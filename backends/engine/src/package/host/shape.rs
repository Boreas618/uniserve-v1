//! Meta device backend (`device = "meta"` / [`ShapeHost`]): runs model `open`, `state`, `next`,
//! `forward`, and `draft` over strided/offset [`MetaTensor`] views using `hlse-builtins`
//! wasm kernels directly with zero hardcoded operator switches.

use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, Mutex};

use hlse::checkpoint::Layout;
use hlse::interface::Interface;
use hlse::mesh::{DeviceMesh, Split};
use hlse::objects::{Device, Module, Scheduler, Tensor};
use hlse::progress::Acceptance;
use ops::family::{ExpertOrder, ExpertShape};
use registry::{
    Access, Extent, Fault, Handle, Handles, HostObject, Koid, ObjectEntry, Objects, Term,
    decode_borrowed, koid, module_extra_borrows, ok_reply, reply, tensor_extra_borrows,
};
use service::lock;
use tensor::DType;

use crate::storage::context::StateField;

use super::backends::{
    CheckpointBackend, CheckpointHost, GraphBackend, RequestRecords, RequestStoreBackend,
    interface_access,
};
use super::files::{Files, concatenated, extents, holds, shard, staged};
use super::{FIELD, PAGES, Paged, Record, code, contiguous_strides, declared_fields, dtype};

/// A strided, offset tensor view on the `"meta"` device: holds zero device storage while
/// preserving exact shapes, element strides, storage offsets, dtypes, and optional host bytes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct MetaTensor {
    pub(crate) shape: Vec<usize>,
    pub(crate) strides: Vec<usize>,
    pub(crate) offset: usize,
    pub(crate) dtype: DType,
    pub(crate) host_bytes: Option<Vec<u8>>,
}

impl MetaTensor {
    /// A row-major contiguous meta tensor of `shape` and `dtype`.
    pub(crate) fn contiguous(shape: Vec<usize>, dtype: DType) -> Self {
        let strides = contiguous_strides(&shape);
        Self {
            shape,
            strides,
            offset: 0,
            dtype,
            host_bytes: None,
        }
    }

    /// A host-resident meta tensor carrying raw little-endian `bytes`.
    pub(crate) fn host(shape: Vec<usize>, dtype: DType, bytes: Vec<u8>) -> Self {
        let strides = contiguous_strides(&shape);
        Self {
            shape,
            strides,
            offset: 0,
            dtype,
            host_bytes: Some(bytes),
        }
    }

    /// Reshapes this view to `new_shape`, checking element count equality.
    pub(crate) fn reshape(&self, new_shape: Vec<usize>) -> Result<Self, String> {
        let old_count: usize = self.shape.iter().product();
        let new_count: usize = new_shape.iter().product();
        if old_count != new_count {
            return Err(format!("{:?} viewed as {new_shape:?}", self.shape));
        }
        Ok(Self {
            strides: contiguous_strides(&new_shape),
            shape: new_shape,
            offset: self.offset,
            dtype: self.dtype,
            host_bytes: self.host_bytes.clone(),
        })
    }

    /// Narrows `axis` to `start..start + len`, advancing `offset` by `start * strides[axis]`.
    pub(crate) fn narrow(&self, axis: usize, start: usize, len: usize) -> Result<Self, String> {
        let rank = self.shape.len();
        let extent = self
            .shape
            .get(axis)
            .copied()
            .ok_or_else(|| format!("a tensor of {rank} axes has no axis {axis}"))?;
        if start.checked_add(len).is_none_or(|end| end > extent) {
            return Err(format!("entries {start}..+{len} of {extent}"));
        }
        let mut shape = self.shape.clone();
        shape[axis] = len;
        let offset = self.offset + start * self.strides[axis];
        Ok(Self {
            shape,
            strides: self.strides.clone(),
            offset,
            dtype: self.dtype,
            host_bytes: None,
        })
    }

    /// Swaps axes `first` and `second` in both `shape` and `strides`.
    pub(crate) fn transpose(&self, first: usize, second: usize) -> Result<Self, String> {
        let rank = self.shape.len();
        if first >= rank || second >= rank {
            return Err(format!(
                "transpose({first}, {second}) out of bounds for rank {rank}"
            ));
        }
        let mut shape = self.shape.clone();
        let mut strides = self.strides.clone();
        shape.swap(first, second);
        strides.swap(first, second);
        Ok(Self {
            shape,
            strides,
            offset: self.offset,
            dtype: self.dtype,
            host_bytes: None,
        })
    }

    /// Reorders axes according to permutation `dims`.
    pub(crate) fn permute(&self, dims: &[usize]) -> Result<Self, String> {
        let rank = self.shape.len();
        if dims.len() != rank {
            return Err(format!("permute({dims:?}) does not match rank {rank}"));
        }
        let mut seen = vec![false; rank];
        let mut shape = Vec::with_capacity(rank);
        let mut strides = Vec::with_capacity(rank);
        for &axis in dims {
            if axis >= rank || seen[axis] {
                return Err(format!("invalid permutation {dims:?} for rank {rank}"));
            }
            seen[axis] = true;
            shape.push(self.shape[axis]);
            strides.push(self.strides[axis]);
        }
        Ok(Self {
            shape,
            strides,
            offset: self.offset,
            dtype: self.dtype,
            host_bytes: None,
        })
    }

    /// Broadcasts to `target` with stride 0 on expanded/prepended axes.
    pub(crate) fn broadcast_as(&self, target: Vec<usize>) -> Result<Self, String> {
        let rank = self.shape.len();
        if target.len() < rank {
            return Err(format!(
                "cannot broadcast {:?} to lower-rank {target:?}",
                self.shape
            ));
        }
        let lead = target.len() - rank;
        let mut strides = Vec::with_capacity(target.len());
        for (i, &t_dim) in target.iter().enumerate() {
            if i < lead {
                strides.push(0);
            } else {
                let s_dim = self.shape[i - lead];
                let s_stride = self.strides[i - lead];
                if s_dim == t_dim {
                    strides.push(s_stride);
                } else if s_dim == 1 {
                    strides.push(0);
                } else {
                    return Err(format!(
                        "cannot broadcast {:?} to {target:?} along axis {i}",
                        self.shape
                    ));
                }
            }
        }
        Ok(Self {
            shape: target,
            strides,
            offset: self.offset,
            dtype: self.dtype,
            host_bytes: None,
        })
    }

    /// The bytes this view addresses read as elements of `target`, as the CUDA host's
    /// `Tensor::view` reads them, so a profile run refuses what a serving run refuses: the
    /// strides and the start restated in the new element size (`tensor::Layout::reinterpreted`),
    /// a broadcast axis staying one.
    pub(crate) fn view_as(&self, target: DType) -> Result<Self, String> {
        if self.dtype == target {
            return Ok(self.clone());
        }
        let from = self
            .dtype
            .size_in_bytes()
            .ok_or_else(|| format!("{:?} has no whole-byte size", self.dtype))?;
        let to = target
            .size_in_bytes()
            .ok_or_else(|| format!("{target:?} has no whole-byte size"))?;
        let layout = tensor::Layout::new(
            tensor::Shape::from(self.shape.clone()),
            self.strides.clone(),
            self.offset,
        )
        .reinterpreted(from, to)
        .map_err(|error| format!("viewing {:?} as {target:?}: {error}", self.dtype))?;
        Ok(Self {
            shape: layout.dims().to_vec(),
            strides: layout.stride().to_vec(),
            offset: layout.start_offset(),
            dtype: target,
            host_bytes: self.host_bytes.clone(),
        })
    }
}

fn meta_ref(handles: &Handles<ObjectEntry>, handle: Handle) -> Result<&MetaTensor, String> {
    handles
        .check(handle, Objects::TENSOR_INTERFACE, Access::Read)
        .ok()
        .and_then(ObjectEntry::downcast_ref::<MetaTensor>)
        .ok_or_else(|| format!("no tensor is named {handle}"))
}

/// The bytes of the storage a meta tensor would view that it reaches.
fn meta_extent(tensor: &MetaTensor) -> Extent {
    super::extent(tensor.offset, &tensor.shape, &tensor.strides, tensor.dtype)
}

/// Lends the instance a meta tensor with `access` until `term` ends; a full table lends nothing
/// (the handle `0`, which names nothing).
fn lend_meta_tensor(
    handles: &mut Handles<ObjectEntry>,
    tensor: MetaTensor,
    access: Access,
    term: Term,
) -> Handle {
    let extent = meta_extent(&tensor);
    handles
        .lend(
            Objects::TENSOR_INTERFACE,
            ObjectEntry::payload(tensor),
            extent,
            access,
            term,
        )
        .unwrap_or(0)
}

fn adopt_meta(handles: &mut Handles<ObjectEntry>, tensor: MetaTensor, access: Access) -> Handle {
    lend_meta_tensor(handles, tensor, access, Term::Mount)
}

fn lend_meta(handles: &mut Handles<ObjectEntry>, tensor: MetaTensor, access: Access) -> Handle {
    lend_meta_tensor(handles, tensor, access, Term::Call)
}

/// Names a view of `source`'s meta tensor: within the bytes `source` names, with its access and
/// term (`Handles::derive`).
fn derive_meta(
    handles: &mut Handles<ObjectEntry>,
    source: Handle,
    tensor: MetaTensor,
) -> Result<Handle, String> {
    let access = handles
        .info(source)
        .map_err(|fault| fault.to_string())?
        .access;
    let extent = meta_extent(&tensor);
    handles
        .derive(source, ObjectEntry::payload(tensor), extent, access)
        .map_err(|fault| fault.to_string())
}

/// Names `source`'s meta tensor reshaped: a view of a contiguous source ([`derive_meta`]), and a
/// tensor of its own for a strided one, which a device copies to reshape, with the source's
/// access and term.
fn reshape_meta(
    handles: &mut Handles<ObjectEntry>,
    source: Handle,
    tensor: MetaTensor,
) -> Result<Handle, String> {
    let contiguous =
        meta_ref(handles, source)?.strides == contiguous_strides(&meta_ref(handles, source)?.shape);
    if contiguous {
        return derive_meta(handles, source, tensor);
    }
    let info = handles.info(source).map_err(|fault| fault.to_string())?;
    let extent = meta_extent(&tensor);
    handles
        .lend(
            info.interface,
            ObjectEntry::payload(tensor),
            extent,
            info.access,
            info.term,
        )
        .map_err(|fault| fault.to_string())
}

/// Summary of model layout discovered by running one-token forward/draft on the `"meta"` device.
pub(crate) struct ShapeSummary {
    /// The width and element type of the model's hidden rows, its forward's last hidden state.
    pub(crate) hidden: Option<(usize, DType)>,
    /// The ids the model's logits span, their last extent.
    pub(crate) vocabulary: Option<usize>,
    pub(crate) paged: Paged,
    pub(crate) rows: BTreeMap<String, (Vec<usize>, DType)>,
    pub(crate) history: Option<(usize, usize)>,
    pub(crate) routed: Option<ExpertShape>,
    pub(crate) routed_blocks: BTreeMap<String, u32>,
}

/// The `"meta"` device backend (`device = "meta"`): executes model `open` and `forward` via
/// `hlse-builtins` wasm kernels over [`MetaTensor`] views, with no-op `Module::launch` and
/// `Graph::replay`.
pub(crate) struct ShapeHost {
    checkpoint: Arc<weights::Checkpoint>,
    /// Cached checkpoint file reader filtered by unread components.
    files: Files,
    load_format: String,
    drafts: u32,
    /// How the deployment's verifications accept drafts (`Checkpoint::acceptance`).
    acceptance: hlse::progress::Acceptance,
    /// Each appended context whose fields a kernel borrowed (`context_pages`).
    paged: Paged,
    rows: BTreeMap<String, (Vec<usize>, DType)>,
    hidden: Option<(usize, DType)>,
    vocabulary: Option<usize>,
    routed_blocks: BTreeMap<String, u32>,
    history: Option<(usize, usize)>,
    routed: Option<ExpertShape>,
    order: ExpertOrder,
    /// The identity of the present half of each context lent to the call in progress (the same
    /// in every instance whose handle names it), its name, and the fields each of its layers
    /// keeps when the model declared the context overwritten.
    contexts: Vec<(Koid, String, Vec<StateField>)>,
    record: Option<Record>,
    /// The rank's place in each block of the model that holds it (`Checkpoint::mesh`), for a
    /// model placed by its blocks; `None` for a whole model, which reads no block's place.
    blocks: Option<BTreeMap<String, DeviceMesh>>,
}

impl ShapeHost {
    /// Creates a meta-device host for `checkpoint` using `"safetensors"` load format by default.
    pub(crate) fn new(checkpoint: Arc<weights::Checkpoint>) -> Self {
        let files = Files::of(&checkpoint);
        Self {
            checkpoint,
            files,
            load_format: "safetensors".to_owned(),
            drafts: 0,
            acceptance: hlse::progress::Acceptance::default(),
            paged: Paged::new(),
            rows: BTreeMap::new(),
            hidden: None,
            vocabulary: None,
            routed_blocks: BTreeMap::new(),
            history: None,
            routed: None,
            order: ExpertOrder::new(),
            contexts: Vec::new(),
            record: None,
            blocks: None,
        }
    }

    /// Binds the rank's place in each block of the model that holds it, and the components no
    /// block of the deployment reads.
    pub(crate) fn placed_in(
        mut self,
        blocks: BTreeMap<String, DeviceMesh>,
        unread: Vec<String>,
    ) -> Self {
        self.blocks = Some(blocks);
        self.files = Files::of(&self.checkpoint).without(&unread);
        self
    }

    /// Sets the deployment weight load format (`"safetensors"` or `"dummy"`).
    pub(crate) fn with_format(mut self, format: impl Into<String>) -> Self {
        self.load_format = format.into();
        self
    }

    /// Sets the speculative draft count exposed through `Checkpoint::drafts`.
    pub(crate) fn with_drafts(mut self, drafts: u32) -> Self {
        self.drafts = drafts;
        self
    }

    /// Sets how the deployment's verifications accept drafts, exposed through
    /// `Checkpoint::acceptance`.
    pub(crate) fn with_acceptance(mut self, acceptance: hlse::progress::Acceptance) -> Self {
        self.acceptance = acceptance;
        self
    }

    /// Sets the deployment expert slot order.
    pub(crate) fn ordered(mut self, order: ExpertOrder) -> Self {
        self.order = order;
        self
    }

    /// Registers `Checkpoint`, `Tensor`, `Device` (`"meta"`), `Module` (no-op), `Graph` (no-op),
    /// and `Scheduler` backends into [`Objects`]. Zero `Tracer` or compare hook is installed: every
    /// operator executes through registered wasm kernels.
    ///
    /// The device is a service every module instance of the store is lent when it starts; the
    /// checkpoint is lent to a model for the call that opens it, as it is on the rank
    /// ([`super::backends::tensor_objects`]).
    pub(crate) fn into_objects(
        self,
        store: &Arc<crate::stats::Store>,
        egress: Arc<dyn registry::Egress>,
    ) -> (Objects, Arc<Mutex<Self>>) {
        let host = Arc::new(Mutex::new(self));
        let mut objects = store.objects(egress);
        // The checkpoint is lent to a model for the call that opens it.
        objects.register_backend(CheckpointBackend(Arc::clone(&host)));
        objects.register_backend(ShapeTensorBackend(Arc::clone(&host)));
        objects.register_backend_service(ShapeDeviceBackend(Arc::clone(&host)), Access::Write);
        objects.register_backend(ShapeModuleBackend);
        objects.register_backend(GraphBackend);
        objects.register_service::<dyn Scheduler>(
            Box::new(RequestStoreBackend(Arc::clone(&host))),
            Access::Read,
        );
        (objects, host)
    }

    /// Serves the request `waiting` states and its opaque `extras` to the model's `next` until
    /// [`Self::end_next`].
    pub(crate) fn begin_next(
        &mut self,
        waiting: crate::package::Waiting,
        extras: &std::collections::BTreeMap<String, String>,
    ) {
        let extra = if extras.is_empty() {
            HashMap::new()
        } else {
            extras.iter().map(|(k, v)| (k.clone(), v.clone())).collect()
        };
        self.record = Some(Record {
            extra,
            media: waiting.media,
            generated: u64::from(waiting.generated),
            pending: u64::from(waiting.uncomputed),
            prompt: u64::from(waiting.prompt),
            computed: u64::from(waiting.computed),
            in_flight: u64::from(waiting.in_flight),
        });
    }

    pub(crate) fn end_next(&mut self, handles: &mut Handles<ObjectEntry>) {
        self.record = None;
        self.end_call(handles);
    }

    pub(crate) fn prepare_pass(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        contexts: &[(String, hlse::context::Context)],
    ) -> (hlse::model::BatchHandles, Vec<(String, u32, u32)>) {
        // The one token's draws, and a draw of each draft after it for a drafter that draws its
        // drafts (`PrepareArgs::draws`).
        let draws = 2 + match self.acceptance.drafting {
            hlse::progress::Drafting::Sampled => self.drafts as usize,
            hlse::progress::Drafting::Argmax => 0,
        };
        let inputs = [
            lend_meta(
                handles,
                MetaTensor::contiguous(vec![1], DType::U32),
                Access::Read,
            ),
            lend_meta(
                handles,
                MetaTensor::contiguous(vec![1], DType::I32),
                Access::Read,
            ),
            lend_meta(
                handles,
                MetaTensor::contiguous(vec![1], DType::I32),
                Access::Read,
            ),
            lend_meta(
                handles,
                MetaTensor::contiguous(vec![2], DType::U32),
                Access::Read,
            ),
            lend_meta(
                handles,
                MetaTensor::contiguous(vec![1], DType::U32),
                Access::Read,
            ),
            lend_meta(
                handles,
                MetaTensor::contiguous(vec![draws, 1], DType::F32),
                Access::Read,
            ),
            lend_meta(
                handles,
                MetaTensor::contiguous(vec![1], DType::F32),
                Access::Read,
            ),
            // The token after the one token.
            lend_meta(
                handles,
                MetaTensor::contiguous(vec![1], DType::U32),
                Access::Read,
            ),
            // No draft distributions: the one token was drawn from none.
            0,
            lend_meta(
                handles,
                MetaTensor::contiguous(vec![1], DType::I32),
                Access::Read,
            ),
        ];
        let lent = contexts
            .iter()
            .map(|(name, context)| match context.keyed_by_content() {
                true => (name.clone(), 0, 0),
                false => {
                    let (past, present) =
                        self.lend_context(handles, name, declared_fields(context));
                    (name.clone(), past, present)
                }
            })
            .collect();
        (inputs, lent)
    }

    pub(crate) fn finish_pass(&mut self, handles: &mut Handles<ObjectEntry>) {
        self.end_call(handles);
    }

    /// Records what the outputs of the model's forward over extents state: the width and
    /// element type of its last hidden state `hidden`, and the vocabulary, the last extent of
    /// the logits `logits` it computes of that state (`Model::compute_logits`).
    pub(crate) fn record_outputs(
        &mut self,
        handles: &Handles<ObjectEntry>,
        hidden: Option<u32>,
        logits: Option<u32>,
    ) {
        if let Some(handle) = logits
            && let Ok(meta) = meta_ref(handles, handle)
            && let Some(&vocabulary) = meta.shape.last()
            && vocabulary > 0
        {
            self.vocabulary = Some(vocabulary);
        }
        if let Some(handle) = hidden
            && let Ok(meta) = meta_ref(handles, handle)
            && let Some(&width) = meta.shape.last()
        {
            self.hidden = Some((width, meta.dtype));
        }
    }

    pub(crate) fn summary(&self) -> ShapeSummary {
        ShapeSummary {
            hidden: self.hidden,
            vocabulary: self.vocabulary,
            paged: self.paged.clone(),
            rows: self.rows.clone(),
            history: self.history,
            routed: self.routed,
            routed_blocks: self.routed_blocks.clone(),
        }
    }

    fn lend_context(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        name: &str,
        fields: Vec<StateField>,
    ) -> (u32, u32) {
        let (shape, dtype) = self
            .rows
            .get(name)
            .cloned()
            .unwrap_or((vec![1], DType::U32));
        let past = lend_meta(handles, MetaTensor::contiguous(shape, dtype), Access::Read);
        let present = lend_meta(
            handles,
            MetaTensor::contiguous(vec![0], DType::U8),
            Access::Write,
        );
        if let Some(identity) = koid(handles, present) {
            self.contexts.push((identity, name.to_owned(), fields));
        }
        (past, present)
    }

    /// The context lent to the call in progress whose present half `present` names.
    fn context_of(
        &self,
        handles: &Handles<ObjectEntry>,
        present: u32,
    ) -> Option<&(Koid, String, Vec<StateField>)> {
        let identity = koid(handles, present)?;
        self.contexts.iter().find(|(lent, ..)| *lent == identity)
    }

    /// Field `name` of the overwritten context whose present half is `present`, lent for the
    /// one-token probe: one request of one token (a step of one stride, span one), its page at
    /// offset zero of an arena of one state of the field, and no state kept after each token.
    fn context_field(
        &self,
        handles: &mut Handles<ObjectEntry>,
        present: u32,
        name: &str,
    ) -> Result<(Vec<u32>, Vec<u64>), String> {
        let (_, context, fields) = self
            .context_of(handles, present)
            .ok_or_else(|| format!("tensor {present} is the half of no context"))?;
        let field = fields
            .iter()
            .find(|field| field.name == name)
            .ok_or_else(|| format!("the context `{context}` declares no field `{name}`"))?;
        let elements = field.dims.iter().product::<usize>();

        // Span and checkpoint columns are U32, page columns I64 byte offsets, and the arena one
        // axis of the field's elements (`hlse::context::Field`).
        let column = |length: usize| Some(MetaTensor::contiguous(vec![length], DType::U32));
        let pages = || Some(MetaTensor::contiguous(vec![1], DType::I64));
        let tensors = [
            column(2),
            column(1),
            pages(),
            column(1),
            pages(),
            Some(MetaTensor::contiguous(vec![elements], field.dtype)),
            None,
            column(1),
        ];
        let lent = FIELD.lend(tensors, |tensor, access| lend_meta(handles, tensor, access));
        // A page of one position: the probe keeps no checkpoint inside a step.
        Ok((lent, vec![1, 1]))
    }

    /// Field `name` of the appended context whose present half is `present`, lent for the
    /// one-token probe: one row of one token over one block of one position, the row's table
    /// one block, and the kernel workspace one byte. The context is recorded as one whose fields
    /// the function in progress borrows, which makes it a context of pages ([`ShapeSummary`]).
    fn context_pages(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        present: u32,
        name: &str,
    ) -> Result<(Vec<u32>, Vec<u64>), String> {
        let (_, context, fields) = self
            .context_of(handles, present)
            .ok_or_else(|| format!("tensor {present} is the half of no context"))?;
        let field = fields
            .iter()
            .find(|field| field.name == name)
            .ok_or_else(|| format!("the context `{context}` declares no field `{name}`"))?;
        let (context, entry) = (context.clone(), [&[1, 1], field.dims.as_slice()].concat());
        let dtype = field.dtype;

        self.paged.insert(context);

        let meta = |shape: Vec<usize>, dtype| Some(MetaTensor::contiguous(shape, dtype));
        let tensors = [
            meta(entry, dtype),
            None,
            meta(vec![1], DType::U8),
            meta(vec![1, 1], DType::U32),
            meta(vec![1], DType::U32),
            meta(vec![2], DType::U32),
            meta(vec![1], DType::U32),
            meta(vec![1], DType::I64),
            meta(vec![1], DType::U8),
            meta(vec![1, 1], DType::U32),
            // A step of one stride keeps no drafts.
            None,
        ];
        let lent = PAGES.lend(tensors, |tensor, access| lend_meta(handles, tensor, access));
        // A block of one position, and a step of one stride: one token a row.
        Ok((lent, vec![1, 1]))
    }

    fn end_call(&mut self, handles: &mut Handles<ObjectEntry>) {
        self.contexts.clear();
        handles.end_call();
    }

    fn checkpoint_file(&self, name: &str) -> Result<Vec<u8>, String> {
        self.files.read(name)
    }

    fn checkpoint_holds(&self, name: &str) -> Result<bool, String> {
        if self.load_format == "dummy" {
            return Ok(false);
        }
        Ok(holds(&self.checkpoint, name))
    }

    fn checkpoint_mesh(&self, block: &str) -> Result<DeviceMesh, String> {
        super::block_mesh(self.blocks.as_ref(), block)
    }

    /// The read of the checkpoint's tensor `name` (its part `split` of axis `axis`) as a meta
    /// tensor of the extents and the element type the device read gives it: a floating tensor in
    /// the requested floating type, any other in its stored one.
    fn checkpoint_tensor(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        name: &str,
        (axis, split): (u32, Split),
        dtype: DType,
        layout: hlse::checkpoint::Layout,
    ) -> Result<u32, String> {
        if self.load_format == "dummy" {
            return Err(format!(
                "load_format = \"dummy\" does not read checkpoint weight `{name}`"
            ));
        }
        let (mut dims, stored) = extents(&self.checkpoint, name)
            .ok_or_else(|| format!("the checkpoint holds no tensor `{name}`"))?;
        if split.parts > 1 {
            let (_, selection) = shard(name, &dims, (axis, split))?;
            for (axis, runs) in selection {
                dims[axis as usize] = runs.iter().map(|(_, len)| *len as usize).sum();
            }
        }
        weights::check_arrange(name, &dims, layout).map_err(|error| error.to_string())?;
        let read = MetaTensor::contiguous(layout.extents(&dims), read_type(stored, dtype));
        Ok(adopt_meta(handles, read, Access::Read))
    }

    /// The read of the entries `parts` names, viewed with the extents `shape`, as a meta tensor
    /// ([`Self::checkpoint_tensor`]).
    fn checkpoint_select(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        parts: &[hlse::base::Part],
        (shape, dtype): (&[usize], DType),
        layout: hlse::checkpoint::Layout,
    ) -> Result<u32, String> {
        if self.load_format == "dummy" {
            return Err("load_format = \"dummy\" does not read checkpoint shards".to_owned());
        }
        let (first, _) = parts.first().ok_or("a read of no parts")?;
        let (_, stored) = extents(&self.checkpoint, first)
            .ok_or_else(|| format!("the checkpoint holds no tensor `{first}`"))?;

        // A read that states no extents is viewed in its parts' own: their first axes summed,
        // as the launching host reads it (`Weights::concat`).
        let shape = match shape {
            [] => {
                let (stage, staged) = staged(&self.checkpoint, parts)?;
                concatenated(&staged, |name| extents(stage, name).map(|(dims, _)| dims))?.0
            }
            stated => stated.to_vec(),
        };
        weights::check_arrange(first, &shape, layout).map_err(|error| error.to_string())?;
        let read = MetaTensor::contiguous(layout.extents(&shape), read_type(stored, dtype));
        Ok(adopt_meta(handles, read, Access::Read))
    }

    /// Records routed block `block` and the model's routed shape, the last block's.
    fn routed(&mut self, block: &str, shape: ExpertShape) -> Vec<u32> {
        if !block.is_empty() {
            self.routed_blocks.insert(block.to_owned(), shape.experts);
        }
        self.routed = Some(shape);
        self.order.get(block).cloned().unwrap_or_default()
    }

    fn copy(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        to: u32,
        from: u32,
    ) -> Result<(), String> {
        let src = meta_ref(handles, from)?.clone();
        if let Some((_, context, _)) = self.context_of(handles, to) {
            self.rows.insert(context.clone(), (src.shape, src.dtype));
            return Ok(());
        }
        // Regular tensor copy (used by `ToDevice`, `InvFreq`, `Cat`, `Concat`, `SliceSet`): the
        // target keeps its shape, which the source must have, as the CUDA host's copy requires.
        let mut dst = meta_ref(handles, to)?.clone();
        if dst.shape != src.shape {
            return Err(format!(
                "copy_from: tensor {from} of {:?} into tensor {to} of {:?}",
                src.shape, dst.shape
            ));
        }
        if src.host_bytes.is_some() && dst.dtype == src.dtype {
            dst.host_bytes = src.host_bytes;
            handles
                .rebind(to, Objects::TENSOR_INTERFACE, ObjectEntry::payload(dst))
                .map_err(|fault| fault.to_string())?;
        }
        Ok(())
    }

    /// Records the model's declared token history, `width` ids before each row and `fill`
    /// before a sequence's start, and lends a `[1, width]` U32 history of extents: a forward over
    /// extents reads no ids.
    fn token_history(&mut self, handles: &mut Handles<ObjectEntry>, width: u32, fill: u32) -> u32 {
        self.history = Some((width as usize, fill as usize));
        lend_meta(
            handles,
            MetaTensor::contiguous(vec![1, width as usize], DType::U32),
            Access::Read,
        )
    }

    fn tensor_reshape(
        &self,
        handles: &mut Handles<ObjectEntry>,
        tensor: u32,
        shape: &[u64],
    ) -> Result<u32, String> {
        let shape: Vec<usize> = shape.iter().map(|&extent| extent as usize).collect();
        let viewed = meta_ref(handles, tensor)?.reshape(shape)?;
        reshape_meta(handles, tensor, viewed)
    }

    fn tensor_narrow(
        &self,
        handles: &mut Handles<ObjectEntry>,
        tensor: u32,
        axis: u32,
        start: u64,
        len: u64,
    ) -> Result<u32, String> {
        let viewed =
            meta_ref(handles, tensor)?.narrow(axis as usize, start as usize, len as usize)?;
        derive_meta(handles, tensor, viewed)
    }

    fn tensor_transpose(
        &self,
        handles: &mut Handles<ObjectEntry>,
        tensor: u32,
        first: u32,
        second: u32,
    ) -> Result<u32, String> {
        let viewed = meta_ref(handles, tensor)?.transpose(first as usize, second as usize)?;
        derive_meta(handles, tensor, viewed)
    }

    fn tensor_permute(
        &self,
        handles: &mut Handles<ObjectEntry>,
        tensor: u32,
        dims: &[u32],
    ) -> Result<u32, String> {
        let dims: Vec<usize> = dims.iter().map(|&d| d as usize).collect();
        let viewed = meta_ref(handles, tensor)?.permute(&dims)?;
        derive_meta(handles, tensor, viewed)
    }

    fn tensor_broadcast_as(
        &self,
        handles: &mut Handles<ObjectEntry>,
        tensor: u32,
        shape: &[u64],
    ) -> Result<u32, String> {
        let shape: Vec<usize> = shape.iter().map(|&d| d as usize).collect();
        let viewed = meta_ref(handles, tensor)?.broadcast_as(shape)?;
        derive_meta(handles, tensor, viewed)
    }

    fn tensor_view_as(
        &self,
        handles: &mut Handles<ObjectEntry>,
        tensor: u32,
        element: u32,
    ) -> Result<u32, String> {
        let viewed = meta_ref(handles, tensor)?.view_as(dtype(element)?)?;
        derive_meta(handles, tensor, viewed)
    }
}

impl CheckpointHost for ShapeHost {
    fn checkpoint_file(&self, name: &str) -> Result<Vec<u8>, String> {
        ShapeHost::checkpoint_file(self, name)
    }

    fn checkpoint_holds(&mut self, name: &str) -> Result<bool, String> {
        ShapeHost::checkpoint_holds(self, name)
    }

    fn checkpoint_tensor(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        name: &str,
        split: (u32, Split),
        dtype: DType,
        layout: Layout,
    ) -> Result<u32, String> {
        ShapeHost::checkpoint_tensor(self, handles, name, split, dtype, layout)
    }

    fn checkpoint_select(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        parts: &[hlse::base::Part],
        target: (&[usize], DType),
        layout: Layout,
    ) -> Result<u32, String> {
        ShapeHost::checkpoint_select(self, handles, parts, target, layout)
    }

    fn checkpoint_mesh(&self, block: &str) -> Result<DeviceMesh, String> {
        ShapeHost::checkpoint_mesh(self, block)
    }

    fn checkpoint_format(&self) -> &str {
        &self.load_format
    }

    fn checkpoint_drafts(&self) -> u32 {
        self.drafts
    }

    fn checkpoint_acceptance(&self) -> &Acceptance {
        &self.acceptance
    }
}

impl RequestRecords for ShapeHost {
    fn request_record(&self, request: u64) -> Option<&Record> {
        self.record.as_ref().filter(|_| request == 0)
    }
}

struct ShapeTensorBackend(Arc<Mutex<ShapeHost>>);

impl HostObject for ShapeTensorBackend {
    fn interface(&self) -> &'static str {
        <dyn Tensor as Interface>::NAME
    }

    fn access(&self, method: u32) -> Access {
        interface_access::<dyn Tensor>(method, Access::Write)
    }

    fn extra_borrows(
        &self,
        handle: Handle,
        method: u32,
        input: &[u8],
    ) -> std::result::Result<Vec<(&'static str, Vec<(Handle, Access)>)>, Fault> {
        tensor_extra_borrows(handle, method, input)
    }

    fn call(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        handle: Handle,
        method: u32,
        input: &[u8],
    ) -> hlse::Result<Vec<u8>> {
        let mut host = lock(&self.0);
        match method {
            <dyn Tensor>::SHAPE => reply(meta_ref(handles, handle).map(|m| {
                m.shape
                    .iter()
                    .map(|&extent| extent as u64)
                    .collect::<Vec<_>>()
            })),
            <dyn Tensor>::DTYPE => reply(meta_ref(handles, handle).and_then(|m| code(m.dtype))),
            <dyn Tensor>::RESHAPE => {
                let (shape,): (Vec<u64>,) = hlse::abi::decode(input)?;
                reply(host.tensor_reshape(handles, handle, &shape))
            }
            <dyn Tensor>::NARROW => {
                let (axis, start, len): (u32, u64, u64) = hlse::abi::decode(input)?;
                reply(host.tensor_narrow(handles, handle, axis, start, len))
            }
            <dyn Tensor>::RELEASE => {
                handles.release(handle);
                ok_reply(&())
            }
            <dyn Tensor>::COPY_FROM => {
                let (from,): (u32,) = hlse::abi::decode(input)?;
                reply(host.copy(handles, handle, from))
            }
            <dyn Tensor>::ALL_REDUCE => reply(meta_ref(handles, handle).map(drop)),
            <dyn Tensor>::ALL_GATHER_INTO | <dyn Tensor>::ALL_TO_ALL_INTO => {
                let (_axis, send): (u32, u32) = hlse::abi::decode(input)?;
                reply(meta_ref(handles, send).and_then(|_| meta_ref(handles, handle).map(drop)))
            }
            <dyn Tensor>::START_ALL_TO_ALL_INTO => {
                let (_axis, send): (u32, u32) = hlse::abi::decode(input)?;
                reply(meta_ref(handles, send).and_then(|_| meta_ref(handles, handle).map(|_| 0u32)))
            }
            <dyn Tensor>::START_GATHER_ROWS => reply(meta_ref(handles, handle).map(|_| 0u32)),
            <dyn Tensor>::BROADCAST => reply(
                meta_ref(handles, handle)
                    .cloned()
                    .map(|meta| adopt_meta(handles, meta, Access::Write)),
            ),
            <dyn Tensor>::CONTEXT_FIELD => {
                let (_layer, name): (u64, &str) = decode_borrowed(input)?;
                reply(host.context_field(handles, handle, name))
            }
            <dyn Tensor>::STRIDES => reply(
                meta_ref(handles, handle)
                    .map(|m| m.strides.iter().map(|&s| s as u64).collect::<Vec<_>>()),
            ),
            <dyn Tensor>::OFFSET => reply(meta_ref(handles, handle).map(|m| m.offset as u64)),
            <dyn Tensor>::TRANSPOSE => {
                let (first, second): (u32, u32) = hlse::abi::decode(input)?;
                reply(host.tensor_transpose(handles, handle, first, second))
            }
            <dyn Tensor>::PERMUTE => {
                let (dims,): (Vec<u32>,) = hlse::abi::decode(input)?;
                reply(host.tensor_permute(handles, handle, &dims))
            }
            <dyn Tensor>::BROADCAST_AS => {
                let (shape,): (Vec<u64>,) = hlse::abi::decode(input)?;
                reply(host.tensor_broadcast_as(handles, handle, &shape))
            }
            <dyn Tensor>::VIEW_AS => {
                let (element,): (u32,) = hlse::abi::decode(input)?;
                reply(host.tensor_view_as(handles, handle, element))
            }
            <dyn Tensor>::READ_BYTES => reply(meta_ref(handles, handle).map(|m| {
                m.host_bytes.clone().unwrap_or_else(|| {
                    let count: usize = m.shape.iter().product();
                    vec![0u8; count * m.dtype.size_in_bytes().unwrap_or(1)]
                })
            })),
            <dyn Tensor>::CONTEXT_PAGES => {
                let (_layer, name): (u64, &str) = decode_borrowed(input)?;
                reply(host.context_pages(handles, handle, name))
            }
            <dyn Tensor>::DISPATCH => {
                let (_axis, ids, _weights): (u32, u32, u32) = hlse::abi::decode(input)?;
                reply(dispatched(handles, handle, ids))
            }
            <dyn Tensor>::COMBINE_INTO => {
                let (_axis, sums): (u32, u32) = hlse::abi::decode(input)?;
                reply(meta_ref(handles, sums).and_then(|_| meta_ref(handles, handle).map(drop)))
            }
            <dyn Tensor>::CONTEXT_CONTENT => ok_reply(&Vec::<(String, u32)>::new()),
            other => Err(hlse::interface::unknown(self.interface(), other)),
        }
    }
}

/// What a dispatch of the rows `hidden` with their routes `ids` delivers under the meta device,
/// which meets no other rank: rows of the extents it sent, lent as a dispatch lends them (the
/// rows, ids, weights and live count read-only, the sums writable).
fn dispatched(
    handles: &mut Handles<ObjectEntry>,
    hidden: u32,
    ids: u32,
) -> Result<Vec<u32>, String> {
    let (rows, dtype) = {
        let hidden = meta_ref(handles, hidden)?;
        (hidden.shape.clone(), hidden.dtype)
    };
    let routes = meta_ref(handles, ids)?.shape.clone();
    let lent = [
        (MetaTensor::contiguous(rows.clone(), dtype), Access::Read),
        (
            MetaTensor::contiguous(routes.clone(), DType::U32),
            Access::Read,
        ),
        (MetaTensor::contiguous(routes, DType::F32), Access::Read),
        (MetaTensor::contiguous(vec![1], DType::U32), Access::Read),
        (MetaTensor::contiguous(rows, dtype), Access::Write),
    ];
    Ok(lent
        .into_iter()
        .map(|(tensor, access)| lend_meta(handles, tensor, access))
        .collect())
}

struct ShapeDeviceBackend(Arc<Mutex<ShapeHost>>);

impl HostObject for ShapeDeviceBackend {
    fn interface(&self) -> &'static str {
        <dyn Device as Interface>::NAME
    }

    fn access(&self, method: u32) -> Access {
        interface_access::<dyn Device>(method, Access::Write)
    }

    fn call(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        _handle: Handle,
        method: u32,
        input: &[u8],
    ) -> hlse::Result<Vec<u8>> {
        let mut host = lock(&self.0);
        match method {
            <dyn Device>::TENSOR_TEMPORARY | <dyn Device>::TENSOR_NEW => {
                let (shape, element): (Vec<u64>, u32) = hlse::abi::decode(input)?;
                let shape = shape.iter().map(|&extent| extent as usize).collect();
                reply(dtype(element).map(|dt| {
                    adopt_meta(handles, MetaTensor::contiguous(shape, dt), Access::Write)
                }))
            }
            <dyn Device>::TENSOR_HOST => {
                let (shape, element, bytes): (Vec<u64>, u32, Vec<u8>) = hlse::abi::decode(input)?;
                let shape = shape.iter().map(|&extent| extent as usize).collect();
                reply(dtype(element).map(|dt| {
                    adopt_meta(handles, MetaTensor::host(shape, dt, bytes), Access::Write)
                }))
            }
            <dyn Device>::COMPILE_MODULE => {
                let handle = handles
                    .lend(
                        Objects::MODULE_INTERFACE,
                        ObjectEntry::payload(()),
                        Extent::whole(),
                        Access::Read,
                        Term::Mount,
                    )
                    .map_err(|fault| hlse::Error::new(fault.to_string()))?;
                ok_reply(&handle)
            }
            <dyn Device>::ROUTED => {
                let (block, experts, top, intermediate, hidden): (&str, u32, u32, u32, u32) =
                    decode_borrowed(input)?;
                let shape = ExpertShape {
                    experts,
                    intermediate,
                    top,
                    hidden,
                };
                ok_reply(&host.routed(block, shape))
            }
            <dyn Device>::WAIT => ok_reply(&()),
            <dyn Device>::PROPERTIES => reply(crate::modules::kernels::properties()),
            // A meta forward lends no step: every row holds a token, nothing counts load, and
            // it meets no other rank.
            <dyn Device>::LIVE_ROWS | <dyn Device>::EXPERT_LOAD => ok_reply(&0u32),
            <dyn Device>::SYMMETRIC => ok_reply(&Option::<(Vec<u32>, u64, u64)>::None),
            // A forward over extents alone is lent no sampling record.
            <dyn Device>::SAMPLING => ok_reply(&Option::<Vec<u32>>::None),
            <dyn Device>::TOKEN_HISTORY => {
                let (width, fill): (u32, u32) = hlse::abi::decode(input)?;
                ok_reply(&host.token_history(handles, width, fill))
            }
            // Return meta F32 tensors matching each requested shape (ABI parity with
            // `DeviceBackend::call`).
            <dyn Device>::TENSOR_NORMAL => {
                let (shapes, _seed): (Vec<Vec<u64>>, u64) = hlse::abi::decode(input)?;
                let drawn: Vec<u32> = shapes
                    .iter()
                    .map(|shape| {
                        let shape = shape.iter().map(|&extent| extent as usize).collect();
                        adopt_meta(
                            handles,
                            MetaTensor::contiguous(shape, DType::F32),
                            Access::Write,
                        )
                    })
                    .collect();
                ok_reply(&drawn)
            }
            // A meta forward starts nothing, so it finishes nothing.
            <dyn Device>::FINISH => ok_reply(&()),
            // It meets no other rank, so no axis has symmetric buffers.
            <dyn Device>::SYMMETRIC_RANKS => ok_reply(&Option::<u64>::None),
            // A forward over extents alone loads no module.
            <dyn Device>::LOADS_MODULES => ok_reply(&false),
            other => Err(hlse::interface::unknown(self.interface(), other)),
        }
    }
}

struct ShapeModuleBackend;

impl HostObject for ShapeModuleBackend {
    fn interface(&self) -> &'static str {
        <dyn Module as Interface>::NAME
    }

    fn access(&self, method: u32) -> Access {
        interface_access::<dyn Module>(method, Access::Read)
    }

    fn extra_borrows(
        &self,
        handle: Handle,
        method: u32,
        input: &[u8],
    ) -> std::result::Result<Vec<(&'static str, Vec<(Handle, Access)>)>, Fault> {
        module_extra_borrows(handle, method, input)
    }

    fn call(
        &mut self,
        _handles: &mut Handles<ObjectEntry>,
        _handle: Handle,
        method: u32,
        _input: &[u8],
    ) -> hlse::Result<Vec<u8>> {
        // A meta forward launches nothing, a collective launch or a started one as little as
        // another; a started launch is named to its finish as none.
        match method {
            <dyn Module>::LAUNCH | <dyn Module>::LAUNCH_ALONG => ok_reply(&()),
            <dyn Module>::START | <dyn Module>::START_ALONG => ok_reply(&0u32),
            // A plan's workspace is sized by the module's plan entry on a device, and a meta
            // model loads no module: it has no answer to give, and a guessed one would size the
            // model's memory wrong.
            <dyn Module>::PLAN => reply::<u64>(Err(
                "a meta model loads no module, so no plan entry sizes a call's workspace"
                    .to_owned(),
            )),
            other => Err(hlse::interface::unknown(self.interface(), other)),
        }
    }
}

/// The element type a checkpoint read of a tensor stored as `stored` delivers when `requested`
/// is asked: the requested type when both are floating (the read converts), the stored one
/// otherwise.
fn read_type(stored: DType, requested: DType) -> DType {
    let floating = |dtype: DType| matches!(dtype, DType::BF16 | DType::F16 | DType::F32);
    match floating(stored) && floating(requested) {
        true => requested,
        false => stored,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn context_pages_lends_i64_slots_for_meta_probe() {
        let mut host = ShapeHost::new(Arc::new(weights::Checkpoint::config_only(
            std::path::Path::new("."),
        )));
        let mut handles = Handles::new();
        let (_, present) = host.lend_context(
            &mut handles,
            "kv",
            vec![StateField {
                name: "key".to_owned(),
                dtype: DType::BF16,
                dims: vec![1, 64],
            }],
        );

        let (lent, numbers) = host
            .context_pages(&mut handles, present, "key")
            .expect("context_pages lends probe tensors");
        assert_eq!(numbers, vec![1, 1]);

        let slots = meta_ref(&handles, lent[7]).expect("slots handle is lent");
        assert_eq!(slots.shape, vec![1]);
        assert_eq!(slots.dtype, DType::I64);
    }
}
