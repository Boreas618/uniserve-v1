//! Meta device backend (`device = "meta"` / [`ShapeHost`]): runs model `open`, `state`, `next`,
//! `forward`, and `draft` over strided/offset [`MetaTensor`] views using `evoserve-builtins`
//! wasm kernels directly with zero hardcoded operator switches.

use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, Mutex};

use evoserve::interface::Interface;
use evoserve::mesh::{DeviceMesh, Split};
use evoserve::objects::{
    CheckpointObject, DeviceObject, GraphObject, ModuleObject, RequestStoreObject, TensorObject,
};
use nn::family::{ExpertOrder, ExpertShape};
use registry::{
    Access, Argument, Extent, Fault, Handle, Handles, InterfaceBackend, Koid, ObjectEntry, Objects,
    Term, check_operator_arguments, decode_borrowed, koid, module_extra_borrows, ok_reply, reply,
    tensor_extra_borrows,
};
use service::lock;
use tensor::DType;

use crate::memory::context::StateField;

use super::files::{Files, concatenated, extents, holds, shard, staged};
use super::{
    FIELD, PAGES, Paged, Record, code, contiguous_strides, declared_fields, dtype, opened_key,
    record_field, selected_key,
};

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
        if start.saturating_add(len) > extent {
            return Err(format!("entries {start}..{} of {extent}", start + len));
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
            ObjectEntry::Payload(Box::new(tensor)),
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
        .derive(
            source,
            ObjectEntry::Payload(Box::new(tensor)),
            extent,
            access,
        )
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
            ObjectEntry::Payload(Box::new(tensor)),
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
/// `evoserve-builtins` wasm kernels over [`MetaTensor`] views, with no-op `Module::launch` and
/// `Graph::replay`.
pub(crate) struct ShapeHost {
    checkpoint: Arc<nn::Checkpoint>,
    load_format: String,
    drafts: u32,
    /// How the deployment's verifications accept drafts (`Checkpoint::acceptance`).
    acceptance: evoserve::progress::Acceptance,
    /// Each appended context whose fields a kernel borrowed (`context_pages`).
    paged: Paged,
    rows: BTreeMap<String, (Vec<usize>, DType)>,
    hidden: Option<(usize, DType)>,
    vocabulary: Option<usize>,
    routed_blocks: BTreeMap<String, u32>,
    history: Option<(usize, usize)>,
    routed: Option<ExpertShape>,
    sources: HashMap<u32, String>,
    opening: bool,
    open_tensors: u32,
    order: ExpertOrder,
    /// The identity of the present half of each context lent to the call in progress (the same
    /// in every instance whose handle names it), its name, and the fields each of its layers
    /// keeps when the model declared the context overwritten.
    contexts: Vec<(Koid, String, Vec<StateField>)>,
    record: Option<Record>,
    /// The rank's place in each block of the model that holds it (`Checkpoint::mesh`), for a
    /// model placed by its blocks; `None` for a whole model, which reads no block's place.
    blocks: Option<BTreeMap<String, DeviceMesh>>,
    /// The checkpoint components no block of the deployment reads, whose files the model is
    /// shown none of (`Files::without`).
    unread: Vec<String>,
}

impl ShapeHost {
    /// Creates a meta-device host for `checkpoint` using `"safetensors"` load format by default.
    pub(crate) fn new(checkpoint: Arc<nn::Checkpoint>) -> Self {
        Self {
            checkpoint,
            load_format: "safetensors".to_owned(),
            drafts: 0,
            acceptance: evoserve::progress::Acceptance::default(),
            paged: Paged::new(),
            rows: BTreeMap::new(),
            hidden: None,
            vocabulary: None,
            routed_blocks: BTreeMap::new(),
            history: None,
            routed: None,
            sources: HashMap::new(),
            opening: true,
            open_tensors: 0,
            order: ExpertOrder::new(),
            contexts: Vec::new(),
            record: None,
            blocks: None,
            unread: Vec::new(),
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
        self.unread = unread;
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
    pub(crate) fn with_acceptance(mut self, acceptance: evoserve::progress::Acceptance) -> Self {
        self.acceptance = acceptance;
        self
    }

    /// Sets the deployment expert slot order.
    pub(crate) fn ordered(mut self, order: ExpertOrder) -> Self {
        self.order = order;
        self
    }

    /// Registers `Checkpoint`, `Tensor`, `Device` (`"meta"`), `Module` (no-op), `Graph` (no-op),
    /// and `RequestStore` backends into [`Objects`]. Zero `OperatorBackend` is installed: every
    /// operator executes through registered wasm kernels.
    ///
    /// The device is a service every module instance of the store is lent when it starts; the
    /// checkpoint is lent to a model for the call that opens it, as it is on the rank
    /// ([`super::TensorHost::into_objects`]).
    pub(crate) fn into_objects(self) -> (Objects, Arc<Mutex<Self>>) {
        let host = Arc::new(Mutex::new(self));
        let mut objects = crate::stats::objects();
        // The checkpoint is lent to a model for the call that opens it.
        objects.register_backend(ShapeCheckpointBackend(Arc::clone(&host)));
        objects.register_backend(ShapeTensorBackend(Arc::clone(&host)));
        objects.register_backend_service(ShapeDeviceBackend(Arc::clone(&host)), Access::Write);
        objects.register_backend(ShapeModuleBackend);
        objects.register_backend(ShapeGraphBackend);
        objects.register_service::<dyn RequestStoreObject>(
            Box::new(ShapeRequestStore(Arc::clone(&host))),
            Access::Read,
        );
        (objects, host)
    }

    /// Serves the request `waiting` states to the model's `next` until [`Self::end_next`].
    pub(crate) fn begin_next(&mut self, waiting: crate::package::Waiting) {
        self.record = Some(Record {
            extra: HashMap::new(),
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
        contexts: &[(String, evoserve::context::Context)],
    ) -> (evoserve::model::BatchHandles, Vec<(String, u32, u32)>) {
        self.opening = false;
        // The one token's draws, and a draw of each draft after it for a drafter that draws its
        // drafts (`PrepareArgs::draws`).
        let draws = 2 + match self.acceptance.drafting {
            evoserve::progress::Drafting::Sampled => self.drafts as usize,
            evoserve::progress::Drafting::Argmax => 0,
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

    fn adopt_read(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        tensor: MetaTensor,
        key: Option<String>,
    ) -> u32 {
        let handle = adopt_meta(handles, tensor, Access::Read);
        if let Some(key) = key {
            self.sources.insert(handle, key);
        }
        handle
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
        // axis of the field's elements (`evoserve::context::Field`).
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
            meta(vec![1], DType::U32),
            meta(vec![1], DType::U8),
            meta(vec![1, 1], DType::U32),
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
        Files::of(&self.checkpoint).without(&self.unread).read(name)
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
        layout: evoserve::checkpoint::Layout,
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
        nn::check_arrange(name, &dims, layout).map_err(|error| error.to_string())?;
        let key = opened_key(name, axis, split);
        let read = MetaTensor::contiguous(layout.extents(&dims), read_type(stored, dtype));
        Ok(self.adopt_read(handles, read, Some(key)))
    }

    /// The read of the entries `parts` names, viewed with the extents `shape`, as a meta tensor
    /// ([`Self::checkpoint_tensor`]).
    fn checkpoint_select(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        parts: &[evoserve::base::Part],
        (shape, dtype): (&[usize], DType),
        layout: evoserve::checkpoint::Layout,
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
        nn::check_arrange(first, &shape, layout).map_err(|error| error.to_string())?;
        let read = MetaTensor::contiguous(layout.extents(&shape), read_type(stored, dtype));
        Ok(self.adopt_read(handles, read, Some(selected_key(parts))))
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
                .rebind(
                    to,
                    Objects::TENSOR_INTERFACE,
                    ObjectEntry::Payload(Box::new(dst)),
                )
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
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        tensor: u32,
        shape: &[u64],
    ) -> Result<u32, String> {
        let shape: Vec<usize> = shape.iter().map(|&extent| extent as usize).collect();
        let viewed = meta_ref(handles, tensor)?.reshape(shape)?;
        let key = self.sources.get(&tensor).cloned();
        let handle = reshape_meta(handles, tensor, viewed)?;
        if let Some(key) = key {
            self.sources.insert(handle, key);
        }
        Ok(handle)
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

struct ShapeCheckpointBackend(Arc<Mutex<ShapeHost>>);

impl InterfaceBackend for ShapeCheckpointBackend {
    fn interface(&self) -> &'static str {
        <dyn CheckpointObject as Interface>::NAME
    }

    fn access(&self, method: u32) -> Access {
        <dyn CheckpointObject as Interface>::ACCESS
            .get(method as usize)
            .copied()
            .unwrap_or(Access::Read)
    }

    fn call(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        _handle: Handle,
        method: u32,
        input: &[u8],
    ) -> evoserve::Result<Vec<u8>> {
        let mut host = lock(&self.0);
        match method {
            0 => {
                let (name,): (&str,) = decode_borrowed(input)?;
                reply(host.checkpoint_file(name))
            }
            1 => {
                let (name,): (&str,) = decode_borrowed(input)?;
                reply(host.checkpoint_holds(name))
            }
            2 => {
                let (name, axis, split, element, layout): (
                    &str,
                    u32,
                    Split,
                    u32,
                    evoserve::checkpoint::Layout,
                ) = decode_borrowed(input)?;
                reply(dtype(element).and_then(|dtype| {
                    host.checkpoint_tensor(handles, name, (axis, split), dtype, layout)
                }))
            }
            3 => {
                let (parts, shape, element, layout): (
                    Vec<evoserve::base::Part>,
                    Vec<u64>,
                    u32,
                    evoserve::checkpoint::Layout,
                ) = evoserve::abi::decode(input)?;
                let shape: Vec<usize> = shape.into_iter().map(|extent| extent as usize).collect();
                reply(dtype(element).and_then(|dtype| {
                    host.checkpoint_select(handles, &parts, (&shape, dtype), layout)
                }))
            }
            4 => {
                let (component,): (&str,) = decode_borrowed(input)?;
                reply(host.checkpoint_mesh(component))
            }
            5 => ok_reply(&host.load_format),
            6 => ok_reply(&host.drafts),
            7 => ok_reply(&host.acceptance),
            other => Err(evoserve::interface::unknown(self.interface(), other)),
        }
    }
}

struct ShapeTensorBackend(Arc<Mutex<ShapeHost>>);

impl InterfaceBackend for ShapeTensorBackend {
    fn interface(&self) -> &'static str {
        <dyn TensorObject as Interface>::NAME
    }

    fn access(&self, method: u32) -> Access {
        <dyn TensorObject as Interface>::ACCESS
            .get(method as usize)
            .copied()
            .unwrap_or(Access::Write)
    }

    fn extra_borrows(
        &self,
        handle: Handle,
        method: u32,
        input: &[u8],
    ) -> std::result::Result<Vec<(&'static str, Vec<(Handle, Access)>)>, Fault> {
        tensor_extra_borrows(handle, method, input)
    }

    fn dispatch(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        handle: Handle,
        method: u32,
        input: &[u8],
    ) -> std::result::Result<evoserve::Result<Vec<u8>>, Fault> {
        match method {
            5 => {
                let (from,): (u32,) =
                    decode_borrowed(input).map_err(|e| Fault::Trapped(e.to_string()))?;
                handles.borrow(
                    Objects::TENSOR_INTERFACE,
                    &[(handle, Access::Write), (from, Access::Read)],
                )?;
                let mut host = lock(&self.0);
                Ok(reply(host.copy(handles, handle, from)))
            }
            7..=9 => {
                let (_axis, send): (u32, u32) =
                    decode_borrowed(input).map_err(|e| Fault::Trapped(e.to_string()))?;
                handles.borrow(
                    Objects::TENSOR_INTERFACE,
                    &[(handle, Access::Write), (send, Access::Read)],
                )?;
                let outcome = match method {
                    9 => reply(
                        meta_ref(handles, send)
                            .and_then(|_| meta_ref(handles, handle).map(|_| 0u32)),
                    ),
                    _ => reply(
                        meta_ref(handles, send).and_then(|_| meta_ref(handles, handle).map(drop)),
                    ),
                };
                Ok(outcome)
            }
            _ => Ok(self.call(handles, handle, method, input)),
        }
    }

    fn call(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        handle: Handle,
        method: u32,
        input: &[u8],
    ) -> evoserve::Result<Vec<u8>> {
        let mut host = lock(&self.0);
        match method {
            0 => reply(meta_ref(handles, handle).map(|m| {
                m.shape
                    .iter()
                    .map(|&extent| extent as u64)
                    .collect::<Vec<_>>()
            })),
            1 => reply(meta_ref(handles, handle).and_then(|m| code(m.dtype))),
            2 => {
                let (shape,): (Vec<u64>,) = evoserve::abi::decode(input)?;
                reply(host.tensor_reshape(handles, handle, &shape))
            }
            3 => {
                let (axis, start, len): (u32, u64, u64) = evoserve::abi::decode(input)?;
                reply(host.tensor_narrow(handles, handle, axis, start, len))
            }
            4 => {
                handles.release(handle);
                ok_reply(&())
            }
            5 => {
                let (from,): (u32,) = evoserve::abi::decode(input)?;
                reply(host.copy(handles, handle, from))
            }
            6 => reply(meta_ref(handles, handle).map(drop)),
            7 | 8 => {
                let (_axis, send): (u32, u32) = evoserve::abi::decode(input)?;
                reply(meta_ref(handles, send).and_then(|_| meta_ref(handles, handle).map(drop)))
            }
            9 => {
                let (_axis, send): (u32, u32) = evoserve::abi::decode(input)?;
                reply(meta_ref(handles, send).and_then(|_| meta_ref(handles, handle).map(|_| 0u32)))
            }
            10 => reply(meta_ref(handles, handle).map(|_| 0u32)),
            11 => reply(
                meta_ref(handles, handle)
                    .cloned()
                    .map(|meta| adopt_meta(handles, meta, Access::Write)),
            ),
            12 => {
                let (_layer, name): (u64, &str) = decode_borrowed(input)?;
                reply(host.context_field(handles, handle, name))
            }
            13 => reply(
                meta_ref(handles, handle)
                    .map(|m| m.strides.iter().map(|&s| s as u64).collect::<Vec<_>>()),
            ),
            14 => reply(meta_ref(handles, handle).map(|m| m.offset as u64)),
            15 => {
                let (first, second): (u32, u32) = evoserve::abi::decode(input)?;
                reply(host.tensor_transpose(handles, handle, first, second))
            }
            16 => {
                let (dims,): (Vec<u32>,) = evoserve::abi::decode(input)?;
                reply(host.tensor_permute(handles, handle, &dims))
            }
            17 => {
                let (shape,): (Vec<u64>,) = evoserve::abi::decode(input)?;
                reply(host.tensor_broadcast_as(handles, handle, &shape))
            }
            18 => {
                let (element,): (u32,) = evoserve::abi::decode(input)?;
                reply(host.tensor_view_as(handles, handle, element))
            }
            19 => reply(meta_ref(handles, handle).map(|m| {
                m.host_bytes.clone().unwrap_or_else(|| {
                    let count: usize = m.shape.iter().product();
                    vec![0u8; count * m.dtype.size_in_bytes().unwrap_or(1)]
                })
            })),
            20 => {
                let (_layer, name): (u64, &str) = decode_borrowed(input)?;
                reply(host.context_pages(handles, handle, name))
            }
            21 => {
                let (_axis, ids, _weights): (u32, u32, u32) = evoserve::abi::decode(input)?;
                reply(dispatched(handles, handle, ids))
            }
            22 => {
                let (_axis, sums): (u32, u32) = evoserve::abi::decode(input)?;
                reply(meta_ref(handles, sums).and_then(|_| meta_ref(handles, handle).map(drop)))
            }
            23 => ok_reply(&Vec::<(String, u32)>::new()),
            other => Err(evoserve::interface::unknown(self.interface(), other)),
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

impl InterfaceBackend for ShapeDeviceBackend {
    fn interface(&self) -> &'static str {
        <dyn DeviceObject as Interface>::NAME
    }

    fn access(&self, method: u32) -> Access {
        <dyn DeviceObject as Interface>::ACCESS
            .get(method as usize)
            .copied()
            .unwrap_or(Access::Write)
    }

    fn call(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        _handle: Handle,
        method: u32,
        input: &[u8],
    ) -> evoserve::Result<Vec<u8>> {
        let mut host = lock(&self.0);
        match method {
            0 | 1 => {
                let (shape, element): (Vec<u64>, u32) = evoserve::abi::decode(input)?;
                let shape = shape.iter().map(|&extent| extent as usize).collect();
                reply(dtype(element).map(|dt| {
                    let handle =
                        adopt_meta(handles, MetaTensor::contiguous(shape, dt), Access::Write);
                    if host.opening {
                        let seq = host.open_tensors;
                        host.open_tensors += 1;
                        host.sources.insert(handle, format!("open_tensor_{seq}"));
                    }
                    handle
                }))
            }
            2 => {
                let (shape, element, bytes): (Vec<u64>, u32, Vec<u8>) =
                    evoserve::abi::decode(input)?;
                let shape = shape.iter().map(|&extent| extent as usize).collect();
                reply(dtype(element).map(|dt| {
                    let handle =
                        adopt_meta(handles, MetaTensor::host(shape, dt, bytes), Access::Write);
                    if host.opening {
                        let seq = host.open_tensors;
                        host.open_tensors += 1;
                        host.sources.insert(handle, format!("open_tensor_{seq}"));
                    }
                    handle
                }))
            }
            3 => {
                let handle = handles
                    .lend(
                        Objects::MODULE_INTERFACE,
                        ObjectEntry::Payload(Box::new(())),
                        Extent::whole(),
                        Access::Read,
                        Term::Mount,
                    )
                    .map_err(|fault| evoserve::Error::new(fault.to_string()))?;
                ok_reply(&handle)
            }
            4 => {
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
            5 => ok_reply(&()),
            6 => reply(crate::modules::kernels::properties()),
            // A meta forward lends no step: every row holds a token, nothing counts load, and
            // it meets no other rank.
            7 => ok_reply(&0u32),
            8 => ok_reply(&0u32),
            9 => ok_reply(&Option::<(Vec<u32>, u64, u64)>::None),
            // A forward over extents alone is lent no sampling record.
            10 => ok_reply(&Option::<Vec<u32>>::None),
            11 => {
                let (width, fill): (u32, u32) = evoserve::abi::decode(input)?;
                ok_reply(&host.token_history(handles, width, fill))
            }
            // A meta forward starts nothing, so it finishes nothing.
            13 => ok_reply(&()),
            // It meets no other rank, so no axis has symmetric buffers.
            14 => ok_reply(&Option::<u64>::None),
            other => Err(evoserve::interface::unknown(self.interface(), other)),
        }
    }
}

struct ShapeModuleBackend;

impl InterfaceBackend for ShapeModuleBackend {
    fn interface(&self) -> &'static str {
        <dyn ModuleObject as Interface>::NAME
    }

    fn access(&self, method: u32) -> Access {
        <dyn ModuleObject as Interface>::ACCESS
            .get(method as usize)
            .copied()
            .unwrap_or(Access::Read)
    }

    fn extra_borrows(
        &self,
        handle: Handle,
        method: u32,
        input: &[u8],
    ) -> std::result::Result<Vec<(&'static str, Vec<(Handle, Access)>)>, Fault> {
        module_extra_borrows(handle, method, input)
    }

    fn dispatch(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        handle: Handle,
        method: u32,
        input: &[u8],
    ) -> std::result::Result<evoserve::Result<Vec<u8>>, Fault> {
        // A meta forward launches nothing, a collective launch (1) or a started one (2) as
        // little as another; a started launch is named to its finish as none.
        let arguments: Vec<Argument> = match method {
            0 | 2 => {
                let (_grid, arguments): ([u64; 3], Vec<Argument>) =
                    evoserve::abi::decode(input).map_err(|e| Fault::Trapped(e.to_string()))?;
                arguments
            }
            1 => {
                let (_axis, _grid, arguments): (u32, [u64; 3], Vec<Argument>) =
                    evoserve::abi::decode(input).map_err(|e| Fault::Trapped(e.to_string()))?;
                arguments
            }
            _ => return Ok(self.call(handles, handle, method, input)),
        };
        check_operator_arguments(handles, &arguments)?;
        match method {
            2 => Ok(ok_reply(&0u32)),
            _ => Ok(ok_reply(&())),
        }
    }

    fn call(
        &mut self,
        _handles: &mut Handles<ObjectEntry>,
        _handle: Handle,
        method: u32,
        _input: &[u8],
    ) -> evoserve::Result<Vec<u8>> {
        match method {
            0 | 1 => ok_reply(&()),
            other => Err(evoserve::interface::unknown(self.interface(), other)),
        }
    }
}

struct ShapeGraphBackend;

impl InterfaceBackend for ShapeGraphBackend {
    fn interface(&self) -> &'static str {
        <dyn GraphObject as Interface>::NAME
    }

    fn access(&self, method: u32) -> Access {
        <dyn GraphObject as Interface>::ACCESS
            .get(method as usize)
            .copied()
            .unwrap_or(Access::Read)
    }

    fn call(
        &mut self,
        _handles: &mut Handles<ObjectEntry>,
        _handle: Handle,
        method: u32,
        _input: &[u8],
    ) -> evoserve::Result<Vec<u8>> {
        match method {
            0 => ok_reply(&()),
            other => Err(evoserve::interface::unknown(self.interface(), other)),
        }
    }
}

struct ShapeRequestStore(Arc<Mutex<ShapeHost>>);

impl RequestStoreObject for ShapeRequestStore {
    fn field(&self, request: u64, field: u32) -> u64 {
        let host = lock(&self.0);
        let record = host.record.as_ref().filter(|_| request == 0);
        record_field(record, field)
    }

    fn output(&self, _request: u64, _name: &str) -> Vec<f32> {
        Vec::new()
    }

    fn extra(&self, request: u64, name: &str) -> Option<String> {
        let host = lock(&self.0);
        host.record
            .as_ref()
            .filter(|_| request == 0)?
            .extra
            .get(name)
            .cloned()
    }

    fn media(&self, request: u64) -> Option<evoserve::request::Media> {
        let host = lock(&self.0);
        host.record
            .as_ref()
            .filter(|_| request == 0)?
            .media
            .as_deref()
            .cloned()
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
