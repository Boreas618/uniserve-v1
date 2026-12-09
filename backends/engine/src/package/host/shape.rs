//! Meta device backend (`device = "meta"` / [`ShapeHost`]): runs model `open`, `state`, `next`,
//! `forward`, and `draft` over strided/offset [`MetaTensor`] views using the shared WASM
//! wire-protocol dispatch layer ([`super::backends`]).

use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, Mutex};

use hlse::checkpoint::Layout;
use hlse::mesh::{Axis, DeviceMesh, Split};
use hlse::progress::Acceptance;
use ops::family::{ExpertOrder, ExpertShape};
use registry::{Access, Extent, Handle, Handles, Koid, ObjectEntry, Objects, Term, koid};
use tensor::DType;

use crate::storage::context::StateField;

use super::backends::{HostOps, RequestStore, TensorMeta, shape_objects};
use super::derived::ViewOp;
use super::files::{Files, concatenated, extents, holds, shard, staged};
use super::open::read_type;
use super::{FIELD, PAGES, Paged, Record, contiguous_strides, declared_fields};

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

    /// Reinterprets the bytes this view addresses as elements of `target`, matching CUDA
    /// `Tensor::view`.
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

fn meta_extent(tensor: &MetaTensor) -> Extent {
    super::extent(tensor.offset, &tensor.shape, &tensor.strides, tensor.dtype)
}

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

/// The `"meta"` device backend (`device = "meta"`): executes model `open`, `state`, `next`, and
/// `forward` over [`MetaTensor`] views via the shared [`super::backends`] wire-protocol layer.
pub(crate) struct ShapeHost {
    checkpoint: Arc<weights::Checkpoint>,
    files: Files,
    drafts: u32,
    acceptance: Acceptance,
    requests: RequestStore,
    paged: Paged,
    rows: BTreeMap<String, (Vec<usize>, DType)>,
    hidden: Option<(usize, DType)>,
    vocabulary: Option<usize>,
    routed_blocks: BTreeMap<String, u32>,
    history: Option<(usize, usize)>,
    routed: Option<ExpertShape>,
    order: ExpertOrder,
    contexts: Vec<(Koid, String, Vec<StateField>)>,
    blocks: Option<BTreeMap<String, DeviceMesh>>,
}

impl ShapeHost {
    /// Creates a meta-device host for `checkpoint` using `"safetensors"` load format by default.
    pub(crate) fn new(checkpoint: Arc<weights::Checkpoint>) -> Self {
        let files = Files::of(&checkpoint);
        Self {
            checkpoint,
            files,
            drafts: 0,
            acceptance: Acceptance::default(),
            requests: RequestStore::new(),
            paged: Paged::new(),
            rows: BTreeMap::new(),
            hidden: None,
            vocabulary: None,
            routed_blocks: BTreeMap::new(),
            history: None,
            routed: None,
            order: ExpertOrder::new(),
            contexts: Vec::new(),
            blocks: None,
        }
    }

    pub(super) fn requests_store(&self) -> RequestStore {
        self.requests.clone()
    }

    /// Binds the rank's place in each block of the model that holds it, and the components no
    /// block of the deployment reads.
    pub(crate) fn placed_in(
        mut self,
        blocks: BTreeMap<String, DeviceMesh>,
        unread: Vec<String>,
    ) -> Self {
        self.blocks = Some(blocks);
        self.files = self.files.without(&unread);
        self
    }

    /// Sets the deployment weight load format (`"safetensors"` or `"dummy"`).
    pub(crate) fn with_format(mut self, format: impl Into<String>) -> Self {
        self.files = self.files.with_format(format);
        self
    }

    /// Sets the speculative draft count exposed through `Checkpoint::drafts`.
    pub(crate) fn with_drafts(mut self, drafts: u32) -> Self {
        self.drafts = drafts;
        self
    }

    /// Sets how the deployment's verifications accept drafts, exposed through
    /// `Checkpoint::acceptance`.
    pub(crate) fn with_acceptance(mut self, acceptance: Acceptance) -> Self {
        self.acceptance = acceptance;
        self
    }

    /// Sets the deployment expert slot order.
    pub(crate) fn ordered(mut self, order: ExpertOrder) -> Self {
        self.order = order;
        self
    }

    /// Registers `Checkpoint`, `Tensor`, `Device` (`"meta"`), `Module` (no-op), `Graph` (no-op),
    /// and independent `RequestStore` backends into [`Objects`] via the shared registration path.
    pub(crate) fn into_objects(
        self,
        store: &Arc<crate::stats::Store>,
        egress: Arc<dyn registry::Egress>,
    ) -> (Objects, Arc<Mutex<Self>>) {
        shape_objects(self, store, egress)
    }

    /// Serves the request `waiting` states and its opaque `extras` to the model's `next` until
    /// [`Self::end_next`].
    pub(crate) fn begin_next(
        &mut self,
        waiting: crate::package::Waiting,
        extras: &BTreeMap<String, String>,
    ) {
        let extra = if extras.is_empty() {
            HashMap::new()
        } else {
            extras.iter().map(|(k, v)| (k.clone(), v.clone())).collect()
        };
        let _ = self.requests.begin_one(Record {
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
        self.requests.clear();
        self.end_call(handles);
    }

    pub(crate) fn prepare_pass(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        contexts: &[(String, hlse::context::Context)],
    ) -> (hlse::model::BatchHandles, Vec<(String, u32, u32)>) {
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
            lend_meta(
                handles,
                MetaTensor::contiguous(vec![1], DType::U32),
                Access::Read,
            ),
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

    fn context_of(
        &self,
        handles: &Handles<ObjectEntry>,
        present: u32,
    ) -> Option<&(Koid, String, Vec<StateField>)> {
        let identity = koid(handles, present)?;
        self.contexts.iter().find(|(lent, ..)| *lent == identity)
    }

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
        Ok((lent, vec![1, 1]))
    }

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
            None,
        ];
        let lent = PAGES.lend(tensors, |tensor, access| lend_meta(handles, tensor, access));
        Ok((lent, vec![1, 1]))
    }

    fn end_call(&mut self, handles: &mut Handles<ObjectEntry>) {
        self.contexts.clear();
        handles.end_call();
    }
}

impl HostOps for ShapeHost {
    fn checkpoint_file(&self, name: &str) -> Result<Vec<u8>, String> {
        self.files.read(name)
    }

    fn checkpoint_holds(&mut self, name: &str) -> Result<bool, String> {
        if self.files.load_format() == "dummy" {
            return Ok(false);
        }
        Ok(holds(&self.checkpoint, name))
    }

    fn checkpoint_tensor(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        name: &str,
        (axis, split): (u32, Split),
        dtype: DType,
        layout: Layout,
    ) -> Result<u32, String> {
        if self.files.load_format() == "dummy" {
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

    fn checkpoint_select(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        parts: &[hlse::base::Part],
        (shape, dtype): (&[usize], DType),
        layout: Layout,
    ) -> Result<u32, String> {
        if self.files.load_format() == "dummy" {
            return Err("load_format = \"dummy\" does not read checkpoint shards".to_owned());
        }
        let (first, _) = parts.first().ok_or("a read of no parts")?;
        let (_, stored) = extents(&self.checkpoint, first)
            .ok_or_else(|| format!("the checkpoint holds no tensor `{first}`"))?;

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

    fn checkpoint_mesh(&self, block: &str) -> Result<DeviceMesh, String> {
        super::block_mesh(self.blocks.as_ref(), block)
    }

    fn checkpoint_format(&self) -> &str {
        self.files.load_format()
    }

    fn checkpoint_drafts(&self) -> u32 {
        self.drafts
    }

    fn checkpoint_acceptance(&self) -> &Acceptance {
        &self.acceptance
    }

    fn tensor_meta(
        &self,
        handles: &Handles<ObjectEntry>,
        handle: u32,
    ) -> Result<TensorMeta, String> {
        let meta = meta_ref(handles, handle)?;
        Ok(TensorMeta {
            shape: meta.shape.clone(),
            strides: meta.strides.clone(),
            offset: meta.offset,
            dtype: meta.dtype,
        })
    }

    fn tensor_view(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        handle: u32,
        op: ViewOp,
    ) -> Result<u32, String> {
        let meta = meta_ref(handles, handle)?;
        match op {
            ViewOp::Reshape(shape) => {
                let viewed = meta.reshape(shape)?;
                reshape_meta(handles, handle, viewed)
            }
            ViewOp::Narrow { axis, start, len } => {
                let viewed = meta.narrow(axis, start, len)?;
                derive_meta(handles, handle, viewed)
            }
            ViewOp::Transpose(first, second) => {
                let viewed = meta.transpose(first, second)?;
                derive_meta(handles, handle, viewed)
            }
            ViewOp::Permute(dims) => {
                let viewed = meta.permute(&dims)?;
                derive_meta(handles, handle, viewed)
            }
            ViewOp::BroadcastAs(shape) => {
                let viewed = meta.broadcast_as(shape)?;
                derive_meta(handles, handle, viewed)
            }
            ViewOp::ViewAs(target) => {
                let viewed = meta.view_as(target)?;
                derive_meta(handles, handle, viewed)
            }
        }
    }

    fn tensor_read_bytes(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        handle: u32,
    ) -> Result<Vec<u8>, String> {
        meta_ref(handles, handle).map(|m| {
            m.host_bytes.clone().unwrap_or_else(|| {
                let count: usize = m.shape.iter().product();
                vec![0u8; count * m.dtype.size_in_bytes().unwrap_or(1)]
            })
        })
    }

    fn tensor_copy(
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

    fn tensor_all_reduce(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        _axis: Axis,
        handle: u32,
    ) -> Result<(), String> {
        meta_ref(handles, handle).map(drop)
    }

    fn tensor_all_gather(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        _axis: Axis,
        send: u32,
        receive: u32,
    ) -> Result<(), String> {
        meta_ref(handles, send).and_then(|_| meta_ref(handles, receive).map(drop))
    }

    fn tensor_all_to_all(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        _axis: Axis,
        send: u32,
        receive: u32,
    ) -> Result<(), String> {
        meta_ref(handles, send).and_then(|_| meta_ref(handles, receive).map(drop))
    }

    fn tensor_start_all_to_all(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        _axis: Axis,
        send: u32,
        receive: u32,
    ) -> Result<u32, String> {
        meta_ref(handles, send).and_then(|_| meta_ref(handles, receive).map(|_| 0))
    }

    fn tensor_start_gather_rows(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        _axis: Axis,
        handle: u32,
        _own: u64,
        _range: (u64, u64),
    ) -> Result<u32, String> {
        meta_ref(handles, handle).map(|_| 0)
    }

    fn tensor_broadcast(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        _axis: Axis,
        handle: u32,
        _root: u32,
    ) -> Result<u32, String> {
        meta_ref(handles, handle)
            .cloned()
            .map(|meta| adopt_meta(handles, meta, Access::Write))
    }

    fn tensor_dispatch(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        _axis: Axis,
        (hidden, ids, _weights): (u32, u32, u32),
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

    fn tensor_combine(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        _axis: Axis,
        (sums, out): (u32, u32),
    ) -> Result<(), String> {
        meta_ref(handles, sums).and_then(|_| meta_ref(handles, out).map(drop))
    }

    fn tensor_context_field(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        handle: u32,
        _layer: u64,
        name: &str,
    ) -> Result<(Vec<u32>, Vec<u64>), String> {
        self.context_field(handles, handle, name)
    }

    fn tensor_context_pages(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        handle: u32,
        _layer: u64,
        name: &str,
    ) -> Result<(Vec<u32>, Vec<u64>), String> {
        self.context_pages(handles, handle, name)
    }

    fn device_temporary(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        shape: &[u64],
        target: DType,
    ) -> Result<u32, String> {
        let shape = shape.iter().map(|&extent| extent as usize).collect();
        Ok(adopt_meta(
            handles,
            MetaTensor::contiguous(shape, target),
            Access::Write,
        ))
    }

    fn device_host(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        shape: &[u64],
        target: DType,
        bytes: &[u8],
    ) -> Result<u32, String> {
        let shape = shape.iter().map(|&extent| extent as usize).collect();
        Ok(adopt_meta(
            handles,
            MetaTensor::host(shape, target, bytes.to_vec()),
            Access::Write,
        ))
    }

    fn device_normal(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        shapes: &[Vec<u64>],
        _seed: u64,
    ) -> Result<Vec<u32>, String> {
        Ok(shapes
            .iter()
            .map(|shape| {
                let shape = shape.iter().map(|&extent| extent as usize).collect();
                adopt_meta(
                    handles,
                    MetaTensor::contiguous(shape, DType::F32),
                    Access::Write,
                )
            })
            .collect())
    }

    fn device_compile_module(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        _source: &[u8],
    ) -> Result<u32, String> {
        handles
            .lend(
                Objects::MODULE_INTERFACE,
                ObjectEntry::payload(()),
                Extent::whole(),
                Access::Read,
                Term::Mount,
            )
            .map_err(|fault| fault.to_string())
    }

    fn device_routed(&mut self, block: &str, shape: ExpertShape) -> Vec<u32> {
        if !block.is_empty() {
            self.routed_blocks.insert(block.to_owned(), shape.experts);
        }
        self.routed = Some(shape);
        self.order.get(block).cloned().unwrap_or_default()
    }

    fn device_token_history(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        width: u32,
        fill: u32,
    ) -> Result<u32, String> {
        self.history = Some((width as usize, fill as usize));
        Ok(lend_meta(
            handles,
            MetaTensor::contiguous(vec![1, width as usize], DType::U32),
            Access::Read,
        ))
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
