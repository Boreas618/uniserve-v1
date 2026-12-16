//! Meta-device backend (`device = "meta"` / [`Meta`]): runs model `open`, `state`, `next`,
//! and `forward` over strided/offset [`MetaTensor`] views through [`super::wire`].

use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, Mutex};

use hlse::checkpoint::Layout;
use hlse::mesh::{DeviceMesh, Split};
use hlse::progress::Acceptance;
use ops::family::{ExpertOrder, ExpertShape};
use registry::{Access, Extent, Handle, Handles, Koid, Lifetime, ObjectEntry, Objects, koid};
use tensor::DType;

use crate::storage::context::StateField;

use super::derived::ViewOp;
use super::files::{Files, concatenated, extents, holds, shard, staged};
use super::wire::{RequestStore, meta_objects};
use super::{FIELD, PAGES, Paged, Record, contiguous_strides, declared_fields, read_type};

/// A strided, offset tensor view on the `"meta"` device with zero device allocation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct MetaTensor {
    pub(crate) shape: Vec<usize>,
    pub(crate) strides: Vec<usize>,
    pub(crate) offset: usize,
    pub(crate) dtype: DType,
    pub(crate) host_bytes: Option<Vec<u8>>,
}

impl MetaTensor {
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

pub(super) fn meta_ref(
    handles: &Handles<ObjectEntry>,
    handle: Handle,
) -> Result<&MetaTensor, String> {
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
    term: Lifetime,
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
    lend_meta_tensor(handles, tensor, access, Lifetime::Mount)
}

fn lend_meta(handles: &mut Handles<ObjectEntry>, tensor: MetaTensor, access: Access) -> Handle {
    lend_meta_tensor(handles, tensor, access, Lifetime::Call)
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

/// Summary of model layout discovered by running one-token forward on the `"meta"` device.
pub(crate) struct ShapeSummary {
    pub(crate) hidden: Option<(usize, DType)>,
    pub(crate) vocabulary: Option<usize>,
    pub(crate) paged: Paged,
    pub(crate) rows: BTreeMap<String, (Vec<usize>, DType)>,
    pub(crate) history: Option<(usize, usize)>,
    pub(crate) routed: Option<ExpertShape>,
    pub(crate) routed_blocks: BTreeMap<String, u32>,
}

/// Flat meta-device state for shape probing and `Model::next`.
pub(crate) struct Meta {
    pub(super) checkpoint: Arc<weights::Checkpoint>,
    pub(super) files: Files,
    pub(super) drafts: u32,
    pub(super) acceptance: Acceptance,
    requests: RequestStore,
    paged: Paged,
    rows: BTreeMap<String, (Vec<usize>, DType)>,
    hidden: Option<(usize, DType)>,
    vocabulary: Option<usize>,
    pub(super) routed_blocks: BTreeMap<String, u32>,
    pub(super) history: Option<(usize, usize)>,
    pub(super) routed: Option<ExpertShape>,
    pub(super) order: ExpertOrder,
    pub(super) redundant_experts: u32,
    contexts: Vec<(Koid, String, Vec<StateField>)>,
    pub(super) blocks: Option<BTreeMap<String, DeviceMesh>>,
}

impl Meta {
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
            redundant_experts: 0,
            contexts: Vec::new(),
            blocks: None,
        }
    }

    pub(super) fn requests_store(&self) -> RequestStore {
        self.requests.clone()
    }

    pub(crate) fn placed_in(
        mut self,
        blocks: BTreeMap<String, DeviceMesh>,
        unread: Vec<String>,
    ) -> Self {
        self.blocks = Some(blocks);
        self.files = self.files.without(&unread);
        self
    }

    pub(crate) fn with_format(mut self, format: impl Into<String>) -> Self {
        self.files = self.files.with_format(format);
        self
    }

    pub(crate) fn with_drafts(mut self, drafts: u32) -> Self {
        self.drafts = drafts;
        self
    }

    pub(crate) fn with_acceptance(mut self, acceptance: Acceptance) -> Self {
        self.acceptance = acceptance;
        self
    }

    pub(crate) fn ordered(mut self, order: ExpertOrder) -> Self {
        self.order = order;
        self
    }

    pub(crate) fn with_redundant_experts(mut self, redundant_experts: u32) -> Self {
        self.redundant_experts = redundant_experts;
        self
    }

    pub(crate) fn into_objects(
        self,
        store: &Arc<crate::stats::Store>,
        egress: Arc<dyn registry::Egress>,
    ) -> (Objects, Arc<Mutex<Self>>) {
        meta_objects(self, store, egress)
    }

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
        self.contexts.clear();
        handles.end_call();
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
        self.contexts.clear();
        handles.end_call();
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

    pub(super) fn checkpoint_holds(&self, name: &str) -> bool {
        self.files.load_format() != "dummy" && holds(&self.checkpoint, name)
    }

    pub(super) fn checkpoint_tensor(
        &self,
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

    pub(super) fn checkpoint_select(
        &self,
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

    pub(super) fn tensor_view(
        &self,
        handles: &mut Handles<ObjectEntry>,
        handle: u32,
        op: ViewOp,
    ) -> Result<u32, String> {
        let meta = meta_ref(handles, handle)?;
        match op {
            ViewOp::Reshape(shape) => reshape_meta(handles, handle, meta.reshape(shape)?),
            ViewOp::Narrow { axis, start, len } => {
                derive_meta(handles, handle, meta.narrow(axis, start, len)?)
            }
            ViewOp::Transpose(first, second) => {
                derive_meta(handles, handle, meta.transpose(first, second)?)
            }
            ViewOp::Permute(dims) => derive_meta(handles, handle, meta.permute(&dims)?),
            ViewOp::BroadcastAs(shape) => derive_meta(handles, handle, meta.broadcast_as(shape)?),
            ViewOp::ViewAs(target) => derive_meta(handles, handle, meta.view_as(target)?),
        }
    }

    pub(super) fn tensor_copy(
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

    pub(super) fn tensor_dispatch(
        &self,
        handles: &mut Handles<ObjectEntry>,
        (hidden, ids): (u32, u32),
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

    pub(super) fn tensor_dispatch_quantized(
        &self,
        handles: &mut Handles<ObjectEntry>,
        (codes, scales, ids): (u32, u32, u32),
        sum_dtype: DType,
    ) -> Result<Vec<u32>, String> {
        let code_shape = meta_ref(handles, codes)?.shape.clone();
        let scale_shape = meta_ref(handles, scales)?.shape.clone();
        let routes = meta_ref(handles, ids)?.shape.clone();
        let lent = [
            (
                MetaTensor::contiguous(code_shape.clone(), DType::F8E4M3),
                Access::Read,
            ),
            (
                MetaTensor::contiguous(scale_shape, DType::F8E8M0),
                Access::Read,
            ),
            (
                MetaTensor::contiguous(routes.clone(), DType::U32),
                Access::Read,
            ),
            (MetaTensor::contiguous(routes, DType::F32), Access::Read),
            (MetaTensor::contiguous(vec![1], DType::U32), Access::Read),
            (MetaTensor::contiguous(code_shape, sum_dtype), Access::Write),
        ];
        Ok(lent
            .into_iter()
            .map(|(tensor, access)| lend_meta(handles, tensor, access))
            .collect())
    }

    pub(super) fn context_field(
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

    pub(super) fn context_pages(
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
            meta(vec![1, 1], DType::U32),
            None,
        ];
        let lent = PAGES.lend(tensors, |tensor, access| lend_meta(handles, tensor, access));
        Ok((lent, vec![1, 1]))
    }

    pub(super) fn device_temporary(
        &self,
        handles: &mut Handles<ObjectEntry>,
        shape: &[u64],
        target: DType,
    ) -> u32 {
        let shape = shape.iter().map(|&extent| extent as usize).collect();
        adopt_meta(
            handles,
            MetaTensor::contiguous(shape, target),
            Access::Write,
        )
    }

    pub(super) fn device_host(
        &self,
        handles: &mut Handles<ObjectEntry>,
        shape: &[u64],
        target: DType,
        bytes: &[u8],
    ) -> u32 {
        let shape = shape.iter().map(|&extent| extent as usize).collect();
        adopt_meta(
            handles,
            MetaTensor::host(shape, target, bytes.to_vec()),
            Access::Write,
        )
    }

    pub(super) fn device_normal(
        &self,
        handles: &mut Handles<ObjectEntry>,
        shapes: &[Vec<u64>],
    ) -> Vec<u32> {
        shapes
            .iter()
            .map(|shape| {
                let shape = shape.iter().map(|&extent| extent as usize).collect();
                adopt_meta(
                    handles,
                    MetaTensor::contiguous(shape, DType::F32),
                    Access::Write,
                )
            })
            .collect()
    }

    pub(super) fn device_token_history(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        width: u32,
        fill: u32,
    ) -> u32 {
        self.history = Some((width as usize, fill as usize));
        lend_meta(
            handles,
            MetaTensor::contiguous(vec![1, width as usize], DType::U32),
            Access::Read,
        )
    }

    pub(super) fn tensor_broadcast(
        &self,
        handles: &mut Handles<ObjectEntry>,
        handle: u32,
    ) -> Result<u32, String> {
        meta_ref(handles, handle)
            .cloned()
            .map(|meta| adopt_meta(handles, meta, Access::Write))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn context_pages_lends_i64_slots_for_meta_probe() {
        let mut meta = Meta::new(Arc::new(weights::Checkpoint::config_only(
            std::path::Path::new("."),
        )));
        let mut handles = Handles::new();
        let (_, present) = meta.lend_context(
            &mut handles,
            "kv",
            vec![StateField {
                name: "key".to_owned(),
                dtype: DType::BF16,
                dims: vec![1, 64],
            }],
        );

        let (lent, numbers) = meta
            .context_pages(&mut handles, present, "key")
            .expect("context_pages lends probe tensors");
        assert_eq!(numbers, vec![1, 1]);

        let slots = meta_ref(&handles, lent[7]).expect("slots handle is lent");
        assert_eq!(slots.shape, vec![1]);
        assert_eq!(slots.dtype, DType::I64);
    }
}
