//! Meta device backend (`device = "meta"` / [`ShapeHost`]): runs model `open`, `state`, `next`,
//! `forward`, and `draft` over strided/offset [`MetaTensor`] views using `uniserve-builtins`
//! wasm kernels directly with zero hardcoded operator switches.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::sync::{Arc, Mutex};

use nn::family::{ExpertOrder, ExpertShape};
use nn::functional::StateAxes;
use nn::quantization::{Declaration, Representation, Scheme};
use ops::moe::grouped::packed_width;
use registry::{
    Access, Argument, Fault, Handle, Handles, InterfaceBackend, ObjectEntry, Objects,
    check_operator_arguments, decode_borrowed, module_extra_borrows, ok_reply, reply,
    tensor_extra_borrows,
};
use service::lock;
use tensor::DType;
use uniserve::interface::Interface;
use uniserve::mesh::{DeviceMesh, Split};
use uniserve::objects::{
    CheckpointObject, DeviceObject, GraphObject, ModuleObject, RequestStoreObject, TensorObject,
};

use crate::memory::context::StateField;

use super::files::{Files, concatenated, extents, holds, shard};
use super::{
    ExchangedLayer, Keys, MATRICES, RING_KEYS, RING_POSITIONS, Record, StepArgs, WINDOW,
    check_step_tensors_borrows, code, contiguous_strides, dtype, held_experts, opened_key,
    record_field, ring_lanes, selected_key, stack_key, state_axes, step_tensors_extra_borrows,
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

    /// Reinterprets the last axis's bytes as elements of `target`.
    pub(crate) fn view_as(&self, target: DType) -> Result<Self, String> {
        if self.dtype == target {
            return Ok(self.clone());
        }
        let from_bytes = self
            .dtype
            .size_in_bytes()
            .ok_or_else(|| format!("{:?} has no whole-byte size", self.dtype))?;
        let to_bytes = target
            .size_in_bytes()
            .ok_or_else(|| format!("{target:?} has no whole-byte size"))?;
        let mut shape = self.shape.clone();
        let last = shape
            .last_mut()
            .ok_or_else(|| "view_as requires at least one axis".to_owned())?;
        if !(*last * from_bytes).is_multiple_of(to_bytes) {
            return Err(format!(
                "last axis {} of {:?} does not divide {target:?}",
                *last, self.dtype
            ));
        }
        *last = (*last * from_bytes) / to_bytes;
        let offset = (self.offset * from_bytes) / to_bytes;
        Ok(Self {
            strides: contiguous_strides(&shape),
            shape,
            offset,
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

fn adopt_meta(handles: &mut Handles<ObjectEntry>, tensor: MetaTensor, access: Access) -> Handle {
    handles.adopt(
        Objects::TENSOR_INTERFACE,
        ObjectEntry::Payload(Box::new(tensor)),
        access,
    )
}

fn lend_meta(handles: &mut Handles<ObjectEntry>, tensor: MetaTensor, access: Access) -> Handle {
    handles.lend(
        Objects::TENSOR_INTERFACE,
        ObjectEntry::Payload(Box::new(tensor)),
        access,
    )
}

fn derive_meta(
    handles: &mut Handles<ObjectEntry>,
    source: Handle,
    tensor: MetaTensor,
) -> Result<Handle, String> {
    handles
        .derive(source, ObjectEntry::Payload(Box::new(tensor)))
        .map_err(|fault| fault.to_string())
}

/// Summary of model layout discovered by running one-token forward/draft on the `"meta"` device.
pub(crate) struct ShapeSummary {
    pub(crate) embedding: Option<(Vec<usize>, DType)>,
    pub(crate) vocabulary: Option<usize>,
    pub(crate) keys: Keys,
    pub(crate) draft_keys: Keys,
    pub(crate) index_keys: BTreeMap<String, (usize, usize)>,
    pub(crate) states: BTreeMap<String, BTreeMap<usize, Vec<StateField>>>,
    pub(crate) rows: BTreeMap<String, (Vec<usize>, DType)>,
    pub(crate) history: Option<(usize, usize)>,
    pub(crate) experts: BTreeSet<usize>,
    pub(crate) routed: Option<ExpertShape>,
    pub(crate) exchanged: Vec<ExchangedLayer>,
    pub(crate) routed_blocks: BTreeMap<String, u32>,
}

/// The `"meta"` device backend (`device = "meta"`): executes model `open` and `forward` via
/// `uniserve-builtins` wasm kernels over [`MetaTensor`] views, with no-op `Module::launch` and
/// `Graph::replay` and zero hardcoded operator switches.
pub(crate) struct ShapeHost {
    checkpoint: Arc<nn::Checkpoint>,
    load_format: String,
    keys: Keys,
    draft_keys: Keys,
    drafting: bool,
    rows: BTreeMap<String, (Vec<usize>, DType)>,
    embedding: Option<(Vec<usize>, DType)>,
    vocabulary: Option<usize>,
    states: BTreeMap<String, BTreeMap<usize, Vec<StateField>>>,
    experts: BTreeSet<usize>,
    index_keys: BTreeMap<String, (usize, usize)>,
    routed_blocks: BTreeMap<String, u32>,
    history: Option<(usize, usize)>,
    routed: Option<ExpertShape>,
    exchanged: Vec<ExchangedLayer>,
    sources: HashMap<u32, String>,
    stacked: HashSet<u32>,
    opening: bool,
    open_tensors: u32,
    order: ExpertOrder,
    contexts: Vec<(u32, String)>,
    record: Option<Record>,
    representation: Option<Representation>,
}

impl ShapeHost {
    /// Creates a meta-device host for `checkpoint` using `"safetensors"` load format by default.
    pub(crate) fn new(checkpoint: Arc<nn::Checkpoint>) -> Self {
        Self {
            checkpoint,
            load_format: "safetensors".to_owned(),
            keys: Keys::new(),
            draft_keys: Keys::new(),
            drafting: false,
            rows: BTreeMap::new(),
            embedding: None,
            vocabulary: None,
            states: BTreeMap::new(),
            experts: BTreeSet::new(),
            index_keys: BTreeMap::new(),
            routed_blocks: BTreeMap::new(),
            history: None,
            routed: None,
            exchanged: Vec::new(),
            sources: HashMap::new(),
            stacked: HashSet::new(),
            opening: true,
            open_tensors: 0,
            order: ExpertOrder::new(),
            contexts: Vec::new(),
            record: None,
            representation: None,
        }
    }

    /// Resolves the checkpoint's quantization scheme for `weight` once from its declaration.
    fn scheme(&mut self, weight: &str) -> Result<Scheme, String> {
        if self.representation.is_none() {
            let representation = Declaration::read(&self.checkpoint)
                .and_then(|declaration| declaration.resolve(&self.checkpoint))
                .map_err(|error| format!("the checkpoint's representation: {error}"))?;
            self.representation = Some(representation);
        }
        Ok(self
            .representation
            .as_ref()
            .map_or(Scheme::Dense, |representation| {
                representation.scheme(weight)
            }))
    }

    /// Sets the deployment weight load format (`"safetensors"` or `"dummy"`).
    pub(crate) fn with_format(mut self, format: impl Into<String>) -> Self {
        self.load_format = format.into();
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
    pub(crate) fn into_objects(self) -> (Objects, Arc<Mutex<Self>>, Handle) {
        let host = Arc::new(Mutex::new(self));
        let mut objects = Objects::new();
        objects.register_backend(ShapeCheckpointBackend(Arc::clone(&host)));
        let checkpoint =
            objects.adopt_payload(<dyn CheckpointObject as Interface>::NAME, (), Access::Read);
        objects.register_backend(ShapeTensorBackend(Arc::clone(&host)));
        objects.register_backend_service(ShapeDeviceBackend(Arc::clone(&host)), Access::Write);
        objects.register_backend(ShapeModuleBackend);
        objects.register_backend(ShapeGraphBackend);
        objects.register_service::<dyn RequestStoreObject>(
            Box::new(ShapeRequestStore(Arc::clone(&host))),
            Access::Read,
        );
        (objects, host, checkpoint)
    }

    pub(crate) fn begin_next(
        &mut self,
        prompt: u32,
        generated: u32,
        uncomputed: u32,
        extra: HashMap<String, String>,
    ) {
        self.record = Some(Record {
            extra,
            generated: u64::from(generated),
            pending: u64::from(uncomputed),
            prompt: u64::from(prompt),
        });
    }

    pub(crate) fn end_next(&mut self, handles: &mut Handles<ObjectEntry>) {
        self.record = None;
        self.end_call(handles);
    }

    pub(crate) fn prepare_pass(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        drafting: bool,
        contexts: &[(String, uniserve::context::Context)],
    ) -> ([u32; 5], Vec<(String, u32, u32)>) {
        self.opening = false;
        self.drafting = drafting;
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
                MetaTensor::contiguous(vec![1], DType::F32),
                Access::Read,
            ),
        ];
        let lent = contexts
            .iter()
            .map(|(name, context)| match context.keyed_by_content() {
                true => (name.clone(), 0, 0),
                false => {
                    let (past, present) = self.lend_context(handles, name);
                    (name.clone(), past, present)
                }
            })
            .collect();
        (inputs, lent)
    }

    pub(crate) fn finish_pass(&mut self, handles: &mut Handles<ObjectEntry>, clear_draft: bool) {
        self.end_call(handles);
        self.drafting = false;
        if clear_draft {
            self.draft_keys.clear();
        }
    }

    /// Records fallback vocabulary / embedding dimensions obtained from `outputs.last_hidden()`
    /// and `Model::compute_logits` when a deployment overrides `Sample` or `Embedding` (e.g.
    /// `packages/mock`).
    pub(crate) fn record_head_observation(
        &mut self,
        handles: &Handles<ObjectEntry>,
        hidden: Option<u32>,
        logits: Option<u32>,
    ) {
        if let Some(handle) = logits
            && self.vocabulary.is_none()
            && let Ok(meta) = meta_ref(handles, handle)
            && let Some(&vocab) = meta.shape.last()
            && vocab > 0
        {
            self.vocabulary = Some(vocab);
        }
        if let Some(handle) = hidden
            && self.embedding.is_none()
            && let Ok(meta) = meta_ref(handles, handle)
            && let Some(&width) = meta.shape.last()
        {
            let vocab = self.vocabulary.unwrap_or(1);
            self.embedding = Some((vec![vocab, width], meta.dtype));
        }
    }

    pub(crate) fn summary(&self) -> ShapeSummary {
        ShapeSummary {
            embedding: self.embedding.clone(),
            vocabulary: self.vocabulary,
            keys: self.keys.clone(),
            draft_keys: self.draft_keys.clone(),
            index_keys: self.index_keys.clone(),
            states: self.states.clone(),
            rows: self.rows.clone(),
            history: self.history,
            experts: self.experts.clone(),
            routed: self.routed,
            exchanged: self.exchanged.clone(),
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

    fn source(
        &self,
        handles: &Handles<ObjectEntry>,
        handle: u32,
    ) -> Result<(String, Vec<usize>), String> {
        let key = self
            .sources
            .get(&handle)
            .cloned()
            .unwrap_or_else(|| format!("tensor_{handle}"));
        Ok((key, meta_ref(handles, handle)?.shape.clone()))
    }

    fn route(&mut self, experts: Option<u32>, top: Option<u32>, intermediate: Option<u32>) {
        let routed = self.routed.get_or_insert(ExpertShape {
            experts: 0,
            intermediate: 0,
            top: 0,
            encoded: false,
        });
        routed.experts = experts.unwrap_or(routed.experts);
        routed.top = top.unwrap_or(routed.top);
        routed.intermediate = intermediate.unwrap_or(routed.intermediate);
    }

    fn lend_context(&mut self, handles: &mut Handles<ObjectEntry>, name: &str) -> (u32, u32) {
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
        self.contexts.push((present, name.to_owned()));
        (past, present)
    }

    fn context(&self, present: u32) -> Option<String> {
        self.contexts
            .iter()
            .find(|(handle, _)| *handle == present)
            .map(|(_, name)| name.clone())
    }

    fn write_state(&mut self, present: u32, layer: u64, field: StateField) -> Result<(), String> {
        let name = self
            .context(present)
            .ok_or_else(|| format!("tensor {present} is the half of no context"))?;
        let fields = self
            .states
            .entry(name)
            .or_default()
            .entry(layer as usize)
            .or_default();
        match fields.iter().position(|kept| kept.name == field.name) {
            Some(index) => fields[index] = field,
            None => fields.push(field),
        }
        Ok(())
    }

    fn end_call(&mut self, handles: &mut Handles<ObjectEntry>) {
        self.contexts.clear();
        handles.end_call();
    }

    fn checkpoint_file(&self, name: &str) -> Result<Vec<u8>, String> {
        Files::of(&self.checkpoint).read(name)
    }

    fn checkpoint_holds(&self, name: &str) -> Result<bool, String> {
        if self.load_format == "dummy" {
            return Ok(false);
        }
        Ok(holds(&self.checkpoint, name))
    }

    fn checkpoint_mesh(&self, component: &str) -> Result<DeviceMesh, String> {
        match Files::of(&self.checkpoint).holds(component) {
            true => Ok(DeviceMesh::WHOLE),
            false => Err(format!("the checkpoint has no component `{component}`")),
        }
    }

    fn checkpoint_tensor(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        name: &str,
        axis: u32,
        split: Split,
    ) -> Result<u32, String> {
        if self.load_format == "dummy" {
            return Err(format!(
                "load_format = \"dummy\" does not read checkpoint weight `{name}`"
            ));
        }
        let (mut dims, dtype) = extents(&self.checkpoint, name)
            .ok_or_else(|| format!("the checkpoint holds no tensor `{name}`"))?;
        if split.parts > 1 {
            let (_, selection) = shard(name, &dims, (axis, split))?;
            for (axis, runs) in selection {
                dims[axis as usize] = runs.iter().map(|(_, len)| *len as usize).sum();
            }
        }
        let key = opened_key(name, axis, split);
        Ok(self.adopt_read(handles, MetaTensor::contiguous(dims, dtype), Some(key)))
    }

    fn checkpoint_select(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        parts: &[uniserve::base::Part],
    ) -> Result<u32, String> {
        if self.load_format == "dummy" {
            return Err("load_format = \"dummy\" does not read checkpoint shards".to_owned());
        }
        let (shape, _) = concatenated(parts, |name| {
            extents(&self.checkpoint, name).map(|(dims, _)| dims)
        })?;
        let (first, _) = parts.first().ok_or("a read of no parts")?;
        let (_, dtype) = extents(&self.checkpoint, first)
            .ok_or_else(|| format!("the checkpoint holds no tensor `{first}`"))?;
        Ok(self.adopt_read(
            handles,
            MetaTensor::contiguous(shape, dtype),
            Some(selected_key(parts)),
        ))
    }

    fn expert_order(&self, block: &str) -> Vec<u32> {
        self.order.get(block).cloned().unwrap_or_default()
    }

    fn copy(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        to: u32,
        from: u32,
    ) -> Result<(), String> {
        let src = meta_ref(handles, from)?.clone();
        if let Some(context) = self.context(to) {
            self.rows.insert(context, (src.shape, src.dtype));
            return Ok(());
        }
        // Regular tensor copy (used by `ToDevice`, `InvFreq`, `Cat`, `Concat`, `SliceSet`).
        let mut dst = meta_ref(handles, to)?.clone();
        if src.host_bytes.is_some() && dst.shape == src.shape && dst.dtype == src.dtype {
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

    /// Observes structural metadata reported by built-in kernels during meta forward/draft.
    fn step_tensors(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        kind: &str,
        args: &[u64],
    ) -> Result<Vec<u32>, String> {
        let (tag, payload) = kind.split_once(':').unwrap_or((kind, ""));
        match tag {
            "embedding" => {
                if let [table] = args {
                    let meta = meta_ref(handles, *table as u32)?;
                    self.embedding = Some((meta.shape.clone(), meta.dtype));
                }
                Ok(Vec::new())
            }
            "vocab_unpad" => {
                if let [vocab] = args {
                    self.vocabulary = Some(*vocab as usize);
                }
                Ok(Vec::new())
            }
            "sample" => {
                if let Some(&logits) = args.first()
                    && let Ok(meta) = meta_ref(handles, logits as u32)
                    && let Some(&vocab) = meta.shape.last()
                {
                    self.vocabulary = Some(vocab);
                }
                Ok(Vec::new())
            }
            "paged_attention" => {
                let [_, key, _, _, present, layer, ..] = args else {
                    return Ok(Vec::new());
                };
                if let Some(name) = self.context(*present as u32) {
                    let meta = meta_ref(handles, *key as u32)?;
                    let map = if self.drafting {
                        &mut self.draft_keys
                    } else {
                        &mut self.keys
                    };
                    map.entry(name)
                        .or_default()
                        .insert(*layer as usize, (meta.shape.clone(), meta.dtype));
                }
                Ok(Vec::new())
            }
            "kv_write" => {
                let [key, _, _, present, layer] = args else {
                    return Ok(Vec::new());
                };
                if let Some(name) = self.context(*present as u32) {
                    let meta = meta_ref(handles, *key as u32)?;
                    let map = if self.drafting {
                        &mut self.draft_keys
                    } else {
                        &mut self.keys
                    };
                    map.entry(name)
                        .or_default()
                        .insert(*layer as usize, (meta.shape.clone(), meta.dtype));
                }
                Ok(Vec::new())
            }
            "causal_conv1d" => {
                let [x, weight, _, dilation, _, present, layer, _] = args else {
                    return Ok(Vec::new());
                };
                let x_meta = meta_ref(handles, *x as u32)?.clone();
                let w_meta = meta_ref(handles, *weight as u32)?.clone();
                if let (&[_, channels], &[_, width]) =
                    (x_meta.shape.as_slice(), w_meta.shape.as_slice())
                {
                    let history = width.saturating_sub(1) * *dilation as usize;
                    let field = StateField {
                        name: WINDOW,
                        dtype: x_meta.dtype,
                        dims: vec![history, channels],
                    };
                    self.write_state(*present as u32, *layer, field)?;
                }
                Ok(Vec::new())
            }
            "gated_delta_rule" => {
                let [query, _, value, _, _, _, _, axes, _, present, layer, _] = args else {
                    return Ok(Vec::new());
                };
                let q_meta = meta_ref(handles, *query as u32)?.clone();
                let v_meta = meta_ref(handles, *value as u32)?.clone();
                if let (&[_, _, key_dim], &[_, heads, value_dim]) =
                    (q_meta.shape.as_slice(), v_meta.shape.as_slice())
                {
                    let dims = match state_axes(*axes)? {
                        StateAxes::KeyValue => vec![heads, key_dim, value_dim],
                        StateAxes::ValueKey => vec![heads, value_dim, key_dim],
                    };
                    let field = StateField {
                        name: MATRICES,
                        dtype: DType::F32,
                        dims,
                    };
                    self.write_state(*present as u32, *layer, field)?;
                }
                Ok(Vec::new())
            }
            "topk_softmax" => {
                if let [scores, top, ..] = args {
                    let experts = meta_ref(handles, *scores as u32)?
                        .shape
                        .get(1)
                        .copied()
                        .unwrap_or(0);
                    self.experts.insert(experts);
                    if !payload.is_empty() {
                        self.routed_blocks
                            .insert(payload.to_owned(), experts as u32);
                    }
                    self.route(Some(experts as u32), Some(*top as u32), None);
                }
                Ok(Vec::new())
            }
            "gather_gemm" => {
                if let [_, up_gate, ..] = args
                    && !self.stacked.contains(&(*up_gate as u32))
                {
                    let width = meta_ref(handles, *up_gate as u32)?
                        .shape
                        .get(1)
                        .copied()
                        .unwrap_or(0)
                        / 2;
                    self.route(None, None, Some(width as u32));
                }
                Ok(Vec::new())
            }
            "expert_exchange" => {
                if let [_, _, _, up_gate, down, experts, act, _] = args {
                    if !self.stacked.contains(&(*up_gate as u32)) {
                        let width = meta_ref(handles, *up_gate as u32)?
                            .shape
                            .get(1)
                            .copied()
                            .unwrap_or(0)
                            / 2;
                        self.route(None, None, Some(width as u32));
                    }
                    let up_src = self.source(handles, *up_gate as u32)?;
                    let down_src = self.source(handles, *down as u32)?;
                    if !self.drafting {
                        self.exchanged
                            .push((up_src, down_src, *experts as usize, *act));
                    }
                }
                Ok(Vec::new())
            }
            "experts" => {
                let parts: Vec<&str> = payload.split('|').collect();
                let [list, projections, block] = parts.as_slice() else {
                    return Ok(Vec::new());
                };
                let [_experts, first, held, first_column, columns, hidden_arg, dt] = args else {
                    return Ok(Vec::new());
                };
                let names: Vec<&str> = projections.split(',').collect();
                let held = *held as usize;
                let share = *columns as usize;
                let window = held_experts(&self.order, block, *first as usize, held);
                let first_expert = window.first().copied().unwrap_or(0);
                let col_range = (*first_column as u32)..(*first_column as u32 + *columns as u32);
                let up_key = stack_key(list, "up_gate", &window, &col_range);
                let down_key = stack_key(list, "down", &window, &col_range);

                let (element, width, inputs, hidden, down_width, packed) = if let [up, _, down] =
                    names.as_slice()
                    && self.load_format != "dummy"
                    && let Some(up_tensor) = self
                        .checkpoint
                        .tensor(&format!("{list}.{first_expert}.{up}.weight"))
                    && let Some(down_tensor) = self
                        .checkpoint
                        .tensor(&format!("{list}.{first_expert}.{down}.weight"))
                    && let (&[rows, inputs], &[hidden, _]) =
                        (up_tensor.shape.dims(), down_tensor.shape.dims())
                {
                    // Packed codes are either calibrated NVFP4 stacks (padded to whole tiles with
                    // fused exchange encoding) or weight-only NVFP4 stacks decoded on demand.
                    let element = up_tensor.dtype;
                    let weight_only = self.scheme(&format!("{list}.{first_expert}.{up}.weight"))?
                        == Scheme::Nvfp4WeightOnly;
                    let packed = element == DType::U8 && !weight_only;
                    let width = match (share < rows, packed) {
                        (true, true) => packed_width(share as u32) as usize,
                        _ => share,
                    };
                    let down_width = if element == DType::U8 {
                        width / 2
                    } else {
                        width
                    };
                    (element, width, inputs, hidden, down_width, packed)
                } else {
                    let element = dtype(*dt as u32)?;
                    let hidden = *hidden_arg as usize;
                    (element, share, hidden, hidden, share, false)
                };

                let up = self.adopt_read(
                    handles,
                    MetaTensor::contiguous(vec![held, 2 * width, inputs], element),
                    Some(up_key),
                );
                let down = self.adopt_read(
                    handles,
                    MetaTensor::contiguous(vec![held, hidden, down_width], element),
                    Some(down_key),
                );
                self.stacked.extend([up, down]);
                self.route(None, None, Some(share as u32));
                if let Some(routed) = self.routed.as_mut() {
                    routed.encoded = packed;
                }
                Ok(vec![up, down])
            }
            "index_keys" => {
                let [_, present, _layer, width, ratio] = args else {
                    return Ok(Vec::new());
                };
                if let Some(name) = self.context(*present as u32) {
                    self.index_keys
                        .insert(name, (*width as usize, *ratio as usize));
                }
                Ok(vec![
                    lend_meta(
                        handles,
                        MetaTensor::contiguous(vec![1, 1, *width as usize], DType::BF16),
                        Access::Write,
                    ),
                    lend_meta(
                        handles,
                        MetaTensor::contiguous(vec![1, 1], DType::U32),
                        Access::Read,
                    ),
                    lend_meta(
                        handles,
                        MetaTensor::contiguous(vec![1], DType::U32),
                        Access::Read,
                    ),
                ])
            }
            "ring" => {
                let [_, present, layer, capacity, _group, width, dt, axes] = args else {
                    return Ok(Vec::new());
                };
                let element = dtype(*dt as u32)?;
                let lanes = ring_lanes(*axes as usize);
                self.write_state(
                    *present as u32,
                    *layer,
                    StateField {
                        name: RING_KEYS,
                        dtype: element,
                        dims: vec![*capacity as usize, *width as usize],
                    },
                )?;
                self.write_state(
                    *present as u32,
                    *layer,
                    StateField {
                        name: RING_POSITIONS,
                        dtype: DType::I32,
                        dims: vec![*capacity as usize, lanes],
                    },
                )?;
                Ok(vec![
                    lend_meta(
                        handles,
                        MetaTensor::contiguous(
                            vec![1, *capacity as usize, *width as usize],
                            element,
                        ),
                        Access::Write,
                    ),
                    lend_meta(
                        handles,
                        MetaTensor::contiguous(vec![1, *capacity as usize, lanes], DType::I32),
                        Access::Write,
                    ),
                ])
            }
            "token_history" => {
                let [width, fill] = args else {
                    return Ok(Vec::new());
                };
                self.history = Some((*width as usize, *fill as usize));
                Ok(vec![lend_meta(
                    handles,
                    MetaTensor::contiguous(vec![1, *width as usize], DType::U32),
                    Access::Read,
                )])
            }
            _ => Ok(Vec::new()),
        }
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
        let handle = derive_meta(handles, tensor, viewed)?;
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
    ) -> uniserve::Result<Vec<u8>> {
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
                let (name, axis, split): (&str, u32, Split) = decode_borrowed(input)?;
                reply(host.checkpoint_tensor(handles, name, axis, split))
            }
            3 => {
                let (parts,): (Vec<uniserve::base::Part>,) = uniserve::abi::decode(input)?;
                reply(host.checkpoint_select(handles, &parts))
            }
            4 => {
                let (component,): (&str,) = decode_borrowed(input)?;
                reply(host.checkpoint_mesh(component))
            }
            5 => ok_reply(&host.load_format),
            other => Err(uniserve::interface::unknown(self.interface(), other)),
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
    ) -> std::result::Result<uniserve::Result<Vec<u8>>, Fault> {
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
    ) -> uniserve::Result<Vec<u8>> {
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
                let (shape,): (Vec<u64>,) = uniserve::abi::decode(input)?;
                reply(host.tensor_reshape(handles, handle, &shape))
            }
            3 => {
                let (axis, start, len): (u32, u64, u64) = uniserve::abi::decode(input)?;
                reply(host.tensor_narrow(handles, handle, axis, start, len))
            }
            4 => {
                handles.release(handle);
                ok_reply(&())
            }
            5 => {
                let (from,): (u32,) = uniserve::abi::decode(input)?;
                reply(host.copy(handles, handle, from))
            }
            6 => reply(meta_ref(handles, handle).map(drop)),
            7 | 8 => {
                let (_axis, send): (u32, u32) = uniserve::abi::decode(input)?;
                reply(meta_ref(handles, send).and_then(|_| meta_ref(handles, handle).map(drop)))
            }
            9 => {
                let (_axis, send): (u32, u32) = uniserve::abi::decode(input)?;
                reply(meta_ref(handles, send).and_then(|_| meta_ref(handles, handle).map(|_| 0u32)))
            }
            10 => reply(meta_ref(handles, handle).map(|_| 0u32)),
            11 => reply(
                meta_ref(handles, handle)
                    .cloned()
                    .map(|meta| adopt_meta(handles, meta, Access::Write)),
            ),
            12 => Err(uniserve::Error::new(
                "context_field is not served on meta device",
            )),
            13 => reply(
                meta_ref(handles, handle)
                    .map(|m| m.strides.iter().map(|&s| s as u64).collect::<Vec<_>>()),
            ),
            14 => reply(meta_ref(handles, handle).map(|m| m.offset as u64)),
            15 => {
                let (first, second): (u32, u32) = uniserve::abi::decode(input)?;
                reply(host.tensor_transpose(handles, handle, first, second))
            }
            16 => {
                let (dims,): (Vec<u32>,) = uniserve::abi::decode(input)?;
                reply(host.tensor_permute(handles, handle, &dims))
            }
            17 => {
                let (shape,): (Vec<u64>,) = uniserve::abi::decode(input)?;
                reply(host.tensor_broadcast_as(handles, handle, &shape))
            }
            18 => {
                let (element,): (u32,) = uniserve::abi::decode(input)?;
                reply(host.tensor_view_as(handles, handle, element))
            }
            19 => reply(meta_ref(handles, handle).map(|m| {
                m.host_bytes.clone().unwrap_or_else(|| {
                    let count: usize = m.shape.iter().product();
                    vec![0u8; count * m.dtype.size_in_bytes().unwrap_or(1)]
                })
            })),
            other => Err(uniserve::interface::unknown(self.interface(), other)),
        }
    }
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

    fn extra_borrows(
        &self,
        _handle: Handle,
        method: u32,
        input: &[u8],
    ) -> std::result::Result<Vec<(&'static str, Vec<(Handle, Access)>)>, Fault> {
        step_tensors_extra_borrows(method, input)
    }

    fn dispatch(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        handle: Handle,
        method: u32,
        input: &[u8],
    ) -> std::result::Result<uniserve::Result<Vec<u8>>, Fault> {
        if method == 6 {
            let (kind, args): (&str, StepArgs) =
                decode_borrowed(input).map_err(|e| Fault::Trapped(e.to_string()))?;
            check_step_tensors_borrows(handles, kind, &args)?;
            let mut host = lock(&self.0);
            return Ok(reply(host.step_tensors(handles, kind, &args)));
        }
        Ok(self.call(handles, handle, method, input))
    }

    fn call(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        _handle: Handle,
        method: u32,
        input: &[u8],
    ) -> uniserve::Result<Vec<u8>> {
        let mut host = lock(&self.0);
        match method {
            0 | 1 => {
                let (shape, element): (Vec<u64>, u32) = uniserve::abi::decode(input)?;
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
                    uniserve::abi::decode(input)?;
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
                let handle = handles.adopt(
                    Objects::MODULE_INTERFACE,
                    ObjectEntry::Payload(Box::new(())),
                    Access::Read,
                );
                ok_reply(&handle)
            }
            4 => {
                let (block,): (&str,) = decode_borrowed(input)?;
                ok_reply(&host.expert_order(block))
            }
            5 => ok_reply(&()),
            6 => {
                let (kind, args): (&str, StepArgs) = decode_borrowed(input)?;
                reply(host.step_tensors(handles, kind, &args))
            }
            7 => ok_reply(&"meta"),
            other => Err(uniserve::interface::unknown(self.interface(), other)),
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
    ) -> std::result::Result<uniserve::Result<Vec<u8>>, Fault> {
        if method == 0 {
            let (_grid, arguments): ([u64; 3], Vec<Argument>) =
                uniserve::abi::decode(input).map_err(|e| Fault::Trapped(e.to_string()))?;
            check_operator_arguments(handles, &arguments)?;
            return Ok(ok_reply(&()));
        }
        Ok(self.call(handles, handle, method, input))
    }

    fn call(
        &mut self,
        _handles: &mut Handles<ObjectEntry>,
        _handle: Handle,
        method: u32,
        _input: &[u8],
    ) -> uniserve::Result<Vec<u8>> {
        match method {
            0 => ok_reply(&()),
            other => Err(uniserve::interface::unknown(self.interface(), other)),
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
    ) -> uniserve::Result<Vec<u8>> {
        match method {
            0 => ok_reply(&()),
            other => Err(uniserve::interface::unknown(self.interface(), other)),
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
}
