//! Extent-only package host (`ShapeHost`): runs a model's one-token forward and draft over
//! checkpoint headers before allocating weights or caches.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::sync::{Arc, Mutex};

use nn::family::{ExpertOrder, ExpertShape};
use nn::functional::StateAxes;
use nn::quantization::{Declaration, Representation, Scheme};
use ops::moe::grouped::packed_width;
use registry::{
    Access, Argument, Fault, Handle, Handles, InterfaceBackend, ObjectEntry, Objects,
    OperatorBackend, module_extra_borrows, ok_reply, reply, tensor_extra_borrows,
};
use service::lock;
use tensor::DType;
use uniserve::interface::Interface;
use uniserve::mesh::{DeviceMesh, Split};
use uniserve::objects::{
    CheckpointObject, DeviceObject, ModuleObject, RequestStoreObject, TensorObject,
};

use crate::memory::context::StateField;

use super::files::{Files, concatenated, extents, holds, shard};
use super::weights::held_experts;
use super::{
    ExchangedLayer, Keys, MATRICES, RING_KEYS, RING_POSITIONS, Record, Shaped, WINDOW, code, dtype,
    opened_key, record_field, ring_lanes, selected_key, stack_key, state_axes,
};

fn shaped_ref(handles: &Handles<ObjectEntry>, handle: Handle) -> Result<&Shaped, String> {
    handles
        .check(handle, Objects::TENSOR_INTERFACE, Access::Read)
        .ok()
        .and_then(ObjectEntry::downcast_ref::<Shaped>)
        .ok_or_else(|| format!("no tensor is named {handle}"))
}

fn adopt_shaped(handles: &mut Handles<ObjectEntry>, shaped: Shaped, access: Access) -> Handle {
    handles.adopt(
        Objects::TENSOR_INTERFACE,
        ObjectEntry::Payload(Box::new(shaped)),
        access,
    )
}

fn lend_shaped(handles: &mut Handles<ObjectEntry>, shaped: Shaped, access: Access) -> Handle {
    handles.lend(
        Objects::TENSOR_INTERFACE,
        ObjectEntry::Payload(Box::new(shaped)),
        access,
    )
}

fn derive_shaped(
    handles: &mut Handles<ObjectEntry>,
    source: Handle,
    shaped: Shaped,
) -> Result<Handle, String> {
    handles
        .derive(source, ObjectEntry::Payload(Box::new(shaped)))
        .map_err(|fault| fault.to_string())
}

/// A model's instance over extents alone: a tensor is its extents and element type, a
/// checkpoint's tensor is what its header states, and the base's kernels compute nothing but
/// what the forward shows of the keys and values it writes, its embeddings and its logits.
pub(crate) struct ShapeHost {
    checkpoint: std::sync::Arc<nn::Checkpoint>,
    /// Each attention layer's keys the model's forward writes, `[tokens, kv_heads, head_dim]`
    /// and their element type, by the context's name and the layer's index in it.
    keys: Keys,
    /// The same of the draft function's attention layers ([`ShapeHost::draft`]).
    draft_keys: Keys,
    /// Whether the call in progress is the draft function's.
    drafting: bool,
    /// The rows the forward copies into a context, `[tokens, width]` and their element type,
    /// by the context's name: the hidden rows a drafter reads.
    rows: BTreeMap<String, (Vec<usize>, DType)>,
    /// The embedding table's `[vocabulary, hidden]` and element type.
    embedding: Option<(Vec<usize>, DType)>,
    /// The vocabulary the logits span.
    vocabulary: Option<usize>,
    /// What the forward wrote of each overwritten context, by the context's name: each of its
    /// layers' fields, by the layer's index in the context, in the order the forward's calls
    /// wrote them.
    states: BTreeMap<String, BTreeMap<usize, Vec<StateField>>>,
    /// The experts of each routed block the forward's top-k selected over.
    experts: BTreeSet<usize>,
    /// The index keys each appended context's attention layers keep beside their keys and
    /// values, `(width, ratio)`, by the context's name.
    index_keys: BTreeMap<String, (usize, usize)>,
    /// The routed blocks of the decoder stack by module path, each with its experts.
    routed_blocks: BTreeMap<String, u32>,
    /// The ids before each entry the forward reads, `(width, fill)`.
    history: Option<(usize, usize)>,
    /// What the forward's routed blocks state of their experts: the router's experts, each
    /// token's routes and an expert's intermediate width on the rank; `None` for a model that
    /// routes none.
    routed: Option<ExpertShape>,
    /// The routed layers whose experts an expert group exchanges, in the forward's order.
    exchanged: Vec<ExchangedLayer>,
    /// The name `open` keeps each checkpoint read under ([`opened_key`], [`selected_key`]), by
    /// the handles that read and its views name.
    sources: HashMap<u32, String>,
    /// The handles of the stacks the `experts` operator read, which state the rank's width of
    /// each expert themselves.
    stacked: HashSet<u32>,
    /// The experts each routed block's slots hold, as [`TensorHost`] responds to them.
    order: ExpertOrder,
    /// The contexts lent to the forward in progress: the handle of the half a package writes
    /// each through, and its name.
    contexts: Vec<(u32, String)>,
    /// The record of the request whose `next` is asked ([`crate::package::Next`]), which the
    /// call's view names as request 0.
    record: Option<Record>,
    /// How the checkpoint stores its weights, read when a forward first asks
    /// ([`ShapeHost::scheme`]).
    representation: Option<Representation>,
}

impl ShapeHost {
    /// The host of a model opened from `checkpoint`.
    pub(crate) fn new(checkpoint: std::sync::Arc<nn::Checkpoint>) -> Self {
        Self {
            checkpoint,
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
            order: ExpertOrder::new(),
            contexts: Vec::new(),
            record: None,
            representation: None,
        }
    }

    /// Wraps this host into a [`registry::Objects`] table registering `Checkpoint`, `Tensor`,
    /// `Device`, `Module`, `RequestStore`, and extent-only operator dispatch.
    pub(crate) fn into_objects(self) -> (Objects, Arc<Mutex<Self>>, Handle) {
        let host = Arc::new(Mutex::new(self));
        let mut objects = Objects::new();
        objects.register_backend(ShapeCheckpointBackend(Arc::clone(&host)));
        let checkpoint = objects.adopt_payload(
            <dyn CheckpointObject as Interface>::NAME,
            (),
            Access::Read,
        );
        objects.register_backend(ShapeTensorBackend(Arc::clone(&host)));
        objects.register_backend_service(ShapeDeviceBackend(Arc::clone(&host)), Access::Write);
        objects.register_backend(ShapeModuleBackend);
        objects.register_service::<dyn RequestStoreObject>(
            Box::new(ShapeRequestStore(Arc::clone(&host))),
            Access::Read,
        );
        objects.set_operators(ShapeOperators(Arc::clone(&host)));
        (objects, host, checkpoint)
    }

    /// How the checkpoint stores `weight`, as its declaration resolved against its shards states
    /// it ([`Declaration::resolve`]), read once.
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

    /// This host for a model whose routed blocks' experts are held in `order`.
    pub(crate) fn ordered(mut self, order: ExpertOrder) -> Self {
        self.order = order;
        self
    }

    /// Adopts `shaped`, a read `open` keeps under `key`, or a view of one.
    fn adopt_read(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        shaped: (Vec<usize>, DType),
        key: Option<String>,
    ) -> u32 {
        let handle = adopt_shaped(handles, shaped, Access::Read);
        if let Some(key) = key {
            self.sources.insert(handle, key);
        }
        handle
    }

    /// The name `open` keeps the read `handle` views under, and its extents.
    fn source(&self, handles: &Handles<ObjectEntry>, handle: u32) -> Result<(String, Vec<usize>), String> {
        let key = self
            .sources
            .get(&handle)
            .cloned()
            .ok_or_else(|| format!("tensor {handle} is no read of the model's open"))?;
        Ok((key, shaped_ref(handles, handle)?.0.clone()))
    }

    /// Records what a routed block's call states of its experts: `experts` and `top` from its
    /// top-k, `intermediate` from its stacks.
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

    /// Lends the halves of a context named `name` for the call in progress: `(past, present)`,
    /// the handles of what earlier steps wrote and of what this one writes. The past of a
    /// context of rows is the rows the forward kept in it.
    fn lend_context(&mut self, handles: &mut Handles<ObjectEntry>, name: &str) -> (u32, u32) {
        // The past of another context is one entry's length or slot.
        let (shape, dtype) = self
            .rows
            .get(name)
            .cloned()
            .unwrap_or((vec![1], DType::U32));
        let past = lend_shaped(handles, (shape, dtype), Access::Read);
        let present = lend_shaped(handles, (vec![0], DType::U8), Access::Write);
        self.contexts.push((present, name.to_owned()));
        (past, present)
    }

    /// States whether the calls that follow are the draft function's, whose attention layers'
    /// keys are recorded apart ([`ShapeHost::draft_keys`]).
    fn draft(&mut self, drafting: bool) {
        self.drafting = drafting;
    }

    /// The name of the context the package writes through `present`.
    fn context(&self, present: u32) -> Result<String, String> {
        self.contexts
            .iter()
            .find(|(handle, _)| *handle == present)
            .map(|(_, name)| name.clone())
            .ok_or_else(|| format!("tensor {present} is the half of no context"))
    }

    /// Records `field` of layer `layer` of the overwritten context the package writes through
    /// `present`.
    fn write_state(&mut self, present: u32, layer: u64, field: StateField) -> Result<(), String> {
        let name = self.context(present)?;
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

    /// Ends the handles lent for the call that returned.
    fn end_call(&mut self, handles: &mut Handles<ObjectEntry>) {
        self.contexts.clear();
        handles.end_call();
    }

    /// The extents and element types of what a kernel of the tensor library makes of
    /// `arguments`, as its operation states them; `None` for another operator.
    fn made(
        &self,
        handles: &Handles<ObjectEntry>,
        operator: &str,
        arguments: &[Argument],
    ) -> Result<Option<Vec<Shaped>>, String> {
        use Argument::{Float, Integer, Output, Read, Text};
        use uniserve::ops::binary::{EQ, GE, LT};

        let shaped = |handle: u32| shaped_ref(handles, handle);
        let compares = |function: &u64| matches!(*function as usize, GE | LT | EQ);
        let one = |shaped: Shaped| Ok(Some(vec![shaped]));

        match (operator, arguments) {
            ("cast", [Read(x), Integer(code), Output]) => {
                let (shape, _) = shaped(*x)?;
                one((shape.clone(), dtype(*code as u32)?))
            }
            // Each time's embedding of `dim` FP32 features (`uniserve::ops::Sinusoidal`).
            ("sinusoidal", [Read(times), Integer(dim), Output]) => {
                let (shape, _) = shaped(*times)?;
                let count = shape.iter().product();
                one((vec![count, *dim as usize], DType::F32))
            }
            (
                "contiguous" | "to_device" | "affine" | "exp" | "silu" | "unary" | "clamp",
                [Read(x), ..],
            ) => one(shaped(*x)?.clone()),
            ("scalar", [Read(x), Integer(function), Float(_), Output]) => {
                let (shape, element) = shaped(*x)?.clone();
                let element = if compares(function) {
                    DType::U8
                } else {
                    element
                };
                one((shape, element))
            }
            ("binary", [Read(lhs), Read(rhs), Integer(function), Output]) => {
                let ((left, element), (right, _)) = (shaped(*lhs)?, shaped(*rhs)?);
                let shape = broadcast(left, right)?;
                let element = if compares(function) {
                    DType::U8
                } else {
                    *element
                };
                one((shape, element))
            }
            (
                "broadcast_add" | "broadcast_sub" | "broadcast_mul" | "broadcast_div",
                [Read(lhs), Read(rhs), Output],
            ) => {
                let ((left, element), (right, _)) = (shaped(*lhs)?, shaped(*rhs)?);
                one((broadcast(left, right)?, *element))
            }
            ("where_cond", [Read(mask), Read(on_true), Read(on_false), Output]) => {
                let (shape, element) = shaped(*on_false)?;
                let shape = broadcast(
                    &broadcast(&shaped(*mask)?.0, shape)?,
                    &shaped(*on_true)?.0,
                )?;
                one((shape, *element))
            }
            ("sum" | "mean", [Read(x), Integer(axis), Output]) => {
                let (mut shape, element) = shaped(*x)?.clone();
                if (*axis as usize) < shape.len() {
                    shape.remove(*axis as usize);
                }
                one((shape, element))
            }
            ("take", [Read(x), Read(indices), Integer(axis), Output]) => {
                let (mut shape, element) = shaped(*x)?.clone();
                let count = shaped(*indices)?.0.iter().product();
                if let Some(extent) = shape.get_mut(*axis as usize) {
                    *extent = count;
                }
                one((shape, element))
            }
            ("concat", [Integer(axis), inputs @ .., Output]) => {
                let mut joined: Option<Shaped> = None;
                for input in inputs {
                    let Read(handle) = input else {
                        return Err("a concatenation of something other than tensors".to_owned());
                    };
                    let (shape, element) = shaped(*handle)?;
                    match joined.as_mut() {
                        None => joined = Some((shape.clone(), *element)),
                        Some((total, _)) => {
                            if let (Some(sum), Some(extent)) =
                                (total.get_mut(*axis as usize), shape.get(*axis as usize))
                            {
                                *sum += extent;
                            }
                        }
                    }
                }
                Ok(joined.map(|shaped| vec![shaped]))
            }
            ("view_as", [Read(x), Integer(code), Output]) => {
                let (mut shape, element) = shaped(*x)?.clone();
                let target = dtype(*code as u32)?;
                let (from, to) = (
                    element.size_in_bytes().unwrap_or(1),
                    target.size_in_bytes().unwrap_or(1),
                );
                if let Some(last) = shape.last_mut() {
                    *last = *last * from / to;
                }
                one((shape, target))
            }
            ("broadcast_as" | "zeros", [_, Text(extents), ..]) => {
                let shape = extents
                    .split(',')
                    .filter(|extent| !extent.is_empty())
                    .map(|extent| {
                        extent
                            .parse::<usize>()
                            .map_err(|_| format!("{operator}: extents {extents}"))
                    })
                    .collect::<Result<Vec<_>, String>>()?;
                let element = match arguments {
                    [_, _, Integer(code), Output] => dtype(*code as u32)?,
                    [Read(x), ..] => shaped(*x)?.1,
                    _ => DType::F32,
                };
                one((shape, element))
            }
            ("transpose", [Read(x), Integer(first), Integer(second), Output]) => {
                let (mut shape, element) = shaped(*x)?.clone();
                shape.swap(*first as usize, *second as usize);
                one((shape, element))
            }
            ("top_k", [Read(scores), Integer(k), Output, Output]) => {
                let (shape, element) = shaped(*scores)?;
                let rows = shape.first().copied().unwrap_or(1);
                Ok(Some(vec![
                    (vec![rows, *k as usize], *element),
                    (vec![rows, *k as usize], DType::U32),
                ]))
            }
            ("index_scores", [Read(query), ..]) => {
                let tokens = shaped(*query)?.0.first().copied().unwrap_or(1);
                one((vec![tokens, 1], DType::F32))
            }
            ("indexed_attention", [Read(query), ..]) => one(shaped(*query)?.clone()),
            ("apply_rotary_emb", [Read(x), Read(_), Read(_), Output]) => {
                let (shape, element) = shaped(*x)?.clone();
                one((shape, element))
            }
            // The factors of each token's coordinates, `[tokens, pairs]` FP32 each.
            ("rotary_factors", [Read(positions), Read(inv_freq), _, _, Output, Output]) => {
                let tokens = shaped(*positions)?.0.last().copied().unwrap_or(1);
                let pairs = shaped(*inv_freq)?.0.first().copied().unwrap_or(1);
                let factors = (vec![tokens, pairs], DType::F32);
                Ok(Some(vec![factors.clone(), factors]))
            }
            _ => Ok(None),
        }
    }
}

/// The extents two operands of extents `left` and `right` broadcast to, NumPy's rule.
fn broadcast(left: &[usize], right: &[usize]) -> Result<Vec<usize>, String> {
    let rank = left.len().max(right.len());
    let extent = |shape: &[usize], axis: usize| {
        (axis + shape.len())
            .checked_sub(rank)
            .map_or(1, |index| shape[index])
    };

    (0..rank)
        .map(|axis| match (extent(left, axis), extent(right, axis)) {
            (a, b) if a == b || b == 1 => Ok(a),
            (1, b) => Ok(b),
            (a, b) => Err(format!(
                "extents {left:?} and {right:?} do not broadcast ({a}, {b})"
            )),
        })
        .collect()
}

/// What one token's forward and draft over extents observed of a model package's architecture.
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

impl ShapeHost {
    /// Installs the waiting request record for one `Model::next` call and returns its view.
    pub(crate) fn begin_next(
        &mut self,
        prompt: u32,
        generated: u32,
        uncomputed: u32,
        extra: HashMap<String, String>,
    ) -> uniserve::request::Request {
        self.record = Some(Record {
            extra,
            generated: u64::from(generated),
            pending: u64::from(uncomputed),
            prompt: u64::from(prompt),
        });
        uniserve::request::Request::new(uniserve::request::RequestId(0), None)
    }

    /// Clears the request record and temporary handles lent for one `Model::next` call.
    pub(crate) fn end_next(&mut self, handles: &mut Handles<ObjectEntry>) {
        self.record = None;
        self.end_call(handles);
    }

    /// Lends one token's inputs (read-only) and every non-content context for a forward or draft pass.
    pub(crate) fn prepare_pass(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        drafting: bool,
        contexts: &[(String, uniserve::context::Context)],
    ) -> ([u32; 5], Vec<(String, u32, u32)>) {
        self.draft(drafting);
        let inputs = [
            lend_shaped(handles, (vec![1], DType::U32), Access::Read),
            lend_shaped(handles, (vec![1], DType::I32), Access::Read),
            lend_shaped(handles, (vec![2], DType::U32), Access::Read),
            lend_shaped(handles, (vec![1], DType::U32), Access::Read),
            lend_shaped(handles, (vec![1], DType::F32), Access::Read),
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

    /// Ends one forward or draft pass, dropping partial draft keys when the model has no draft.
    pub(crate) fn finish_pass(&mut self, handles: &mut Handles<ObjectEntry>, clear_draft: bool) {
        self.end_call(handles);
        self.draft(false);
        if clear_draft {
            self.draft_keys.clear();
        }
    }

    /// Summarizes everything the forward and draft passes observed about the model's layout.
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

    fn checkpoint_file(&self, name: &str) -> Result<Vec<u8>, String> {
        Files::of(&self.checkpoint).read(name)
    }

    fn checkpoint_holds(&self, name: &str) -> Result<bool, String> {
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
        let (mut dims, dtype) = extents(&self.checkpoint, name)
            .ok_or_else(|| format!("the checkpoint holds no tensor `{name}`"))?;
        if split.parts > 1 {
            let (_, selection) = shard(name, &dims, (axis, split))?;
            for (axis, runs) in selection {
                dims[axis as usize] = runs.iter().map(|(_, len)| *len as usize).sum();
            }
        }

        let key = opened_key(name, axis, split);
        Ok(self.adopt_read(handles, (dims, dtype), Some(key)))
    }

    fn expert_order(&self, block: &str) -> Vec<u32> {
        self.order.get(block).cloned().unwrap_or_default()
    }

    fn copy(
        &mut self,
        handles: &Handles<ObjectEntry>,
        to: u32,
        from: u32,
    ) -> Result<(), String> {
        let context = self.context(to)?;
        let rows = shaped_ref(handles, from)?.clone();
        self.rows.insert(context, rows);
        Ok(())
    }

    fn checkpoint_select(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        parts: &[uniserve::base::Part],
    ) -> Result<u32, String> {
        let (shape, _) = concatenated(parts, |name| {
            extents(&self.checkpoint, name).map(|(dims, _)| dims)
        })?;
        let (first, _) = parts.first().ok_or("a read of no parts")?;
        let (_, dtype) = extents(&self.checkpoint, first)
            .ok_or_else(|| format!("the checkpoint holds no tensor `{first}`"))?;

        Ok(self.adopt_read(handles, (shape, dtype), Some(selected_key(parts))))
    }

    fn tensor_reshape(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        tensor: u32,
        shape: &[u64],
    ) -> Result<u32, String> {
        let (old, element) = shaped_ref(handles, tensor)?.clone();
        let shape: Vec<usize> = shape.iter().map(|extent| *extent as usize).collect();
        if old.iter().product::<usize>() != shape.iter().product::<usize>() {
            return Err(format!("{old:?} viewed as {shape:?}"));
        }
        let key = self.sources.get(&tensor).cloned();
        let handle = derive_shaped(handles, tensor, (shape, element))?;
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
        let (mut shape, element) = shaped_ref(handles, tensor)?.clone();
        let rank = shape.len();
        let extent = shape
            .get_mut(axis as usize)
            .ok_or_else(|| format!("a tensor of {rank} axes has no axis {axis}"))?;
        if start + len > *extent as u64 {
            return Err(format!("entries {start}..{} of {extent}", start + len));
        }
        *extent = len as usize;
        derive_shaped(handles, tensor, (shape, element))
    }

    fn call(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        key: &str,
        arguments: &[Argument],
    ) -> Result<Vec<u32>, String> {
        let operator = key.split('/').next().unwrap_or(key);
        match (operator, arguments) {
            ("load", [Argument::Read(stored), Argument::Output]) => {
                let key = self.sources.get(stored).cloned();
                let stored = shaped_ref(handles, *stored)?.clone();
                Ok(vec![self.adopt_read(handles, stored, key)])
            }
            ("inv_freq", [_, Argument::Integer(dim), Argument::Output]) => Ok(vec![
                adopt_shaped(handles, (vec![*dim as usize / 2], DType::F32), Access::Read),
            ]),
            ("embedding", [_, Argument::Read(table), _, _]) => {
                self.embedding = Some(shaped_ref(handles, *table)?.clone());
                Ok(Vec::new())
            }
            (
                "paged_attention",
                [
                    _,
                    Argument::Read(key),
                    _,
                    _,
                    Argument::Write(present),
                    Argument::Integer(layer),
                    ..,
                ],
            ) => {
                let shaped = shaped_ref(handles, *key)?.clone();
                let context = self.context(*present)?;
                let keys = match self.drafting {
                    true => &mut self.draft_keys,
                    false => &mut self.keys,
                };
                keys.entry(context)
                    .or_default()
                    .insert(*layer as usize, shaped);
                Ok(Vec::new())
            }
            // Keys and values written apart from the attention that reads them.
            (
                "kv_write",
                [
                    Argument::Read(key),
                    _,
                    _,
                    Argument::Write(present),
                    Argument::Integer(layer),
                ],
            ) => {
                let shaped = shaped_ref(handles, *key)?.clone();
                let context = self.context(*present)?;
                let keys = match self.drafting {
                    true => &mut self.draft_keys,
                    false => &mut self.keys,
                };
                keys.entry(context)
                    .or_default()
                    .insert(*layer as usize, shaped);
                Ok(Vec::new())
            }

            // The index keys a context's attention layers keep: one key of `width` for every
            // `ratio` positions. Over extents, a plane of one page of one group, one entry's
            // table of one page, and one token's slot.
            (
                "index_keys",
                [
                    _,
                    Argument::Write(present),
                    _,
                    Argument::Integer(width),
                    Argument::Integer(ratio),
                    ..,
                ],
            ) => {
                let context = self.context(*present)?;
                let (width, ratio) = (*width as usize, *ratio as usize);
                self.index_keys.insert(context, (width, ratio));
                let element = self
                    .embedding
                    .as_ref()
                    .map_or(DType::BF16, |(_, element)| *element);

                Ok(vec![
                    adopt_shaped(handles, (vec![1, 1, width], element), Access::Write),
                    adopt_shaped(handles, (vec![1, 1], DType::U32), Access::Read),
                    adopt_shaped(handles, (vec![1], DType::I32), Access::Read),
                ])
            }

            // A ring of raw index keys and their rotary coordinates, `capacity` rows a slot,
            // kept whole by groups of `group` rows.
            (
                "ring",
                [
                    _,
                    Argument::Write(present),
                    Argument::Integer(layer),
                    Argument::Integer(capacity),
                    Argument::Integer(group),
                    Argument::Integer(width),
                    Argument::Integer(code),
                    Argument::Integer(axes),
                    ..,
                ],
            ) => {
                let (capacity, _) = (*capacity as usize, *group);
                let element = dtype(*code as u32)?;
                let lanes = ring_lanes(*axes as usize);
                for (name, dims, element) in [
                    (RING_KEYS, vec![capacity, *width as usize], element),
                    (RING_POSITIONS, vec![capacity, lanes], DType::I32),
                ] {
                    let field = StateField {
                        name,
                        dtype: element,
                        dims,
                    };
                    self.write_state(*present, *layer, field)?;
                }

                Ok(vec![
                    adopt_shaped(
                        handles,
                        (vec![1, capacity, *width as usize], element),
                        Access::Write,
                    ),
                    adopt_shaped(
                        handles,
                        (vec![1, capacity, lanes], DType::I32),
                        Access::Write,
                    ),
                ])
            }

            ("token_history", [Argument::Integer(width), Argument::Integer(fill), _]) => {
                self.history = Some((*width as usize, *fill as usize));
                Ok(vec![adopt_shaped(
                    handles,
                    (vec![1, *width as usize], DType::U32),
                    Access::Read,
                )])
            }

            (
                "experts",
                [
                    Argument::Text(list),
                    Argument::Text(projections),
                    _,
                    Argument::Text(block),
                    Argument::Integer(first),
                    Argument::Integer(held),
                    Argument::Integer(first_column),
                    Argument::Integer(columns),
                    ..,
                ],
            ) => {
                let names: Vec<&str> = projections.split(',').collect();
                let window = held_experts(&self.order, block, *first as usize, *held as usize);
                let first_expert = window.first().copied().unwrap_or(0);
                let stored = |module: &str| {
                    let name = format!("{list}.{first_expert}.{module}.weight");
                    self.checkpoint
                        .tensor(&name)
                        .map(|stored| (stored.shape.dims().to_vec(), stored.dtype))
                        .ok_or_else(|| format!("the checkpoint holds no tensor `{name}`"))
                };
                let (&[up, _, down], held) = (names.as_slice(), *held as usize) else {
                    return Err(format!("{key}: projections `{projections}`"));
                };
                let ((up_dims, element), (down_dims, _)) = (stored(up)?, stored(down)?);
                let (&[rows, inputs], &[hidden, _]) = (up_dims.as_slice(), down_dims.as_slice())
                else {
                    return Err(format!(
                        "{key}: projections of {up_dims:?} and {down_dims:?}"
                    ));
                };
                let weight_only = self.scheme(&format!("{list}.{first_expert}.{up}.weight"))?
                    == Scheme::Nvfp4WeightOnly;
                let packed = element == DType::U8 && !weight_only;
                let share = *columns as usize;
                let width = match (share < rows, packed) {
                    (true, true) => packed_width(share as u32) as usize,
                    _ => share,
                };
                let down_width = match element == DType::U8 {
                    true => width / 2,
                    false => width,
                };

                let span = *first_column as u32..(*first_column + *columns) as u32;
                let up_gate = self.adopt_read(
                    handles,
                    (vec![held, 2 * width, inputs], element),
                    Some(stack_key(list, "up_gate", &window, &span)),
                );
                let down = self.adopt_read(
                    handles,
                    (vec![held, hidden, down_width], element),
                    Some(stack_key(list, "down", &window, &span)),
                );
                self.stacked.extend([up_gate, down]);
                self.route(None, None, Some(share as u32));
                if let Some(routed) = self.routed.as_mut() {
                    routed.encoded = packed;
                }
                Ok(vec![up_gate, down])
            }

            ("vocab_unpad", [_, Argument::Integer(vocabulary), _, _]) => {
                self.vocabulary = Some(*vocabulary as usize);
                Ok(Vec::new())
            }

            ("contiguous", [Argument::Read(x), Argument::Output])
            | ("act_and_mul", [_, Argument::Read(x), _, _, Argument::Output]) => {
                let shaped = shaped_ref(handles, *x)?.clone();
                Ok(vec![adopt_shaped(handles, shaped, Access::Write)])
            }

            (
                "topk_softmax",
                [
                    Argument::Read(scores),
                    Argument::Integer(top),
                    _,
                    Argument::Text(block),
                    ..,
                ],
            ) => {
                let experts = shaped_ref(handles, *scores)?.0.get(1).copied().unwrap_or(0);
                self.experts.insert(experts);
                if !block.is_empty() {
                    self.routed_blocks.insert(block.clone(), experts as u32);
                }
                self.route(Some(experts as u32), Some(*top as u32), None);
                Ok(Vec::new())
            }

            ("gather_gemm", [_, Argument::Read(up_gate), .., Argument::Output]) => {
                let width = shaped_ref(handles, *up_gate)?.0.get(1).copied().unwrap_or(0) / 2;
                if !self.stacked.contains(up_gate) {
                    self.route(None, None, Some(width as u32));
                }
                let element = shaped_ref(handles, *up_gate)?.1;
                Ok(vec![adopt_shaped(
                    handles,
                    (vec![1, width.max(1)], element),
                    Access::Write,
                )])
            }

            (
                "expert_exchange",
                [
                    _,
                    _,
                    _,
                    Argument::Read(up_gate),
                    Argument::Read(down),
                    Argument::Integer(experts),
                    Argument::Integer(code),
                    _,
                ],
            ) => {
                if !self.stacked.contains(up_gate) {
                    let width = shaped_ref(handles, *up_gate)?.0.get(1).copied().unwrap_or(0) / 2;
                    self.route(None, None, Some(width as u32));
                }
                let (up_gate, down) = (
                    self.source(handles, *up_gate)?,
                    self.source(handles, *down)?,
                );
                if !self.drafting {
                    self.exchanged
                        .push((up_gate, down, *experts as usize, *code));
                }
                Ok(Vec::new())
            }

            (
                "causal_conv1d",
                [
                    Argument::Read(x),
                    Argument::Read(weight),
                    _,
                    Argument::Integer(dilation),
                    _,
                    Argument::Write(present),
                    Argument::Integer(layer),
                    _,
                ],
            ) => {
                let (inputs, element) = shaped_ref(handles, *x)?.clone();
                let (taps, _) = shaped_ref(handles, *weight)?.clone();
                let (&[_, channels], &[_, width]) = (inputs.as_slice(), taps.as_slice()) else {
                    return Err(format!(
                        "{key}: inputs of {inputs:?} and taps of {taps:?}, [tokens, channels] \
                         and [channels, width] expected"
                    ));
                };
                let history = width.saturating_sub(1) * *dilation as usize;
                let field = StateField {
                    name: WINDOW,
                    dtype: element,
                    dims: vec![history, channels],
                };
                self.write_state(*present, *layer, field)?;
                Ok(Vec::new())
            }

            (
                "gated_delta_rule",
                [
                    Argument::Read(query),
                    _,
                    Argument::Read(value),
                    _,
                    _,
                    _,
                    _,
                    Argument::Integer(order),
                    _,
                    Argument::Write(present),
                    Argument::Integer(layer),
                    _,
                ],
            ) => {
                let (queries, _) = shaped_ref(handles, *query)?.clone();
                let (values, _) = shaped_ref(handles, *value)?.clone();
                let (&[_, _, key_dim], &[_, heads, value_dim]) =
                    (queries.as_slice(), values.as_slice())
                else {
                    return Err(format!(
                        "{key}: queries of {queries:?} and values of {values:?}, [tokens, heads, \
                         dim] expected"
                    ));
                };
                let dims = match state_axes(*order)? {
                    StateAxes::KeyValue => vec![heads, key_dim, value_dim],
                    StateAxes::ValueKey => vec![heads, value_dim, key_dim],
                };
                let field = StateField {
                    name: MATRICES,
                    dtype: DType::F32,
                    dims,
                };
                self.write_state(*present, *layer, field)?;
                Ok(Vec::new())
            }
            _ => match self.made(handles, operator, arguments)? {
                Some(made) => Ok(made
                    .into_iter()
                    .map(|shaped| adopt_shaped(handles, shaped, Access::Write))
                    .collect()),
                None => Ok(arguments
                    .iter()
                    .filter(|argument| matches!(argument, Argument::Output))
                    .map(|_| adopt_shaped(handles, (vec![1], DType::F32), Access::Write))
                    .collect()),
            },
        }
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
                let (name,): (String,) = uniserve::abi::decode(input)?;
                reply(host.checkpoint_file(&name))
            }
            1 => {
                let (name,): (String,) = uniserve::abi::decode(input)?;
                reply(host.checkpoint_holds(&name))
            }
            2 => {
                let (name, axis, split): (String, u32, Split) = uniserve::abi::decode(input)?;
                reply(host.checkpoint_tensor(handles, &name, axis, split))
            }
            3 => {
                let (parts,): (Vec<uniserve::base::Part>,) = uniserve::abi::decode(input)?;
                reply(host.checkpoint_select(handles, &parts))
            }
            4 => {
                let (component,): (String,) = uniserve::abi::decode(input)?;
                reply(host.checkpoint_mesh(&component))
            }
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

    fn call(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        handle: Handle,
        method: u32,
        input: &[u8],
    ) -> uniserve::Result<Vec<u8>> {
        let mut host = lock(&self.0);
        match method {
            0 => reply(shaped_ref(handles, handle).map(|(shape, _)| {
                shape.iter().map(|extent| *extent as u64).collect::<Vec<_>>()
            })),
            1 => reply(shaped_ref(handles, handle).and_then(|(_, element)| code(*element))),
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
            6 => reply(shaped_ref(handles, handle).map(drop)),
            7 | 8 => {
                let (_axis, send): (u32, u32) = uniserve::abi::decode(input)?;
                reply(shaped_ref(handles, send).and_then(|_| shaped_ref(handles, handle).map(drop)))
            }
            9 => {
                let (_axis, send): (u32, u32) = uniserve::abi::decode(input)?;
                reply(
                    shaped_ref(handles, send)
                        .and_then(|_| shaped_ref(handles, handle).map(|_| 0u32)),
                )
            }
            10 => reply(shaped_ref(handles, handle).map(|_| 0u32)),
            11 => reply(
                shaped_ref(handles, handle)
                    .cloned()
                    .map(|shaped| adopt_shaped(handles, shaped, Access::Write)),
            ),
            12 => Err(uniserve::Error::new(
                "context_field is not served over extents alone",
            )),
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

    fn call(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        _handle: Handle,
        method: u32,
        input: &[u8],
    ) -> uniserve::Result<Vec<u8>> {
        let host = lock(&self.0);
        match method {
            0 | 1 => {
                let (shape, element): (Vec<u64>, u32) = uniserve::abi::decode(input)?;
                let shape = shape.iter().map(|extent| *extent as usize).collect();
                reply(dtype(element).map(|dtype| adopt_shaped(handles, (shape, dtype), Access::Write)))
            }
            2 => {
                let (shape, element, _bytes): (Vec<u64>, u32, Vec<u8>) =
                    uniserve::abi::decode(input)?;
                let shape = shape.iter().map(|extent| *extent as usize).collect();
                reply(dtype(element).map(|dtype| adopt_shaped(handles, (shape, dtype), Access::Write)))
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
                let (block,): (String,) = uniserve::abi::decode(input)?;
                ok_reply(&host.expert_order(&block))
            }
            5 => ok_reply(&()),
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

struct ShapeOperators(Arc<Mutex<ShapeHost>>);

impl OperatorBackend for ShapeOperators {
    fn call(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        key: &str,
        arguments: &[Argument],
    ) -> Result<Vec<u32>, String> {
        lock(&self.0).call(handles, key, arguments)
    }
}
