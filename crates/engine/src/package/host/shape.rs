//! Extent-only package host (`ShapeHost`): runs a model's one-token forward and draft over
//! checkpoint headers before allocating weights or caches.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use nn::family::{ExpertOrder, ExpertShape};
use nn::functional::StateAxes;
use nn::quantization::{Declaration, Representation, Scheme};
use ops::moe::grouped::packed_width;
use registry::{Argument, Handles, Host};
use tensor::DType;
use uniserve::mesh::{Axis, DeviceMesh, Split};

use crate::memory::context::StateField;

use super::files::{Files, concatenated, extents, holds, shard};
use super::weights::held_experts;
use super::{
    ExchangedLayer, Keys, MATRICES, RING_KEYS, RING_POSITIONS, Record, Shaped, WINDOW, code, dtype,
    opened_key, record_field, ring_lanes, selected_key, stack_key, state_axes,
};

/// A model's instance over extents alone: a tensor is its extents and element type, a
/// checkpoint's tensor is what its header states, and the base's kernels compute nothing but
/// what the forward shows of the keys and values it writes, its embeddings and its logits.
pub(crate) struct ShapeHost {
    tensors: Handles<(Vec<usize>, DType)>,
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
            tensors: Handles::new(),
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
    fn adopt_read(&mut self, shaped: (Vec<usize>, DType), key: Option<String>) -> u32 {
        let handle = self.tensors.adopt(shaped);
        if let Some(key) = key {
            self.sources.insert(handle, key);
        }
        handle
    }

    /// The name `open` keeps the read `handle` views under, and its extents.
    fn source(&self, handle: u32) -> Result<(String, Vec<usize>), String> {
        let key = self
            .sources
            .get(&handle)
            .cloned()
            .ok_or_else(|| format!("tensor {handle} is no read of the model's open"))?;
        Ok((key, self.shaped(handle)?.0.clone()))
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
    fn lend_context(&mut self, name: &str) -> (u32, u32) {
        // The past of another context is one entry's length or slot.
        let (shape, dtype) = self
            .rows
            .get(name)
            .cloned()
            .unwrap_or((vec![1], DType::U32));
        let past = self.lend(&shape, dtype);
        let present = self.lend(&[0], DType::U8);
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

    /// Lends a tensor of `shape` and `dtype` for the call in progress.
    fn lend(&mut self, shape: &[usize], dtype: DType) -> u32 {
        self.tensors.lend((shape.to_vec(), dtype))
    }

    /// Ends the handles lent for the call that returned.
    fn end_call(&mut self) {
        self.contexts.clear();
        self.tensors.end_call();
    }

    fn shaped(&self, handle: u32) -> Result<&(Vec<usize>, DType), String> {
        self.tensors
            .get(handle)
            .ok_or_else(|| format!("no tensor is named {handle}"))
    }

    /// The extents and element types of what a kernel of the tensor library makes of
    /// `arguments`, as its operation states them; `None` for another operator.
    fn made(&self, operator: &str, arguments: &[Argument]) -> Result<Option<Vec<Shaped>>, String> {
        use Argument::{Float, Integer, Output, Read, Text};
        use uniserve::ops::binary::{EQ, GE, LT};

        let compares = |function: &u64| matches!(*function as usize, GE | LT | EQ);
        let one = |shaped: Shaped| Ok(Some(vec![shaped]));

        match (operator, arguments) {
            ("cast", [Read(x), Integer(code), Output]) => {
                let (shape, _) = self.shaped(*x)?;
                one((shape.clone(), dtype(*code as u32)?))
            }
            // Each time's embedding of `dim` FP32 features (`uniserve::ops::Sinusoidal`).
            ("sinusoidal", [Read(times), Integer(dim), Output]) => {
                let (shape, _) = self.shaped(*times)?;
                let count = shape.iter().product();
                one((vec![count, *dim as usize], DType::F32))
            }
            (
                "contiguous" | "to_device" | "affine" | "exp" | "silu" | "unary" | "clamp",
                [Read(x), ..],
            ) => one(self.shaped(*x)?.clone()),
            ("scalar", [Read(x), Integer(function), Float(_), Output]) => {
                let (shape, element) = self.shaped(*x)?.clone();
                let element = if compares(function) {
                    DType::U8
                } else {
                    element
                };
                one((shape, element))
            }
            ("binary", [Read(lhs), Read(rhs), Integer(function), Output]) => {
                let ((left, element), (right, _)) = (self.shaped(*lhs)?, self.shaped(*rhs)?);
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
                let ((left, element), (right, _)) = (self.shaped(*lhs)?, self.shaped(*rhs)?);
                one((broadcast(left, right)?, *element))
            }
            ("where_cond", [Read(mask), Read(on_true), Read(on_false), Output]) => {
                let (shape, element) = self.shaped(*on_false)?;
                let shape = broadcast(
                    &broadcast(&self.shaped(*mask)?.0, shape)?,
                    &self.shaped(*on_true)?.0,
                )?;
                one((shape, *element))
            }
            ("sum" | "mean", [Read(x), Integer(axis), Output]) => {
                let (mut shape, element) = self.shaped(*x)?.clone();
                if (*axis as usize) < shape.len() {
                    shape.remove(*axis as usize);
                }
                one((shape, element))
            }
            ("take", [Read(x), Read(indices), Integer(axis), Output]) => {
                let (mut shape, element) = self.shaped(*x)?.clone();
                let count = self.shaped(*indices)?.0.iter().product();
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
                    let (shape, element) = self.shaped(*handle)?;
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
                let (mut shape, element) = self.shaped(*x)?.clone();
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
                    [Read(x), ..] => self.shaped(*x)?.1,
                    _ => DType::F32,
                };
                one((shape, element))
            }
            ("transpose", [Read(x), Integer(first), Integer(second), Output]) => {
                let (mut shape, element) = self.shaped(*x)?.clone();
                shape.swap(*first as usize, *second as usize);
                one((shape, element))
            }
            ("top_k", [Read(scores), Integer(k), Output, Output]) => {
                let (shape, element) = self.shaped(*scores)?;
                let rows = shape.first().copied().unwrap_or(1);
                Ok(Some(vec![
                    (vec![rows, *k as usize], *element),
                    (vec![rows, *k as usize], DType::U32),
                ]))
            }
            ("index_scores", [Read(query), ..]) => {
                let tokens = self.shaped(*query)?.0.first().copied().unwrap_or(1);
                one((vec![tokens, 1], DType::F32))
            }
            ("indexed_attention", [Read(query), ..]) => one(self.shaped(*query)?.clone()),
            ("apply_rotary_emb", [Read(x), Read(_), Read(_), Output]) => {
                let (shape, element) = self.shaped(*x)?.clone();
                one((shape, element))
            }
            // The factors of each token's coordinates, `[tokens, pairs]` FP32 each.
            ("rotary_factors", [Read(positions), Read(inv_freq), _, _, Output, Output]) => {
                let tokens = self.shaped(*positions)?.0.last().copied().unwrap_or(1);
                let pairs = self.shaped(*inv_freq)?.0.first().copied().unwrap_or(1);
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
    pub(crate) fn end_next(&mut self) {
        self.record = None;
        self.end_call();
    }

    /// Lends one token's inputs and every non-content context for a forward or draft pass.
    pub(crate) fn prepare_pass(
        &mut self,
        drafting: bool,
        contexts: &[(String, uniserve::context::Context)],
    ) -> ([u32; 5], Vec<(String, u32, u32)>) {
        self.draft(drafting);
        let inputs = [
            self.lend(&[1], DType::U32),
            self.lend(&[1], DType::I32),
            self.lend(&[2], DType::U32),
            self.lend(&[1], DType::U32),
            self.lend(&[1], DType::F32),
        ];
        let lent = contexts
            .iter()
            .map(|(name, context)| match context.keyed_by_content() {
                true => (name.clone(), 0, 0),
                false => {
                    let (past, present) = self.lend_context(name);
                    (name.clone(), past, present)
                }
            })
            .collect();
        (inputs, lent)
    }

    /// Ends one forward or draft pass, dropping partial draft keys when the model has no draft.
    pub(crate) fn finish_pass(&mut self, clear_draft: bool) {
        self.end_call();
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
}

impl Host for ShapeHost {
    fn checkpoint_file(&mut self, _checkpoint: u32, name: &str) -> Result<Vec<u8>, String> {
        Files::of(&self.checkpoint).read(name)
    }

    fn checkpoint_holds(&mut self, _checkpoint: u32, name: &str) -> Result<bool, String> {
        Ok(holds(&self.checkpoint, name))
    }

    /// A pipeline's component over extents alone, as the scheduler's model and a profile run
    /// open it: whole, since no rank's block places it here.
    fn checkpoint_mesh(&mut self, _checkpoint: u32, component: &str) -> Result<DeviceMesh, String> {
        match Files::of(&self.checkpoint).holds(component) {
            true => Ok(DeviceMesh::WHOLE),
            false => Err(format!("the checkpoint has no component `{component}`")),
        }
    }

    fn request_field(&mut self, request: u64, field: u32) -> u64 {
        let record = self.record.as_ref().filter(|_| request == 0);
        record_field(record, field)
    }

    fn request_extra(&mut self, request: u64, name: &str) -> Option<String> {
        self.record
            .as_ref()
            .filter(|_| request == 0)?
            .extra
            .get(name)
            .cloned()
    }

    fn checkpoint_tensor(
        &mut self,
        _checkpoint: u32,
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
        Ok(self.adopt_read((dims, dtype), Some(key)))
    }

    fn expert_order(&mut self, block: &str) -> Vec<u32> {
        self.order.get(block).cloned().unwrap_or_default()
    }

    /// A collective over extents alone: its tensors keep their extents.
    fn all_reduce(&mut self, _axis: Axis, tensor: u32) -> Result<(), String> {
        self.shaped(tensor).map(drop)
    }

    fn all_gather(&mut self, _axis: Axis, send: u32, receive: u32) -> Result<(), String> {
        self.shaped(send)?;
        self.shaped(receive).map(drop)
    }

    fn all_to_all(&mut self, _axis: Axis, send: u32, receive: u32) -> Result<(), String> {
        self.shaped(send)?;
        self.shaped(receive).map(drop)
    }

    fn broadcast(&mut self, _axis: Axis, tensor: u32, _root: u32) -> Result<u32, String> {
        let shaped = self.shaped(tensor)?.clone();
        Ok(self.tensors.adopt(shaped))
    }

    /// A copy into a context's present half keeps the rows copied there: the hidden rows a
    /// drafter reads.
    fn copy(&mut self, to: u32, from: u32) -> Result<(), String> {
        let context = self.context(to)?;
        let rows = self.shaped(from)?.clone();
        self.rows.insert(context, rows);
        Ok(())
    }

    fn checkpoint_select(
        &mut self,
        _checkpoint: u32,
        parts: &[uniserve::base::Part],
    ) -> Result<u32, String> {
        let (shape, _) = concatenated(parts, |name| {
            extents(&self.checkpoint, name).map(|(dims, _)| dims)
        })?;
        let (first, _) = parts.first().ok_or("a read of no parts")?;
        let (_, dtype) = extents(&self.checkpoint, first)
            .ok_or_else(|| format!("the checkpoint holds no tensor `{first}`"))?;

        Ok(self.adopt_read((shape, dtype), Some(selected_key(parts))))
    }

    fn tensor_shape(&mut self, tensor: u32) -> Result<Vec<u64>, String> {
        let (shape, _) = self.shaped(tensor)?;
        Ok(shape.iter().map(|extent| *extent as u64).collect())
    }

    fn tensor_dtype(&mut self, tensor: u32) -> Result<u32, String> {
        let (_, element) = self.shaped(tensor)?;
        code(*element)
    }

    fn tensor_temporary(&mut self, shape: &[u64], element: u32) -> Result<u32, String> {
        let shape = shape.iter().map(|extent| *extent as usize).collect();
        Ok(self.tensors.adopt((shape, dtype(element)?)))
    }

    fn tensor_host(&mut self, shape: &[u64], element: u32, _bytes: &[u8]) -> Result<u32, String> {
        let shape = shape.iter().map(|extent| *extent as usize).collect();
        Ok(self.tensors.adopt((shape, dtype(element)?)))
    }

    fn tensor_release(&mut self, tensor: u32) {
        self.tensors.release(tensor);
    }

    fn tensor_reshape(&mut self, tensor: u32, shape: &[u64]) -> Result<u32, String> {
        let (old, element) = self.shaped(tensor)?.clone();
        let shape: Vec<usize> = shape.iter().map(|extent| *extent as usize).collect();
        if old.iter().product::<usize>() != shape.iter().product::<usize>() {
            return Err(format!("{old:?} viewed as {shape:?}"));
        }
        let key = self.sources.get(&tensor).cloned();
        Ok(self.adopt_read((shape, element), key))
    }

    fn tensor_narrow(
        &mut self,
        tensor: u32,
        axis: u32,
        start: u64,
        len: u64,
    ) -> Result<u32, String> {
        let (mut shape, element) = self.shaped(tensor)?.clone();
        let rank = shape.len();
        let extent = shape
            .get_mut(axis as usize)
            .ok_or_else(|| format!("a tensor of {rank} axes has no axis {axis}"))?;
        if start + len > *extent as u64 {
            return Err(format!("entries {start}..{} of {extent}", start + len));
        }
        *extent = len as usize;
        Ok(self.tensors.adopt((shape, element)))
    }

    /// A kernel's module over extents alone: nothing is compiled or launched.
    fn module(&mut self, _message: &[u8]) -> Result<u32, String> {
        Ok(0)
    }

    fn launch(
        &mut self,
        _module: u32,
        _grid: [u64; 3],
        _arguments: &[Argument],
    ) -> Result<(), String> {
        Ok(())
    }

    fn call(&mut self, key: &str, arguments: &[Argument]) -> Result<Vec<u32>, String> {
        let operator = key.split('/').next().unwrap_or(key);
        match (operator, arguments) {
            ("load", [Argument::Read(stored), Argument::Output]) => {
                let key = self.sources.get(stored).cloned();
                let stored = self.shaped(*stored)?.clone();
                Ok(vec![self.adopt_read(stored, key)])
            }
            ("inv_freq", [_, Argument::Integer(dim), Argument::Output]) => Ok(vec![
                self.tensors.adopt((vec![*dim as usize / 2], DType::F32)),
            ]),
            ("embedding", [_, Argument::Read(table), _, _]) => {
                self.embedding = Some(self.shaped(*table)?.clone());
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
                let shaped = self.shaped(*key)?.clone();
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
                let shaped = self.shaped(*key)?.clone();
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
                    self.tensors.adopt((vec![1, 1, width], element)),
                    self.tensors.adopt((vec![1, 1], DType::U32)),
                    self.tensors.adopt((vec![1], DType::I32)),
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
                    self.tensors
                        .adopt((vec![1, capacity, *width as usize], element)),
                    self.tensors.adopt((vec![1, capacity, lanes], DType::I32)),
                ])
            }

            ("token_history", [Argument::Integer(width), Argument::Integer(fill), _]) => {
                self.history = Some((*width as usize, *fill as usize));
                Ok(vec![
                    self.tensors.adopt((vec![1, *width as usize], DType::U32)),
                ])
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
                // Each projection's stacks are its stored matrices, one an expert: dense
                // `[rows, columns]`, or packed bytes of two codes `[rows, columns / 2]`, at the
                // rank's block of every expert's width, a packed block padded to whole tiles of
                // the packed products.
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
                // Packed codes are a calibrated export's encoded products, whose stacks are padded
                // to whole tiles and whose exchange encodes its rows, or a weight-only export's,
                // which its products decode as they are stored.
                let weight_only = self.scheme(&format!("{list}.{first_expert}.{up}.weight"))?
                    == Scheme::Nvfp4WeightOnly;
                let packed = element == DType::U8 && !weight_only;
                let share = *columns as usize;
                let width = match (share < rows, packed) {
                    (true, true) => packed_width(share as u32) as usize,
                    _ => share,
                };
                // A packed row holds two codes a byte.
                let down_width = match element == DType::U8 {
                    true => width / 2,
                    false => width,
                };

                let span = *first_column as u32..(*first_column + *columns) as u32;
                let up_gate = self.adopt_read(
                    (vec![held, 2 * width, inputs], element),
                    Some(stack_key(list, "up_gate", &window, &span)),
                );
                let down = self.adopt_read(
                    (vec![held, hidden, down_width], element),
                    Some(stack_key(list, "down", &window, &span)),
                );
                // The width the rank holds of each expert, unpadded, and whether its products
                // read packed codes.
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

            // A view laid out again, and a gated product, are of the extents of what they read.
            ("contiguous", [Argument::Read(x), Argument::Output])
            | ("act_and_mul", [_, Argument::Read(x), _, _, Argument::Output]) => {
                let shaped = self.shaped(*x)?.clone();
                Ok(vec![self.tensors.adopt(shaped)])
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
                let experts = self.shaped(*scores)?.0.get(1).copied().unwrap_or(0);
                self.experts.insert(experts);
                // A block of the decoder stack is named by its module path; one outside it
                // (a drafter's) by none.
                if !block.is_empty() {
                    self.routed_blocks.insert(block.clone(), experts as u32);
                }
                self.route(Some(experts as u32), Some(*top as u32), None);
                Ok(Vec::new())
            }

            // An expert's intermediate width on the rank: half the rows of its stacked first
            // projection.
            ("gather_gemm", [_, Argument::Read(up_gate), .., Argument::Output]) => {
                // Stacks the `experts` operator read stated their width, which their packed
                // products may pad.
                if !self.stacked.contains(up_gate) {
                    let width = self.shaped(*up_gate)?.0.get(1).copied().unwrap_or(0) / 2;
                    self.route(None, None, Some(width as u32));
                }
                Ok(vec![0])
            }

            // A layer an expert group exchanges: what a step with no tokens of the rank's own
            // computes of it.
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
                    let width = self.shaped(*up_gate)?.0.get(1).copied().unwrap_or(0) / 2;
                    self.route(None, None, Some(width as u32));
                }
                let (up_gate, down) = (self.source(*up_gate)?, self.source(*down)?);
                // A draft's layers run in no step of an expert group: a group does not speculate.
                if !self.drafting {
                    self.exchanged
                        .push((up_gate, down, *experts as usize, *code));
                }
                Ok(Vec::new())
            }

            // The window of a convolution's last inputs: the inputs before a token, `[(width −
            // 1) · dilation, channels]` in the inputs' type.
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
                let (inputs, element) = self.shaped(*x)?.clone();
                let (taps, _) = self.shaped(*weight)?.clone();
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

            // A delta rule's matrices: one FP32 `key_dim × value_dim` matrix a value head.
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
                let (queries, _) = self.shaped(*query)?.clone();
                let (values, _) = self.shaped(*value)?.clone();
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
            // A kernel of the tensor library makes tensors of the extents its operation states;
            // every other kernel writes tensors whose extents the package declared.
            _ => match self.made(operator, arguments)? {
                Some(made) => Ok(made
                    .into_iter()
                    .map(|shaped| self.tensors.adopt(shaped))
                    .collect()),
                None => Ok(arguments
                    .iter()
                    .filter(|argument| matches!(argument, Argument::Output))
                    .map(|_| 0)
                    .collect()),
            },
        }
    }
}
