//! The base's side of a model package's instance on a rank: tensors, the base's kernels over
//! the tensor library, and what a call lends.
//!
//! Two embedders answer a model's instance:
//!
//! - [`TensorHost`] serves it on a rank: a handle names a tensor of the tensor library, and each
//!   of the base's kernels is the `nn::functional` operation today's models launch, so a
//!   forward in the module launches what the same forward written natively launches.
//! - [`ShapeHost`] runs it once over extents alone, before anything is allocated: what the
//!   model's forward states of the keys and values it writes, its hidden width, its element
//!   type and its vocabulary.

use std::path::PathBuf;

use nn::functional::{self as f, Activation, WeightOrder};
use nn::modules::{Precision, RotaryConfig, Spectrum};
use nn::{KvCache, TokenBatch, WeightLoader};
use registry::{Argument, Handles, Host};
use tensor::{DType, Shape, Tensor};
use uniserve::abi;
use uniserve::mesh::DeviceMesh;

/// The element type of a boundary code.
pub(crate) fn dtype(code: u32) -> Result<DType, String> {
    match abi::dtype_of(code) {
        Some(uniserve::tensor::DType::Bf16) => Ok(DType::BF16),
        Some(uniserve::tensor::DType::F16) => Ok(DType::F16),
        Some(uniserve::tensor::DType::F32) => Ok(DType::F32),
        Some(uniserve::tensor::DType::Fp8) => Ok(DType::F8E4M3),
        Some(uniserve::tensor::DType::I32) => Ok(DType::I32),
        Some(uniserve::tensor::DType::U32) => Ok(DType::U32),
        Some(uniserve::tensor::DType::U8) => Ok(DType::U8),
        None => Err(format!("no element type has the code {code}")),
    }
}

/// The boundary code of an element type.
pub(crate) fn code(dtype: DType) -> Result<u32, String> {
    let named = match dtype {
        DType::BF16 => uniserve::tensor::DType::Bf16,
        DType::F16 => uniserve::tensor::DType::F16,
        DType::F32 => uniserve::tensor::DType::F32,
        DType::F8E4M3 => uniserve::tensor::DType::Fp8,
        DType::I32 => uniserve::tensor::DType::I32,
        DType::U32 => uniserve::tensor::DType::U32,
        DType::U8 => uniserve::tensor::DType::U8,
        other => {
            return Err(format!(
                "{other:?} has no element type at the module boundary"
            ));
        }
    };
    Ok(abi::dtype_code(named))
}

/// What a handle of a [`TensorHost`] names: a tensor, or a temporary the package declared whose
/// storage its first writer makes.
#[derive(Clone, Debug)]
pub(crate) enum Slot {
    Declared { shape: Vec<usize>, dtype: DType },
    Bound(Tensor),
}

/// What one call of a model's forward is lent: the batch's index columns and the cache its
/// layers write, as the causal runner states them, and the runner's selection of each row's
/// token.
pub(crate) struct Lent<'a> {
    pub(crate) batch: &'a TokenBatch,
    pub(crate) cache: &'a [KvCache],
    /// The runner's selection of each row's token from its logits.
    pub(crate) sample: &'a mut dyn FnMut(&Tensor) -> nn::Result<Tensor>,
}

/// The base's side of a model's instance on a rank.
pub(crate) struct TensorHost {
    pub(crate) tensors: Handles<Slot>,
    /// The checkpoint's directory, whose files a model reads.
    root: PathBuf,
    /// The weights a model's `open` reads, lent for that call alone ([`TensorHost::loading`]).
    loader: Option<*const WeightLoader<'static>>,
    /// What a forward is lent, for that call alone ([`TensorHost::lending`]).
    lent: Option<*mut Lent<'static>>,
}

// SAFETY: the raw pointers are set only for the duration of one call made on the thread that
// lent them (`lend_loader`, `lend_step`) and cleared when it returns (`end_lending`); between
// calls the host holds tensors alone, which are `Send`.
unsafe impl Send for TensorHost {}

impl TensorHost {
    /// The host of a model opened from the checkpoint at `root`.
    pub(crate) fn new(root: PathBuf) -> Self {
        Self {
            tensors: Handles::new(),
            root,
            loader: None,
            lent: None,
        }
    }

    /// Lends `loader` to the `open` the caller makes next, until [`TensorHost::end_lending`].
    ///
    /// # Safety
    ///
    /// `loader` outlives every call into the instance before `end_lending`.
    pub(crate) unsafe fn lend_loader(&mut self, loader: &WeightLoader<'_>) {
        self.loader = Some(std::ptr::from_ref(loader).cast());
    }

    /// Lends `lent` to the forward the caller makes next, until [`TensorHost::end_lending`].
    ///
    /// # Safety
    ///
    /// `lent` outlives every call into the instance before `end_lending`, and nothing else
    /// borrows it meanwhile.
    pub(crate) unsafe fn lend_step(&mut self, lent: &mut Lent<'_>) {
        self.lent = Some(std::ptr::from_mut(lent).cast());
    }

    /// Ends what [`TensorHost::lend_loader`] and [`TensorHost::lend_step`] lent, and every
    /// handle lent for the call that returned.
    pub(crate) fn end_lending(&mut self) {
        self.loader = None;
        self.lent = None;
        self.tensors.end_call();
    }

    fn loader(&self) -> Result<&WeightLoader<'static>, String> {
        // SAFETY: set by `lend_loader` for the duration of the call in progress.
        self.loader
            .map(|loader| unsafe { &*loader })
            .ok_or_else(|| "a checkpoint's tensors are read while the model opens".to_owned())
    }

    fn lent(&mut self) -> Result<&mut Lent<'static>, String> {
        // SAFETY: set by `lend_step` for the duration of the forward in progress.
        self.lent
            .map(|lent| unsafe { &mut *lent })
            .ok_or_else(|| "no batch is lent outside a forward".to_owned())
    }

    /// The tensor `handle` names, bound.
    fn tensor(&self, handle: u32) -> Result<&Tensor, String> {
        match self.tensors.get(handle) {
            Some(Slot::Bound(tensor)) => Ok(tensor),
            Some(Slot::Declared { .. }) => Err(format!(
                "tensor {handle} is read before any kernel wrote it"
            )),
            None => Err(format!("no tensor is named {handle}")),
        }
    }

    /// Binds what a kernel computed to the tensor `handle` the package passed for it.
    fn bind(&mut self, handle: u32, tensor: Tensor) -> Result<(), String> {
        self.tensors
            .rebind(handle, Slot::Bound(tensor))
            .map(drop)
            .ok_or_else(|| format!("no tensor is named {handle}"))
    }

    /// Lends `tensor` for the call in progress.
    pub(crate) fn lend(&mut self, tensor: Tensor) -> u32 {
        self.tensors.lend(Slot::Bound(tensor))
    }

    /// Takes the tensor `handle` names out of the package's hold.
    pub(crate) fn take(&mut self, handle: u32) -> Result<Tensor, String> {
        match self.tensors.take(handle) {
            Some(Slot::Bound(tensor)) => Ok(tensor),
            Some(Slot::Declared { .. }) => Err(format!("output {handle} was never written")),
            None => Err(format!("no tensor is named {handle}")),
        }
    }

    /// The base's kernel at `key` on `arguments`.
    fn launch(&mut self, key: &str, arguments: &[Argument]) -> Result<Vec<u32>, String> {
        let operator = key.split('/').next().unwrap_or(key);
        let fail = |error: nn::Error| format!("{key}: {error}");

        match (operator, arguments) {
            ("load", [Argument::Read(stored), Argument::Output]) => {
                // The checkpoint's tensor, as its loader read it onto the device.
                let tensor = self.tensor(*stored)?.clone();
                Ok(vec![self.tensors.adopt(Slot::Bound(tensor))])
            }

            (
                "inv_freq",
                [
                    Argument::Float(theta),
                    Argument::Integer(dim),
                    Argument::Output,
                ],
            ) => {
                let config = RotaryConfig {
                    theta: *theta,
                    dim: *dim as u32,
                    spectrum: Spectrum::Default,
                    precision: Precision::F32,
                };
                let frequencies = config.inverse_frequencies().map_err(fail)?;
                let tensor = self
                    .loader()?
                    .root()
                    .pp("rotary_emb")
                    .constant("inv_freq", DType::F32, frequencies.len(), &frequencies)
                    .map_err(fail)?;
                Ok(vec![self.tensors.adopt(Slot::Bound(tensor))])
            }

            (
                "embedding",
                [
                    Argument::Read(ids),
                    Argument::Read(table),
                    Argument::Write(out),
                ],
            ) => {
                let embedded =
                    f::embedding(self.tensor(*ids)?, self.tensor(*table)?, 0).map_err(fail)?;
                self.bind(*out, embedded)?;
                Ok(Vec::new())
            }

            (
                "gemm",
                [
                    Argument::Read(x),
                    Argument::Read(weight),
                    Argument::Write(out),
                ],
            ) => {
                let product = f::linear(
                    self.tensor(*x)?,
                    self.tensor(*weight)?,
                    None,
                    WeightOrder::NxK,
                )
                .map_err(fail)?;
                self.bind(*out, product)?;
                Ok(Vec::new())
            }

            (
                "rms_norm",
                [
                    Argument::Read(x),
                    Argument::Read(weight),
                    Argument::Float(eps),
                    Argument::Write(out),
                ],
            ) => {
                let x = self.tensor(*x)?;
                let normalized =
                    f::rms_norm(x, self.tensor(*weight)?, *eps, false, x.dtype()).map_err(fail)?;
                self.bind(*out, normalized)?;
                Ok(Vec::new())
            }

            (
                "add_rms_norm",
                [
                    Argument::Read(x),
                    Argument::Write(residual),
                    Argument::Read(weight),
                    Argument::Float(eps),
                    Argument::Write(out),
                ],
            ) => {
                let (normalized, sum) = f::add_rms_norm(
                    self.tensor(*x)?,
                    self.tensor(*residual)?,
                    self.tensor(*weight)?,
                    *eps,
                    false,
                )
                .map_err(fail)?;
                self.bind(*residual, sum)?;
                self.bind(*out, normalized)?;
                Ok(Vec::new())
            }

            (
                "silu_and_mul",
                [
                    Argument::Read(gate),
                    Argument::Read(up),
                    Argument::Write(out),
                ],
            ) => {
                let gated = f::act_and_mul(
                    self.tensor(*gate)?,
                    self.tensor(*up)?,
                    Activation::Silu,
                    false,
                )
                .map_err(fail)?;
                self.bind(*out, gated)?;
                Ok(Vec::new())
            }

            (
                "rotary",
                [
                    Argument::Read(positions),
                    Argument::Read(inv_freq),
                    Argument::Write(cos),
                    Argument::Write(sin),
                ],
            ) => {
                let (cosines, sines) = f::rotary_factors(
                    self.tensor(*positions)?,
                    self.tensor(*inv_freq)?,
                    &[],
                    false,
                )
                .map_err(fail)?;
                self.bind(*cos, cosines)?;
                self.bind(*sin, sines)?;
                Ok(Vec::new())
            }

            (
                "qk_norm_rope",
                [
                    Argument::Write(query),
                    Argument::Write(key),
                    Argument::Read(query_weight),
                    Argument::Read(key_weight),
                    Argument::Read(cos),
                    Argument::Read(sin),
                    Argument::Float(eps),
                ],
            ) => {
                let (turned_query, turned_key) = f::qk_norm_rope(
                    self.tensor(*query)?,
                    self.tensor(*key)?,
                    Some((self.tensor(*query_weight)?, self.tensor(*key_weight)?)),
                    self.tensor(*cos)?,
                    self.tensor(*sin)?,
                    *eps,
                    false,
                )
                .map_err(fail)?;
                self.bind(*query, turned_query)?;
                self.bind(*key, turned_key)?;
                Ok(Vec::new())
            }

            (
                "paged_attention",
                [
                    Argument::Read(query),
                    Argument::Read(key),
                    Argument::Read(value),
                    Argument::Read(_past),
                    Argument::Write(_present),
                    Argument::Integer(layer),
                    Argument::Float(scale),
                    Argument::Integer(max_kv_len),
                    Argument::Write(out),
                ],
            ) => {
                let (query, key, value) = (
                    self.tensor(*query)?.clone(),
                    self.tensor(*key)?.clone(),
                    self.tensor(*value)?.clone(),
                );
                let layer = *layer as usize;
                let lent = self.lent()?;
                let cache = lent
                    .cache
                    .first()
                    .ok_or_else(|| "a forward lent no key/value cache".to_owned())?;

                // The decode kernel's arrival counters live in the cache's workspace, which every
                // forward reuses: they are cleared once, before the context's first layer, for
                // the batch's rows of the query heads.
                if layer == 0 {
                    let heads = query.dims().get(1).copied().unwrap_or(0) as u32;
                    f::zero_arrival_counters_(&cache.workspace, lent.batch.rows(), heads)
                        .map_err(fail)?;
                }
                f::kv_write_(cache, layer, lent.batch, &key, &value).map_err(fail)?;
                let attended = f::paged_attention(
                    &query,
                    lent.batch,
                    cache,
                    layer,
                    *scale,
                    None,
                    *max_kv_len as u32,
                )
                .map_err(fail)?;
                self.bind(*out, attended)?;
                Ok(Vec::new())
            }

            (
                "index_select",
                [
                    Argument::Read(x),
                    Argument::Read(indices),
                    Argument::Write(out),
                ],
            ) => {
                let selected = self
                    .tensor(*x)?
                    .index_select(self.tensor(*indices)?, 0)
                    .map_err(|error| format!("{key}: {error}"))?;
                self.bind(*out, selected)?;
                Ok(Vec::new())
            }

            (
                "vocab_unpad",
                [
                    Argument::Read(projected),
                    Argument::Integer(vocabulary),
                    Argument::Write(out),
                ],
            ) => {
                let logits = f::vocab_unpad(self.tensor(*projected)?, *vocabulary as u32, 1)
                    .map_err(fail)?;
                self.bind(*out, logits)?;
                Ok(Vec::new())
            }

            (
                "sample",
                [
                    Argument::Read(logits),
                    Argument::Read(_sampling),
                    Argument::Write(tokens),
                ],
            ) => {
                // The runner's selection of each row's token: its sampler over the batch's
                // parameters and draws.
                let logits = self.tensor(*logits)?.clone();
                let lent = self.lent()?;
                let chosen = (lent.sample)(&logits).map_err(fail)?;
                self.bind(*tokens, chosen)?;
                Ok(Vec::new())
            }

            _ => Err(format!(
                "no kernel of the base covers `{key}` with {} arguments of these kinds",
                arguments.len()
            )),
        }
    }
}

impl Host for TensorHost {
    fn checkpoint_file(&mut self, _checkpoint: u32, name: &str) -> Result<Vec<u8>, String> {
        checkpoint_file(&self.root, name)
    }

    fn checkpoint_tensor(
        &mut self,
        _checkpoint: u32,
        name: &str,
        mesh: &DeviceMesh,
    ) -> Result<u32, String> {
        whole(mesh)?;
        let loader = self.loader()?;
        let stored = loader
            .checkpoint()
            .tensor(name)
            .ok_or_else(|| format!("the checkpoint holds no tensor `{name}`"))?;
        let tensor = loader
            .root()
            .get(stored.shape.clone(), name)
            .map_err(|error| format!("loading `{name}`: {error}"))?;

        Ok(self.tensors.adopt(Slot::Bound(tensor)))
    }

    fn tensor_shape(&mut self, tensor: u32) -> Result<Vec<u64>, String> {
        let shape = match self.tensors.get(tensor) {
            Some(Slot::Bound(tensor)) => tensor.dims().to_vec(),
            Some(Slot::Declared { shape, .. }) => shape.clone(),
            None => return Err(format!("no tensor is named {tensor}")),
        };
        Ok(shape.into_iter().map(|extent| extent as u64).collect())
    }

    fn tensor_dtype(&mut self, tensor: u32) -> Result<u32, String> {
        match self.tensors.get(tensor) {
            Some(Slot::Bound(tensor)) => code(tensor.dtype()),
            Some(Slot::Declared { dtype, .. }) => code(*dtype),
            None => Err(format!("no tensor is named {tensor}")),
        }
    }

    fn tensor_temporary(&mut self, shape: &[u64], element: u32) -> Result<u32, String> {
        Ok(self.tensors.adopt(Slot::Declared {
            shape: shape.iter().map(|extent| *extent as usize).collect(),
            dtype: dtype(element)?,
        }))
    }

    fn tensor_release(&mut self, tensor: u32) {
        self.tensors.release(tensor);
    }

    fn tensor_reshape(&mut self, tensor: u32, shape: &[u64]) -> Result<u32, String> {
        let shape: Vec<usize> = shape.iter().map(|extent| *extent as usize).collect();
        let viewed = self
            .tensor(tensor)?
            .reshape(Shape::from(shape))
            .map_err(|error| format!("reshaping tensor {tensor}: {error}"))?;

        Ok(self.tensors.adopt(Slot::Bound(viewed)))
    }

    fn tensor_narrow(
        &mut self,
        tensor: u32,
        axis: u32,
        start: u64,
        len: u64,
    ) -> Result<u32, String> {
        let viewed = self
            .tensor(tensor)?
            .narrow(axis as usize, start as usize, len as usize)
            .map_err(|error| format!("narrowing tensor {tensor}: {error}"))?;

        Ok(self.tensors.adopt(Slot::Bound(viewed)))
    }

    fn call(&mut self, key: &str, arguments: &[Argument]) -> Result<Vec<u32>, String> {
        self.launch(key, arguments)
    }
}

/// The file `name` of the checkpoint at `root`.
fn checkpoint_file(root: &std::path::Path, name: &str) -> Result<Vec<u8>, String> {
    if name.contains('/') || name.starts_with('.') {
        return Err(format!("`{name}` is no file of the checkpoint's directory"));
    }
    std::fs::read(root.join(name)).map_err(|error| format!("reading {name}: {error}"))
}

/// Refuses a part of a tensor other than the whole: a package's tensor-parallel weights are
/// read by the families that split them.
fn whole(mesh: &DeviceMesh) -> Result<(), String> {
    let split = [mesh.tensor, mesh.pipeline, mesh.sequence, mesh.experts];
    match split.iter().all(|axis| axis.parts == 1) {
        true => Ok(()),
        false => Err("a package's model reads its tensors whole on one rank".to_owned()),
    }
}

/// What a model's forward states, read over extents alone ([`ShapeHost`]).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct Stated {
    /// Each attention layer's keys, `[tokens, kv_heads, head_dim]`, by the layer's index in
    /// its context.
    pub(crate) keys: std::collections::BTreeMap<usize, Vec<usize>>,
    /// The element type of the keys.
    pub(crate) key_dtype: Option<DType>,
    /// The embedding table's `[vocabulary, hidden]` and element type.
    pub(crate) embedding: Option<(Vec<usize>, DType)>,
    /// The vocabulary the logits span.
    pub(crate) vocabulary: Option<usize>,
}

/// A model's instance over extents alone: a tensor is its extents and element type, a
/// checkpoint's tensor is what its header states, and the base's kernels compute nothing.
pub(crate) struct ShapeHost {
    tensors: Handles<(Vec<usize>, DType)>,
    checkpoint: nn::Checkpoint,
    pub(crate) stated: Stated,
}

impl ShapeHost {
    /// The host of a model opened from `checkpoint`.
    pub(crate) fn new(checkpoint: nn::Checkpoint) -> Self {
        Self {
            tensors: Handles::new(),
            checkpoint,
            stated: Stated::default(),
        }
    }

    /// Lends a tensor of `shape` and `dtype` for the call in progress.
    pub(crate) fn lend(&mut self, shape: &[usize], dtype: DType) -> u32 {
        self.tensors.lend((shape.to_vec(), dtype))
    }

    /// Ends the handles lent for the call that returned.
    pub(crate) fn end_call(&mut self) {
        self.tensors.end_call();
    }

    fn shaped(&self, handle: u32) -> Result<&(Vec<usize>, DType), String> {
        self.tensors
            .get(handle)
            .ok_or_else(|| format!("no tensor is named {handle}"))
    }
}

impl Host for ShapeHost {
    fn checkpoint_file(&mut self, _checkpoint: u32, name: &str) -> Result<Vec<u8>, String> {
        checkpoint_file(self.checkpoint.root(), name)
    }

    fn checkpoint_tensor(
        &mut self,
        _checkpoint: u32,
        name: &str,
        mesh: &DeviceMesh,
    ) -> Result<u32, String> {
        whole(mesh)?;
        let stored = self
            .checkpoint
            .tensor(name)
            .ok_or_else(|| format!("the checkpoint holds no tensor `{name}`"))?;
        let shaped = (stored.shape.dims().to_vec(), stored.dtype);

        Ok(self.tensors.adopt(shaped))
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

    fn tensor_release(&mut self, tensor: u32) {
        self.tensors.release(tensor);
    }

    fn tensor_reshape(&mut self, tensor: u32, shape: &[u64]) -> Result<u32, String> {
        let (old, element) = self.shaped(tensor)?.clone();
        let shape: Vec<usize> = shape.iter().map(|extent| *extent as usize).collect();
        if old.iter().product::<usize>() != shape.iter().product::<usize>() {
            return Err(format!("{old:?} viewed as {shape:?}"));
        }
        Ok(self.tensors.adopt((shape, element)))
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

    fn call(&mut self, key: &str, arguments: &[Argument]) -> Result<Vec<u32>, String> {
        let operator = key.split('/').next().unwrap_or(key);
        match (operator, arguments) {
            ("load", [Argument::Read(stored), Argument::Output]) => {
                let stored = self.shaped(*stored)?.clone();
                Ok(vec![self.tensors.adopt(stored)])
            }
            ("inv_freq", [_, Argument::Integer(dim), Argument::Output]) => Ok(vec![
                self.tensors.adopt((vec![*dim as usize / 2], DType::F32)),
            ]),
            ("embedding", [_, Argument::Read(table), _]) => {
                self.stated.embedding = Some(self.shaped(*table)?.clone());
                Ok(Vec::new())
            }
            (
                "paged_attention",
                [
                    _,
                    Argument::Read(key),
                    _,
                    _,
                    _,
                    Argument::Integer(layer),
                    ..,
                ],
            ) => {
                let (shape, element) = self.shaped(*key)?.clone();
                self.stated.keys.insert(*layer as usize, shape);
                self.stated.key_dtype = Some(element);
                Ok(Vec::new())
            }
            ("vocab_unpad", [_, Argument::Integer(vocabulary), _]) => {
                self.stated.vocabulary = Some(*vocabulary as usize);
                Ok(Vec::new())
            }
            // Every other kernel writes tensors whose extents the package declared.
            _ => Ok(arguments
                .iter()
                .filter(|argument| matches!(argument, Argument::Output))
                .map(|_| 0)
                .collect()),
        }
    }
}
