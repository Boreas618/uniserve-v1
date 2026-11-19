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

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::PathBuf;

use nn::family::{StateField, StateRows};
use nn::functional::{self as f, Activation, StateAxes, WeightOrder};
use nn::modules::{Precision, RotaryConfig, Spectrum};
use nn::weights::{PartBlock, WeightLayout, WeightSource};
use nn::{KvCache, RecurrentState, TokenBatch, WeightLoader};
use registry::{Argument, Handles, Host};
use tensor::{DType, Device, Shape, Tensor};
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

/// The runner's selection of each row's token from its logits, which the base's `sample`
/// kernel is.
pub(crate) type Select<'a> = dyn FnMut(&Tensor) -> nn::Result<Tensor> + 'a;

/// The base's side of a model's instance on a rank.
pub(crate) struct TensorHost {
    pub(crate) tensors: Handles<Slot>,
    /// The checkpoint's directory, whose files a model reads.
    root: PathBuf,
    /// The weights a model's `open` reads, lent for that call alone
    /// ([`TensorHost::lend_loader`]).
    loader: Option<*const WeightLoader<'static>>,
    /// What every `open` read through the loader, by name: the checkpoint's tensors and the
    /// constants it made. They are the base's (`specs/design.md` §5.1): a model opened again in
    /// a new instance of its module, after a trap ended the one before, maps the same device
    /// memory and reads nothing again ([`TensorHost::reopened`]).
    opened: HashMap<String, Tensor>,
    /// Whether the call in progress is the model's `open`, in which the model's tensors are
    /// made: a computation there is one the load does once, never a launch.
    opening: bool,
    /// The checkpoint tensor each handle of the `open` in progress names, by handle: the
    /// tensor read, and a view or a load of it. A cast of one is a conversion at load.
    read: HashMap<u32, String>,
    /// The tensors the `open` in progress made: host values it moved to the device, each
    /// published as a constant, and tables it reserved, each writable. Each is named by its
    /// place in that order, which an `open` again repeats.
    made: usize,
    /// The base's kernels the call in progress launched: whether a forward that trapped left
    /// work on the stream.
    pub(crate) launched: u64,
    /// The batch's index columns, the cache its layers write and the runner's selection, lent
    /// for one forward alone ([`TensorHost::lend_step`]).
    batch: Option<*const TokenBatch>,
    cache: Option<*const [KvCache]>,
    select: Option<*mut Select<'static>>,
    /// The records of the requests of the call in progress, by their place in its batch
    /// ([`TensorHost::lend_requests`]).
    requests: Vec<Record>,
    /// The recurrent state of the overwritten contexts, lent for one forward alone, and how
    /// each context lies in it ([`TensorHost::lend_step`]).
    state: Option<*const RecurrentState>,
    overwritten: Vec<Overwritten>,
    /// The modules the package's kernels asked for (`Host::module`), by the handle each was
    /// answered with: a launch names one of them.
    modules: Vec<ops::compute::Module>,
    /// The tensors a compared call writes, held while the candidate writes their twins through
    /// the same handles (`Host::lend`).
    lent: Vec<(u32, Tensor)>,
    /// The present half of the context of rows lent to the call in progress, and the tensor a
    /// copy kept in it ([`TensorHost::lend_rows`]).
    rows: Option<(u32, Option<u32>)>,
    /// The functions a probed copy of the module brackets, by the number its calls report
    /// (`registry::Module::probed`), and the ranges entered and not yet exited, innermost last.
    bracketed: Vec<String>,
    entered: Vec<(u32, ops::profiler::Entered)>,
}

/// The keys each attention layer writes into a context, by the context's name and the layer's
/// index in it: `[tokens, kv_heads, head_dim]` and their element type.
pub(crate) type Keys = BTreeMap<String, BTreeMap<usize, (Vec<usize>, DType)>>;

/// Where one overwritten context lies in the recurrent state a forward is lent: the handle of
/// the half the package writes it through, the first of the state's layers that are its own,
/// and the names of each layer's fields in their order.
#[derive(Clone, Debug)]
pub(crate) struct Overwritten {
    pub(crate) present: u32,
    pub(crate) first: usize,
    pub(crate) fields: Vec<&'static str>,
}

/// The field a convolution's window is kept in, and the field a delta rule's matrices are.
pub(crate) const WINDOW: &str = "conv";
pub(crate) const MATRICES: &str = "recurrent";

/// The order the base lays a delta rule's matrices out in: a head's key axis, then its value
/// axis.
const AXES: StateAxes = StateAxes::KeyValue;

/// The activation an `act_and_mul` or a `gather_gemm` names ([`uniserve::ops::activation`]).
fn activation(code: u64) -> Result<Activation, String> {
    use uniserve::ops::activation::{GELU, GELU_TANH, SIGMOID, SILU};

    match code as usize {
        SILU => Ok(Activation::Silu),
        GELU => Ok(Activation::Gelu),
        GELU_TANH => Ok(Activation::GeluTanh),
        SIGMOID => Ok(Activation::Sigmoid),
        other => Err(format!("no activation has the code {other}")),
    }
}

/// The name of the constant that maps each of `experts` experts to the slot it is held in.
fn expert_slots(experts: usize) -> String {
    format!("expert_slots/{experts}")
}

/// What a package reads of a request's record: the fields the base resolved from what its
/// client sent ([`uniserve::request::Request::extra`]), and the tokens its function computed and
/// the ones that wait.
#[derive(Clone, Debug, Default)]
pub(crate) struct Record {
    pub(crate) extra: HashMap<String, String>,
    pub(crate) generated: u64,
    pub(crate) pending: u64,
}

/// The fields of a request record a package reads by number (`uniserve::base::RequestField`).
const GENERATED: u32 = 3;
const PENDING: u32 = 4;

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
            opened: HashMap::new(),
            opening: false,
            read: HashMap::new(),
            made: 0,
            launched: 0,
            batch: None,
            cache: None,
            select: None,
            requests: Vec::new(),
            state: None,
            overwritten: Vec::new(),
            modules: Vec::new(),
            lent: Vec::new(),
            rows: None,
            bracketed: Vec::new(),
            entered: Vec::new(),
        }
    }

    /// This host for an instance of a probed copy of the module that brackets `functions`, in
    /// the order the copy numbers them.
    pub(crate) fn bracketing(mut self, functions: Vec<String>) -> Self {
        self.bracketed = functions;
        self
    }

    /// The host of a model opened again from the checkpoint at `root`, in a new instance of its
    /// module: it holds what the earlier host's `open` read (`opened`), so the new `open` needs
    /// no loader and binds the same device memory.
    pub(crate) fn reopened(root: PathBuf, opened: HashMap<String, Tensor>) -> Self {
        Self {
            opened,
            opening: true,
            ..Self::new(root)
        }
    }

    /// What every `open` of this host read through the loader, by name, for the host a model is
    /// opened again in.
    pub(crate) fn take_opened(&mut self) -> HashMap<String, Tensor> {
        std::mem::take(&mut self.opened)
    }

    /// The tensor `open` read under `name`, read through the loader by `read` the first time.
    fn opened(
        &mut self,
        name: String,
        read: impl FnOnce(&WeightLoader<'static>) -> Result<Tensor, String>,
    ) -> Result<Tensor, String> {
        if let Some(tensor) = self.opened.get(&name) {
            return Ok(tensor.clone());
        }
        let tensor = read(self.loader()?)?;
        self.opened.insert(name, tensor.clone());
        Ok(tensor)
    }

    /// Lends `loader` to the `open` the caller makes next, until [`TensorHost::end_lending`].
    ///
    /// # Safety
    ///
    /// `loader` outlives every call into the instance before `end_lending`.
    pub(crate) unsafe fn lend_loader(&mut self, loader: &WeightLoader<'_>) {
        self.loader = Some(std::ptr::from_ref(loader).cast());
        self.opening = true;
    }

    /// The checkpoint tensor `name` of the `open` in progress read as `dtype`: the loader
    /// converts its elements as it reads them, as a module that pins its representation does,
    /// and the result is read again by an `open` in a new instance.
    pub(crate) fn opened_as(&mut self, name: &str, dtype: DType) -> Result<Tensor, String> {
        self.opened(format!("{name} as {dtype:?}"), |loader| {
            read_tensor(loader, name, Some(dtype))
        })
    }

    /// The host tensor `values` the `open` in progress moves to the device, published through
    /// the loader as a constant of the model: the next in the order this `open` makes them.
    pub(crate) fn opened_values(&mut self, values: &Tensor) -> Result<Tensor, String> {
        let name = format!("constant/{}", self.made);
        self.made += 1;

        self.opened(name.clone(), |loader| {
            loader
                .root()
                .constant_from(&name, values)
                .map_err(|error| format!("{name}: {error}"))
        })
    }

    /// A table of zeros the `open` in progress reserves, which the model's launches write after
    /// the load (`initialize`): writable on the device for as long as the model, the next in the
    /// order this `open` makes them.
    pub(crate) fn opened_table(&mut self, shape: &[usize], dtype: DType) -> Result<Tensor, String> {
        let name = format!("table/{}", self.made);
        self.made += 1;

        self.opened(name.clone(), |loader| {
            loader
                .root()
                .writable_zeros(&name, dtype, Shape::from(shape.to_vec()))
                .map_err(|error| format!("{name}: {error}"))
        })
    }

    /// The checkpoint tensor handle `tensor` of the `open` in progress names, if it names one.
    pub(crate) fn read_name(&self, tensor: u32) -> Option<&String> {
        self.read.get(&tensor)
    }

    /// Whether the call in progress is the model's `open`.
    pub(crate) fn opening(&self) -> bool {
        self.opening
    }

    /// Makes the constant that holds each expert of a routed block of `experts` experts in its
    /// own slot, for every count in `counts`, while `open` is lent the loader: the map a router's
    /// top-k writes its routes through. A package's experts are held in the checkpoint's order.
    pub(crate) fn hold_experts(&mut self, counts: &BTreeSet<usize>) -> Result<(), String> {
        for &experts in counts {
            let slots: Vec<u32> = (0..experts as u32).collect();
            self.opened(expert_slots(experts), |loader| {
                let order = Tensor::new(slots.as_slice(), &Device::Cpu)
                    .map_err(|error| format!("the expert slots: {error}"))?;
                loader
                    .root()
                    .constant_from(&expert_slots(experts), &order)
                    .map_err(|error| format!("the expert slots: {error}"))
            })?;
        }
        Ok(())
    }

    /// Lends `batch`, `cache`, the recurrent state `state` of the overwritten contexts that lie
    /// in it as `overwritten` states, and `select` to the forward the caller makes next, until
    /// [`TensorHost::end_lending`].
    ///
    /// # Safety
    ///
    /// The four outlive every call into the instance before `end_lending`, and nothing else
    /// borrows `select` meanwhile.
    pub(crate) unsafe fn lend_step(
        &mut self,
        batch: &TokenBatch,
        cache: &[KvCache],
        (state, overwritten): (Option<&RecurrentState>, Vec<Overwritten>),
        select: &mut Select<'_>,
    ) {
        self.launched = 0;
        self.batch = Some(std::ptr::from_ref(batch));
        self.cache = Some(std::ptr::from_ref(cache));
        self.state = state.map(std::ptr::from_ref);
        self.overwritten = overwritten;
        // SAFETY: the lifetime is erased for the duration the caller guarantees.
        self.select = Some(unsafe {
            std::mem::transmute::<*mut Select<'_>, *mut Select<'static>>(std::ptr::from_mut(select))
        });
    }

    /// Lends the records of the requests of the call the caller makes next, in its batch's
    /// order, until [`TensorHost::end_lending`].
    pub(crate) fn lend_requests(&mut self, requests: Vec<Record>) {
        self.requests = requests;
    }

    /// Ends what [`TensorHost::lend_loader`], [`TensorHost::lend_step`] and
    /// [`TensorHost::lend_requests`] lent, and every handle lent for the call that returned.
    pub(crate) fn end_lending(&mut self) {
        self.loader = None;
        self.opening = false;
        self.read.clear();
        self.made = 0;
        self.batch = None;
        self.cache = None;
        self.select = None;
        self.requests.clear();
        self.state = None;
        self.overwritten.clear();
        self.rows = None;
        self.tensors.end_call();
    }

    /// A constant `open` computes on the host and keeps as long as the model, `values` in FP32,
    /// read through the loader under `name` the first time.
    pub(crate) fn opened_constant(
        &mut self,
        name: String,
        values: &[f32],
    ) -> Result<Tensor, String> {
        self.opened(name.clone(), |loader| {
            loader
                .root()
                .constant(&name, DType::F32, values.len(), values)
                .map_err(|error| format!("{name}: {error}"))
        })
    }

    fn loader(&self) -> Result<&WeightLoader<'static>, String> {
        // SAFETY: set by `lend_loader` for the duration of the call in progress.
        self.loader
            .map(|loader| unsafe { &*loader })
            .ok_or_else(|| "a checkpoint's tensors are read while the model opens".to_owned())
    }

    /// The batch and the cache lent to the forward in progress.
    fn step(&self) -> Result<(&TokenBatch, &[KvCache]), String> {
        match (self.batch, self.cache) {
            // SAFETY: set by `lend_step` for the duration of the forward in progress.
            (Some(batch), Some(cache)) => Ok(unsafe { (&*batch, &*cache) }),
            _ => Err("no batch is lent outside a forward".to_owned()),
        }
    }

    /// Lends the present half `present` of a context of rows to the call in progress, until
    /// [`TensorHost::end_lending`]: a copy into it keeps the rows the next draft reads.
    pub(crate) fn lend_rows(&mut self, present: Option<u32>) {
        self.rows = present.map(|present| (present, None));
    }

    /// What a copy kept in the context of rows during the call in progress.
    pub(crate) fn kept_rows(&self) -> Option<u32> {
        self.rows.and_then(|(_, kept)| kept)
    }

    /// The recurrent state lent to the forward in progress, and the layer `layer` and field
    /// `field` of the overwritten context the package writes through `present`, as indices of
    /// that state.
    fn recurrent(
        &self,
        present: u32,
        layer: u64,
        field: &str,
    ) -> Result<(&TokenBatch, &RecurrentState, usize, usize), String> {
        let (batch, _) = self.step()?;
        // SAFETY: set by `lend_step` for the duration of the forward in progress.
        let state = self
            .state
            .map(|state| unsafe { &*state })
            .ok_or_else(|| "a forward lent no recurrent state".to_owned())?;
        let context = self
            .overwritten
            .iter()
            .find(|context| context.present == present)
            .ok_or_else(|| format!("tensor {present} is the half of no overwritten context"))?;
        let index = context
            .fields
            .iter()
            .position(|name| *name == field)
            .ok_or_else(|| format!("the overwritten context keeps no field `{field}`"))?;

        Ok((batch, state, context.first + layer as usize, index))
    }

    /// The runner's selection lent to the forward in progress.
    fn select(&mut self) -> Result<&mut Select<'static>, String> {
        // SAFETY: set by `lend_step` for the duration of the forward in progress, and borrowed
        // by nothing else meanwhile.
        self.select
            .map(|select| unsafe { &mut *select })
            .ok_or_else(|| "no selection is lent outside a forward".to_owned())
    }

    /// The tensor `handle` names, bound.
    pub(crate) fn tensor(&self, handle: u32) -> Result<&Tensor, String> {
        match self.tensors.get(handle) {
            Some(Slot::Bound(tensor)) => Ok(tensor),
            Some(Slot::Declared { .. }) => Err(format!(
                "tensor {handle} is read before any kernel wrote it"
            )),
            None => Err(format!("no tensor is named {handle}")),
        }
    }

    /// The tensor a kernel writes at `handle`: a tensor the package declared takes its storage
    /// when a kernel writes it first.
    fn storage(&mut self, handle: u32) -> Result<Tensor, String> {
        if let Some(Slot::Declared { shape, dtype }) = self.tensors.get(handle) {
            let made = ops::empty(Shape::from(shape.clone()), *dtype)
                .map_err(|error| error.to_string())?;
            self.bind(handle, made)?;
        }
        self.tensor(handle).cloned()
    }

    /// Binds what a kernel computed to the tensor `handle` the package passed for it.
    pub(crate) fn bind(&mut self, handle: u32, tensor: Tensor) -> Result<(), String> {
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
        self.launched += 1;
        let operator = key.split('/').next().unwrap_or(key);
        let fail = |error: nn::Error| format!("{key}: {error}");

        match (operator, arguments) {
            ("load", [Argument::Read(stored), Argument::Output]) => {
                // The checkpoint's tensor, as its loader read it onto the device.
                let tensor = self.tensor(*stored)?.clone();
                let handle = self.tensors.adopt(Slot::Bound(tensor));
                if let Some(name) = self.read.get(stored).cloned() {
                    self.read.insert(handle, name);
                }
                Ok(vec![handle])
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
                let tensor = self.opened(format!("inv_freq/{theta}/{dim}"), |loader| {
                    loader
                        .root()
                        .pp("rotary_emb")
                        .constant("inv_freq", DType::F32, frequencies.len(), &frequencies)
                        .map_err(fail)
                })?;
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
                    Argument::Integer(centred),
                    Argument::Write(out),
                ],
            ) => {
                let x = self.tensor(*x)?;
                let normalized =
                    f::rms_norm(x, self.tensor(*weight)?, *eps, *centred != 0, x.dtype())
                        .map_err(fail)?;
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
                    Argument::Integer(centred),
                    Argument::Write(out),
                ],
            ) => {
                let (normalized, sum) = f::add_rms_norm(
                    self.tensor(*x)?,
                    self.tensor(*residual)?,
                    self.tensor(*weight)?,
                    *eps,
                    *centred != 0,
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
                    Argument::Integer(centred),
                ],
            ) => {
                let (turned_query, turned_key) = f::qk_norm_rope(
                    self.tensor(*query)?,
                    self.tensor(*key)?,
                    Some((self.tensor(*query_weight)?, self.tensor(*key_weight)?)),
                    self.tensor(*cos)?,
                    self.tensor(*sin)?,
                    *eps,
                    *centred != 0,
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
                let (batch, cache) = self.step()?;
                let cache = cache
                    .first()
                    .ok_or_else(|| "a forward lent no key/value cache".to_owned())?;

                // The decode kernel's arrival counters live in the cache's workspace, which every
                // forward reuses: they are cleared once, before the context's first layer, for
                // the batch's rows of the query heads.
                if layer == 0 {
                    let heads = query.dims().get(1).copied().unwrap_or(0) as u32;
                    f::zero_arrival_counters_(&cache.workspace, batch.rows(), heads)
                        .map_err(fail)?;
                }
                f::kv_write_(cache, layer, batch, &key, &value).map_err(fail)?;
                let attended = f::paged_attention(
                    &query,
                    batch,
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
                let chosen = (self.select()?)(&logits).map_err(fail)?;
                self.bind(*tokens, chosen)?;
                Ok(Vec::new())
            }

            (
                "cat",
                [
                    Argument::Read(left),
                    Argument::Read(right),
                    Argument::Write(out),
                ],
            ) => {
                let left = self.tensor(*left)?;
                let axis = left.rank().saturating_sub(1);
                let joined = Tensor::cat(&[left, self.tensor(*right)?], axis)
                    .map_err(|error| format!("{key}: {error}"))?;
                self.bind(*out, joined)?;
                Ok(Vec::new())
            }

            ("contiguous", [Argument::Read(x), Argument::Output]) => {
                let laid = self
                    .tensor(*x)?
                    .contiguous()
                    .map_err(|error| format!("{key}: {error}"))?;
                Ok(vec![self.tensors.adopt(Slot::Bound(laid))])
            }

            (
                "act_and_mul",
                [
                    Argument::Read(gate),
                    Argument::Read(value),
                    Argument::Integer(code),
                    Argument::Integer(stepwise),
                    Argument::Output,
                ],
            ) => {
                let gated = f::act_and_mul(
                    self.tensor(*gate)?,
                    self.tensor(*value)?,
                    activation(*code)?,
                    *stepwise != 0,
                )
                .map_err(fail)?;
                Ok(vec![self.tensors.adopt(Slot::Bound(gated))])
            }

            (
                "gated_rms_norm",
                [
                    Argument::Read(x),
                    Argument::Read(gate),
                    Argument::Read(weight),
                    Argument::Float(eps),
                    Argument::Integer(sigmoid),
                    Argument::Write(out),
                ],
            ) => {
                let normalized = f::gated_rms_norm(
                    self.tensor(*x)?,
                    self.tensor(*gate)?,
                    self.tensor(*weight)?,
                    *eps,
                    *sigmoid != 0,
                )
                .map_err(fail)?;
                self.bind(*out, normalized)?;
                Ok(Vec::new())
            }

            (
                "topk_softmax",
                [
                    Argument::Read(scores),
                    Argument::Integer(top),
                    Argument::Integer(renormalize),
                    Argument::Text(block),
                    Argument::Write(ids),
                    Argument::Write(weights),
                ],
            ) => {
                let scores = self.tensor(*scores)?;
                let experts = scores.dims().get(1).copied().unwrap_or(0);
                let slots = self
                    .opened
                    .get(&expert_slots(experts))
                    .ok_or_else(|| format!("{key}: no expert slots of {experts} experts"))?;
                let (batch, _) = self.step()?;

                // The routes of the batch's live tokens count into the block's expert load, when
                // the serving context lends one under its name.
                let load = match block.as_str() {
                    "" => None,
                    block => ops::moe::layer_load(block),
                };
                let (routes, route_weights) = f::topk_softmax(
                    scores,
                    *top as u32,
                    *renormalize != 0,
                    None,
                    Some(slots),
                    batch.live_tokens.as_ref(),
                    load.as_ref(),
                )
                .map_err(fail)?;
                self.bind(*ids, routes)?;
                self.bind(*weights, route_weights)?;
                Ok(Vec::new())
            }

            (
                "moe_sort",
                [
                    Argument::Read(ids),
                    Argument::Read(weights),
                    Argument::Integer(experts),
                    Argument::Integer(first),
                    Argument::Integer(held),
                    Argument::Output,
                ],
            ) => {
                let (batch, _) = self.step()?;
                let maps = f::moe_sort(
                    self.tensor(*ids)?,
                    self.tensor(*weights)?,
                    *experts as u32,
                    *first as u32..(*first + *held) as u32,
                    batch.live_tokens.as_ref(),
                )
                .map_err(fail)?;
                Ok(vec![self.tensors.adopt(Slot::Bound(maps))])
            }

            (
                "gather_gemm",
                [
                    Argument::Read(hidden),
                    Argument::Read(up_gate),
                    Argument::Read(ids),
                    Argument::Read(maps),
                    Argument::Integer(code),
                    Argument::Output,
                ],
            ) => {
                let gated = f::gather_gemm(
                    self.tensor(*hidden)?,
                    self.tensor(*up_gate)?,
                    self.tensor(*ids)?,
                    self.tensor(*maps)?,
                    activation(*code)?,
                )
                .map_err(fail)?;
                Ok(vec![self.tensors.adopt(Slot::Bound(gated))])
            }

            (
                "route_gemm",
                [
                    Argument::Read(gated),
                    Argument::Read(down),
                    Argument::Read(ids),
                    Argument::Read(maps),
                    Argument::Output,
                ],
            ) => {
                let products = f::route_gemm(
                    self.tensor(*gated)?,
                    self.tensor(*down)?,
                    self.tensor(*ids)?,
                    self.tensor(*maps)?,
                )
                .map_err(fail)?;
                Ok(vec![self.tensors.adopt(Slot::Bound(products))])
            }

            (
                "moe_unpermute",
                [
                    Argument::Read(products),
                    Argument::Read(maps),
                    Argument::Read(weights),
                    Argument::Write(out),
                ],
            ) => {
                let summed = f::moe_unpermute(
                    self.tensor(*products)?,
                    self.tensor(*maps)?,
                    self.tensor(*weights)?,
                    None,
                )
                .map_err(fail)?;
                self.bind(*out, summed)?;
                Ok(Vec::new())
            }

            (
                "sigmoid_gated_add",
                [
                    Argument::Read(update),
                    Argument::Read(gate),
                    Argument::Write(target),
                ],
            ) => {
                let added = f::sigmoid_gated_add_(
                    self.tensor(*target)?.clone(),
                    self.tensor(*update)?,
                    self.tensor(*gate)?,
                )
                .map_err(fail)?;
                self.bind(*target, added)?;
                Ok(Vec::new())
            }

            (
                "causal_conv1d",
                [
                    Argument::Read(x),
                    Argument::Read(weight),
                    Argument::Integer(silu),
                    Argument::Read(_past),
                    Argument::Write(present),
                    Argument::Integer(layer),
                    Argument::Write(out),
                ],
            ) => {
                let (batch, state, layer, field) = self.recurrent(*present, *layer, WINDOW)?;
                let mixed = f::causal_conv1d(
                    self.tensor(*x)?,
                    self.tensor(*weight)?,
                    1,
                    *silu != 0,
                    batch,
                    state,
                    layer,
                    field,
                )
                .map_err(fail)?;
                self.bind(*out, mixed)?;
                Ok(Vec::new())
            }

            (
                "gated_delta_rule",
                [
                    Argument::Read(query),
                    Argument::Read(key_heads),
                    Argument::Read(value),
                    Argument::Read(a),
                    Argument::Read(b),
                    Argument::Read(a_log),
                    Argument::Read(dt_bias),
                    Argument::Read(_past),
                    Argument::Write(present),
                    Argument::Integer(layer),
                    Argument::Write(out),
                ],
            ) => {
                let (batch, state, layer, field) = self.recurrent(*present, *layer, MATRICES)?;
                let core = f::gated_delta_rule(
                    self.tensor(*query)?,
                    self.tensor(*key_heads)?,
                    self.tensor(*value)?,
                    self.tensor(*a)?,
                    self.tensor(*b)?,
                    self.tensor(*a_log)?,
                    self.tensor(*dt_bias)?,
                    AXES,
                    batch,
                    state,
                    layer,
                    field,
                )
                .map_err(fail)?;
                self.bind(*out, core)?;
                Ok(Vec::new())
            }

            _ => self.launch_layer(key, arguments).unwrap_or_else(|| {
                Err(format!(
                    "no kernel of the base covers `{key}` with {} arguments of these kinds",
                    arguments.len()
                ))
            }),
        }
    }
}

impl TensorHost {
    /// A bracketed function of the package entered (`exit` false) or returned, inside a forward:
    /// the context's profiler places its probe point while the forward is captured, which every
    /// replay of the graph then runs (`crate::profiling::markers`). A point the profiler cannot
    /// launch is logged; the forward goes on, as a probe never changes what it computes.
    fn bracket(&mut self, function: u32, exit: bool) {
        if !exit {
            let Some(name) = self.bracketed.get(function as usize) else {
                return;
            };
            match ops::profiler::enter(name) {
                Ok(Some(entered)) => self.entered.push((function, entered)),
                Ok(None) => {}
                Err(error) => tracing::warn!(function = %name, %error, "a probe point failed"),
            }
            return;
        }
        let Some(position) = self.entered.iter().rposition(|(entered, _)| *entered == function)
        else {
            return;
        };
        let (_, entered) = self.entered.remove(position);
        if let Err(error) = entered.exit() {
            tracing::warn!(%error, "a probe point failed");
        }
    }
}

impl Host for TensorHost {
    fn probe(&mut self, function: u32, exit: bool) {
        self.bracket(function, exit);
    }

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
        let tensor = self.opened(name.to_owned(), |loader| read_tensor(loader, name, None))?;

        let handle = self.tensors.adopt(Slot::Bound(tensor));
        self.read.insert(handle, name.to_owned());
        Ok(handle)
    }

    fn tensor_host(&mut self, shape: &[u64], element: u32, bytes: &[u8]) -> Result<u32, String> {
        let shape: Vec<usize> = shape.iter().map(|extent| *extent as usize).collect();
        let made = super::operators::host_tensor(&shape, dtype(element)?, bytes)?;

        Ok(self.tensors.adopt(Slot::Bound(made)))
    }

    fn request_field(&mut self, request: u64, field: u32) -> u64 {
        let record = self.requests.get(request as usize);
        match field {
            GENERATED => record.map_or(0, |record| record.generated),
            PENDING => record.map_or(0, |record| record.pending),
            _ => 0,
        }
    }

    fn request_extra(&mut self, request: u64, name: &str) -> Option<String> {
        self.requests
            .get(request as usize)?
            .extra
            .get(name)
            .cloned()
    }

    /// A copy into the context of rows lent to the call keeps the copied rows there for the
    /// next draft: the runner keeps the step's hidden states, which the forward returns, so the
    /// copy records which rows it named and moves nothing ([`PackageModel`] checks that they
    /// are the returned ones).
    fn copy(&mut self, to: u32, from: u32) -> Result<(), String> {
        self.tensor(from)?;
        match &mut self.rows {
            Some((present, kept)) if *present == to => {
                *kept = Some(from);
                Ok(())
            }
            _ => Err(format!(
                "tensor {to} is no context of rows a copy keeps rows in"
            )),
        }
    }

    fn checkpoint_select(
        &mut self,
        _checkpoint: u32,
        parts: &[uniserve::base::Part],
    ) -> Result<u32, String> {
        let tensor = self.opened(format!("{parts:?}"), |loader| {
            let checkpoint = loader.checkpoint();
            let (shape, blocks) = concatenated(parts, |name| {
                checkpoint
                    .tensor(name)
                    .map(|stored| stored.shape.dims().to_vec())
            })?;
            let shape = Shape::from(shape);
            let name = parts.first().map_or("", |(name, _)| name.as_str());

            loader
                .root()
                .load(
                    name,
                    &WeightSource::Blocks {
                        parts: blocks,
                        shape: shape.clone(),
                    },
                    WeightLayout::ROW_MAJOR,
                    &shape,
                    false,
                )
                .map_err(|error| format!("loading `{name}`: {error}"))
        })?;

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

        let handle = self.tensors.adopt(Slot::Bound(viewed));
        if let Some(name) = self.read.get(&tensor).cloned() {
            self.read.insert(handle, name);
        }
        Ok(handle)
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

    fn entered(&mut self, _key: &str, _path: &str) {
        ops::begin_call();
    }

    /// A launch table names a module's kernel by the path it is registered at and the identity
    /// `package`: the modules its launch reached are the ones a generation loads for it.
    fn exited(&mut self, _key: &str, path: &str) {
        ops::end_call(path, "package");
    }

    fn compares(&mut self, key: &str) -> bool {
        ops::comparison::current().is_some_and(|(comparison, _)| comparison.compares(key))
    }

    fn lend(&mut self, written: &[u32]) -> Result<(), String> {
        let (comparison, stream) = ops::comparison::current()
            .ok_or_else(|| "a call is compared outside a paired forward".to_owned())?;
        let tensors = written
            .iter()
            .map(|&handle| self.storage(handle))
            .collect::<Result<Vec<Tensor>, String>>()?;
        let operands = tensors
            .iter()
            .map(ops::operand)
            .collect::<ops::Result<Vec<_>>>()
            .map_err(|error| error.to_string())?;
        let twins = comparison
            .lend(&operands, &stream)
            .map_err(|error| error.to_string())?;

        for ((&handle, tensor), twin) in written.iter().zip(tensors).zip(twins) {
            let lent = ops::retained(
                twin.ptr.address(),
                tensor.dims(),
                tensor.dtype(),
                tensor.device(),
            )
            .map_err(|error| error.to_string())?;
            self.bind(handle, lent)?;
            self.lent.push((handle, tensor));
        }
        Ok(())
    }

    fn restore(&mut self, written: &[u32]) -> Result<(), String> {
        for (handle, tensor) in std::mem::take(&mut self.lent) {
            debug_assert!(written.contains(&handle));
            self.bind(handle, tensor)?;
        }
        Ok(())
    }

    fn compare(&mut self, key: &str, written: &[u32]) -> Result<(), String> {
        let (comparison, stream) = ops::comparison::current()
            .ok_or_else(|| "a call is compared outside a paired forward".to_owned())?;
        let references = written
            .iter()
            .map(|&handle| {
                self.tensor(handle)
                    .and_then(|tensor| ops::operand(tensor).map_err(|error| error.to_string()))
            })
            .collect::<Result<Vec<_>, String>>()?;
        comparison
            .compare(key, &references, &stream)
            .map_err(|error| error.to_string())
    }

    fn module(&mut self, message: &[u8]) -> Result<u32, String> {
        let module = super::compute::module(message)?;
        // A kernel asks for its module at every launch; one handle per key keeps the list to the
        // modules the package compiles. The module answered now replaces the one held: an
        // instance that ran a meta forward (a profile run) holds a module of no image, which a
        // launching context then answers with the one its generation loaded.
        if let Some(held) = self
            .modules
            .iter()
            .position(|held| held.key() == module.key())
        {
            self.modules[held] = module;
            return Ok(held as u32);
        }
        self.modules.push(module);
        Ok((self.modules.len() - 1) as u32)
    }

    fn launch(
        &mut self,
        module: u32,
        grid: [u64; 3],
        arguments: &[Argument],
    ) -> Result<(), String> {
        self.launched += 1;
        let held = self
            .modules
            .get(module as usize)
            .cloned()
            .ok_or_else(|| format!("no module is named {module}"))?;

        super::compute::launch(&held, grid, arguments, |handle, written| {
            if written {
                self.storage(handle)
            } else {
                self.tensor(handle).cloned()
            }
        })
    }
}

/// The file `name` of the checkpoint at `root`: a file of its directory, or of a component's
/// directory below it (`transformer/config.json`).
fn checkpoint_file(root: &std::path::Path, name: &str) -> Result<Vec<u8>, String> {
    let path = std::path::Path::new(name);
    let inside = path
        .components()
        .all(|part| matches!(part, std::path::Component::Normal(_)));
    if !inside || name.starts_with('.') {
        return Err(format!("`{name}` is no file of the checkpoint's directory"));
    }
    std::fs::read(root.join(path)).map_err(|error| format!("reading {name}: {error}"))
}

/// The checkpoint's tensor `name` as `loader` reads it, its elements converted to `pinned` when
/// that states a type. A pipeline's tensor is named by its component, `transformer.proj_in.weight`:
/// the component's directory, then the tensor's name in its shards.
fn read_tensor(
    loader: &WeightLoader<'_>,
    name: &str,
    pinned: Option<DType>,
) -> Result<Tensor, String> {
    let checkpoint = loader.checkpoint();
    if holds(checkpoint, name) {
        return read_stored(loader, name, pinned)
            .map_err(|error| format!("loading `{name}`: {error}"));
    }

    let (component, tensor) = name
        .split_once('.')
        .ok_or_else(|| format!("the checkpoint holds no tensor `{name}`"))?;
    let stage = checkpoint
        .stage(component)
        .map_err(|_| format!("the checkpoint holds no tensor `{name}`"))?;
    if !holds(stage, tensor) {
        return Err(format!(
            "the checkpoint's {component} holds no tensor `{tensor}`"
        ));
    }
    let loader = loader
        .reborrow(stage)
        .map_err(|error| format!("loading `{name}`: {error}"))?;

    read_stored(&loader, tensor, pinned).map_err(|error| format!("loading `{name}`: {error}"))
}

/// Whether `checkpoint`'s own shards hold the tensor `name`, stored or weight-normalized.
fn holds(checkpoint: &nn::Checkpoint, name: &str) -> bool {
    let (direction, gain) = weight_normalized(name);
    checkpoint.tensor(name).is_some()
        || (checkpoint.tensor(&direction).is_some() && checkpoint.tensor(&gain).is_some())
}

/// The tensors PyTorch's weight normalization stores a weight `name` as: its direction and its
/// gain.
fn weight_normalized(name: &str) -> (String, String) {
    (format!("{name}_v"), format!("{name}_g"))
}

/// The tensor `name` of the shards `loader` reads ([`holds`]): as stored, or, for a weight that
/// PyTorch's weight normalization parametrizes, the product of its direction and its gain,
/// computed in FP32.
fn read_stored(
    loader: &WeightLoader<'_>,
    name: &str,
    pinned: Option<DType>,
) -> Result<Tensor, nn::Error> {
    if let Some(stored) = loader.checkpoint().tensor(name) {
        return pin(loader.root(), pinned).get(stored.shape.clone(), name);
    }

    let (direction, gain) = weight_normalized(name);
    loader.weight_norm(name, &direction, &gain, Some(pinned.unwrap_or(DType::F32)))
}

/// `root` with every tensor read as `pinned`, when that states a type.
fn pin<'l, 'a>(root: nn::VarBuilder<'l, 'a>, pinned: Option<DType>) -> nn::VarBuilder<'l, 'a> {
    match pinned {
        Some(dtype) => root.to_dtype(dtype),
        None => root,
    }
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

/// The extents of the entries `selection` names of a tensor of extents `dims`, and the blocks
/// of the tensor that hold them in row-major order ([`WeightSource::Blocks`]): along each axis
/// the selection lists, its runs `(start, length)` in their order, every other axis whole.
///
/// A block is rows of the second-to-last axis, each a run of the last: the last axis is read
/// whole or in one run, and the axes before the second-to-last one entry at a time.
///
/// # Errors
///
/// An axis the tensor does not have or names twice, a run outside its extent, or several runs
/// of the last axis.
fn selected(
    dims: &[usize],
    selection: &[(u32, Vec<(u64, u64)>)],
) -> Result<(Vec<usize>, Vec<PartBlock>), String> {
    let rank = dims.len();
    let mut runs: Vec<Vec<(u64, u64)>> = dims
        .iter()
        .map(|extent| vec![(0, *extent as u64)])
        .collect();
    let mut named = BTreeSet::new();
    for (axis, listed) in selection {
        let axis = *axis as usize;
        if axis >= rank || !named.insert(axis) {
            return Err(format!(
                "axis {axis} of a tensor of {rank} axes, or named twice"
            ));
        }
        if let Some((start, len)) = listed
            .iter()
            .find(|(start, len)| start + len > dims[axis] as u64)
        {
            return Err(format!(
                "entries {start}..{} of {}",
                start + len,
                dims[axis]
            ));
        }
        runs[axis] = listed.clone();
    }

    let extents: Vec<usize> = runs
        .iter()
        .map(|axis| axis.iter().map(|(_, len)| *len as usize).sum())
        .collect();
    let &[(column, columns)] = runs.last().map_or(&[][..], Vec::as_slice) else {
        return Err("the last axis is read whole or in one run".to_owned());
    };

    // Each axis's stride in elements of the stored tensor, row-major.
    let mut strides = vec![1u64; rank];
    for axis in (0..rank.saturating_sub(1)).rev() {
        strides[axis] = strides[axis + 1] * dims[axis + 1] as u64;
    }
    let row_stride = dims[rank - 1] as u64;

    // The entries of every axis before the second-to-last one, enumerated in row-major order;
    // a vector's one axis is its last, read as one row.
    let outer = rank.saturating_sub(2);
    let mut offsets = vec![0u64];
    for axis in 0..outer {
        let stride = strides[axis];
        offsets = offsets
            .iter()
            .flat_map(|offset| {
                runs[axis].iter().flat_map(move |(start, len)| {
                    (*start..start + len).map(move |entry| offset + entry * stride)
                })
            })
            .collect();
    }
    let rows: Vec<(u64, u64)> = match rank {
        1 => vec![(0, 1)],
        _ => runs[rank - 2].clone(),
    };

    let blocks = offsets
        .iter()
        .flat_map(|offset| {
            rows.iter().map(move |(start, len)| PartBlock {
                start: offset + start * row_stride + column,
                rows: *len,
                columns,
                row_stride,
            })
        })
        .collect();
    Ok((extents, blocks))
}

/// The blocks of stored tensors one read gathers, each by its tensor's name, in row-major order.
type Blocks = Vec<(String, PartBlock)>;

/// The extents of the parts `parts` names of the checkpoint's tensors, concatenated along their
/// first axis, and the blocks of the stored tensors that hold them in row-major order
/// ([`WeightSource::Blocks`]); `dims` states a stored tensor's extents by name.
///
/// # Errors
///
/// No parts, a tensor `dims` knows nothing of, a part [`selected`] refuses, or parts whose
/// axes after the first differ.
fn concatenated(
    parts: &[uniserve::base::Part],
    dims: impl Fn(&str) -> Option<Vec<usize>>,
) -> Result<(Vec<usize>, Blocks), String> {
    let mut extents: Option<Vec<usize>> = None;
    let mut blocks = Vec::new();
    for (name, selection) in parts {
        let stored =
            dims(name).ok_or_else(|| format!("the checkpoint holds no tensor `{name}`"))?;
        let (shape, held) = selected(&stored, selection)
            .map_err(|problem| format!("selecting `{name}`: {problem}"))?;
        extents = match extents {
            None => Some(shape),
            Some(mut sum) if sum.get(1..) == shape.get(1..) && !shape.is_empty() => {
                sum[0] += shape[0];
                Some(sum)
            }
            Some(sum) => {
                return Err(format!(
                    "`{name}` reads {shape:?} after parts of {sum:?}: their axes after the first \
                     differ"
                ));
            }
        };
        blocks.extend(held.into_iter().map(|block| (name.clone(), block)));
    }
    let extents = extents.ok_or("a read of no parts")?;
    Ok((extents, blocks))
}

/// A model's instance over extents alone: a tensor is its extents and element type, a
/// checkpoint's tensor is what its header states, and the base's kernels compute nothing but
/// what the forward shows of the keys and values it writes, its embeddings and its logits.
pub(crate) struct ShapeHost {
    tensors: Handles<(Vec<usize>, DType)>,
    checkpoint: nn::Checkpoint,
    /// Each attention layer's keys the model's forward writes, `[tokens, kv_heads, head_dim]`
    /// and their element type, by the context's name and the layer's index in it.
    pub(crate) keys: Keys,
    /// The same of the draft function's attention layers ([`ShapeHost::draft`]).
    pub(crate) draft_keys: Keys,
    /// Whether the call in progress is the draft function's.
    drafting: bool,
    /// The rows the forward copies into a context, `[tokens, width]` and their element type,
    /// by the context's name: the hidden rows a drafter reads.
    pub(crate) rows: BTreeMap<String, (Vec<usize>, DType)>,
    /// The embedding table's `[vocabulary, hidden]` and element type.
    pub(crate) embedding: Option<(Vec<usize>, DType)>,
    /// The vocabulary the logits span.
    pub(crate) vocabulary: Option<usize>,
    /// What the forward wrote of each overwritten context, by the context's name: each of its
    /// layers' fields, by the layer's index in the context, in the order the forward's calls
    /// wrote them.
    pub(crate) states: BTreeMap<String, BTreeMap<usize, Vec<StateField>>>,
    /// The experts of each routed block the forward's top-k selected over.
    pub(crate) experts: BTreeSet<usize>,
    /// The contexts lent to the forward in progress: the handle of the half a package writes
    /// each through, and its name.
    contexts: Vec<(u32, String)>,
}

impl ShapeHost {
    /// The host of a model opened from `checkpoint`.
    pub(crate) fn new(checkpoint: nn::Checkpoint) -> Self {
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
            contexts: Vec::new(),
        }
    }

    /// Lends the halves of a context named `name` for the call in progress: `(past, present)`,
    /// the handles of what earlier steps wrote and of what this one writes. The past of a
    /// context of rows is the rows the forward kept in it.
    pub(crate) fn lend_context(&mut self, name: &str) -> (u32, u32) {
        let (shape, dtype) = self.rows.get(name).cloned().unwrap_or((vec![0], DType::U8));
        let past = self.lend(&shape, dtype);
        let present = self.lend(&[0], DType::U8);
        self.contexts.push((present, name.to_owned()));
        (past, present)
    }

    /// States whether the calls that follow are the draft function's, whose attention layers'
    /// keys are recorded apart ([`ShapeHost::draft_keys`]).
    pub(crate) fn draft(&mut self, drafting: bool) {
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
    pub(crate) fn lend(&mut self, shape: &[usize], dtype: DType) -> u32 {
        self.tensors.lend((shape.to_vec(), dtype))
    }

    /// Ends the handles lent for the call that returned.
    pub(crate) fn end_call(&mut self) {
        self.contexts.clear();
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
            self.checkpoint
                .tensor(name)
                .map(|stored| stored.shape.dims().to_vec())
        })?;
        let (first, _) = parts.first().ok_or("a read of no parts")?;
        let dtype = self
            .checkpoint
            .tensor(first)
            .map(|stored| stored.dtype)
            .ok_or_else(|| format!("the checkpoint holds no tensor `{first}`"))?;

        Ok(self.tensors.adopt((shape, dtype)))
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
                let stored = self.shaped(*stored)?.clone();
                Ok(vec![self.tensors.adopt(stored)])
            }
            ("inv_freq", [_, Argument::Integer(dim), Argument::Output]) => Ok(vec![
                self.tensors.adopt((vec![*dim as usize / 2], DType::F32)),
            ]),
            ("embedding", [_, Argument::Read(table), _]) => {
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
            ("vocab_unpad", [_, Argument::Integer(vocabulary), _]) => {
                self.vocabulary = Some(*vocabulary as usize);
                Ok(Vec::new())
            }

            // A view laid out again, and a gated product, are of the extents of what they read.
            ("contiguous", [Argument::Read(x), Argument::Output])
            | ("act_and_mul", [_, Argument::Read(x), _, _, Argument::Output]) => {
                let shaped = self.shaped(*x)?.clone();
                Ok(vec![self.tensors.adopt(shaped)])
            }

            ("topk_softmax", [Argument::Read(scores), ..]) => {
                let experts = self.shaped(*scores)?.0.get(1).copied().unwrap_or(0);
                self.experts.insert(experts);
                Ok(Vec::new())
            }

            // The window of a convolution's last inputs: the inputs before a token, `[width −
            // 1, channels]` in the inputs' type.
            (
                "causal_conv1d",
                [
                    Argument::Read(x),
                    Argument::Read(weight),
                    _,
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
                let history = width.saturating_sub(1);
                let field = StateField {
                    name: WINDOW,
                    dtype: element,
                    dims: vec![history, channels],
                    stepwise: false,
                    rows: StateRows::Window { history },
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
                    ..,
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
                let dims = match AXES {
                    StateAxes::KeyValue => vec![heads, key_dim, value_dim],
                    StateAxes::ValueKey => vec![heads, value_dim, key_dim],
                };
                let field = StateField {
                    name: MATRICES,
                    dtype: DType::F32,
                    dims,
                    stepwise: false,
                    rows: StateRows::Whole,
                };
                self.write_state(*present, *layer, field)?;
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
