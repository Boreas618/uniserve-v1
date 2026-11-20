//! Operators and kernels: the interface between a model and device code.
//!
//! An operator is a name and its arguments. A kernel is one implementation of it on a device.
//! A model calls [`call`]; the base finds the kernel registered for the operator's key and
//! launches it. Any crate declares an operator, and any package registers a kernel for it; the
//! base holds a kernel of its own for each operator this module declares.

use crate::abi::Argument;
use crate::interface::{Access, Interface, output, unknown};
use crate::ops::device::Arg;
use crate::tensor::Tensor;
use crate::{Result, abi, base};

/// An operator.
pub trait Op: 'static {
    /// The operator's name, the first segment of its kernels' keys.
    const NAME: &'static str;

    /// What a call passes: tensors read by `&`, tensors written by `&mut`, and scalars.
    type Args<'a>;

    /// The path under [`Self::NAME`] that one call resolves its kernel at: what the operator's
    /// kernels specialize on, such as the element type of a weight. `NAME` and this path, joined
    /// by `/`, are the call's whole key; an operator that does not specialize returns nothing
    /// and its key is its name. A kernel registered at a shorter path covers the call unless
    /// one at a longer path matches.
    fn key(_arguments: &Self::Args<'_>) -> String {
        String::new()
    }

    /// The arguments in the order a kernel of the base reads them: what crosses the module
    /// boundary when the kernel that covers the call is the base's.
    fn arguments<'a>(arguments: &'a mut Self::Args<'_>) -> Vec<Arg<'a>>;

    /// The arguments [`Self::arguments`] listed, read back from the list: how the base hands a
    /// call another module computed to a kernel of this module, as an update's comparison does
    /// when the module it replaces registers a kernel at the call's key (`specs/design.md`
    /// §5.4). The key is resolved before, so a field only [`Self::key`] reads and the list does
    /// not hold takes its default.
    ///
    /// # Errors
    ///
    /// A list of other arguments. An operator whose arguments are not all in the list, a list
    /// of tensors held by reference among them, keeps the default, which refuses every list:
    /// no call of it is computed from a list.
    fn from_arguments<'a>(arguments: Vec<Arg<'a>>) -> Result<Self::Args<'a>> {
        let _ = arguments;
        Err(crate::Error::new(format!(
            "`{}` is not computed from an argument list",
            Self::NAME
        )))
    }
}

/// The `N` arguments of a list [`Op::from_arguments`] reads, in order.
///
/// # Errors
///
/// A list of another length.
pub fn listed<'a, const N: usize>(operator: &str, arguments: Vec<Arg<'a>>) -> Result<[Arg<'a>; N]> {
    let count = arguments.len();
    arguments.try_into().map_err(|_| {
        crate::Error::new(format!(
            "`{operator}` takes {N} arguments, and the list holds {count}"
        ))
    })
}

/// An implementation of the operator `O` on a device.
pub trait Kernel<O: Op>: 'static {
    /// Computes the operator on `arguments`.
    fn launch(&self, arguments: O::Args<'_>) -> Result<()>;
}

impl<O: Op> Interface for dyn Kernel<O> {
    const NAME: &'static str = "Kernel";
    const METHODS: &'static [&'static str] = &["launch", "launch_arguments"];
    const ACCESS: &'static [Access] = &[Access::Read, Access::Read];

    /// `launch` (method 0): the input is the address of the call's typed arguments in the
    /// module's memory, which [`call`] made and the base passed on.
    ///
    /// `launch_arguments` (method 1): the input is the call's argument list ([`Op::arguments`])
    /// with the handles of the tensors the base lent this module for it, which the kernel's
    /// arguments are read back from ([`Op::from_arguments`]); the output is the handles of the
    /// tensors the kernel made, one per [`Argument::Output`] in order, which the base holds from
    /// then on. A lent handle stays the base's: releasing it is ignored.
    fn dispatch(kernel: &mut Self, method: u32, input: &[u8]) -> Result<Vec<u8>> {
        match method {
            0 => {
                let typed: u64 = abi::decode(input)?;

                // SAFETY: `typed` is the address of the `Option<O::Args>` that `call::<O>` holds
                // on its stack for the duration of the call, which resolved to this kernel of `O`;
                // it is taken once.
                let arguments = unsafe { (*(typed as usize as *mut Option<O::Args<'_>>)).take() };
                let arguments = arguments
                    .ok_or_else(|| crate::Error::new("a call's arguments were taken twice"))?;

                kernel.launch(arguments)?;
                output(&())
            }
            1 => {
                let listed: Vec<Argument> = abi::decode(input)?;
                let made = launch_listed(&*kernel, &listed)?;
                output(&made)
            }
            _ => Err(unknown(Self::NAME, method)),
        }
    }
}

/// Launches `kernel` on the arguments read back from `listed`, and returns the handles of the
/// tensors it made, in the order of the list's outputs.
fn launch_listed<O: Op>(kernel: &dyn Kernel<O>, listed: &[Argument]) -> Result<Vec<u32>> {
    // One tensor per tensor of the list, in its order: a lent handle, or an unbound output the
    // kernel binds.
    let mut tensors: Vec<Tensor> = listed
        .iter()
        .filter_map(|argument| match argument {
            Argument::Read(handle) | Argument::Write(handle) => Some(Tensor::from_handle(*handle)),
            Argument::Output => Some(Tensor::unbound()),
            Argument::Float(_) | Argument::Integer(_) | Argument::Text(_) => None,
        })
        .collect();

    let launched = {
        let mut held = tensors.iter_mut();
        let mut arguments = Vec::with_capacity(listed.len());
        for argument in listed {
            arguments.push(match argument {
                Argument::Float(value) => Arg::Float(*value),
                Argument::Integer(value) => Arg::Integer(*value as usize),
                Argument::Text(text) => Arg::Text(text),
                tensor => {
                    let held = held
                        .next()
                        .ok_or_else(|| crate::Error::new("an argument list lost a tensor"))?;
                    match tensor {
                        Argument::Read(_) => Arg::Read(held),
                        Argument::Write(_) => Arg::Write(held),
                        _ => Arg::Output(held),
                    }
                }
            });
        }
        O::from_arguments(arguments).and_then(|typed| kernel.launch(typed))
    };

    // The outputs are the base's from here on, and are not released with this module's
    // tensors; releasing a lent handle is ignored.
    let mut made = Vec::new();
    for (argument, tensor) in listed
        .iter()
        .filter(|argument| {
            matches!(
                argument,
                Argument::Read(_) | Argument::Write(_) | Argument::Output
            )
        })
        .zip(tensors)
    {
        if *argument == Argument::Output {
            made.push(std::mem::ManuallyDrop::new(tensor).handle());
        }
    }
    launched.map(|()| made)
}

/// Calls the operator `O`: the base resolves the call's key to the kernel registered at its
/// longest matching path and launches it.
///
/// # Errors
///
/// No kernel covers the key, or the kernel fails.
pub fn call<O: Op>(arguments: O::Args<'_>) -> Result<()> {
    let key = match O::key(&arguments).as_str() {
        "" => O::NAME.to_owned(),
        path => format!("{}/{path}", O::NAME),
    };
    let mut arguments = Some(arguments);

    // The list a kernel of the base reads, encoded before the call so no borrow of the
    // arguments outlives it: a kernel of the module takes them by their address instead.
    let (entries, count) = match arguments.as_mut() {
        Some(typed) => crate::ops::device::entries(&mut O::arguments(typed)),
        None => (Vec::new(), 0),
    };

    base::call(&key, (&raw mut arguments) as usize, &entries, count)
}

/// Declares an operator whose arguments are named fields of one kind each, in the order a
/// kernel of the base reads them: `read` (`&Tensor`), `write` (`&mut Tensor`), `output` (an
/// unbound `&mut Tensor` the kernel binds), `float` (`f32`) and `integer` (`usize`).
///
/// ```ignore
/// operator! {
///     /// `out = silu(x)`.
///     Silu, SiluArgs = "silu" { x: read, out: output }
/// }
/// ```
macro_rules! operator {
    (
        $(#[$meta:meta])*
        $op:ident, $args:ident = $name:literal {
            $($(#[$field_meta:meta])* $field:ident: $kind:ident),* $(,)?
        }
    ) => {
        $(#[$meta])*
        pub struct $op;

        #[doc = concat!("The arguments of [`", stringify!($op), "`].")]
        pub struct $args<'a> {
            $($(#[$field_meta])* pub $field: operator!(@type 'a, $kind),)*
        }

        impl crate::ops::core::Op for $op {
            const NAME: &'static str = $name;
            type Args<'a> = $args<'a>;

            fn arguments<'a>(arguments: &'a mut $args<'_>) -> Vec<$crate::ops::device::Arg<'a>> {
                vec![$(operator!(@arg $kind, arguments.$field)),*]
            }

            fn from_arguments<'a>(
                arguments: Vec<$crate::ops::device::Arg<'a>>,
            ) -> $crate::Result<$args<'a>> {
                let [$($field),*] = $crate::ops::core::listed(Self::NAME, arguments)?;
                Ok($args {
                    $($field: operator!(@from $kind, $field),)*
                })
            }
        }
    };

    (@type $lifetime:lifetime, read) => { &$lifetime $crate::tensor::Tensor };
    (@type $lifetime:lifetime, write) => { &$lifetime mut $crate::tensor::Tensor };
    (@type $lifetime:lifetime, output) => { &$lifetime mut $crate::tensor::Tensor };
    (@type $lifetime:lifetime, float) => { f32 };
    (@type $lifetime:lifetime, integer) => { usize };

    (@arg read, $value:expr) => { $crate::ops::device::Arg::Read($value) };
    (@arg write, $value:expr) => { $crate::ops::device::Arg::Write(&mut *$value) };
    (@arg output, $value:expr) => { $crate::ops::device::Arg::Output(&mut *$value) };
    (@arg float, $value:expr) => { $crate::ops::device::Arg::Float($value) };
    (@arg integer, $value:expr) => { $crate::ops::device::Arg::Integer($value) };

    (@from read, $value:ident) => { $value.read()? };
    (@from write, $value:ident) => { $value.write()? };
    (@from output, $value:ident) => { $value.output()? };
    (@from float, $value:ident) => { $value.float()? };
    (@from integer, $value:ident) => { $value.integer()? };
}

/// `into = x + into`.
pub struct Add;

pub struct AddArgs<'a> {
    pub x: &'a Tensor,
    pub into: &'a mut Tensor,
}

impl Op for Add {
    const NAME: &'static str = "scaled_add";
    type Args<'a> = AddArgs<'a>;

    fn arguments<'a>(arguments: &'a mut AddArgs<'_>) -> Vec<Arg<'a>> {
        vec![Arg::Read(arguments.x), Arg::Write(arguments.into)]
    }

    fn from_arguments<'a>(
        arguments: Vec<crate::ops::device::Arg<'a>>,
    ) -> crate::Result<AddArgs<'a>> {
        let [x, into] = crate::ops::core::listed(Self::NAME, arguments)?;
        Ok(AddArgs {
            x: x.read()?,
            into: into.write()?,
        })
    }
}

/// `out = [left, right]` along the last axis.
pub struct Cat;

pub struct CatArgs<'a> {
    pub left: &'a Tensor,
    pub right: &'a Tensor,
    pub out: &'a mut Tensor,
}

impl Op for Cat {
    const NAME: &'static str = "cat";
    type Args<'a> = CatArgs<'a>;

    fn arguments<'a>(arguments: &'a mut CatArgs<'_>) -> Vec<Arg<'a>> {
        vec![
            Arg::Read(arguments.left),
            Arg::Read(arguments.right),
            Arg::Write(arguments.out),
        ]
    }

    fn from_arguments<'a>(
        arguments: Vec<crate::ops::device::Arg<'a>>,
    ) -> crate::Result<CatArgs<'a>> {
        let [left, right, out] = crate::ops::core::listed(Self::NAME, arguments)?;
        Ok(CatArgs {
            left: left.read()?,
            right: right.read()?,
            out: out.write()?,
        })
    }
}

/// `out[i] = table[ids[i] - first]`, and zeros for an id outside the table's rows: the rows of
/// a vocabulary shard whose first id is `first` (zero for a whole table).
pub struct Embedding;

pub struct EmbeddingArgs<'a> {
    pub ids: &'a Tensor,
    pub table: &'a Tensor,
    /// The vocabulary id of the table's first row.
    pub first: usize,
    pub out: &'a mut Tensor,
}

impl Op for Embedding {
    const NAME: &'static str = "embedding";
    type Args<'a> = EmbeddingArgs<'a>;

    fn arguments<'a>(arguments: &'a mut EmbeddingArgs<'_>) -> Vec<Arg<'a>> {
        vec![
            Arg::Read(arguments.ids),
            Arg::Read(arguments.table),
            Arg::Integer(arguments.first),
            Arg::Write(arguments.out),
        ]
    }

    fn from_arguments<'a>(
        arguments: Vec<crate::ops::device::Arg<'a>>,
    ) -> crate::Result<EmbeddingArgs<'a>> {
        let [ids, table, first, out] = crate::ops::core::listed(Self::NAME, arguments)?;
        Ok(EmbeddingArgs {
            ids: ids.read()?,
            table: table.read()?,
            first: first.integer()?,
            out: out.write()?,
        })
    }
}

/// `out = x · weightᵀ`.
pub struct Gemm;

pub struct GemmArgs<'a> {
    pub x: &'a Tensor,
    pub weight: &'a Tensor,
    pub out: &'a mut Tensor,
}

impl Op for Gemm {
    const NAME: &'static str = "gemm";
    type Args<'a> = GemmArgs<'a>;

    /// A weight's element type selects the kernel: `gemm/bf16`, `gemm/f16`.
    fn key(arguments: &GemmArgs<'_>) -> String {
        arguments.weight.dtype().name().to_owned()
    }

    fn arguments<'a>(arguments: &'a mut GemmArgs<'_>) -> Vec<Arg<'a>> {
        vec![
            Arg::Read(arguments.x),
            Arg::Read(arguments.weight),
            Arg::Write(arguments.out),
        ]
    }

    fn from_arguments<'a>(
        arguments: Vec<crate::ops::device::Arg<'a>>,
    ) -> crate::Result<GemmArgs<'a>> {
        let [x, weight, out] = crate::ops::core::listed(Self::NAME, arguments)?;
        Ok(GemmArgs {
            x: x.read()?,
            weight: weight.read()?,
            out: out.write()?,
        })
    }
}

/// Block-scaled MXFP8 dense product: `out[:, g] = (codes[:, g] * a_scale[:, g]) · (weight[g] * w_scale[g])ᵀ`.
pub struct Mxfp8Gemm;

pub struct Mxfp8GemmArgs<'a> {
    pub codes: &'a Tensor,
    pub a_scale: &'a Tensor,
    pub weight: &'a Tensor,
    pub w_scale: &'a Tensor,
    pub groups: usize,
    pub out: &'a mut Tensor,
}

impl Op for Mxfp8Gemm {
    const NAME: &'static str = "mxfp8_gemm";
    type Args<'a> = Mxfp8GemmArgs<'a>;

    fn key(arguments: &Mxfp8GemmArgs<'_>) -> String {
        arguments.out.dtype().name().to_owned()
    }

    fn arguments<'a>(arguments: &'a mut Mxfp8GemmArgs<'_>) -> Vec<Arg<'a>> {
        vec![
            Arg::Read(arguments.codes),
            Arg::Read(arguments.a_scale),
            Arg::Read(arguments.weight),
            Arg::Read(arguments.w_scale),
            Arg::Integer(arguments.groups),
            Arg::Write(arguments.out),
        ]
    }

    fn from_arguments<'a>(
        arguments: Vec<crate::ops::device::Arg<'a>>,
    ) -> crate::Result<Mxfp8GemmArgs<'a>> {
        let [codes, a_scale, weight, w_scale, groups, out] =
            crate::ops::core::listed(Self::NAME, arguments)?;
        Ok(Mxfp8GemmArgs {
            codes: codes.read()?,
            a_scale: a_scale.read()?,
            weight: weight.read()?,
            w_scale: w_scale.read()?,
            groups: groups.integer()?,
            out: out.write()?,
        })
    }
}

/// `out[i] = x[indices[i]]` along the first axis.
pub struct IndexSelect;

pub struct IndexSelectArgs<'a> {
    pub x: &'a Tensor,
    pub indices: &'a Tensor,
    pub out: &'a mut Tensor,
}

impl Op for IndexSelect {
    const NAME: &'static str = "index_select";
    type Args<'a> = IndexSelectArgs<'a>;

    fn arguments<'a>(arguments: &'a mut IndexSelectArgs<'_>) -> Vec<Arg<'a>> {
        vec![
            Arg::Read(arguments.x),
            Arg::Read(arguments.indices),
            Arg::Write(arguments.out),
        ]
    }

    fn from_arguments<'a>(
        arguments: Vec<crate::ops::device::Arg<'a>>,
    ) -> crate::Result<IndexSelectArgs<'a>> {
        let [x, indices, out] = crate::ops::core::listed(Self::NAME, arguments)?;
        Ok(IndexSelectArgs {
            x: x.read()?,
            indices: indices.read()?,
            out: out.write()?,
        })
    }
}

/// Brings one tensor of a checkpoint onto the device as the model computes with it. The
/// kernel makes `loaded`; a kernel at a narrower key may give it another representation than
/// the checkpoint's, and the operators that read it resolve their kernels by its element type.
pub struct Load;

pub struct LoadArgs<'a> {
    /// The tensor as the checkpoint stores it.
    pub stored: &'a Tensor,
    /// An unbound tensor ([`Tensor::unbound`]) the kernel binds.
    pub loaded: &'a mut Tensor,
}

impl Op for Load {
    const NAME: &'static str = "load";
    type Args<'a> = LoadArgs<'a>;

    fn key(arguments: &LoadArgs<'_>) -> String {
        arguments.stored.dtype().name().to_owned()
    }

    fn arguments<'a>(arguments: &'a mut LoadArgs<'_>) -> Vec<Arg<'a>> {
        vec![Arg::Read(arguments.stored), Arg::Output(arguments.loaded)]
    }

    fn from_arguments<'a>(
        arguments: Vec<crate::ops::device::Arg<'a>>,
    ) -> crate::Result<LoadArgs<'a>> {
        let [stored, loaded] = crate::ops::core::listed(Self::NAME, arguments)?;
        Ok(LoadArgs {
            stored: stored.read()?,
            loaded: loaded.output()?,
        })
    }
}

/// Chooses each request's next token from its logits, under its sampling parameters and seed.
pub struct Sample;

pub struct SampleArgs<'a> {
    pub logits: &'a Tensor,
    /// Each request's temperature, top-p, top-k and seed, from its record.
    pub sampling: &'a Tensor,
    pub tokens: &'a mut Tensor,
}

impl Op for Sample {
    const NAME: &'static str = "sample";
    type Args<'a> = SampleArgs<'a>;

    fn arguments<'a>(arguments: &'a mut SampleArgs<'_>) -> Vec<Arg<'a>> {
        vec![
            Arg::Read(arguments.logits),
            Arg::Read(arguments.sampling),
            Arg::Write(arguments.tokens),
        ]
    }

    fn from_arguments<'a>(
        arguments: Vec<crate::ops::device::Arg<'a>>,
    ) -> crate::Result<SampleArgs<'a>> {
        let [logits, sampling, tokens] = crate::ops::core::listed(Self::NAME, arguments)?;
        Ok(SampleArgs {
            logits: logits.read()?,
            sampling: sampling.read()?,
            tokens: tokens.write()?,
        })
    }
}

/// A probe point on the device. When a probe attaches to a function that runs on the device,
/// the base inserts this call at the function's entry and exit as it captures the function.
/// The kernel writes one record into a slot of a ring of pinned host memory, which the base
/// reads after the step and hands to the probe with the call's span.
///
/// The built-in kernel writes the device's timer. A probe's package registers its own kernel
/// under the function's path (`range_marker/<function>`) to record something else of `tensors`.
pub struct RangeMarker;

pub struct RangeMarkerArgs<'a> {
    /// The function the point belongs to.
    pub function: &'a str,
    /// The tensors the function was called with or returned.
    pub tensors: &'a [&'a Tensor],
    pub record: &'a mut Tensor,
}

impl Op for RangeMarker {
    const NAME: &'static str = "range_marker";
    type Args<'a> = RangeMarkerArgs<'a>;

    fn key(arguments: &RangeMarkerArgs<'_>) -> String {
        arguments.function.to_owned()
    }

    fn arguments<'a>(arguments: &'a mut RangeMarkerArgs<'_>) -> Vec<Arg<'a>> {
        let mut list = vec![Arg::Text(arguments.function)];
        list.extend(arguments.tensors.iter().map(|tensor| Arg::Read(tensor)));
        list.push(Arg::Write(arguments.record));
        list
    }
}

/// `residual = x + residual`, then `out = rms_norm(residual) · weight`, or `· (1 + weight)` for
/// a weight stored zero-centred.
pub struct AddRmsNorm;

pub struct AddRmsNormArgs<'a> {
    pub x: &'a Tensor,
    pub residual: &'a mut Tensor,
    pub weight: &'a Tensor,
    pub eps: f32,
    /// Whether the weight is stored zero-centred, so a row is scaled by one plus it.
    pub centred: bool,
    pub out: &'a mut Tensor,
}

impl Op for AddRmsNorm {
    const NAME: &'static str = "add_rms_norm";
    type Args<'a> = AddRmsNormArgs<'a>;

    fn arguments<'a>(arguments: &'a mut AddRmsNormArgs<'_>) -> Vec<Arg<'a>> {
        vec![
            Arg::Read(arguments.x),
            Arg::Write(arguments.residual),
            Arg::Read(arguments.weight),
            Arg::Float(arguments.eps),
            Arg::Integer(usize::from(arguments.centred)),
            Arg::Write(arguments.out),
        ]
    }

    fn from_arguments<'a>(
        arguments: Vec<crate::ops::device::Arg<'a>>,
    ) -> crate::Result<AddRmsNormArgs<'a>> {
        let [x, residual, weight, eps, centred, out] =
            crate::ops::core::listed(Self::NAME, arguments)?;
        Ok(AddRmsNormArgs {
            x: x.read()?,
            residual: residual.write()?,
            weight: weight.read()?,
            eps: eps.float()?,
            centred: centred.integer()? != 0,
            out: out.write()?,
        })
    }
}

/// `out = rms_norm(x) · weight`, or `· (1 + weight)` for a weight stored zero-centred.
pub struct RmsNorm;

pub struct RmsNormArgs<'a> {
    pub x: &'a Tensor,
    pub weight: &'a Tensor,
    pub eps: f32,
    /// Whether the weight is stored zero-centred, so a row is scaled by one plus it.
    pub centred: bool,
    pub out: &'a mut Tensor,
}

impl Op for RmsNorm {
    const NAME: &'static str = "rms_norm";
    type Args<'a> = RmsNormArgs<'a>;

    fn arguments<'a>(arguments: &'a mut RmsNormArgs<'_>) -> Vec<Arg<'a>> {
        vec![
            Arg::Read(arguments.x),
            Arg::Read(arguments.weight),
            Arg::Float(arguments.eps),
            Arg::Integer(usize::from(arguments.centred)),
            Arg::Write(arguments.out),
        ]
    }

    fn from_arguments<'a>(
        arguments: Vec<crate::ops::device::Arg<'a>>,
    ) -> crate::Result<RmsNormArgs<'a>> {
        let [x, weight, eps, centred, out] = crate::ops::core::listed(Self::NAME, arguments)?;
        Ok(RmsNormArgs {
            x: x.read()?,
            weight: weight.read()?,
            eps: eps.float()?,
            centred: centred.integer()? != 0,
            out: out.write()?,
        })
    }
}

/// `out = silu(gate) · up`: vLLM's `SiluAndMul` over two projections.
pub struct SiluAndMul;

pub struct SiluAndMulArgs<'a> {
    pub gate: &'a Tensor,
    pub up: &'a Tensor,
    pub out: &'a mut Tensor,
}

impl Op for SiluAndMul {
    const NAME: &'static str = "silu_and_mul";
    type Args<'a> = SiluAndMulArgs<'a>;

    fn arguments<'a>(arguments: &'a mut SiluAndMulArgs<'_>) -> Vec<Arg<'a>> {
        vec![
            Arg::Read(arguments.gate),
            Arg::Read(arguments.up),
            Arg::Write(arguments.out),
        ]
    }

    fn from_arguments<'a>(
        arguments: Vec<crate::ops::device::Arg<'a>>,
    ) -> crate::Result<SiluAndMulArgs<'a>> {
        let [gate, up, out] = crate::ops::core::listed(Self::NAME, arguments)?;
        Ok(SiluAndMulArgs {
            gate: gate.read()?,
            up: up.read()?,
            out: out.write()?,
        })
    }
}

/// The inverse frequencies of a rotary embedding over `dim` channels of base `theta`:
/// `1 / theta^(2i / dim)`, FP32 `[dim / 2]`, computed in FP32 as transformers' default
/// embedding does.
pub struct InvFreq;

pub struct InvFreqArgs<'a> {
    pub theta: f32,
    pub dim: usize,
    /// An unbound tensor the kernel binds.
    pub out: &'a mut Tensor,
}

impl Op for InvFreq {
    const NAME: &'static str = "inv_freq";
    type Args<'a> = InvFreqArgs<'a>;

    fn arguments<'a>(arguments: &'a mut InvFreqArgs<'_>) -> Vec<Arg<'a>> {
        vec![
            Arg::Float(arguments.theta),
            Arg::Integer(arguments.dim),
            Arg::Output(arguments.out),
        ]
    }

    fn from_arguments<'a>(
        arguments: Vec<crate::ops::device::Arg<'a>>,
    ) -> crate::Result<InvFreqArgs<'a>> {
        let [theta, dim, out] = crate::ops::core::listed(Self::NAME, arguments)?;
        Ok(InvFreqArgs {
            theta: theta.float()?,
            dim: dim.integer()?,
            out: out.output()?,
        })
    }
}

/// The rotation factor tables of a batch's positions: `cos` and `sin`, FP32 `[tokens, dim / 2]`.
pub struct Rotary;

pub struct RotaryArgs<'a> {
    pub positions: &'a Tensor,
    pub inv_freq: &'a Tensor,
    pub cos: &'a mut Tensor,
    pub sin: &'a mut Tensor,
}

impl Op for Rotary {
    const NAME: &'static str = "rotary";
    type Args<'a> = RotaryArgs<'a>;

    fn arguments<'a>(arguments: &'a mut RotaryArgs<'_>) -> Vec<Arg<'a>> {
        vec![
            Arg::Read(arguments.positions),
            Arg::Read(arguments.inv_freq),
            Arg::Write(arguments.cos),
            Arg::Write(arguments.sin),
        ]
    }

    fn from_arguments<'a>(
        arguments: Vec<crate::ops::device::Arg<'a>>,
    ) -> crate::Result<RotaryArgs<'a>> {
        let [positions, inv_freq, cos, sin] = crate::ops::core::listed(Self::NAME, arguments)?;
        Ok(RotaryArgs {
            positions: positions.read()?,
            inv_freq: inv_freq.read()?,
            cos: cos.write()?,
            sin: sin.write()?,
        })
    }
}

/// Each head of `query` and `key`, `[tokens, heads, head_dim]`, normalized by RMS with its
/// weight and rotated by the factor tables, in place. Tables narrower than a head rotate its
/// leading channels alone (a partial rotary embedding).
pub struct QkNormRope;

pub struct QkNormRopeArgs<'a> {
    pub query: &'a mut Tensor,
    pub key: &'a mut Tensor,
    pub query_weight: &'a Tensor,
    pub key_weight: &'a Tensor,
    pub cos: &'a Tensor,
    pub sin: &'a Tensor,
    pub eps: f32,
    /// Whether the weights are stored zero-centred, so a head is scaled by one plus them.
    pub centred: bool,
}

impl Op for QkNormRope {
    const NAME: &'static str = "qk_norm_rope";
    type Args<'a> = QkNormRopeArgs<'a>;

    fn arguments<'a>(arguments: &'a mut QkNormRopeArgs<'_>) -> Vec<Arg<'a>> {
        vec![
            Arg::Write(arguments.query),
            Arg::Write(arguments.key),
            Arg::Read(arguments.query_weight),
            Arg::Read(arguments.key_weight),
            Arg::Read(arguments.cos),
            Arg::Read(arguments.sin),
            Arg::Float(arguments.eps),
            Arg::Integer(usize::from(arguments.centred)),
        ]
    }

    fn from_arguments<'a>(
        arguments: Vec<crate::ops::device::Arg<'a>>,
    ) -> crate::Result<QkNormRopeArgs<'a>> {
        let [query, key, query_weight, key_weight, cos, sin, eps, centred] =
            crate::ops::core::listed(Self::NAME, arguments)?;
        Ok(QkNormRopeArgs {
            query: query.write()?,
            key: key.write()?,
            query_weight: query_weight.read()?,
            key_weight: key_weight.read()?,
            cos: cos.read()?,
            sin: sin.read()?,
            eps: eps.float()?,
            centred: centred.integer()? != 0,
        })
    }
}

/// Causal attention of a step's queries over a request's keys and values: the ones earlier
/// steps wrote (`past`) and the ones this step writes (`present`), of which `key` and `value`
/// are written at the step's positions.
pub struct PagedAttention;

pub struct PagedAttentionArgs<'a> {
    /// `[tokens, heads, head_dim]`.
    pub query: &'a Tensor,
    /// `[tokens, kv_heads, head_dim]`.
    pub key: &'a Tensor,
    /// `[tokens, kv_heads, head_dim]`.
    pub value: &'a Tensor,
    pub past: &'a Tensor,
    pub present: &'a mut Tensor,
    /// Which of the context's layers these keys and values are.
    pub layer: usize,
    /// The softmax scale.
    pub scale: f32,
    /// The most keys a row reads: the context length the model was built for.
    pub max_kv_len: usize,
    /// `[tokens, heads, head_dim]`.
    pub out: &'a mut Tensor,
}

impl Op for PagedAttention {
    const NAME: &'static str = "paged_attention";
    type Args<'a> = PagedAttentionArgs<'a>;

    fn arguments<'a>(arguments: &'a mut PagedAttentionArgs<'_>) -> Vec<Arg<'a>> {
        vec![
            Arg::Read(arguments.query),
            Arg::Read(arguments.key),
            Arg::Read(arguments.value),
            Arg::Read(arguments.past),
            Arg::Write(arguments.present),
            Arg::Integer(arguments.layer),
            Arg::Float(arguments.scale),
            Arg::Integer(arguments.max_kv_len),
            Arg::Write(arguments.out),
        ]
    }

    fn from_arguments<'a>(
        arguments: Vec<crate::ops::device::Arg<'a>>,
    ) -> crate::Result<PagedAttentionArgs<'a>> {
        let [
            query,
            key,
            value,
            past,
            present,
            layer,
            scale,
            max_kv_len,
            out,
        ] = crate::ops::core::listed(Self::NAME, arguments)?;
        Ok(PagedAttentionArgs {
            query: query.read()?,
            key: key.read()?,
            value: value.read()?,
            past: past.read()?,
            present: present.write()?,
            layer: layer.integer()?,
            scale: scale.float()?,
            max_kv_len: max_kv_len.integer()?,
            out: out.write()?,
        })
    }
}

/// The logits of a head's projection over the vocabulary, FP32 `[rows, vocabulary]`:
/// `projected` holds `ranks` equal vocabulary shards side by side in each row (one whole shard
/// for a head of one rank), read back into vocabulary order with the columns beyond the
/// vocabulary (the padding of the last shard) dropped.
pub struct VocabUnpad;

pub struct VocabUnpadArgs<'a> {
    pub projected: &'a Tensor,
    pub vocabulary: usize,
    /// The shards side by side in a row of `projected`.
    pub ranks: usize,
    pub out: &'a mut Tensor,
}

impl Op for VocabUnpad {
    const NAME: &'static str = "vocab_unpad";
    type Args<'a> = VocabUnpadArgs<'a>;

    fn arguments<'a>(arguments: &'a mut VocabUnpadArgs<'_>) -> Vec<Arg<'a>> {
        vec![
            Arg::Read(arguments.projected),
            Arg::Integer(arguments.vocabulary),
            Arg::Integer(arguments.ranks),
            Arg::Write(arguments.out),
        ]
    }

    fn from_arguments<'a>(
        arguments: Vec<crate::ops::device::Arg<'a>>,
    ) -> crate::Result<VocabUnpadArgs<'a>> {
        let [projected, vocabulary, ranks, out] = crate::ops::core::listed(Self::NAME, arguments)?;
        Ok(VocabUnpadArgs {
            projected: projected.read()?,
            vocabulary: vocabulary.integer()?,
            ranks: ranks.integer()?,
            out: out.write()?,
        })
    }
}

/// `out = x` with its elements in row-major order.
pub struct Contiguous;

pub struct ContiguousArgs<'a> {
    pub x: &'a Tensor,
    /// An unbound tensor the kernel binds.
    pub out: &'a mut Tensor,
}

impl Op for Contiguous {
    const NAME: &'static str = "contiguous";
    type Args<'a> = ContiguousArgs<'a>;

    fn arguments<'a>(arguments: &'a mut ContiguousArgs<'_>) -> Vec<Arg<'a>> {
        vec![Arg::Read(arguments.x), Arg::Output(arguments.out)]
    }

    fn from_arguments<'a>(
        arguments: Vec<crate::ops::device::Arg<'a>>,
    ) -> crate::Result<ContiguousArgs<'a>> {
        let [x, out] = crate::ops::core::listed(Self::NAME, arguments)?;
        Ok(ContiguousArgs {
            x: x.read()?,
            out: out.output()?,
        })
    }
}

/// The activations [`ActAndMul`] applies: its `activation` argument.
pub mod activation {
    /// `x · sigmoid(x)`.
    pub const SILU: usize = 0;
    /// The exact GELU.
    pub const GELU: usize = 1;
    /// GELU's tanh approximation.
    pub const GELU_TANH: usize = 2;
    /// The logistic sigmoid.
    pub const SIGMOID: usize = 3;
}

/// `out = activation(gate) · value`; with `stepwise` the activation rounds to the operands' type
/// before the product, as a reference that computes the two in two steps does.
pub struct ActAndMul;

pub struct ActAndMulArgs<'a> {
    pub gate: &'a Tensor,
    pub value: &'a Tensor,
    /// One of [`activation`].
    pub activation: usize,
    /// `1` rounds after the activation, `0` once at the end.
    pub stepwise: usize,
    /// An unbound tensor the kernel binds, of `value`'s extents.
    pub out: &'a mut Tensor,
}

impl Op for ActAndMul {
    const NAME: &'static str = "act_and_mul";
    type Args<'a> = ActAndMulArgs<'a>;

    fn arguments<'a>(arguments: &'a mut ActAndMulArgs<'_>) -> Vec<Arg<'a>> {
        vec![
            Arg::Read(arguments.gate),
            Arg::Read(arguments.value),
            Arg::Integer(arguments.activation),
            Arg::Integer(arguments.stepwise),
            Arg::Output(arguments.out),
        ]
    }

    fn from_arguments<'a>(
        arguments: Vec<crate::ops::device::Arg<'a>>,
    ) -> crate::Result<ActAndMulArgs<'a>> {
        let [gate, value, activation, stepwise, out] =
            crate::ops::core::listed(Self::NAME, arguments)?;
        Ok(ActAndMulArgs {
            gate: gate.read()?,
            value: value.read()?,
            activation: activation.integer()?,
            stepwise: stepwise.integer()?,
            out: out.output()?,
        })
    }
}

/// `out = rms_norm(x) · weight · act(gate)` over each row of `x`, `act` SiLU or, with
/// `sigmoid`, the logistic sigmoid: the gated output norm of a gated delta network, one row a
/// value head.
pub struct GatedRmsNorm;

pub struct GatedRmsNormArgs<'a> {
    /// `[rows, width]`.
    pub x: &'a Tensor,
    /// `[rows, width]`: the gate of each row.
    pub gate: &'a Tensor,
    /// `[width]`.
    pub weight: &'a Tensor,
    pub eps: f32,
    pub sigmoid: bool,
    /// `[rows, width]` in `x`'s type.
    pub out: &'a mut Tensor,
}

impl Op for GatedRmsNorm {
    const NAME: &'static str = "gated_rms_norm";
    type Args<'a> = GatedRmsNormArgs<'a>;

    fn arguments<'a>(arguments: &'a mut GatedRmsNormArgs<'_>) -> Vec<Arg<'a>> {
        vec![
            Arg::Read(arguments.x),
            Arg::Read(arguments.gate),
            Arg::Read(arguments.weight),
            Arg::Float(arguments.eps),
            Arg::Integer(usize::from(arguments.sigmoid)),
            Arg::Write(arguments.out),
        ]
    }

    fn from_arguments<'a>(
        arguments: Vec<crate::ops::device::Arg<'a>>,
    ) -> crate::Result<GatedRmsNormArgs<'a>> {
        let [x, gate, weight, eps, sigmoid, out] = crate::ops::core::listed(Self::NAME, arguments)?;
        Ok(GatedRmsNormArgs {
            x: x.read()?,
            gate: gate.read()?,
            weight: weight.read()?,
            eps: eps.float()?,
            sigmoid: sigmoid.integer()? != 0,
            out: out.write()?,
        })
    }
}
