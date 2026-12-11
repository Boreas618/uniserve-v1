//! Operator and kernel mechanism: the interface between model/layer code and device kernels.
//!
//! An operator is a type implementing [`Op`] (a name, key specialization, and argument list). A
//! kernel is an implementation of [`Kernel<O>`] registered under `O::NAME[/key]`. Calling
//! [`call`] resolves the longest matching registration through the base and launches it. Any
//! crate declares operators (such as `layers`), and any package registers kernels for them.
//!
//! A query is what the base asks a package's kernels on the host, before it computes with them:
//! a type implementing [`Query`] (a target kernel path, query kind, typed arguments and a typed
//! answer), answered by [`Kernel::query`] on the registered kernel itself. An answer is computed
//! from its arguments, the device's properties and the kernel's own configuration, launching
//! nothing and lending no tensor.

use serde::Serialize;
use serde::de::DeserializeOwned;

use crate::abi::Argument;
use crate::interface::{Access, Interface, output, unknown};
use crate::tensor::Tensor;
use crate::{Result, abi, base};

/// An argument of a kernel launch or operator call.
///
/// A tensor the kernel writes is passed by `&mut`, so the base enforces `Access::Write` on
/// writable handles and refuses writes to read-only tensors (weights, `past` contexts,
/// published tensors).
///
/// A number is an integer or a floating value, each wide enough for every value of its kind (any
/// `u64` and any `i64`, any `f64`): a launch converts it to the type the kernel's parameter
/// declares, refusing an integer the parameter's range does not hold, and rounding a floating
/// value to a single-precision parameter.
#[derive(Debug)]
pub enum Arg<'a> {
    Read(&'a Tensor),
    Write(&'a mut Tensor),
    /// A tensor the kernel may overwrite as scratch: an input the call consumes, whose content
    /// after it is no part of its result ([`crate::abi::Argument::Clobber`]).
    Clobber(&'a mut Tensor),
    Float(f64),
    Integer(i128),
    /// A tensor the kernel creates and binds into this unbound handle.
    Output(&'a mut Tensor),
    /// A UTF-8 string parameter (for example a block name or shape specification).
    Text(&'a str),
    /// The handle of an object of another interface than a tensor's that the kernel reads, such
    /// as the checkpoint a `load` kernel reads ([`crate::abi::Argument::Borrow`]).
    Borrow(u32),
}

impl<'a> From<&'a Tensor> for Arg<'a> {
    fn from(tensor: &'a Tensor) -> Self {
        Self::Read(tensor)
    }
}

impl<'a> From<&'a mut Tensor> for Arg<'a> {
    fn from(tensor: &'a mut Tensor) -> Self {
        Self::Write(tensor)
    }
}

/// A floating value is an argument of its value.
macro_rules! floating_arguments {
    ($($floating:ty),*) => {
        $(impl From<$floating> for Arg<'_> {
            fn from(value: $floating) -> Self {
                Self::Float(f64::from(value))
            }
        })*
    };
}

floating_arguments!(f32, f64);

/// An integer is an argument of its value; a `usize` and an `isize` are at most 64 bits wide.
macro_rules! integer_arguments {
    ($($integer:ty),*) => {
        $(impl From<$integer> for Arg<'_> {
            fn from(value: $integer) -> Self {
                Self::Integer(value as i128)
            }
        })*
    };
}

integer_arguments!(u8, u16, u32, u64, usize, i8, i16, i32, i64, isize);

impl From<bool> for Arg<'_> {
    fn from(value: bool) -> Self {
        Self::Integer(i128::from(value))
    }
}

/// An integer type an [`Arg::Integer`] reads as ([`Arg::integer`]).
pub trait Integer: TryFrom<i128> {
    /// Type name reported in range-check refusal messages.
    const NAME: &'static str;
}

macro_rules! integer_targets {
    ($($integer:ty),*) => {
        $(impl Integer for $integer {
            const NAME: &'static str = stringify!($integer);
        })*
    };
}

integer_targets!(
    u8, u16, u32, u64, u128, usize, i8, i16, i32, i64, i128, isize
);

/// A floating type an [`Arg::Float`] reads as ([`Arg::float`]).
pub trait Floating: Sized {
    /// `value` in this type, rounded to nearest where it is narrower.
    fn of(value: f64) -> Self;
}

impl Floating for f32 {
    fn of(value: f64) -> Self {
        value as f32
    }
}

impl Floating for f64 {
    fn of(value: f64) -> Self {
        value
    }
}

impl<'a> Arg<'a> {
    /// A tensor read that may be unbound ([`Tensor::unbound`], such as a field the base lends
    /// none of): the tensor, or the integer 0 for an unbound one, which names no handle the base
    /// could borrow. [`Arg::bound`] reads it back.
    pub fn read_bound(tensor: &'a Tensor) -> Self {
        match tensor.handle() {
            0 => Self::Integer(0),
            _ => Self::Read(tensor),
        }
    }

    /// A tensor written that the caller may lend none of: the tensor, or the integer 0 for
    /// none, which names no handle. [`Arg::bound_mut`] reads it back.
    pub fn write_bound(tensor: Option<&'a mut Tensor>) -> Self {
        match tensor {
            Some(tensor) => Self::Write(tensor),
            None => Self::Integer(0),
        }
    }
}

/// The unbound tensor an [`Arg::read_bound`] of an unbound one reads back as.
static UNBOUND: std::sync::LazyLock<Tensor> = std::sync::LazyLock::new(Tensor::unbound);

/// Typed extraction from a cross-instance [`Arg`] list (`Op::from_arguments`).
impl<'a> Arg<'a> {
    /// The tensor an [`Arg::read_bound`] names: the tensor read, or an unbound one for the
    /// integer 0.
    pub fn bound(self) -> Result<&'a Tensor> {
        match self {
            Self::Integer(0) => Ok(&UNBOUND),
            other => other.read(),
        }
    }

    /// The tensor an [`Arg::write_bound`] names: the tensor written, or `None` for the integer 0.
    pub fn bound_mut(self) -> Result<Option<&'a mut Tensor>> {
        match self {
            Self::Integer(0) => Ok(None),
            other => other.write().map(Some),
        }
    }

    /// The tensor an [`Arg::Read`] names.
    pub fn read(self) -> Result<&'a Tensor> {
        match self {
            Self::Read(tensor) => Ok(tensor),
            other => Err(expected_arg("a tensor read", &other)),
        }
    }

    /// The tensor an [`Arg::Write`] names.
    pub fn write(self) -> Result<&'a mut Tensor> {
        match self {
            Self::Write(tensor) => Ok(tensor),
            other => Err(expected_arg("a tensor written", &other)),
        }
    }

    /// The tensor an [`Arg::Clobber`] names.
    pub fn clobbered(self) -> Result<&'a mut Tensor> {
        match self {
            Self::Clobber(tensor) => Ok(tensor),
            other => Err(expected_arg("a tensor clobbered", &other)),
        }
    }

    /// The unbound tensor an [`Arg::Output`] names.
    pub fn output(self) -> Result<&'a mut Tensor> {
        match self {
            Self::Output(tensor) => Ok(tensor),
            other => Err(expected_arg("a tensor made", &other)),
        }
    }

    /// The value of an [`Arg::Float`] in the floating type `T` takes it in.
    pub fn float<T: Floating>(self) -> Result<T> {
        match self {
            Self::Float(value) => Ok(T::of(value)),
            other => Err(expected_arg("a float", &other)),
        }
    }

    /// The value of an [`Arg::Integer`] in the integer type `T` takes it in.
    ///
    /// # Errors
    ///
    /// Another argument, or an integer `T`'s range does not hold.
    pub fn integer<T: Integer>(self) -> Result<T> {
        match self {
            Self::Integer(value) => T::try_from(value).map_err(|_| {
                crate::Error::new(format!(
                    "an operator's argument list holds the integer {value}, beyond the range of \
                     the {} its arguments take",
                    T::NAME
                ))
            }),
            other => Err(expected_arg("an integer", &other)),
        }
    }

    /// The text of an [`Arg::Text`].
    pub fn text(self) -> Result<&'a str> {
        match self {
            Self::Text(text) => Ok(text),
            other => Err(expected_arg("a text", &other)),
        }
    }

    /// The handle of an [`Arg::Borrow`].
    pub fn borrow(self) -> Result<u32> {
        match self {
            Self::Borrow(handle) => Ok(handle),
            other => Err(expected_arg("an object read", &other)),
        }
    }
}

fn expected_arg(expected: &str, argument: &Arg<'_>) -> crate::Error {
    crate::Error::new(format!(
        "an operator's argument list holds {argument:?} where its arguments take {expected}"
    ))
}

/// Builds a mutable argument slice for [`crate::compute::launch`].
#[macro_export]
macro_rules! args {
    ($($argument:expr),* $(,)?) => {
        &mut [$($crate::compute::Arg::from($argument)),*]
    };
}

/// Encodes an argument slice into the [`crate::abi::ArgEntry`] wire layout used by `base::call`.
pub fn entries(arguments: &mut [Arg<'_>]) -> (Vec<u8>, usize) {
    use crate::abi::ArgKind;
    #[cfg(target_arch = "wasm32")]
    use crate::abi::pack;

    let mut bytes = Vec::with_capacity(arguments.len() * crate::abi::ARG_ENTRY);
    for argument in arguments.iter_mut() {
        // An entry's value is 128 bits wide: an integer's two's complement, or the low word alone
        // for every other kind.
        let (kind, value): (ArgKind, u128) = match argument {
            Arg::Read(tensor) => (ArgKind::Read, u128::from(tensor.id)),
            Arg::Write(tensor) => (ArgKind::Write, u128::from(tensor.id)),
            Arg::Clobber(tensor) => (ArgKind::Clobber, u128::from(tensor.id)),
            Arg::Borrow(handle) => (ArgKind::Borrow, u128::from(*handle)),
            Arg::Float(value) => (ArgKind::Float, u128::from(value.to_bits())),
            Arg::Integer(value) => (ArgKind::Integer, *value as u128),
            // The base writes the created handle directly into the unbound tensor's handle slot.
            Arg::Output(tensor) => (ArgKind::Output, (&raw mut tensor.id) as usize as u128),
            #[cfg(target_arch = "wasm32")]
            Arg::Text(text) => (
                ArgKind::Text,
                u128::from(pack(text.as_ptr() as usize as u32, text.len() as u32)),
            ),
            #[cfg(not(target_arch = "wasm32"))]
            Arg::Text(text) => (ArgKind::Text, text.as_ptr() as usize as u128),
        };
        let second: u32 = match argument {
            #[cfg(not(target_arch = "wasm32"))]
            Arg::Text(text) => text.len() as u32,
            _ => 0,
        };
        bytes.extend_from_slice(&(kind as u32).to_le_bytes());
        bytes.extend_from_slice(&second.to_le_bytes());
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    (bytes, arguments.len())
}

/// An operator resolved by key to a registered [`Kernel`].
pub trait Op: 'static {
    /// The operator's name, the first segment of its kernels' keys.
    const NAME: &'static str;

    /// What a call passes: tensors read by `&`, tensors written by `&mut`, and scalars.
    type Args<'a>;

    /// The path under [`Self::NAME`] that one call resolves its kernel at (for example
    /// `"bf16"` or `"dummy/bf16"`). Empty resolves at `Self::NAME` directly.
    fn key(_arguments: &Self::Args<'_>) -> String {
        String::new()
    }

    /// Flat argument list crossing module boundaries when the resolved kernel lives in another
    /// WebAssembly instance (e.g. a deployment kernel covering a built-in model call).
    fn arguments<'a>(arguments: &'a mut Self::Args<'_>) -> Vec<Arg<'a>>;

    /// Reconstructs typed arguments from a cross-instance argument list.
    fn from_arguments<'a>(arguments: Vec<Arg<'a>>) -> Result<Self::Args<'a>> {
        let _ = arguments;
        Err(crate::Error::new(format!(
            "`{}` is not computed from an argument list",
            Self::NAME
        )))
    }

    /// Optional custom cross-instance encoding for operators whose arguments contain non-tensor
    /// handles or `Option<Tensor>` outputs (such as [`crate::checkpoint::Load`]).
    ///
    /// `cross_outputs` and `cross_texts` live on [`call`]'s stack frame for the duration of
    /// `base::call`, so `Arg::Output` and `Arg::Text` entries referencing them remain valid.
    fn encode_cross(
        arguments: &mut Self::Args<'_>,
        cross_outputs: &mut Vec<Tensor>,
        cross_texts: &mut Vec<String>,
    ) -> (Vec<u8>, usize) {
        let _ = (cross_outputs, cross_texts);
        entries(&mut Self::arguments(arguments))
    }

    /// Binds handles written into `cross_outputs` back into `arguments` after a cross-instance
    /// call. Only called when method 0 (same-instance) did not consume `arguments`.
    fn apply_cross_outputs(_arguments: &mut Self::Args<'_>, _cross_outputs: Vec<Tensor>) {}

    /// Dispatches a cross-instance `Kernel::launch_arguments` call. Operators with custom
    /// [`Self::encode_cross`] override this to reconstruct their arguments directly from `listed`.
    fn launch_listed(kernel: &dyn Kernel<Self>, listed: &[Argument]) -> Result<Vec<u32>>
    where
        Self: Sized,
    {
        default_launch_listed(kernel, listed)
    }
}

/// The operators whose kernels compute the base's own accounts on the device: a step's inputs
/// and cache slots from the requests' progress ([`crate::progress::PrepareInputs`]), the commit
/// of a step's results into that progress ([`crate::progress::Commit`]), the moves of the
/// entries a commit compacts ([`crate::progress::CompactEntries`]), the writes of the quantized
/// drafts a commit keeps ([`crate::progress::CommitEntries`]) and the copies that settle a
/// request slot's recurrent-state ring into its live block ([`crate::context::CopyPages`]).
///
/// The base lends these kernels every request slot's progress and the whole arena writable, so
/// what they compute is trusted as the base's own: only the built-in packages' module registers
/// a kernel at one of these paths, once, and no registration covers it, at the path or below it.
pub const RESERVED: [&str; 5] = [
    abi::OP_PREPARE_INPUTS,
    abi::OP_COMMIT,
    abi::OP_COMPACT_ENTRIES,
    abi::OP_COMMIT_ENTRIES,
    abi::OP_COPY_PAGES,
];

/// The operator of [`RESERVED`] whose kernels' paths hold `key` (the operator's name, or a path
/// below it), or `None` for a key of another operator.
pub fn reserved(key: &str) -> Option<&'static str> {
    RESERVED.into_iter().find(|operator| {
        key.strip_prefix(operator)
            .is_some_and(|below| below.is_empty() || below.starts_with('/'))
    })
}

/// Checks and unpacks `N` arguments from a cross-instance [`Op::from_arguments`] list.
pub fn listed<'a, const N: usize>(operator: &str, arguments: Vec<Arg<'a>>) -> Result<[Arg<'a>; N]> {
    let count = arguments.len();
    arguments.try_into().map_err(|_| {
        crate::Error::new(format!(
            "`{operator}` takes {N} arguments, and the list holds {count}"
        ))
    })
}

/// An implementation of operator `O`.
pub trait Kernel<O: Op>: 'static {
    /// Computes the operator on `arguments`.
    fn launch(&self, arguments: O::Args<'_>) -> Result<()>;

    /// Answers a host-side static query (`kind`, encoded `input`) about this kernel without
    /// launching device work, returning `Ok(None)` when this kernel does not answer `kind`.
    fn query(&self, _kind: &str, _input: &[u8]) -> Result<Option<Vec<u8>>> {
        Ok(None)
    }
}

crate::interface::define_interface_methods! {
    /// Wire interface name and compile-time method ordinals for [`Kernel`].
    pub mod methods {
        name = "Kernel";
        LAUNCH => "launch" (Access::Read),
        LAUNCH_ARGUMENTS => "launch_arguments" (Access::Read),
        QUERY => "query" (Access::Read),
    }
}

impl<O: Op> Interface for dyn Kernel<O> {
    const NAME: &'static str = methods::NAME;
    const METHODS: &'static [&'static str] = methods::METHODS;
    const ACCESS: &'static [Access] = methods::ACCESS;

    fn dispatch(kernel: &mut Self, method: u32, input: &[u8]) -> Result<Vec<u8>> {
        match method {
            methods::LAUNCH => {
                let typed: u64 = abi::decode(input)?;

                // SAFETY: `typed` is the stack address of `Option<O::Args>` held alive across
                // `base::call` in the same instance, resolved to this `Kernel<O>` registration,
                // and consumed exactly once.
                let arguments = unsafe { (*(typed as usize as *mut Option<O::Args<'_>>)).take() };
                let arguments = arguments
                    .ok_or_else(|| crate::Error::new("a call's arguments were taken twice"))?;

                kernel.launch(arguments)?;
                output(&())
            }
            methods::LAUNCH_ARGUMENTS => {
                let listed: Vec<Argument> = abi::decode(input)?;
                let made = O::launch_listed(&*kernel, &listed)?;
                output(&made)
            }
            methods::QUERY => {
                let (kind, payload): (String, Vec<u8>) = abi::decode(input)?;
                output(&kernel.query(&kind, &payload)?)
            }
            _ => Err(unknown(Self::NAME, method)),
        }
    }
}

/// Default implementation of cross-instance `launch_arguments` via [`Op::from_arguments`].
fn default_launch_listed<O: Op>(kernel: &dyn Kernel<O>, listed: &[Argument]) -> Result<Vec<u32>> {
    use std::mem::ManuallyDrop;

    // Wrap every borrowed and output tensor in `ManuallyDrop` so borrowed Read/Write handles from
    // the calling instance are NEVER released when this cross-instance helper returns.
    let mut tensors: Vec<ManuallyDrop<Tensor>> = listed
        .iter()
        .filter_map(|argument| match argument {
            Argument::Read(handle) | Argument::Write(handle) | Argument::Clobber(handle) => {
                Some(ManuallyDrop::new(Tensor::from_handle(*handle)))
            }
            Argument::Output => Some(ManuallyDrop::new(Tensor::unbound())),
            Argument::Float(_) | Argument::Integer(_) | Argument::Text(_) | Argument::Borrow(_) => {
                None
            }
        })
        .collect();

    let launched = {
        let mut held = tensors.iter_mut();
        let mut arguments = Vec::with_capacity(listed.len());
        for argument in listed {
            arguments.push(match argument {
                Argument::Float(value) => Arg::Float(*value),
                Argument::Integer(value) => Arg::Integer(*value),
                Argument::Text(text) => Arg::Text(text),
                Argument::Borrow(handle) => Arg::Borrow(*handle),
                tensor => {
                    let held = held
                        .next()
                        .ok_or_else(|| crate::Error::new("an argument list lost a tensor"))?;
                    match tensor {
                        Argument::Read(_) => Arg::Read(held),
                        Argument::Write(_) => Arg::Write(held),
                        Argument::Clobber(_) => Arg::Clobber(held),
                        _ => Arg::Output(held),
                    }
                }
            });
        }
        O::from_arguments(arguments).and_then(|typed| kernel.launch(typed))
    };

    // On success, transfer created output handles to the caller; on error, release any newly
    // created output handles without touching borrowed Read/Write handles.
    let mut made = Vec::new();
    for (argument, tensor) in listed
        .iter()
        .filter(|argument| {
            matches!(
                argument,
                Argument::Read(_) | Argument::Write(_) | Argument::Clobber(_) | Argument::Output
            )
        })
        .zip(tensors)
    {
        if *argument == Argument::Output {
            if launched.is_ok() {
                made.push(tensor.handle());
            } else {
                drop(ManuallyDrop::into_inner(tensor));
            }
        }
    }
    launched.map(|()| made)
}

/// Calls operator `O`: resolves `O::NAME[/O::key]` to the longest matching registered [`Kernel`]
/// and launches it.
///
/// # Errors
///
/// Fails when no registered kernel covers the resolved key, or when the kernel fails.
pub fn call<O: Op>(arguments: O::Args<'_>) -> Result<()> {
    let key = match O::key(&arguments).as_str() {
        "" => O::NAME.to_owned(),
        path => format!("{}/{path}", O::NAME),
    };
    let mut arguments = Some(arguments);
    let mut cross_outputs = Vec::new();
    let mut cross_texts = Vec::new();

    let (entries, count) = match arguments.as_mut() {
        Some(typed) => O::encode_cross(typed, &mut cross_outputs, &mut cross_texts),
        None => (Vec::new(), 0),
    };

    base::call(&key, (&raw mut arguments) as usize, &entries, count)?;
    drop(cross_texts);

    // If method 0 (same-instance) ran, it consumed `arguments`. Otherwise cross-instance method 1
    // ran and populated `cross_outputs`.
    if let Some(typed) = arguments.as_mut() {
        O::apply_cross_outputs(typed, cross_outputs);
    }

    Ok(())
}

/// A question the base asks on the host about a registered kernel, such as whether a cache writer
/// keeps a verification's drafts ([`crate::progress::KeptEntries`]). The base resolves the kernel
/// registered at the longest covering path for [`Self::KERNEL`] and calls [`Kernel::query`] with
/// [`Self::NAME`].
pub trait Query: 'static {
    /// The operator kernel path prefix that answers this query (for example `"kv_write"`).
    const KERNEL: &'static str;

    /// The query kind passed to [`Kernel::query`].
    const NAME: &'static str;

    /// What the base asks with: plain values, no tensor.
    type Args: Serialize + DeserializeOwned;

    /// What the kernel replies.
    type Answer: Serialize + DeserializeOwned;
}

/// Decodes `input` as `Q::Args`, runs `answer`, and encodes the reply when `kind == Q::NAME`;
/// returns `Ok(None)` for any other query kind.
pub fn answer_query<Q: Query>(
    kind: &str,
    input: &[u8],
    answer: impl FnOnce(Q::Args) -> Result<Q::Answer>,
) -> Result<Option<Vec<u8>>> {
    if kind != Q::NAME {
        return Ok(None);
    }
    let arguments: Q::Args = abi::decode(input)?;
    let reply = answer(arguments)?;
    Ok(Some(abi::encode(&reply)?))
}
