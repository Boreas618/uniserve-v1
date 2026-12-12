//! The byte layout at the module boundary: how the base and a package's module call each other.
//!
//! A deployment builds into one WebAssembly module (wasm32), layered over the precompiled
//! `hlse-builtins` module. The base instantiates each module, runs its `main` ([`MAIN`]),
//! seals the registry, and from then on the two sides call each other through the boundary
//! functions below and nothing else.
//!
//! # Values
//!
//! - **Handles.** Every base object a package names (a tensor, a checkpoint, a compiled module, a
//!   graph, a queue, a time series, a span, a service of the base) crosses as a `u32` handle of
//!   the instance's own handle table (`hlse_core::Handles`): the number of the table's slot
//!   (from 1) and the slot's generation. A handle names the bytes of its object it was lent with,
//!   the access its holder has, and its term: a handle lent for a call ends when the call
//!   returns, one the instance made or was lent when it started ([`STARTUP`]) when it releases
//!   it or ends. A handle whose term ended is refused as expired, and `0` names nothing.
//! - **Bytes.** Buffers cross linear memory allocated by [`ALLOC`] and freed by [`FREE`], packed
//!   as `(pointer << 32) | length` ([`pack`]).
//! - **Messages.** Arguments and results of interface calls ([`INVOKE`] and [`OBJECT`]) are
//!   [`postcard`] messages of `(args...)` and `Result<T, String>`.
//! - **Status.** A boundary function that may fail returns an `i32` status ([`OK`] or [`FAILED`])
//!   or a negative `i64`; the failure text is then read via `error`.

use crate::{Error, Result};
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};

/// The module the base's functions are imported from.
pub const IMPORTS: &str = "hlse";

/// The export that allocates `len` bytes in the module's memory: `(len: i32) -> i32`.
pub const ALLOC: &str = "hlse_alloc";

/// The export that frees what [`ALLOC`] allocated: `(pointer: i32, len: i32)`.
pub const FREE: &str = "hlse_free";

/// The export that calls a method of a registered package implementation:
/// `(dispatch: i32, entry: i32, method: i32, pointer: i32, len: i32) -> i64`, the result's
/// message packed ([`pack`]).
pub const INVOKE: &str = "hlse_invoke";

/// Fast-path variant of [`INVOKE`] that collapses 1-byte `Ok(())` replies to `0` inside the
/// module so the host skips a re-entrant [`FREE`] crossing on unit-returning calls.
pub const INVOKE_FAST: &str = "hlse_invoke_fast";

/// Intra-instance `Kernel::launch(typed)` fast-path export: `(dispatch: i32, entry: i32,
/// typed: i32) -> i64`, encoding the typed argument handle inside guest memory and collapsing
/// `Ok(())` to `0`.
pub const LAUNCH: &str = "hlse_launch";

/// The import that calls a method of a registered native base object by handle:
/// `(handle: u32, interface: u32, interface_len: u32, method: u32, input: u32, len: u32) -> i64`.
pub const OBJECT: &str = "object";

/// The import that names the service of an interface the base lent the instance when it started
/// (the device, the clock, the scheduler's queue), which the instance holds until it ends, as a
/// Zircon process takes the handles it was started with (`zx_take_startup_handle`):
/// `(interface: u32, interface_len: u32) -> i64`, the handle, or [`FAILED`] when the base lent
/// the instance none.
pub const STARTUP: &str = "startup";

/// The import that calls a method of the implementation of an interface mounted at the path
/// that covers a key, a decision a composing package lends on to a child path:
/// `(interface: u32, interface_len: u32, key: u32, key_len: u32, method: u32, input: u32,
/// len: u32) -> i64`, the reply's value packed ([`pack`]) or [`FAILED`].
pub const INVOKE_MOUNTED: &str = "invoke_mounted";

/// The deployment's `main`, which the base runs once in each instance: `(argc: i32, argv: i32)
/// -> i32`.
pub const MAIN: &str = "main";

/// A base function succeeded.
pub const OK: i32 = 0;

/// A base function failed; the import `error` returns why.
pub const FAILED: i32 = -1;

/// Severity of a log record emitted by a package through [`crate::base::log`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Level {
    Error = 1,
    Warn = 2,
    Info = 3,
    Debug = 4,
    Trace = 5,
}

impl Level {
    /// Decodes a wire severity code passed across the module boundary.
    pub const fn from_wire(level: u32) -> Option<Self> {
        match level {
            1 => Some(Self::Error),
            2 => Some(Self::Warn),
            3 => Some(Self::Info),
            4 => Some(Self::Debug),
            5 => Some(Self::Trace),
            _ => None,
        }
    }
}

/// One argument of an operator call or kernel launch: decoded from [`ArgEntry`] or serialized
/// across a cross-instance `Kernel::launch_arguments` / `Module::launch` call.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum Argument {
    /// A tensor the kernel reads (`Access::Read`).
    Read(u32),
    /// A tensor the kernel writes (`Access::Write`).
    Write(u32),
    /// A tensor the kernel may overwrite as scratch (`Access::Write`): an input it consumes, whose
    /// content after the call is no part of the call's result, so two kernels of the call agree
    /// whatever each leaves there.
    Clobber(u32),
    /// An object of another interface than a tensor's that the kernel reads (`Access::Read`),
    /// such as the checkpoint a `load` kernel reads: lent on to a kernel of another instance for
    /// its call like a tensor.
    Borrow(u32),
    /// A floating value, which a launch converts to its parameter's floating type.
    Float(f64),
    /// An integer, which a launch passes to a parameter whose range holds it.
    Integer(i128),
    /// A tensor the kernel makes: the kernel returns its handle, in output order.
    Output,
    Text(String),
}

/// The methods of [`crate::allocator::Allocator`] by the index the base dispatches them at: their
/// declaration order, generated from `#[interface]` on `Allocator`.
pub mod allocator {
    use crate::allocator::Allocator;

    /// [`crate::allocator::Allocator::allocate`].
    pub const ALLOCATE: u32 = <dyn Allocator>::ALLOCATE;
    /// [`crate::allocator::Allocator::deallocate`].
    pub const DEALLOCATE: u32 = <dyn Allocator>::DEALLOCATE;
    /// [`crate::allocator::Allocator::migrate`].
    pub const MIGRATE: u32 = <dyn Allocator>::MIGRATE;
    /// [`crate::allocator::Allocator::room`].
    pub const ROOM: u32 = <dyn Allocator>::ROOM;
    /// [`crate::allocator::Allocator::fix`].
    pub const FIX: u32 = <dyn Allocator>::FIX;
    /// [`crate::allocator::Allocator::vacancy`].
    pub const VACANCY: u32 = <dyn Allocator>::VACANCY;
    /// [`crate::allocator::Allocator::holds`].
    pub const HOLDS: u32 = <dyn Allocator>::HOLDS;
    /// [`crate::Checkpointable::save`].
    pub const SAVE: u32 = <dyn Allocator>::SAVE;
    /// [`crate::Checkpointable::restore`].
    pub const RESTORE: u32 = <dyn Allocator>::RESTORE;
}

/// The function a registration names to dispatch the base's calls to its implementation in wasm32:
/// `entry` is the implementation, `method` the method's index in the interface's declaration
/// order, and `input` the message of its arguments, which the function frees. Returns the
/// packed reply message ([`pack`]).
#[cfg(target_arch = "wasm32")]
pub type Dispatch = extern "C" fn(entry: usize, method: u32, input: usize, len: usize) -> u64;

/// `pointer` and `len` as one `u64`, the pointer in the high half.
pub fn pack(pointer: u32, len: u32) -> u64 {
    (u64::from(pointer) << 32) | u64::from(len)
}

/// The pointer and the length [`pack`] joined.
pub fn unpack(packed: u64) -> (u32, u32) {
    ((packed >> 32) as u32, packed as u32)
}

/// The message of `value`.
///
/// # Errors
///
/// A value postcard cannot encode.
pub fn encode<T: Serialize + ?Sized>(value: &T) -> Result<Vec<u8>> {
    postcard::to_allocvec(value).map_err(|error| Error::new(format!("encoding a message: {error}")))
}

/// The value of the message `bytes`.
///
/// # Errors
///
/// Bytes that are not the message of a `T`.
pub fn decode<T: DeserializeOwned>(bytes: &[u8]) -> Result<T> {
    postcard::from_bytes(bytes).map_err(|error| Error::new(format!("decoding a message: {error}")))
}

/// The kind of an operator call's argument, the first field of its [`ArgEntry`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum ArgKind {
    /// A tensor the kernel reads: the value is its handle.
    Read = 0,
    /// A tensor the kernel writes: the value is its handle.
    Write = 1,
    /// An `f64`: the value holds its bits.
    Float = 2,
    /// An integer: the value holds its 128-bit two's complement.
    Integer = 3,
    /// A tensor the kernel makes: the value is the address of the `u32` in the module's memory
    /// the base writes the new tensor's handle to.
    Output = 4,
    /// A string: the value is its pointer and length, packed ([`pack`]).
    Text = 5,
    /// An object of another interface than a tensor's that the kernel reads: the value is its
    /// handle.
    Borrow = 6,
    /// A tensor the kernel may overwrite as scratch ([`Argument::Clobber`]): the value is its
    /// handle.
    Clobber = 7,
}

impl ArgKind {
    /// The kind `value` encodes.
    pub fn of(value: u32) -> Option<Self> {
        Some(match value {
            0 => Self::Read,
            1 => Self::Write,
            2 => Self::Float,
            3 => Self::Integer,
            4 => Self::Output,
            5 => Self::Text,
            6 => Self::Borrow,
            7 => Self::Clobber,
            _ => return None,
        })
    }
}

/// One argument of an operator call as the import `call` lists it: 24 bytes, little-endian.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct ArgEntry {
    /// An [`ArgKind`].
    pub kind: u32,
    /// Zero.
    pub reserved: u32,
    /// The argument, as its kind states, as the low and the high word of a 128-bit value: an
    /// integer's two's complement, so any `u64` and any `i64` travels whole, and the low word
    /// alone for every other kind.
    pub value: [u64; 2],
}

/// The ABI identity of this SDK: the SHA-256 of the tokens of its sources and its macros', and
/// of the items of `hlse-core` they reach (`build.rs`, `hlse_identity`), as 64 lowercase
/// hexadecimal digits. It changes with every token the crate compiles from, its reached core
/// items' included, and with none of its comments, documentation, formatting, lint settings or
/// tests. Every module carries the identity of the SDK it was built against in its
/// [`IDENTITY_SECTION`], and a base instantiates only modules of its own identity, so a module of
/// another SDK's encodings is refused by name instead of misread.
pub const IDENTITY: &str = env!("HLSE_ABI");

/// The custom section of a module that holds the [`IDENTITY`] of the SDK it was built against.
pub const IDENTITY_SECTION: &str = "hlse_abi";

/// The identity's bytes, which the module's [`IDENTITY_SECTION`] holds.
#[cfg(target_arch = "wasm32")]
#[used]
#[unsafe(link_section = "hlse_abi")]
static IDENTITY_BYTES: [u8; 64] = {
    let identity = IDENTITY.as_bytes();
    let mut bytes = [0; 64];
    let mut at = 0;
    while at < 64 {
        bytes[at] = identity[at];
        at += 1;
    }
    bytes
};

/// The bytes of one [`ArgEntry`].
pub const ARG_ENTRY: usize = 24;

/// One part of a read of a checkpoint's tensors ([`crate::base::checkpoint_select`]): the
/// tensor's name, and along each axis the selection lists, its runs `(start, length)` in their
/// order.
pub type Part = (String, Vec<(u32, Vec<(u64, u64)>)>);

/// The element type of a tensor.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum DType {
    Bf16,
    F16,
    F32,
    Fp8,
    I32,
    I64,
    U32,
    U8,
    I16,
    F64,
    /// A signed byte: what a checkpoint stores packed values in, such as DeepSeek-V4.1's FP4
    /// expert weights (two E2M1 values a byte).
    I8,
    /// An MX block scale (OCP E8M0): eight exponent bits of bias 127, no sign or mantissa,
    /// `0xff` NaN.
    E8m0,
}

impl DType {
    /// The bytes of one element.
    pub fn size(self) -> usize {
        match self {
            Self::Fp8 | Self::U8 | Self::I8 | Self::E8m0 => 1,
            Self::Bf16 | Self::F16 | Self::I16 => 2,
            Self::F32 | Self::I32 | Self::U32 => 4,
            Self::I64 | Self::F64 => 8,
        }
    }

    /// The type's name as a key path writes it.
    pub fn name(self) -> &'static str {
        match self {
            Self::Bf16 => "bf16",
            Self::F16 => "f16",
            Self::F32 => "f32",
            Self::Fp8 => "fp8",
            Self::I32 => "i32",
            Self::I64 => "i64",
            Self::U32 => "u32",
            Self::U8 => "u8",
            Self::I16 => "i16",
            Self::F64 => "f64",
            Self::I8 => "i8",
            Self::E8m0 => "e8m0",
        }
    }

    /// The bit pattern, in the low bytes, of the element of this type nearest `value`: a
    /// floating type's encoding rounded to nearest, ties to even (FP8 as E4M3FN), an integer's
    /// two's complement at the element's width of `value` truncated toward zero and saturated.
    /// What the `fill` primitive stores.
    pub fn bits(self, value: f64) -> u64 {
        match self {
            Self::F64 => value.to_bits(),
            Self::F32 => u64::from((value as f32).to_bits()),
            Self::Bf16 => u64::from(half::bf16::from_f64(value).to_bits()),
            Self::F16 => u64::from(half::f16::from_f64(value).to_bits()),
            Self::Fp8 => u64::from(float8::F8E4M3::from_f64(value).to_bits()),
            Self::U8 => u64::from(value as u8),
            Self::U32 => u64::from(value as u32),
            Self::I16 => u64::from(value as i16 as u16),
            Self::I32 => u64::from(value as i32 as u32),
            Self::I64 => value as i64 as u64,
            Self::I8 => u64::from(value as i8 as u8),
            Self::E8m0 => u64::from(e8m0_bits(value)),
        }
    }
}

/// The E8M0 encoding of the power of two nearest `value` (a value from `1.5 · 2^k` up rounds to
/// `2^(k+1)`), clamped to the exponents `-127..=127` the type holds; NaN (`0xff`) for a value
/// that is not positive and finite, which no power of two is.
fn e8m0_bits(value: f64) -> u8 {
    if !(value.is_finite() && value > 0.0) {
        return 0xff;
    }
    let floor = value.log2().floor();
    let exponent = if value >= 1.5 * floor.exp2() {
        floor + 1.0
    } else {
        floor
    };

    (exponent.clamp(-127.0, 127.0) + 127.0) as u8
}

/// The code of an element type at the boundary.
pub fn dtype_code(dtype: DType) -> u32 {
    match dtype {
        DType::Bf16 => 0,
        DType::F16 => 1,
        DType::F32 => 2,
        DType::Fp8 => 3,
        DType::I32 => 4,
        DType::U32 => 5,
        DType::U8 => 6,
        DType::I64 => 7,
        DType::I16 => 8,
        DType::F64 => 9,
        DType::I8 => 10,
        DType::E8m0 => 11,
    }
}

/// The element type of a code [`dtype_code`] gave.
pub fn dtype_of(code: u32) -> Option<DType> {
    Some(match code {
        0 => DType::Bf16,
        1 => DType::F16,
        2 => DType::F32,
        3 => DType::Fp8,
        4 => DType::I32,
        5 => DType::U32,
        6 => DType::U8,
        7 => DType::I64,
        8 => DType::I16,
        9 => DType::F64,
        10 => DType::I8,
        11 => DType::E8m0,
        _ => return None,
    })
}

/// Operator names reserved for the base's own device-side progress and context accounting.
pub const OP_PREPARE_INPUTS: &str = "prepare_inputs";
pub const OP_COMMIT: &str = "commit";
pub const OP_COMPACT_ENTRIES: &str = "compact_entries";
pub const OP_COMMIT_ENTRIES: &str = "commit_entries";
pub const OP_COPY_PAGES: &str = "copy_pages";

/// The exports of a package's module, and the functions the rest of this crate uses to move
/// buffers across the boundary. They exist in a module only.
#[cfg(target_arch = "wasm32")]
pub(crate) mod guest {
    use std::alloc::{Layout, alloc, dealloc};

    use super::{Dispatch, pack, unpack};

    /// The layout of a buffer of `len` bytes; one byte aligned, so any length is valid.
    fn layout(len: usize) -> Layout {
        // SAFETY: an alignment of one is a power of two, and any size is a multiple of it.
        unsafe { Layout::from_size_align_unchecked(len.max(1), 1) }
    }

    /// Allocates `len` bytes for the base to write a buffer into.
    #[unsafe(no_mangle)]
    extern "C" fn hlse_alloc(len: usize) -> usize {
        // SAFETY: the layout's size is not zero.
        unsafe { alloc(layout(len)) as usize }
    }

    /// Frees a buffer [`hlse_alloc`] allocated.
    #[unsafe(no_mangle)]
    extern "C" fn hlse_free(pointer: usize, len: usize) {
        // SAFETY: the base frees only what it allocated with `hlse_alloc` of this length.
        unsafe { dealloc(pointer as *mut u8, layout(len)) }
    }

    /// Calls the method `method` of the implementation `entry` through `dispatch`.
    #[unsafe(no_mangle)]
    extern "C" fn hlse_invoke(
        dispatch: usize,
        entry: usize,
        method: u32,
        input: usize,
        len: usize,
    ) -> u64 {
        // SAFETY: the base passes a `dispatch` the module registered, an index of its function
        // table whose type is `Dispatch`.
        let dispatch: Dispatch = unsafe { std::mem::transmute::<usize, Dispatch>(dispatch) };

        dispatch(entry, method, input, len)
    }

    /// Takes a buffer the base allocated with [`hlse_alloc`] and passed on packed.
    pub(crate) fn take(packed: u64) -> Vec<u8> {
        let (pointer, len) = unpack(packed);
        let (pointer, len) = (pointer as usize, len as usize);
        if len == 0 {
            if pointer != 0 {
                hlse_free(pointer, 0);
            }
            return Vec::new();
        }

        // SAFETY: the base wrote `len` bytes into a buffer `hlse_alloc(len)` made, whose
        // ownership it passed on; it is copied out and freed with its own layout.
        let bytes = unsafe { std::slice::from_raw_parts(pointer as *const u8, len) }.to_vec();
        hlse_free(pointer, len);
        bytes
    }

    /// Reads and frees the message of a dispatch's input.
    pub(crate) fn input(pointer: usize, len: usize) -> Vec<u8> {
        take(pack(pointer as u32, len as u32))
    }

    /// Hands `bytes` to the base, which frees them.
    pub(crate) fn give(bytes: &[u8]) -> u64 {
        let pointer = hlse_alloc(bytes.len());

        // SAFETY: `pointer` holds `bytes.len()` writable bytes, fresh from the allocator.
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), pointer as *mut u8, bytes.len()) };
        pack(pointer as u32, bytes.len() as u32)
    }
}
