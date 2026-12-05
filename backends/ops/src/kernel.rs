//! Loaded modules, their metadata, and the launch of a module's kernel or the call of a native
//! entry, which [`compute::launch`](crate::compute::launch) issues and `platform` hands to the
//! driver.
//!
//! An [`Image`] is a module that has been loaded: a cubin loaded into a device's context, or a
//! native library opened with the C entry it declares. A [`Generation`](crate::Generation) holds
//! one per module key and is immutable once built, so a module stays loaded exactly as long as a
//! generation or a captured graph holds it.
//!
//! ## What a cubin launch takes from here and what from the package
//!
//! The grid is the operator's: it follows from the arguments. The thread-block shape, dynamic shared
//! memory, cluster size, programmatic dependent launch, cooperative launch and global scratch come
//! from the module's own metadata, which is Triton's JSON field for field, so
//! a package cannot declare one launch shape and produce a module for another.
//!
//! ## The native entry ABI
//!
//! A native module declares one C entry per launch:
//!
//! ```c
//! int32_t <entry>(const <CallStruct>* call, void* stream);
//! ```
//!
//! It returns 0 on success and nonzero on a parameter or driver error, with a NUL-terminated
//! message in the call structure's `error` field when it carries one. The structure is
//! `#[repr(C)]` in the operator's module, and the package's C declaration of it is generated from
//! that definition with its layout asserted ([`crate::abi`]). An entry uses only the stream it is
//! given, never allocates, synchronizes or reads device memory on the host, and is safe to call
//! while the stream is capturing.

mod interface;
#[cfg(test)]
mod tests;

pub use interface::{
    Args, Argument, Entered, Extents, Listed, Op, Operand, PACKAGE, Packages, Span, elements, enter,
};
pub(crate) use interface::{current_packages, join};

use std::borrow::Cow;
use std::collections::BTreeMap;
use std::ffi::{c_char, c_void};

use platform::{
    Cluster, Device, DeviceAttribute, DevicePtr, Function, FunctionAttribute, LaunchConfig,
    Library, NativeLibrary, Stream,
};

use tensor::DType;

use crate::abi::MESSAGE;
use crate::{Error, Result};

/// The raw stream handle a native entry receives (`void* stream`).
fn stream_handle(stream: &Stream) -> *mut c_void {
    stream.raw() as *mut c_void
}

/// The signature every native entry has.
pub type Entry = unsafe extern "C" fn(call: *const c_void, stream: *mut c_void) -> i32;

/// A `#[repr(C)]` call structure of a native package that reports its errors as text.
///
/// The default implementation returns `None`, for an entry that reports nothing beyond its status;
/// a structure with an `error` field ([`crate::abi::MESSAGE`] bytes) returns the message it finds
/// there ([`crate::abi::message`]).
pub trait NativeCall: crate::abi::Fields {
    /// The NUL-terminated message the entry wrote, or `None` when it wrote none.
    fn message(&self) -> Option<&str> {
        None
    }
}

/// The call of a native module's load entry ([`crate::LOAD_ENTRY`]): the directory of the module's
/// files, for a module that reads files published beside its library (the cubins a trtllm-gen
/// module launches). Declared to the packages as `hlse_load_call` (`hlse_load.h`,
/// generated with its layout asserted: [`crate::abi`]).
#[repr(C)]
#[derive(crate::abi::Layout)]
pub struct LoadCall {
    /// The NUL-terminated path of the directory the module's files were published in.
    pub directory: *const c_char,
    /// The NUL-terminated message the entry writes before it returns a nonzero status.
    pub error: [c_char; MESSAGE],
}

impl NativeCall for LoadCall {
    fn message(&self) -> Option<&str> {
        crate::abi::message(&self.error)
    }
}

/// A module's launch metadata, in Triton's field names.
///
/// Triton writes this JSON beside every cubin it compiles, the compile environment's Triton driver
/// adds the launch signature and the compile-time definitions, and its CUDA driver writes the same
/// record for a cubin it compiles with nvcc (`backends/compile/python`); `ops` reads those fields
/// directly rather than defining a manifest of its own, so a module's launch shape travels with
/// the module. Every field below is required: a record that lacks one is refused at load instead
/// of launched with a guessed shape. The record's other keys (Triton's compile options, its version, the target) are
/// the compiler's and are not read.
#[derive(Clone, PartialEq, Eq, Debug, serde::Deserialize)]
pub struct CubinMetadata {
    /// The kernel's symbol in the cubin.
    pub name: String,
    /// Warps per thread block; the block is `num_warps × 32` threads.
    pub num_warps: u32,
    /// Dynamic shared memory, in bytes.
    pub shared: u32,
    /// Thread blocks per cluster (Triton's `num_ctas`).
    pub num_ctas: u32,
    /// Launch with programmatic dependent launch.
    pub launch_pdl: bool,
    /// Launch cooperatively.
    pub launch_cooperative_grid: bool,
    /// The parameters the program takes at launch, in order, as the module records them.
    ///
    /// Triton drops constexprs from this list, which is what makes it the authority a launch is
    /// checked against: the operator packs one word per entry here, plus the global scratch when the
    /// module declares one. The record states it as a JSON object whose key order is the
    /// parameters' order.
    #[serde(deserialize_with = "ordered_parameters")]
    signature: Vec<Parameter>,
    /// Global scratch bytes the kernel needs, passed to it as one of its last parameters.
    pub global_scratch_size: u64,
    /// The alignment global scratch must have.
    pub global_scratch_align: u64,
    /// Profile scratch bytes the kernel needs, passed to it after the global scratch.
    ///
    /// Triton's launcher passes the address whatever the size; a launch that runs no profiler passes
    /// null and the kernel never reads it.
    pub profile_scratch_size: u64,
    /// The alignment profile scratch must have.
    pub profile_scratch_align: u64,
    /// The values the module was compiled with, by name: a Triton kernel's constexprs as its
    /// launch table bound them, a CUDA unit's preprocessor definitions.
    ///
    /// A launch that depends on one of them (the tile a grid is counted in) reads it here, from
    /// the module it launches, instead of restating it beside the package. A module compiled with
    /// none states an empty object.
    pub definitions: BTreeMap<String, serde_json::Value>,
}

/// How a kernel node that launches one module launches another compiled from another source of
/// the same call ([`CubinMetadata::replacement`], [`Image::replacement`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Replacement {
    /// The other module takes the launch as it stands: its function, with its own block and
    /// dynamic shared memory, takes the node's place over the node's grid and arguments.
    Function,
    /// The call may launch the other module otherwise: a capture of it states how.
    Capture,
}

/// A signature as text, for a refusal: each parameter's name and type, in order.
fn signature(parameters: &[Parameter]) -> String {
    parameters
        .iter()
        .map(|parameter| format!("{}: {}", parameter.name, parameter.ty))
        .collect::<Vec<_>>()
        .join(", ")
}

/// One parameter of a kernel's runtime signature.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Parameter {
    /// The parameter's name in the compiled program, for error text.
    pub name: String,
    /// Its type as the module records it: `*bf16`, `*i32`, `i32`, `fp32`, ...
    pub ty: String,
}

impl Parameter {
    /// Whether the driver reads a device address out of this parameter.
    pub fn is_pointer(&self) -> bool {
        self.ty.starts_with('*')
    }
}

/// Reads the record's `signature` object into its parameters in the object's own key order, which
/// is the order the kernel takes them in.
fn ordered_parameters<'de, D>(deserializer: D) -> std::result::Result<Vec<Parameter>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    struct Parameters;

    impl<'de> serde::de::Visitor<'de> for Parameters {
        type Value = Vec<Parameter>;

        fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            formatter.write_str("an object of the kernel's parameter names and their types")
        }

        fn visit_map<A>(self, mut map: A) -> std::result::Result<Self::Value, A::Error>
        where
            A: serde::de::MapAccess<'de>,
        {
            let mut parameters = Vec::with_capacity(map.size_hint().unwrap_or(0));
            while let Some((name, ty)) = map.next_entry::<String, String>()? {
                parameters.push(Parameter { name, ty });
            }
            Ok(parameters)
        }
    }

    deserializer.deserialize_map(Parameters)
}

impl CubinMetadata {
    /// Read the metadata record written beside a cubin.
    ///
    /// # Errors
    ///
    /// [`Error::Metadata`] when the record is not JSON, lacks one of the fields a launch reads, or
    /// states one with another type; a warp or cluster count of zero is refused the same way.
    pub fn parse(json: &[u8]) -> Result<Self> {
        let metadata: Self = serde_json::from_slice(json)
            .map_err(|error| Error::Metadata(format!("the module's metadata: {error}")))?;
        if metadata.num_warps == 0 || metadata.num_ctas == 0 {
            return Err(Error::Metadata(format!(
                "`{}` states {} warps per block and {} blocks per cluster: a launch needs at \
                 least one of each",
                metadata.name, metadata.num_warps, metadata.num_ctas
            )));
        }
        Ok(metadata)
    }

    /// The thread block's shape: `num_warps` warps of 32 threads.
    pub const fn threads(&self) -> u32 {
        self.num_warps * 32
    }

    /// How a launch of this module's kernel is a launch of `other`'s, a module compiled from
    /// another source of the same call ([`Replacement`]).
    ///
    /// A call computes one grid and one list of arguments for whichever module it launches, and
    /// reads of a module only its metadata: the parameters its words are packed for, the scratch
    /// it is lent, the definitions a grid is counted in, and its cluster and launch modes. When
    /// all of them are equal, `other` takes the launch as it stands, with its own block and
    /// dynamic shared memory ([`Replacement::Function`]). When a definition, the scratch, the
    /// cluster or a launch mode differs, the call may launch `other` otherwise, and a capture of
    /// the call states how ([`Replacement::Capture`]).
    ///
    /// # Errors
    ///
    /// [`Error::Signature`] when `other` takes other parameters than this module: the call's
    /// words were packed for these, so no launch of the call fits it.
    pub fn replacement(&self, other: &Self) -> Result<Replacement> {
        if self.signature != other.signature {
            return Err(Error::Signature {
                operator: "launch",
                kernel: other.name.clone(),
                problem: format!(
                    "the kernel compiled from the changed source takes ({}) where the call's \
                     launch packs ({})",
                    signature(&other.signature),
                    signature(&self.signature)
                ),
            });
        }
        let same = self.global_scratch_size == other.global_scratch_size
            && self.global_scratch_align == other.global_scratch_align
            && self.profile_scratch_size == other.profile_scratch_size
            && self.profile_scratch_align == other.profile_scratch_align
            && self.num_ctas == other.num_ctas
            && self.launch_pdl == other.launch_pdl
            && self.launch_cooperative_grid == other.launch_cooperative_grid
            && self.definitions == other.definitions;
        Ok(match same {
            true => Replacement::Function,
            false => Replacement::Capture,
        })
    }

    /// The kernel's declared parameters, in parameter order.
    pub fn parameters(&self) -> &[Parameter] {
        &self.signature
    }

    /// The parameter name at `position`, or `"argument {position}"` beyond the signature.
    pub(crate) fn parameter_name(&self, position: usize) -> String {
        self.signature.get(position).map_or_else(
            || format!("argument {position}"),
            |parameter| parameter.name.clone(),
        )
    }

    /// The parameters an operator packs, omitting the compiler-appended scratch addresses.
    pub(crate) fn declared_parameters(&self) -> Vec<&Parameter> {
        self.signature
            .iter()
            .filter(|parameter| {
                !matches!(
                    parameter.name.as_str(),
                    "global_scratch" | "profile_scratch"
                )
            })
            .collect()
    }

    /// Whether the kernel needs global scratch.
    pub const fn needs_scratch(&self) -> bool {
        self.global_scratch_size > 0
    }

    /// The compile-time definition `name`, which the module states as a non-negative integer.
    ///
    /// # Errors
    ///
    /// [`Error::Metadata`] naming the kernel and the definition when the module states none of
    /// that name, or states it as another value than a non-negative integer.
    pub fn integer(&self, name: &str) -> Result<u64> {
        let value = self.definitions.get(name).ok_or_else(|| {
            Error::Metadata(format!(
                "`{}` was compiled with no definition `{name}`",
                self.name
            ))
        })?;
        value.as_u64().ok_or_else(|| {
            Error::Metadata(format!(
                "`{}` defines `{name}` as {value}, which is no non-negative integer",
                self.name
            ))
        })
    }
}

/// The grid of one launch: how many thread blocks along each axis.
///
/// The thread block comes from the module's metadata, so a grid is only block counts.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct LaunchGrid {
    pub blocks: [u32; 3],
}

impl LaunchGrid {
    /// The grid of `blocks` thread blocks along each axis.
    pub fn new(blocks: [u64; 3]) -> Result<Self> {
        if blocks.contains(&0) {
            return Err(Error::Grid(format!("grid {blocks:?} has no block")));
        }
        if let Some(&too_many) = blocks.iter().find(|&&blocks| blocks > u64::from(u32::MAX)) {
            return Err(Error::Grid(format!(
                "grid {blocks:?} asks for {too_many} blocks, above the driver's 2^32-1"
            )));
        }
        Ok(Self {
            blocks: [blocks[0] as u32, blocks[1] as u32, blocks[2] as u32],
        })
    }

    /// A grid of `blocks` thread blocks on the first axis.
    pub fn linear(blocks: u64) -> Result<Self> {
        Self::new([blocks, 1, 1])
    }

    /// The grid of `ceiling / per_block` thread blocks on the first axis.
    pub fn covering(extent: u64, per_block: u64) -> Result<Self> {
        if per_block == 0 {
            return Err(Error::Grid("a launch covers no work per block".to_owned()));
        }
        Self::linear(extent.div_ceil(per_block))
    }
}

/// The arguments of one launch: each word named for the kernel parameter the operator means, and
/// packed into the array a driver launch takes once the kernel's own signature has accepted them.
///
/// The operator states every word with the name of the parameter it fills and its value in the
/// operator's own type. [`Arguments::parameters`] holds that list to the module's signature (the
/// same names in the same order, each value one its parameter's type holds) and only then writes
/// each word as the parameter's type lays it out, so the order and the names a launch packs are
/// checked by the module itself, and a disagreement is refused naming the operator, the position
/// and both names instead of reaching the driver as a misread word.
pub struct Arguments {
    /// The operator whose launch this is ([`crate::Op::NAME`]), for the refusal.
    operator: &'static str,
    /// The words in the order the operator packed them.
    stated: Vec<Word>,
    // One allocation per parameter on purpose: the driver's parameter array points into these
    // words, so their addresses must not change when a later parameter is written.
    #[expect(
        clippy::vec_box,
        reason = "the driver reads the words through pointers, so each word keeps its address"
    )]
    words: Vec<Box<u64>>,
    /// The global scratch address, for a kernel whose metadata asks for one.
    scratch: Option<DevicePtr>,
    /// The word the scratch address is read from at launch.
    scratch_slot: Box<u64>,
    /// The word the profile scratch address is read from at launch.
    profile_slot: Box<u64>,
    parameters: Vec<*mut c_void>,
    /// The address of the first view of no lease packed while a capture is in progress, which
    /// the launch refuses ([`crate::context::hold_operand`]).
    unleased: Option<u64>,
}

/// One word an operator packs: the parameter it means and the value it gives it.
struct Word {
    /// The kernel parameter's name, as the kernel's `def` spells it.
    name: Cow<'static, str>,
    value: Value,
}

/// A packed value, in the type the operator holds it in.
///
/// It is laid out in the parameter's own type only once the signature has accepted it, so an
/// integer packed from a `u32` fills an `i32` parameter exactly when the `i32` holds it.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Value {
    /// A device address.
    Address(u64),
    /// The address a tensor view starts at, with the element type the view holds: what a
    /// pointer parameter of a wider element type is held to.
    Operand { address: u64, dtype: DType },
    /// An integer: every `u64` and every `i64` is one.
    Integer(i128),
    /// A single-precision float.
    F32(f32),
    /// A double-precision float.
    F64(f64),
}

impl Value {
    /// The value, for error text.
    fn describe(self) -> String {
        match self {
            Self::Address(address) => format!("the device address {address:#x}"),
            Self::Operand { address, dtype } => {
                format!("a {} view at {address:#x}", crate::abi::name(dtype))
            }
            Self::Integer(value) => format!("the integer {value}"),
            Self::F32(value) => format!("the f32 {value}"),
            Self::F64(value) => format!("the f64 {value}"),
        }
    }
}

/// What a parameter of a module's signature reads, by its type's spelling.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Reads {
    /// A device address: `*bf16`, `*i32`, ... An operand it takes must hold elements of
    /// `element` bytes, the size the program indexes it in; a byte pointer (`*u8`, `*i8`, a
    /// C entry's opaque buffer) and a pointee of no known size take a view of any element type.
    Address { element: Option<usize> },
    /// An integer of the range a type of that many bits and signedness holds.
    Integer { min: i128, max: i128 },
    /// `fp32`.
    F32,
    /// `fp64`.
    F64,
}

impl Reads {
    /// What a parameter of type `ty` reads, or `None` for a type no launch word fills.
    fn of(ty: &str) -> Option<Self> {
        if let Some(pointee) = ty.strip_prefix('*') {
            let element = match pointee {
                "bf16" | "fp16" | "f16" | "half" | "i16" | "u16" => Some(2),
                "fp32" | "f32" | "float" | "i32" | "u32" => Some(4),
                "fp64" | "f64" | "double" | "i64" | "u64" => Some(8),
                // A byte pointer addresses the bytes of any element type.
                _ => None,
            };
            return Some(Self::Address { element });
        }
        let integer = |bits: u32, signed: bool| {
            let (min, max) = if signed {
                (-(1_i128 << (bits - 1)), (1_i128 << (bits - 1)) - 1)
            } else {
                (0, (1_i128 << bits) - 1)
            };
            Some(Self::Integer { min, max })
        };
        match ty {
            "i8" => integer(8, true),
            "i16" => integer(16, true),
            "i32" => integer(32, true),
            "i64" => integer(64, true),
            "u8" => integer(8, false),
            "u16" => integer(16, false),
            "u32" => integer(32, false),
            "u64" => integer(64, false),
            "fp32" => Some(Self::F32),
            "fp64" => Some(Self::F64),
            _ => None,
        }
    }

    /// The word a parameter reading this holds for `value`, laid out as the driver reads it (the
    /// parameter's bytes are the word's low bytes), or `None` when the parameter cannot hold it.
    fn encode(self, value: Value) -> Option<u64> {
        match (self, value) {
            (Self::Address { .. }, Value::Address(address)) => Some(address),
            // A view's elements are those the program indexes: a packed element (F4) is
            // addressed as its bytes.
            (Self::Address { element }, Value::Operand { address, dtype }) => {
                let held = dtype.size_in_bytes().unwrap_or(1);
                element
                    .is_none_or(|element| element == held)
                    .then_some(address)
            }
            // Two's complement truncated to the word: the low bytes of a value the range holds are
            // the parameter's bytes, whatever its width.
            (Self::Integer { min, max }, Value::Integer(value)) => {
                (min..=max).contains(&value).then_some(value as u64)
            }
            // A floating value converts to the parameter's floating type, rounding to nearest
            // into a single-precision one.
            (Self::F32, Value::F32(value)) => Some(u64::from(value.to_bits())),
            (Self::F32, Value::F64(value)) => Some(u64::from((value as f32).to_bits())),
            (Self::F64, Value::F64(value)) => Some(value.to_bits()),
            (Self::F64, Value::F32(value)) => Some(f64::from(value).to_bits()),
            _ => None,
        }
    }
}

impl Arguments {
    /// No arguments yet, of a launch of `operator`.
    pub fn new(operator: &'static str) -> Self {
        Self {
            operator,
            stated: Vec::new(),
            words: Vec::new(),
            scratch: None,
            scratch_slot: Box::new(0),
            profile_slot: Box::new(0),
            parameters: Vec::new(),
            unleased: None,
        }
    }

    /// Holds `view`'s lease for the capture in progress, noting a view of none for the launch to
    /// refuse.
    fn hold(&mut self, view: &Operand) {
        if hold_operand(view).is_err() {
            self.unleased.get_or_insert(view.ptr().address());
        }
    }

    /// The device address `pointer` views, for the parameter `name`, whatever element type the
    /// kernel's signature reads there.
    pub fn pointer(&mut self, name: impl Into<Cow<'static, str>>, pointer: &Operand) -> &mut Self {
        self.hold(pointer);
        self.packed(name, Value::Address(pointer.ptr().address()))
    }

    /// The address a tensor view starts at, for the parameter `name`, which the kernel's
    /// signature holds to the view's element size.
    pub fn view(&mut self, name: impl Into<Cow<'static, str>>, view: &Operand) -> &mut Self {
        self.hold(view);
        self.packed(
            name,
            Value::Operand {
                address: view.ptr().address(),
                dtype: view.dtype,
            },
        )
    }

    /// An `u64` value of the parameter `name`.
    pub fn u64(&mut self, name: impl Into<Cow<'static, str>>, value: u64) -> &mut Self {
        self.packed(name, Value::Integer(i128::from(value)))
    }

    /// An `i64` value of the parameter `name`.
    pub fn i64(&mut self, name: impl Into<Cow<'static, str>>, value: i64) -> &mut Self {
        self.packed(name, Value::Integer(i128::from(value)))
    }

    /// An `u32` value of the parameter `name`.
    pub fn u32(&mut self, name: impl Into<Cow<'static, str>>, value: u32) -> &mut Self {
        self.packed(name, Value::Integer(i128::from(value)))
    }

    /// An `i32` value of the parameter `name`.
    pub fn i32(&mut self, name: impl Into<Cow<'static, str>>, value: i32) -> &mut Self {
        self.packed(name, Value::Integer(i128::from(value)))
    }

    /// An `f32` value of the parameter `name`.
    pub fn f32(&mut self, name: impl Into<Cow<'static, str>>, value: f32) -> &mut Self {
        self.packed(name, Value::F32(value))
    }

    /// An `f64` value of the parameter `name`.
    pub fn f64(&mut self, name: impl Into<Cow<'static, str>>, value: f64) -> &mut Self {
        self.packed(name, Value::F64(value))
    }

    /// A boolean of the parameter `name`, as the integer 0 or 1 a C `_Bool` parameter takes.
    pub fn flag(&mut self, name: impl Into<Cow<'static, str>>, value: bool) -> &mut Self {
        self.packed(name, Value::Integer(i128::from(value)))
    }

    /// The global scratch the kernel's metadata asks for.
    ///
    /// A kernel whose metadata declares global scratch takes its address as the last parameter; a
    /// caller that omits it, or supplies one to a kernel that declares none, is launching with the
    /// wrong parameter list and fails here rather than in the driver.
    pub fn scratch(&mut self, buffer: Option<&Operand>) -> &mut Self {
        if let Some(buffer) = buffer {
            self.hold(buffer);
        }
        self.scratch = buffer.map(Operand::ptr);
        self
    }

    /// The parameter array of a launch of the kernel `metadata` describes.
    ///
    /// # Errors
    ///
    /// [`Error::Signature`] when the packed words disagree with the kernel's signature (their
    /// number, a name at a position, or a value its parameter's type does not hold), or the
    /// global scratch with what the metadata declares.
    pub fn parameters(&mut self, metadata: &CubinMetadata) -> Result<&mut [*mut c_void]> {
        if let Some(address) = self.unleased {
            return Err(Error::Unleased { address });
        }
        match (metadata.needs_scratch(), self.scratch) {
            (true, None) => {
                return Err(self.refused(
                    metadata,
                    "the kernel declares global scratch and the operator passed none".to_owned(),
                ));
            }
            (false, Some(_)) => {
                return Err(self.refused(
                    metadata,
                    "the operator passed global scratch to a kernel that declares none".to_owned(),
                ));
            }
            _ => {}
        }

        let words = self.check(metadata)?;
        self.words.clear();
        self.words.extend(words.into_iter().map(Box::new));
        self.parameters.clear();
        self.parameters.extend(
            self.words
                .iter_mut()
                .map(|word| word.as_mut() as *mut u64 as *mut c_void),
        );
        // A cubin module takes two parameters after its own signature, which the compiler's
        // launcher appends and its PTX declares whatever their size is: the global scratch address
        // and the profile scratch address. They are values the driver reads at launch, exactly like
        // the packed words above, so they are passed through slots of their own that outlive this
        // call.
        *self.scratch_slot = self.scratch.map_or(0, DevicePtr::address);
        *self.profile_slot = 0;
        self.parameters
            .push(self.scratch_slot.as_mut() as *mut u64 as *mut c_void);
        self.parameters
            .push(self.profile_slot.as_mut() as *mut u64 as *mut c_void);
        Ok(&mut self.parameters)
    }

    /// The words of a launch of the kernel `metadata` describes, each laid out in its parameter's
    /// type, or the refusal of a list that disagrees with the program's own signature.
    ///
    /// The driver reads one value per parameter at the address it is passed, so a list that is
    /// short, long, names another parameter at a position, or holds a value its parameter's type
    /// does not (a scalar where the program reads an address, a float where it reads an integer,
    /// an integer beyond the parameter's range) is not a near miss: the launch dies in the driver,
    /// or the program reads another value than the operator meant, and neither names the operator.
    fn check(&self, metadata: &CubinMetadata) -> Result<Vec<u64>> {
        // `parameters` appends the global and the profile scratch address after the packed words, so
        // the launch passes two more words than the operator packed, whatever the scratch sizes are.
        //
        // The signature is held to the packed words alone, with any entry naming one of those two
        // addresses left out. A module the compiler builds today names neither: `_embedding_kernel`'s
        // signature is its seven parameters and `global_scratch_size`/`profile_scratch_size` are
        // separate fields, so its nine-parameter PTX is those seven plus the two appended here. A
        // module whose metadata does name them states two entries this operator never packs, and
        // filtering keeps that from being counted twice. Either way the count is "what the operator
        // states", which is the only thing it can be held to.
        let declared: Vec<&Parameter> = metadata.declared_parameters();
        if declared.len() != self.stated.len() {
            return Err(self.refused(
                metadata,
                format!(
                    "the operator packs {} words ({}) and the kernel takes {} parameters ({})",
                    self.stated.len(),
                    self.describe_packed(),
                    declared.len(),
                    Self::describe(&declared),
                ),
            ));
        }

        let mut words = Vec::with_capacity(declared.len());
        for (position, (parameter, word)) in declared.iter().zip(&self.stated).enumerate() {
            if parameter.name != word.name {
                return Err(self.refused(
                    metadata,
                    format!(
                        "the operator packs `{}` at position {position}, where the kernel takes \
                         `{}`",
                        word.name, parameter.name
                    ),
                ));
            }
            let Some(reads) = Reads::of(&parameter.ty) else {
                return Err(self.refused(
                    metadata,
                    format!(
                        "parameter {position} `{}` is `{}`, which no launch word fills",
                        parameter.name, parameter.ty
                    ),
                ));
            };
            let encoded = match (reads, word.value) {
                // Cubin kernels accept a null pointer (`0`) for optional `*T` parameters (such as
                // `map`/`live`/`load` in `topk_softmax`). Non-zero integers remain refused so
                // callers cannot forge device addresses from scalars.
                (Reads::Address { .. }, Value::Integer(0)) => Some(0),
                _ => reads.encode(word.value),
            };
            let Some(encoded) = encoded else {
                return Err(self.refused(
                    metadata,
                    format!(
                        "the operator packs {} for `{}` at position {position}, which the \
                         kernel's `{}` parameter does not hold",
                        word.value.describe(),
                        word.name,
                        parameter.ty
                    ),
                ));
            };
            words.push(encoded);
        }
        Ok(words)
    }

    /// The refusal of this launch of the kernel `metadata` describes.
    fn refused(&self, metadata: &CubinMetadata, problem: String) -> Error {
        Error::Signature {
            operator: self.operator,
            kernel: metadata.name.clone(),
            problem,
        }
    }

    /// The parameters of a signature, for error text.
    fn describe(signature: &[&Parameter]) -> String {
        signature
            .iter()
            .map(|parameter| format!("`{}`: {}", parameter.name, parameter.ty))
            .collect::<Vec<_>>()
            .join(", ")
    }

    /// The packed words, for error text.
    fn describe_packed(&self) -> String {
        self.stated
            .iter()
            .map(|word| format!("`{}`", word.name))
            .collect::<Vec<_>>()
            .join(", ")
    }

    fn packed(&mut self, name: impl Into<Cow<'static, str>>, value: Value) -> &mut Self {
        self.stated.push(Word {
            name: name.into(),
            value,
        });
        self
    }
}

/// Packed C-aligned native call bytes and the optional `(offset, len)` span of its error buffer.
pub(crate) type PackedNativeCall = (Vec<u8>, Option<(usize, usize)>);

/// Launch signature metadata written beside a native library (`metadata.json` beside `module.so`),
/// enabling positional [`crate::compute::Arg`] packing into the C entry's `#[repr(C)]` call
/// structure through the exact same `launch` call a cubin uses.
#[derive(Clone, PartialEq, Eq, Debug, serde::Deserialize)]
pub struct NativeMetadata {
    /// The C entry symbol name (typically `"hlse_launch"`).
    pub name: String,
    /// Fields of the C call structure in declaration order.
    #[serde(deserialize_with = "ordered_parameters")]
    pub signature: Vec<Parameter>,
    /// Trailing NUL-terminated error buffer size in bytes (`char error[error_bytes]`), or `0`.
    #[serde(default)]
    pub error_bytes: usize,
}

impl NativeMetadata {
    /// Parses a native module's `metadata.json`.
    ///
    /// # Errors
    ///
    /// [`Error::Metadata`] if the record is not valid JSON or lacks required fields.
    pub fn parse(json: &[u8]) -> Result<Self> {
        serde_json::from_slice(json)
            .map_err(|error| Error::Metadata(format!("native module metadata: {error}")))
    }

    /// Packs positional [`crate::compute::Arg`] values into a C-aligned byte buffer matching
    /// [`Self::signature`] plus trailing [`Self::error_bytes`]. Returns the buffer and optional
    /// `(offset, len)` of the error field.
    ///
    /// Two non-argument field forms are also supported in `signature` for C call structures that
    /// cannot be represented by positional scalar arguments alone:
    /// - `"char[N]"` reserves `N` zero-initialized bytes inline (alignment 1) and records the
    ///   error buffer span when the field is named `"error"` (for structures with fields trailing
    ///   `error`, such as `hlse_moe_sort_call`).
    /// - `"<type>=<literal>"` writes a fixed scalar value of `<type>` (for signed sentinel fields
    ///   such as `window_left: i64=-1` in `hlse_dense_attention_call`).
    pub(crate) fn pack_positional(
        &self,
        arguments: &[crate::compute::Arg<'_>],
    ) -> Result<PackedNativeCall> {
        let expected_args = self
            .signature
            .iter()
            .filter(|parameter| {
                parse_char_array(&parameter.ty).is_none()
                    && parse_fixed_field(&parameter.ty).is_none()
            })
            .count();
        if arguments.len() != expected_args {
            return Err(Error::Signature {
                operator: "launch",
                kernel: self.name.clone(),
                problem: format!(
                    "passed {} arguments to native entry taking {} fields",
                    arguments.len(),
                    expected_args
                ),
            });
        }

        let mut buffer = Vec::new();
        let mut max_align = 1usize;
        let mut inline_error_span: Option<(usize, usize)> = None;
        let mut arg_iter = arguments.iter();

        for (position, parameter) in self.signature.iter().enumerate() {
            if let Some(len) = parse_char_array(&parameter.ty) {
                let offset = buffer.len();
                buffer.resize(offset + len, 0);
                if parameter.name == "error" {
                    if inline_error_span.is_some() || self.error_bytes > 0 {
                        return Err(Error::Metadata(format!(
                            "native module `{}` declares multiple error buffers",
                            self.name
                        )));
                    }
                    inline_error_span = Some((offset, len));
                }
                continue;
            }

            if let Some((base_ty, literal)) = parse_fixed_field(&parameter.ty) {
                let Some(reads) = Reads::of(base_ty) else {
                    return Err(Error::Metadata(format!(
                        "native module `{}` field {position} `{}` has unsupported fixed type `{}`",
                        self.name, parameter.name, base_ty
                    )));
                };
                let Some(value) = parse_fixed_value(reads, literal) else {
                    return Err(Error::Metadata(format!(
                        "native module `{}` field {position} `{}` has invalid `{}` literal `{}`",
                        self.name, parameter.name, base_ty, literal
                    )));
                };
                let Some(word) = reads.encode(value) else {
                    return Err(Error::Metadata(format!(
                        "native module `{}` field {position} `{}`: literal `{}` does not fit `{}`",
                        self.name, parameter.name, literal, base_ty
                    )));
                };
                let (size, align) = field_layout(base_ty);
                max_align = max_align.max(align);
                let pad = (align - (buffer.len() % align)) % align;
                buffer.resize(buffer.len() + pad, 0);
                buffer.extend_from_slice(&word.to_le_bytes()[..size]);
                continue;
            }

            let Some(arg) = arg_iter.next() else {
                return Err(Error::Signature {
                    operator: "launch",
                    kernel: self.name.clone(),
                    problem: format!("missing argument for field {position} `{}`", parameter.name),
                });
            };
            let Some(reads) = Reads::of(&parameter.ty) else {
                return Err(Error::Signature {
                    operator: "launch",
                    kernel: self.name.clone(),
                    problem: format!(
                        "field {position} `{}` has unsupported type `{}`",
                        parameter.name, parameter.ty
                    ),
                });
            };
            let (size, align) = field_layout(&parameter.ty);
            max_align = max_align.max(align);
            let pad = (align - (buffer.len() % align)) % align;
            buffer.resize(buffer.len() + pad, 0);

            let value = match arg {
                crate::compute::Arg::Read(op) | crate::compute::Arg::Write(op) => Value::Operand {
                    address: op.ptr().address(),
                    dtype: op.dtype,
                },
                crate::compute::Arg::Pointer(ptr) => Value::Address(ptr.ptr().address()),
                crate::compute::Arg::I32(v) => Value::Integer(i128::from(*v)),
                crate::compute::Arg::U32(v) => Value::Integer(i128::from(*v)),
                crate::compute::Arg::I64(v) => Value::Integer(i128::from(*v)),
                crate::compute::Arg::U64(v) => Value::Integer(i128::from(*v)),
                crate::compute::Arg::F32(v) => Value::F32(*v),
                crate::compute::Arg::F64(v) => Value::F64(*v),
                crate::compute::Arg::Native(_) => {
                    return Err(Error::KernelForm {
                        operator: "launch",
                        kernel: self.name.clone(),
                        expected: "positional",
                        actual: "native",
                    });
                }
            };
            let word = match (reads, value) {
                // Native C entries accept a null pointer (`0`) for optional `*T` fields (e.g.
                // `bias = None` in `gemm`). Non-zero integers remain refused so packages cannot
                // forge arbitrary device addresses.
                (Reads::Address { .. }, Value::Integer(0)) => Some(0),
                // WASM launches pass `f32` scalars; widening `f32` into `double` (`fp64`) fields
                // such as `hlse_dense_attention_call::scale` is lossless.
                (Reads::F64, Value::F32(v)) => Some(f64::from(v).to_bits()),
                _ => reads.encode(value),
            };
            let Some(word) = word else {
                return Err(Error::Signature {
                    operator: "launch",
                    kernel: self.name.clone(),
                    problem: format!(
                        "argument {position} `{}`: {} does not fit `{}`",
                        parameter.name,
                        value.describe(),
                        parameter.ty
                    ),
                });
            };
            buffer.extend_from_slice(&word.to_le_bytes()[..size]);
        }

        let error_span = if self.error_bytes > 0 {
            let offset = buffer.len();
            buffer.resize(offset + self.error_bytes, 0);
            Some((offset, self.error_bytes))
        } else {
            inline_error_span
        };
        let tail_pad = (max_align - (buffer.len() % max_align)) % max_align;
        buffer.resize(buffer.len() + tail_pad, 0);
        Ok((buffer, error_span))
    }
}

/// Parses an inline fixed-size byte array declaration such as `"char[512]"`.
fn parse_char_array(ty: &str) -> Option<usize> {
    let inner = ty.strip_prefix("char[")?.strip_suffix(']')?;
    let len = inner.parse::<usize>().ok()?;
    (len > 0).then_some(len)
}

/// Splits a fixed-value field declaration such as `"i64=-1"` into `(type_name, literal)`.
fn parse_fixed_field(ty: &str) -> Option<(&str, &str)> {
    ty.split_once('=')
}

/// Parses a literal string for a fixed scalar field into a typed [`Value`].
fn parse_fixed_value(reads: Reads, literal: &str) -> Option<Value> {
    match reads {
        Reads::Integer { .. } => literal.parse::<i128>().ok().map(Value::Integer),
        Reads::F32 => literal.parse::<f32>().ok().map(Value::F32),
        Reads::F64 => literal.parse::<f64>().ok().map(Value::F64),
        Reads::Address { .. } => (literal == "0").then_some(Value::Address(0)),
    }
}

/// Byte size and C alignment of a parameter type string.
fn field_layout(ty: &str) -> (usize, usize) {
    if ty.starts_with('*') {
        return (8, 8);
    }
    match ty {
        "i8" | "u8" => (1, 1),
        "i16" | "u16" => (2, 2),
        "i32" | "u32" | "fp32" => (4, 4),
        "i64" | "u64" | "fp64" => (8, 8),
        _ => (8, 8),
    }
}

/// A C entry of a loaded native library, with the name the package declares for it.
pub struct NativeEntry {
    name: String,
    function: Entry,
}

impl NativeEntry {
    /// Resolve `name` in `library` as an [`Entry`].
    ///
    /// The entry's signature is the package's interface with `ops`: `int32_t entry(const void* call,
    /// void* stream)`, the call structure being the operator's own `#[repr(C)]` type.
    pub fn resolve(library: &NativeLibrary, name: &str) -> Result<Self> {
        // SAFETY: the convention every package follows is exactly `Entry`; a package that declares
        // another signature for its entry name breaks this interface, which its header states.
        let function = unsafe { library.entry::<Entry>(name)? };
        Ok(Self {
            name: name.to_owned(),
            function,
        })
    }

    /// The name the package declares.
    pub fn name(&self) -> &str {
        &self.name
    }
}

/// A module loaded and ready to launch.
pub enum Image {
    /// A cubin loaded into a device's primary context, launched with its own metadata.
    Cubin {
        /// The loaded library; the kernel stays loadable while this is held.
        library: Library,
        /// The kernel inside it.
        function: Function,
        /// Its launch metadata.
        metadata: CubinMetadata,
    },
    /// A native library with the C entry the package declares.
    Native {
        /// The opened library; the kernel stays callable while this is held.
        library: NativeLibrary,
        /// The entry the package declares.
        entry: NativeEntry,
        /// The module's plan entry ([`crate::plan::PLAN_ENTRY`]), for a module that does host
        /// work on a launch; `None` for one that only enqueues its kernels.
        plan: Option<crate::plan::Entry>,
        /// Optional signature metadata enabling unified positional `launch`.
        metadata: Option<NativeMetadata>,
    },
}

impl Image {
    /// Load a cubin, fatbin or PTX image on `device` and resolve the kernel its metadata names.
    ///
    /// A module whose metadata declares more dynamic shared memory than a block may use without
    /// opting in (the device's `MaxSharedMemoryPerBlock`) has its function's limit raised here,
    /// once, before any launch: the launch path never sets an attribute, so nothing an operator
    /// does can surprise a capture.
    pub fn load_cubin(device: &Device, image: &[u8], metadata: CubinMetadata) -> Result<Self> {
        let library = Library::load(device, image)?;
        let function = library.kernel(&metadata.name)?;
        let default_limit = device
            .id()
            .attribute(DeviceAttribute::MaxSharedMemoryPerBlock)?;
        if i64::from(metadata.shared) > i64::from(default_limit) {
            function.set_attribute(
                FunctionAttribute::MaxDynamicSharedMemory,
                metadata.shared as i32,
            )?;
        }
        Ok(Self::Cubin {
            library,
            function,
            metadata,
        })
    }

    /// How a kernel node that launches this module launches `other`, a module compiled from
    /// another source of the same call: as [`CubinMetadata::replacement`] states for two cubins.
    /// A native module's launches are its host code's, which only a capture of the call
    /// records, so a native module on either side is [`Replacement::Capture`].
    ///
    /// # Errors
    ///
    /// [`Error::Signature`] for a cubin that takes other parameters than this one.
    pub fn replacement(&self, other: &Self) -> Result<Replacement> {
        match (self, other) {
            (Self::Cubin { metadata, .. }, Self::Cubin { metadata: next, .. }) => {
                metadata.replacement(next)
            }
            _ => Ok(Replacement::Capture),
        }
    }

    /// The function a kernel node of this cubin launches, and what a node launching another
    /// module's function in its place takes of this module ([`platform::Retarget`]): the
    /// function, its block and its dynamic shared memory. `None` for a native module.
    pub fn retarget(&self) -> Option<(&Function, platform::Retarget<'_>)> {
        match self {
            Self::Cubin {
                function, metadata, ..
            } => Some((
                function,
                platform::Retarget {
                    function,
                    block: [metadata.threads(), 1, 1],
                    shared_memory: metadata.shared,
                },
            )),
            Self::Native { .. } => None,
        }
    }

    /// Open nothing and wrap a native library with the entry the package declares.
    ///
    /// The library is opened by whoever resolved the module ([`NativeLibrary::open`]); this
    /// resolves the package's C entry and keeps the two together, so the library stays loaded while
    /// any generation or captured graph can call it.
    pub fn load_native(library: NativeLibrary, entry: &str) -> Result<Self> {
        Self::load_native_with_metadata(library, entry, None)
    }

    /// Wraps a native library with optional [`NativeMetadata`] for unified positional `launch`.
    pub fn load_native_with_metadata(
        library: NativeLibrary,
        entry: &str,
        metadata: Option<NativeMetadata>,
    ) -> Result<Self> {
        let entry = NativeEntry::resolve(&library, entry)?;
        // SAFETY: probing for the plan entry reads the library's symbol table and calls nothing;
        // a module that exports it declares it with `plan::Entry`'s signature (`hlse_plan.h`).
        let plan = unsafe { library.entry::<crate::plan::Entry>(crate::plan::PLAN_ENTRY) }.ok();
        Ok(Self::Native {
            library,
            entry,
            plan,
            metadata,
        })
    }

    /// The plan entry of this native module ([`crate::plan`]); `None` for a cubin and for a
    /// module that exports none.
    pub(crate) fn plan_entry(&self) -> Option<crate::plan::Entry> {
        match self {
            Self::Native { plan, .. } => *plan,
            Self::Cubin { .. } => None,
        }
    }

    /// Hand this native kernel's module the directory of its files through its load entry.
    ///
    /// `entry` is the module's load entry ([`crate::compute::LOAD_ENTRY`]); the entry records
    /// `directory` and issues no device work, so it is called without a stream.
    ///
    /// # Errors
    ///
    /// [`Error::KernelForm`] for a cubin kernel, [`Error::Platform`] when the library does not
    /// export `entry`, [`Error::Metadata`] for a directory that is not a C string, and
    /// [`Error::Native`] with the entry's message when it refuses the directory.
    pub fn load_directory(&self, entry: &str, directory: &std::path::Path) -> Result<()> {
        use std::os::unix::ffi::OsStrExt as _;

        let path = std::ffi::CString::new(directory.as_os_str().as_bytes())
            .map_err(|_| Error::Metadata(format!("{} is not a C string", directory.display())))?;
        // SAFETY: the package's load entry has `Entry`'s signature and takes a `LoadCall`, which
        // its generated header declares.
        let load = unsafe { self.native_symbol::<Entry>(entry)? };
        let mut call = LoadCall {
            directory: path.as_ptr(),
            error: [0; MESSAGE],
        };
        // SAFETY: `call` has the layout the header declares, and `path` outlives the call; the
        // entry issues no device work and takes no stream.
        let status = unsafe {
            load(
                &mut call as *mut LoadCall as *const c_void,
                std::ptr::null_mut(),
            )
        };
        if status == 0 {
            Ok(())
        } else {
            Err(Error::Native {
                entry: entry.to_owned(),
                status,
                message: call.message().map(str::to_owned),
            })
        }
    }

    /// A further C entry of this native kernel's library, by the name its header gives it.
    ///
    /// A package's launch entry is the one a call launches; a lifecycle entry around it is
    /// resolved here, and the library stays loaded while the kernel is held.
    ///
    /// # Safety
    ///
    /// `F` is the signature the package's header declares for `symbol`.
    pub unsafe fn native_symbol<F: Copy>(&self, symbol: &str) -> Result<F> {
        let Self::Native { library, .. } = self else {
            return Err(Error::KernelForm {
                operator: "native_symbol",
                kernel: self.name().to_owned(),
                expected: "native",
                actual: "cubin",
            });
        };
        // SAFETY: forwarded from the caller.
        unsafe { library.entry::<F>(symbol) }.map_err(Error::Platform)
    }

    /// What this kernel is called, for diagnostics and for a capture's node table.
    pub fn name(&self) -> &str {
        match self {
            Self::Cubin { metadata, .. } => &metadata.name,
            Self::Native { entry, .. } => entry.name(),
        }
    }

    /// The launch metadata of a cubin kernel; a native kernel has none.
    pub fn metadata(&self) -> Option<&CubinMetadata> {
        match self {
            Self::Cubin { metadata, .. } => Some(metadata),
            Self::Native { .. } => None,
        }
    }

    /// The launch metadata of this kernel, which `operator` launches as a cubin.
    ///
    /// # Errors
    ///
    /// [`Error::KernelForm`] when the kernel is native.
    pub fn cubin(&self, operator: &'static str) -> Result<&CubinMetadata> {
        self.metadata().ok_or_else(|| Error::KernelForm {
            operator,
            kernel: self.name().to_owned(),
            expected: "cubin",
            actual: "native",
        })
    }

    /// Whether this kernel is a cubin.
    pub const fn is_cubin(&self) -> bool {
        matches!(self, Self::Cubin { .. })
    }

    /// Launch this cubin kernel with `grid` and `arguments`.
    ///
    /// A launch on a capturing stream is captured; the operator is written so that it is, and the
    /// nodes it adds are what a rebind later rewrites.
    pub fn launch(
        &self,
        grid: LaunchGrid,
        arguments: &mut Arguments,
        stream: &Stream,
    ) -> Result<()> {
        let Self::Cubin {
            function, metadata, ..
        } = self
        else {
            return Err(Error::KernelForm {
                operator: "launch",
                kernel: self.name().to_owned(),
                expected: "cubin",
                actual: "native",
            });
        };
        let parameters = arguments.parameters(metadata)?;

        // The grid is the operator's; the block, the dynamic shared memory, the cluster,
        // programmatic dependent launch and cooperative launch are the module's own metadata.
        let config = LaunchConfig {
            grid: grid.blocks,
            block: [metadata.threads(), 1, 1],
            shared_memory: metadata.shared,
            // A cluster of one block is no cluster: the attribute is only set when the module
            // asks for a real one.
            cluster: (metadata.num_ctas > 1).then(|| Cluster::new([metadata.num_ctas, 1, 1])),
            pdl: metadata.launch_pdl,
            cooperative: metadata.launch_cooperative_grid,
        };
        // SAFETY: `arguments.parameters(metadata)` validated every parameter count, name, and
        // value against the cubin's declared signature and owns the backing word slots whose
        // pointers are passed in `parameters`; `stream` is live for the duration of the launch.
        unsafe { function.launch_ex(stream, &config, parameters) }.map_err(Error::Platform)
    }
}

impl Image {
    /// Calls this native module's entry with the call structure at `call` on `stream`; `message`
    /// is the same structure, which reports the entry's error text.
    ///
    /// # Safety
    ///
    /// `call` points to the structure the module's entry declares, laid out as its header states,
    /// and is `message`'s own address.
    pub(crate) unsafe fn native_raw(
        &self,
        call: *mut c_void,
        message: &dyn NativeCall,
        stream: &Stream,
    ) -> Result<()> {
        let Self::Native { entry, .. } = self else {
            return Err(Error::KernelForm {
                operator: "native",
                kernel: self.name().to_owned(),
                expected: "native",
                actual: "cubin",
            });
        };
        // The stream's context is current for the call, as it is for a cubin's launch: the
        // libraries an entry calls read the device from the calling thread.
        let status = stream
            .with_context(|| {
                // SAFETY: forwarded from the caller.
                unsafe { (entry.function)(call.cast_const(), stream_handle(stream)) }
            })
            .map_err(Error::Platform)?;
        if status == 0 {
            Ok(())
        } else {
            Err(Error::Native {
                entry: entry.name().to_owned(),
                status,
                message: message.message().map(str::to_owned),
            })
        }
    }

    /// Calls this native module's entry with positional [`crate::compute::Arg`] values packed into
    /// its C call struct according to [`NativeMetadata`], on `stream` (or null stream in host-only
    /// unit tests).
    pub fn native_positional(
        &self,
        arguments: &[crate::compute::Arg<'_>],
        stream: Option<&Stream>,
    ) -> Result<()> {
        let Self::Native {
            entry, metadata, ..
        } = self
        else {
            return Err(Error::KernelForm {
                operator: "launch",
                kernel: self.name().to_owned(),
                expected: "native",
                actual: "cubin",
            });
        };

        let meta = metadata.as_ref().ok_or_else(|| {
            Error::Metadata(format!(
                "native module `{}` lacks metadata.json required for positional launch",
                entry.name()
            ))
        })?;
        let (mut buffer, error_span) = meta.pack_positional(arguments)?;
        let ptr = buffer.as_mut_ptr().cast::<c_void>();
        let status = match stream {
            Some(stream) => stream
                .with_context(|| {
                    // SAFETY: `ptr` points to a C-aligned buffer matching the module's declared
                    // `NativeMetadata` signature for the duration of this synchronous FFI call.
                    unsafe { (entry.function)(ptr.cast_const(), stream_handle(stream)) }
                })
                .map_err(Error::Platform)?,
            None => {
                // SAFETY: same layout guarantee; null stream is used only for host-only tests.
                unsafe { (entry.function)(ptr.cast_const(), std::ptr::null_mut()) }
            }
        };

        if status == 0 {
            return Ok(());
        }
        let message = error_span.and_then(|(offset, len)| {
            let slice = buffer.get(offset..offset + len)?;
            let nul = slice.iter().position(|&b| b == 0).unwrap_or(slice.len());
            if nul == 0 {
                return None;
            }
            Some(String::from_utf8_lossy(&slice[..nul]).into_owned())
        });
        Err(Error::Native {
            entry: entry.name().to_owned(),
            status,
            message,
        })
    }
}

impl Image {
    /// Hands this native module's call in `arguments` to its plan entry under `planner`
    /// ([`crate::plan`]). A cubin and a module that exports no plan entry plan nothing.
    pub(crate) fn plan(
        &self,
        planner: &crate::plan::Planner,
        arguments: &mut [crate::compute::Arg<'_>],
    ) -> Result<()> {
        // SAFETY: `with_call` passes the call structure the module's entries declare, valid for
        // the closure.
        self.with_call(arguments, |call, message| unsafe {
            planner.plan(self, call, message)
        })
        .map(Option::unwrap_or_default)
    }

    /// The bytes of device workspace a launch of this native module's call in `arguments`
    /// takes, which its plan entry states for the shape ([`crate::plan::workspace`]), on
    /// `stream`'s device; zero for a cubin and a module that exports no plan entry.
    pub(crate) fn workspace(
        &self,
        arguments: &mut [crate::compute::Arg<'_>],
        stream: &platform::Stream,
    ) -> Result<u64> {
        // SAFETY: as in `plan`.
        self.with_call(arguments, |call, message| unsafe {
            crate::plan::workspace(self, call, message, stream)
        })
        .map(Option::unwrap_or_default)
    }

    /// Runs `body` over this native module's call structure for `arguments`, when the module
    /// exports a plan entry: the structure itself, or the positional values packed into it as
    /// [`Image::native_positional`] packs them, with what reads the error text an entry wrote
    /// into it. `None` for a cubin and a module that exports no plan entry.
    fn with_call<T>(
        &self,
        arguments: &mut [crate::compute::Arg<'_>],
        body: impl FnOnce(*mut c_void, &dyn Fn() -> Option<String>) -> Result<T>,
    ) -> Result<Option<T>> {
        let Self::Native {
            plan: Some(_),
            metadata,
            entry,
            ..
        } = self
        else {
            return Ok(None);
        };
        match arguments {
            [crate::compute::Arg::Native(call)] => {
                let pointer = std::ptr::from_mut::<dyn NativeCall>(&mut **call).cast::<c_void>();
                let message = || call.message().map(str::to_owned);
                body(pointer, &message).map(Some)
            }
            positional => {
                let meta = metadata.as_ref().ok_or_else(|| {
                    Error::Metadata(format!(
                        "native module `{}` lacks metadata.json required for positional launch",
                        entry.name()
                    ))
                })?;
                let (mut buffer, error_span) = meta.pack_positional(positional)?;
                let pointer = buffer.as_mut_ptr().cast::<c_void>();
                let message = || {
                    let (offset, len) = error_span?;
                    // SAFETY: the entry returned before this reads the buffer it wrote, which
                    // `pack_positional` sized past the error span.
                    let bytes =
                        unsafe { std::slice::from_raw_parts(pointer.cast::<u8>(), offset + len) };
                    let slice = bytes.get(offset..)?;
                    let nul = slice.iter().position(|&b| b == 0).unwrap_or(slice.len());
                    (nul > 0).then(|| String::from_utf8_lossy(&slice[..nul]).into_owned())
                };
                body(pointer, &message).map(Some)
            }
        }
    }
}

impl std::fmt::Debug for Image {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Cubin { metadata, .. } => formatter
                .debug_struct("Image::Cubin")
                .field("metadata", metadata)
                .finish_non_exhaustive(),
            Self::Native {
                entry, metadata, ..
            } => formatter
                .debug_struct("Image::Native")
                .field("entry", &entry.name())
                .field("metadata", metadata)
                .finish_non_exhaustive(),
        }
    }
}

/// One argument of a launch, in the kernel's parameter order.
pub enum Arg<'a> {
    /// A tensor the kernel reads: its address.
    Read(&'a Operand),
    /// A tensor the kernel writes: its address.
    Write(&'a Operand),
    /// A device address that is no tensor of the call, such as the scratch a kernel is lent:
    /// the address a view starts at, whatever element type the kernel reads there.
    Pointer(&'a Operand),
    I32(i32),
    U32(u32),
    I64(i64),
    U64(u64),
    F32(f32),
    F64(f64),
    /// The call structure of a native module's entry: its one argument.
    Native(&'a mut dyn NativeCall),
}

/// Holds the lease of `operand`, an argument of a launch, for the capture in progress on this
/// thread: what keeps a launch from capturing an address no lease covers.
///
/// # Errors
///
/// [`Error::Unleased`] for an operand of no lease at an address other than zero while a capture
/// is in progress: an operand over memory no owner lent, whose address the graph would keep
/// beyond any guarantee that it stays mapped.
pub(crate) fn hold_operand(operand: &Operand) -> Result<()> {
    if !crate::base::capturing() {
        return Ok(());
    }
    match operand.lease() {
        Some(lease) => {
            crate::base::hold(lease);
            Ok(())
        }
        None if operand.ptr().address() == 0 => Ok(()),
        None => Err(Error::Unleased {
            address: operand.ptr().address(),
        }),
    }
}

/// The bytes one pair's difference takes: two FP32 numbers, the largest difference and the
/// reference's largest magnitude (`difference`).
pub(crate) const DIFFERENCE_BYTES: u64 = 8;

/// The pairs whose differences a comparison's region holds at its start until they are read.
pub(crate) const PENDING_PAIRS: u64 = 4096;

/// The bytes at the start of a comparison's region its pending differences take
/// ([`PENDING_PAIRS`]); a call's shadow outputs are carved after them.
pub(crate) const DIFFERENCES_AREA: u64 = DIFFERENCE_BYTES * PENDING_PAIRS;

/// Whole-byte extent of `real` for shadow output allocation.
pub(crate) fn whole_bytes(real: &Operand) -> Result<u64> {
    let width = crate::abi::bytes(real.dtype).ok_or_else(|| {
        Error::Shape(format!(
            "{} elements have no whole-byte size; a shadow output cannot address them",
            crate::abi::name(real.dtype)
        ))
    })?;
    Ok(real.numel() * width)
}

/// The bytes a comparison's region takes for one call that writes `written`, each tensor's bytes
/// and the bound of what the call writes of it: the differences area its pending differences
/// take ([`PENDING_PAIRS`]), then the shadow outputs of the tensors, each from an
/// [`crate::base::ALIGNMENT`] boundary: what a profile run records of every call, which sizes the
/// region. A tensor the call writes whole (no bound) takes its bytes once, the shadow output its
/// candidate writes; a tensor the call writes part of, at most the bytes its bound states
/// ([`crate::Extents::bounds`]), takes that bound twice, the parts it kept before the call (and
/// the reference's after it) and the candidate's ([`crate::Comparison::lend`]). A tensor of
/// elements of no whole-byte size is never lent, and its caller states none.
pub fn shadow_bytes(written: impl IntoIterator<Item = (u64, Option<u64>)>) -> u64 {
    let areas = written.into_iter().flat_map(|(whole, bound)| match bound {
        None => [Some(whole), None],
        Some(bound) => [Some(whole.min(bound)); 2],
    });
    let areas = areas.flatten();
    let (end, areas) = areas.fold((0_u64, 0_u64), |(end, areas), bytes| {
        (
            end.next_multiple_of(crate::base::ALIGNMENT) + bytes,
            areas + 1,
        )
    });
    match areas {
        0 => 0,
        _ => DIFFERENCES_AREA + end,
    }
}

/// How a call a package's module makes itself of an operator the base knows the arguments of
/// states what it writes of its tensors, for the operator at `key`: the call's [`Extents`] made
/// from its arguments as the operator's kernel takes them ([`Args::list`](crate::Args::list)),
/// for an operator whose call writes part of its tensors (`copy_pages`, and the shared layers'
/// `index_put`); `None` for every other, whose call may write every element of each. The made
/// extents fail for a call of other arguments than the operator's.
pub type ModuleExtents = fn(&[Argument<'_>]) -> Result<Box<dyn Extents>>;

/// The [`ModuleExtents`] of the operator at `key`.
#[must_use]
pub fn module_extents(key: &str) -> Option<ModuleExtents> {
    match key.split('/').next() {
        Some(crate::rows::CopyPages::NAME) => Some(|arguments| {
            crate::rows::PagesArgs::listed(arguments).map(|args| Box::new(args) as Box<dyn Extents>)
        }),
        Some(crate::rows::INDEX_PUT) => Some(|arguments| {
            crate::rows::PutArgs::listed(arguments).map(|args| Box::new(args) as Box<dyn Extents>)
        }),
        _ => None,
    }
}
