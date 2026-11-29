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

use std::borrow::Cow;
use std::collections::BTreeMap;
use std::ffi::{c_char, c_void};
use std::sync::Arc;

use platform::{
    Cluster, Device, DeviceAttribute, DevicePtr, Function, FunctionAttribute, LaunchConfig, Lease,
    Library, NativeLibrary, Stream,
};

use crate::abi::{self, MESSAGE};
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
/// module launches). Declared to the packages as `evoserve_load_call` (`evoserve_load.h`,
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
        if crate::context::hold_operand(view).is_err() {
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
    /// The C entry symbol name (typically `"evoserve_launch"`).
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
    ///   `error`, such as `evoserve_moe_sort_call`).
    /// - `"<type>=<literal>"` writes a fixed scalar value of `<type>` (for signed sentinel fields
    ///   such as `window_left: i64=-1` in `evoserve_dense_attention_call`).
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
                // such as `evoserve_dense_attention_call::scale` is lossless.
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
        Ok(Self::Native {
            library,
            entry,
            metadata,
        })
    }

    /// Hand this native kernel's module the directory of its files through its load entry.
    ///
    /// `entry` is the module's load entry ([`crate::LOAD_ENTRY`]); the entry records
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
    /// A package's launch entry is the one [`Self::native`] calls; a lifecycle entry around it is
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

    /// Call this native kernel's entry with `call` on `stream`.
    ///
    /// # Safety
    ///
    /// `call` is the structure the package's entry declares, with the layout the package's header
    /// gives it; the entry's signature is [`Entry`].
    pub unsafe fn native<C: NativeCall>(&self, call: &mut C, stream: &Stream) -> Result<()> {
        let Self::Native { entry, .. } = self else {
            return Err(Error::KernelForm {
                operator: "native",
                kernel: self.name().to_owned(),
                expected: "native",
                actual: "cubin",
            });
        };
        // An entry computes on the device the calling thread holds current, as the libraries it
        // calls read it (`cudaGetDevice`), so the stream's context is current for the call as it
        // is for a cubin's launch: a thread that issues the work of several devices would
        // otherwise run the entry for another device than its stream's.
        let status = stream
            .with_context(|| {
                // SAFETY: forwarded from the caller: the entry is this package's `Entry`, and the
                // call structure has the layout the package's header declares for it.
                unsafe { (entry.function)(call as *mut C as *const c_void, stream_handle(stream)) }
            })
            .map_err(Error::Platform)?;
        if status == 0 {
            Ok(())
        } else {
            Err(Error::Native {
                entry: entry.name().to_owned(),
                status,
                message: call.message().map(str::to_owned),
            })
        }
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

#[cfg(test)]
mod kernel_tests {
    use super::{Arguments, CubinMetadata, DevicePtr, Image, NativeLibrary, Replacement};
    use crate::{Error, Operand};
    use tensor::DType;

    /// A metadata record of `_kernel` taking `signature` (a JSON object, in parameter order) and
    /// `global_scratch_size` bytes of global scratch, the other fields as Triton writes them for a
    /// plain kernel.
    fn metadata(signature: &str, global_scratch_size: u64) -> CubinMetadata {
        let signature: serde_json::Value =
            serde_json::from_str(signature).expect("the signature is a JSON object");
        let record = serde_json::json!({
            "name": "_kernel",
            "num_warps": 4,
            "shared": 0,
            "num_ctas": 1,
            "launch_pdl": false,
            "launch_cooperative_grid": false,
            "signature": signature,
            "global_scratch_size": global_scratch_size,
            "global_scratch_align": 1,
            "profile_scratch_size": 0,
            "profile_scratch_align": 1,
            "definitions": {"BLOCK": 1024, "PDL": false},
        });
        CubinMetadata::parse(record.to_string().as_bytes()).expect("the metadata parses")
    }

    /// A module compiled from another source of the same call takes the call's launch when it
    /// states the launch interface the call reads (its parameters, scratch, definitions, cluster
    /// and launch modes), with its own block and dynamic shared memory; other definitions make the
    /// call's launch another, which a capture states; other parameters fit no launch of the call.
    #[test]
    fn a_module_of_the_same_launch_interface_takes_the_launch() {
        let kept = metadata(r#"{"x_ptr": "*bf16", "n": "i32"}"#, 0);
        let mut other_block = kept.clone();
        other_block.num_warps = 8;
        other_block.shared = 4096;
        assert_eq!(
            kept.replacement(&other_block).unwrap(),
            Replacement::Function
        );

        let mut other_definitions = kept.clone();
        other_definitions
            .definitions
            .insert("BLOCK".to_owned(), serde_json::json!(2048));
        assert_eq!(
            kept.replacement(&other_definitions).unwrap(),
            Replacement::Capture
        );
        let mut other_cluster = kept.clone();
        other_cluster.num_ctas = 2;
        assert_eq!(
            kept.replacement(&other_cluster).unwrap(),
            Replacement::Capture
        );

        let other_parameters = metadata(r#"{"x_ptr": "*bf16", "n": "i32", "m": "i32"}"#, 0);
        assert!(matches!(
            kept.replacement(&other_parameters),
            Err(Error::Signature { .. })
        ));
    }

    /// The words the driver reads at each of `parameters`' addresses.
    fn read(parameters: &[*mut std::ffi::c_void]) -> Vec<u64> {
        parameters
            .iter()
            // SAFETY: every entry points at a word the arguments own and keep while borrowed.
            .map(|&parameter| unsafe { *(parameter as *const u64) })
            .collect()
    }

    /// The refusal of `arguments` launching `module`: the operator, the kernel and the problem.
    fn refusal(
        arguments: &mut Arguments,
        module: &CubinMetadata,
    ) -> (&'static str, String, String) {
        match arguments.parameters(module) {
            Err(Error::Signature {
                operator,
                kernel,
                problem,
            }) => (operator, kernel, problem),
            Err(other) => panic!("a disagreement is a signature refusal, not {other}"),
            Ok(_) => panic!("the words disagree with the signature and were accepted"),
        }
    }

    #[test]
    fn a_launch_passes_each_named_word_in_its_parameters_type_then_the_two_scratch_addresses() {
        let module = metadata(
            r#"{"x":"*bf16","rows":"i32","offset":"i64","eps":"fp32","wide":"fp64","bits":"u8"}"#,
            0,
        );
        let mut arguments = Arguments::new("operator");
        arguments
            .pointer(
                "x",
                &Operand::meta(DevicePtr::from_address(0x1000), DType::U8, &[1]),
            )
            .u32("rows", 7)
            .i32("offset", -3)
            .f32("eps", 0.5)
            .f64("wide", 0.25)
            .flag("bits", true);

        // The program's six parameters, then the global and the profile scratch address Triton's
        // launcher appends and its PTX declares whatever their size is. The driver reads each
        // parameter's bytes from the low bytes of its word: `-3` is the `i64` two's complement.
        let words = read(arguments.parameters(&module).unwrap());
        assert_eq!(
            words,
            [
                0x1000,
                7,
                (-3_i64) as u64,
                u64::from(0.5_f32.to_bits()),
                0.25_f64.to_bits(),
                1,
                0,
                0
            ]
        );
    }

    /// A pointer parameter indexes its operand in the elements its type states: a view of
    /// another element size is refused before the launch, whatever access it was lent with,
    /// while a view of the same size (an `I32` view of `U32` bits) and a byte pointer, which a
    /// C entry's opaque buffer is, take it.
    #[test]
    fn a_pointer_parameter_refuses_an_operand_of_another_element_size() {
        let module = metadata(r#"{"cache_ptr":"*bf16","n":"i32"}"#, 0);
        let lent = super::Operand::meta(DevicePtr::from_address(0x2000), tensor::DType::I32, &[4]);

        let mut arguments = Arguments::new("operator");
        arguments.view("cache_ptr", &lent).u32("n", 4);
        match arguments.parameters(&module).unwrap_err() {
            Error::Signature { problem, .. } => {
                assert!(problem.contains("`cache_ptr`"), "{problem}");
            }
            other => panic!("expected a signature refusal, not {other}"),
        }

        let halves =
            super::Operand::meta(DevicePtr::from_address(0x2000), tensor::DType::F16, &[4]);
        let mut arguments = Arguments::new("operator");
        arguments.view("cache_ptr", &halves).u32("n", 4);
        assert_eq!(
            read(arguments.parameters(&module).unwrap()),
            [0x2000, 4, 0, 0]
        );

        let bytes = metadata(r#"{"buffer":"*u8","n":"i32"}"#, 0);
        let mut arguments = Arguments::new("operator");
        arguments.view("buffer", &lent).u32("n", 16);
        assert_eq!(
            read(arguments.parameters(&bytes).unwrap()),
            [0x2000, 16, 0, 0]
        );
    }

    #[test]
    fn a_signature_that_names_its_scratch_is_not_counted_twice() {
        // Triton 3.7's metadata may record the two scratch addresses inside the signature, and the
        // launch appends those two slots itself. A module of two parameters therefore takes two
        // packed words, not four.
        let module = metadata(
            r#"{"x":"*bf16","rows":"i32","global_scratch":"*i8","profile_scratch":"*i8"}"#,
            0,
        );
        let mut arguments = Arguments::new("operator");
        arguments
            .pointer(
                "x",
                &Operand::meta(DevicePtr::from_address(0x1000), DType::U8, &[1]),
            )
            .u32("rows", 7);
        assert_eq!(arguments.parameters(&module).unwrap().len(), 4);
    }

    #[test]
    fn a_list_of_another_length_is_refused_with_both_lists() {
        let module = metadata(r#"{"x":"*bf16","rows":"i32","eps":"fp32"}"#, 0);
        let mut short = Arguments::new("rms_norm");
        short
            .pointer(
                "x",
                &Operand::meta(DevicePtr::from_address(0x1000), DType::U8, &[1]),
            )
            .u32("rows", 7);

        let (operator, kernel, problem) = refusal(&mut short, &module);
        assert_eq!((operator, kernel.as_str()), ("rms_norm", "_kernel"));
        assert!(problem.contains("packs 2 words (`x`, `rows`)"), "{problem}");
        assert!(problem.contains("takes 3 parameters"), "{problem}");
        assert!(problem.contains("`eps`: fp32"), "{problem}");
    }

    #[test]
    fn a_word_named_for_another_parameter_is_refused_by_position_and_both_names() {
        // Two words of one type packed in each other's place: the count and every kind agree, and
        // only the names tell the program would read the row count as the column count.
        let module = metadata(r#"{"x":"*bf16","rows":"i32","columns":"i32"}"#, 0);
        let mut swapped = Arguments::new("operator");
        swapped
            .pointer(
                "x",
                &Operand::meta(DevicePtr::from_address(0x1000), DType::U8, &[1]),
            )
            .u32("columns", 64)
            .u32("rows", 7);

        let (operator, kernel, problem) = refusal(&mut swapped, &module);
        assert_eq!((operator, kernel.as_str()), ("operator", "_kernel"));
        assert!(
            problem.contains("packs `columns` at position 1, where the kernel takes `rows`"),
            "{problem}"
        );
    }

    #[test]
    fn a_scalar_where_the_program_reads_an_address_is_refused_and_so_is_the_reverse() {
        let module = metadata(r#"{"x":"*bf16","rows":"i32"}"#, 0);

        let mut scalar = Arguments::new("operator");
        scalar.u64("x", 0x1000).u32("rows", 7);
        let (_, _, problem) = refusal(&mut scalar, &module);
        assert!(
            problem.contains("the integer 4096 for `x` at position 0"),
            "{problem}"
        );
        assert!(problem.contains("`*bf16`"), "{problem}");

        let mut address = Arguments::new("operator");
        address
            .pointer(
                "x",
                &Operand::meta(DevicePtr::from_address(0x1000), DType::U8, &[1]),
            )
            .pointer(
                "rows",
                &Operand::meta(DevicePtr::from_address(0x2000), DType::U8, &[1]),
            );
        let (_, _, problem) = refusal(&mut address, &module);
        assert!(
            problem.contains("the device address 0x2000 for `rows` at position 1"),
            "{problem}"
        );
    }

    #[test]
    fn an_integer_the_parameters_type_does_not_hold_is_refused() {
        // A `u32` fills an `i32` parameter while the `i32` holds it; beyond `i32::MAX` the program
        // would read a negative number.
        let module = metadata(r#"{"rows":"i32","bits":"u16"}"#, 0);

        let mut wide = Arguments::new("operator");
        wide.u32("rows", 3_000_000_000).u32("bits", 1);
        let (_, _, problem) = refusal(&mut wide, &module);
        assert!(
            problem.contains("the integer 3000000000 for `rows` at position 0"),
            "{problem}"
        );
        assert!(
            problem.contains("`i32` parameter does not hold"),
            "{problem}"
        );

        let mut negative = Arguments::new("operator");
        negative.i32("rows", 1).i64("bits", -1);
        let (_, _, problem) = refusal(&mut negative, &module);
        assert!(problem.contains("the integer -1 for `bits`"), "{problem}");
        assert!(problem.contains("`u16`"), "{problem}");
    }

    #[test]
    fn a_float_and_an_integer_never_fill_each_others_parameters() {
        let module = metadata(r#"{"eps":"fp32","rows":"i32"}"#, 0);

        let mut integer = Arguments::new("operator");
        integer.u32("eps", 1).u32("rows", 7);
        let (_, _, problem) = refusal(&mut integer, &module);
        assert!(problem.contains("`eps` at position 0"), "{problem}");

        let mut float = Arguments::new("operator");
        float.f32("eps", 1e-6).f32("rows", 7.0);
        let (_, _, problem) = refusal(&mut float, &module);
        assert!(problem.contains("the f32 7 for `rows`"), "{problem}");

        // A float of either width fills a floating parameter as the parameter's type: the
        // `f64` reaches the `fp32` parameter as the FP32 number nearest it.
        let mut double = Arguments::new("operator");
        double.f64("eps", 1e-6).u32("rows", 7);
        let words = read(double.parameters(&module).unwrap());
        assert_eq!(words[..2], [u64::from(1e-6_f32.to_bits()), 7]);
    }

    #[test]
    fn a_parameter_of_a_type_no_word_fills_is_refused_by_name() {
        let module = metadata(r#"{"descriptor":"nvTmaDesc"}"#, 0);
        let mut arguments = Arguments::new("operator");
        arguments.u64("descriptor", 0);
        let (_, _, problem) = refusal(&mut arguments, &module);
        assert!(
            problem.contains("parameter 0 `descriptor` is `nvTmaDesc`"),
            "{problem}"
        );
    }

    #[test]
    fn global_scratch_is_a_value_the_caller_supplies_and_its_absence_is_refused() {
        let module = metadata(r#"{"x":"*bf16"}"#, 4096);
        let mut arguments = Arguments::new("operator");
        arguments.pointer(
            "x",
            &Operand::meta(DevicePtr::from_address(0x1000), DType::U8, &[1]),
        );
        arguments.scratch(Some(&Operand::meta(
            DevicePtr::from_address(0x2000),
            DType::U8,
            &[1],
        )));
        // One declared parameter and the two scratch addresses, the global one supplied.
        assert_eq!(
            read(arguments.parameters(&module).unwrap()),
            [0x1000, 0x2000, 0]
        );

        let mut without = Arguments::new("operator");
        without.pointer(
            "x",
            &Operand::meta(DevicePtr::from_address(0x1000), DType::U8, &[1]),
        );
        let (_, _, problem) = refusal(&mut without, &module);
        assert!(problem.contains("global scratch"), "{problem}");
    }

    /// A load entry that refuses the module's directory refuses the module, with the entry's
    /// status: a module installed without its directory would fail at its first launch instead.
    /// `getpid` stands in for an entry that returns a nonzero status.
    #[test]
    fn a_load_entry_s_refusal_refuses_the_module() {
        let library = NativeLibrary::open("libc.so.6").expect("the C library loads");
        let kernel = Image::load_native(library, "getpid").expect("the entry resolves");
        let refused = kernel
            .load_directory("getpid", std::path::Path::new("/module"))
            .unwrap_err();
        assert!(
            matches!(&refused, Error::Native { entry, status, .. } if entry == "getpid" && *status != 0),
            "{refused}"
        );
        let missing = kernel
            .load_directory(
                "evoserve_no_such_load_entry",
                std::path::Path::new("/module"),
            )
            .unwrap_err();
        assert!(
            missing.to_string().contains("evoserve_no_such_load_entry"),
            "{missing}"
        );
    }
}

// ---------------------------------------------------------------------------
// Operand
// ---------------------------------------------------------------------------

use std::fmt;

use tensor::{DType, Layout, Shape};

/// A view of device memory: an address, an element type, extents and element strides, and the
/// lease of the memory it views.
///
/// The address is the first element; a kernel indexes from it with the strides, so a view of a
/// larger tensor needs no copy to be passed to an operator. A view of device memory carries the
/// lease of the range it lies in (`platform::Lease`), which a capture keeps for the graph it makes
/// (`crate::context::hold_operand`): every view made from a tensor ([`crate::operand`]) or from a
/// lease ([`Operand::leased`]) has one, and a view derived from another ([`Operand::narrow`],
/// [`Operand::reshape`]) keeps it. A view of no lease ([`Operand::meta`]) states an address and
/// backs nothing: a meta forward's, an argument a kernel never dereferences, a test's; a capture
/// refuses to launch over one at any address but zero.
///
/// A view's address is its own: it cannot be moved to memory its lease does not lend.
///
/// ```compile_fail
/// fn moved(view: &mut ops::Operand) {
///     view.ptr = platform::DevicePtr::from_address(0x1000);
/// }
/// ```
#[derive(Clone)]
pub struct Operand {
    /// The address of the first element.
    ptr: DevicePtr,
    pub dtype: DType,
    /// The extents and element strides, starting at `ptr`: the start offset is always zero.
    layout: Layout,
    /// The lease of the memory the view lies in; `None` for a view of no memory.
    lease: Option<Lease>,
}

impl Operand {
    /// The row-major view of `dims` elements of `dtype` at the start of `lease`'s range.
    ///
    /// # Errors
    ///
    /// [`Error::Shape`] when the elements do not lie inside the range.
    pub fn leased(lease: &Lease, dtype: DType, dims: &[u64]) -> Result<Self> {
        Self::leased_layout(lease, dtype, &Layout::contiguous(words(dims)))
    }

    /// The view of `dims` elements of `dtype` at the start of `lease`'s range, `strides` elements
    /// apart along each axis.
    ///
    /// # Errors
    ///
    /// [`Error::Shape`] when `strides` has another number of axes than `dims`, or the last
    /// element does not lie inside the range.
    pub fn leased_strided(
        lease: &Lease,
        dtype: DType,
        dims: &[u64],
        strides: &[u64],
    ) -> Result<Self> {
        if dims.len() != strides.len() {
            return Err(Error::Shape(format!(
                "a view of {dims:?} elements at strides {strides:?}"
            )));
        }
        Self::leased_layout(
            lease,
            dtype,
            &Layout::new(Shape::from(words(dims)), words(strides), 0),
        )
    }

    /// The view `layout` states of the elements at the start of `lease`'s range.
    ///
    /// # Errors
    ///
    /// [`Error::Shape`] when an element the layout reaches does not lie inside the range.
    pub fn leased_layout(lease: &Lease, dtype: DType, layout: &Layout) -> Result<Self> {
        let view = Self::with_layout(Some(lease.clone()), lease.ptr(), dtype, layout);
        let span = view.span_bytes();
        if !lease.covers(lease.address(), span) {
            return Err(Error::Shape(format!(
                "a view of {:?} {} elements spans {span} bytes, past the {} its lease lends",
                view.dims(),
                abi::name(dtype),
                lease.bytes()
            )));
        }
        Ok(view)
    }

    /// The row-major view of `dims` elements of `dtype` at `ptr`, which backs no memory: a meta
    /// forward's, or an argument no kernel dereferences.
    pub fn meta(ptr: DevicePtr, dtype: DType, dims: &[u64]) -> Self {
        Self::with_layout(None, ptr, dtype, &Layout::contiguous(words(dims)))
    }

    /// As [`Operand::meta`], `strides` elements apart along each axis.
    ///
    /// # Panics
    ///
    /// When `strides` has another number of axes than `dims`.
    #[track_caller]
    pub fn meta_strided(ptr: DevicePtr, dtype: DType, dims: &[u64], strides: &[u64]) -> Self {
        assert_eq!(dims.len(), strides.len(), "one stride per axis");
        Self::with_layout(
            None,
            ptr,
            dtype,
            &Layout::new(Shape::from(words(dims)), words(strides), 0),
        )
    }

    /// The view `layout` states of the elements at `ptr`, of the memory `lease` lends: `ptr` is
    /// the address of the element at the layout's start, and the view keeps the layout's extents
    /// and strides. The caller checked that the view lies inside the lease.
    pub(crate) fn with_layout(
        lease: Option<Lease>,
        ptr: DevicePtr,
        dtype: DType,
        layout: &Layout,
    ) -> Self {
        Self {
            ptr,
            dtype,
            layout: Layout::new(layout.shape().clone(), layout.stride().to_vec(), 0),
            lease,
        }
    }

    /// The argument of an operand a call does not read: no elements of `U8` at address zero.
    ///
    /// An operator whose mode leaves an operand unused (the combine of an expert exchange reads
    /// no routes) still takes one; a kernel never dereferences it.
    pub fn unread() -> Self {
        Self::meta(DevicePtr::from_address(0), DType::U8, &[0])
    }

    /// The address of the first element.
    pub fn ptr(&self) -> DevicePtr {
        self.ptr
    }

    /// The lease of the memory the view lies in; `None` for a view of no memory.
    pub fn lease(&self) -> Option<&Lease> {
        self.lease.as_ref()
    }

    /// The bytes from the first element to the end of the last the view reaches: zero for a view
    /// of no element, and the packed bytes of an element type narrower than a byte.
    fn span_bytes(&self) -> u64 {
        if self.numel() == 0 {
            return 0;
        }
        let last: u64 = self
            .dims()
            .iter()
            .zip(self.strides())
            .map(|(&extent, &stride)| (extent as u64 - 1) * stride as u64)
            .sum();
        match abi::bytes(self.dtype) {
            Some(bytes) => (last + 1) * bytes,
            None => (last + 1).div_ceil(2),
        }
    }

    /// The extents and strides, starting at the view's address.
    pub fn layout(&self) -> &Layout {
        &self.layout
    }

    /// The extents.
    pub fn shape(&self) -> &Shape {
        self.layout.shape()
    }

    /// The extents, in order.
    pub fn dims(&self) -> &[usize] {
        self.layout.dims()
    }

    /// The element strides, in order.
    pub fn strides(&self) -> &[usize] {
        self.layout.stride()
    }

    /// The number of axes.
    pub fn rank(&self) -> usize {
        self.dims().len()
    }

    /// The extent of `axis`; zero past the last axis.
    ///
    /// An operator's check reads the axes it expects before it compares the view's shape with
    /// them, so a view of fewer axes reads zero there and is refused by the comparison rather
    /// than ending the process.
    pub fn dim(&self, axis: usize) -> u64 {
        self.dims().get(axis).map_or(0, |&dim| dim as u64)
    }

    /// The element stride of `axis`; zero past the last axis, as [`Operand::dim`].
    pub fn stride(&self, axis: usize) -> u64 {
        self.strides().get(axis).map_or(0, |&stride| stride as u64)
    }

    /// The extent of the last axis; zero for a view of no axis.
    pub fn last(&self) -> u64 {
        self.dims().last().map_or(0, |&dim| dim as u64)
    }

    /// The stride of the last axis; zero for a view of no axis.
    pub fn last_stride(&self) -> u64 {
        self.strides().last().map_or(0, |&stride| stride as u64)
    }

    /// The number of elements the view names, the product of the extents; one for a view of no
    /// axis.
    pub fn numel(&self) -> u64 {
        self.dims().iter().map(|&dim| dim as u64).product()
    }

    /// The number of rows the view names, the product of every extent but the last.
    pub fn rows(&self) -> u64 {
        self.dims().split_last().map_or(1, |(_, leading)| {
            leading.iter().map(|&dim| dim as u64).product()
        })
    }

    /// The same view at the start of `lease`'s range, e.g. its shadow buffer.
    ///
    /// # Errors
    ///
    /// [`Error::Shape`] when the view's elements do not lie inside the range.
    pub fn at(&self, lease: &Lease) -> Result<Self> {
        Self::leased_layout(lease, self.dtype, &self.layout)
    }

    /// The same elements under the extents `dims`, with the same element type and address.
    ///
    /// A view whose axes are row-major packed reshapes into the row-major packed view of the new
    /// extents: `[tokens, heads * head_dim]` refined to `[tokens, heads, head_dim]` strides
    /// `(heads * head_dim, head_dim, 1)`. A view that is not row-major cannot be reshaped without
    /// moving bytes, so its strides are kept and only the extents change - correct when the new
    /// extents refine or merge the last axis, which is the only reshape a strided view can
    /// express.
    pub fn reshape(&self, dims: &[u64]) -> Self {
        let layout = if self.is_row_major() {
            Layout::contiguous(words(dims))
        } else {
            Layout::new(Shape::from(words(dims)), self.strides().to_vec(), 0)
        };
        Self {
            layout,
            ..self.clone()
        }
    }

    /// Whether the axes are packed row-major: the last axis's stride is one and every axis's
    /// stride is the extent of the axis after it times that axis's stride.
    pub fn is_row_major(&self) -> bool {
        let mut expected = 1;
        for (&dim, &stride) in self.dims().iter().zip(self.strides()).rev() {
            if stride != expected {
                return false;
            }
            expected *= dim;
        }
        true
    }

    /// The bytes the view's elements occupy, when the element type has a whole-byte size.
    pub fn byte_len(&self) -> Result<u64> {
        let bytes = abi::bytes(self.dtype).ok_or_else(|| {
            Error::Shape(format!(
                "{} elements have no whole-byte size; its storage layout names its bytes",
                abi::name(self.dtype)
            ))
        })?;
        Ok(self.numel() * bytes)
    }

    /// The address of the element at `index`.
    pub fn element(&self, index: &[u64]) -> DevicePtr {
        let element = index
            .iter()
            .zip(self.strides())
            .map(|(value, &stride)| value * stride as u64)
            .sum::<u64>();
        self.offset_elements(element)
    }

    /// The `length` entries of `axis` starting at `start`, at the view's own strides: torch's
    /// `narrow`. Only that axis's extent and the address change, so the result names a subset of
    /// the same elements.
    ///
    /// # Errors
    ///
    /// An axis past the view's rank, or entries past the axis's extent.
    pub fn narrow(&self, axis: usize, start: u64, length: u64) -> Result<Self> {
        if axis >= self.rank() || start + length > self.dim(axis) {
            return Err(Error::Shape(format!(
                "entries {start}..{} of axis {axis} lie outside the view {:?}",
                start + length,
                self.dims()
            )));
        }
        let mut dims = self.dims().to_vec();
        dims[axis] = length as usize;

        Ok(Self {
            ptr: self.offset_elements(start * self.stride(axis)),
            dtype: self.dtype,
            layout: Layout::new(Shape::from(dims), self.strides().to_vec(), 0),
            lease: self.lease.clone(),
        })
    }

    /// The address `elements` elements further, when the element type has a whole-byte size.
    pub fn offset_elements(&self, elements: u64) -> DevicePtr {
        match abi::bytes(self.dtype) {
            Some(bytes) => DevicePtr::from_address(self.ptr.address() + elements * bytes),
            None => self.ptr,
        }
    }

    /// Check that this view is `dtype` with `last` elements on its last axis and a unit last
    /// stride, as every row-wise operator here reads it.
    ///
    /// A refusal names the view it refused: the operator alone does not say *which* of its operands
    /// disagrees with the call's key, and an operator with several same-typed operands (a residual, an
    /// activation's two halves, a projection's input and output) leaves the reader to guess.
    pub fn require_row(&self, operator: &'static str, dtype: DType, last: u64) -> Result<()> {
        if self.dtype != dtype {
            return Err(Error::argument(
                operator,
                format!(
                    "expected {} elements, found {} in the view {:?}",
                    abi::name(dtype),
                    abi::name(self.dtype),
                    self.dims()
                ),
            ));
        }
        if self.last() != last {
            return Err(Error::argument(
                operator,
                format!(
                    "expected {last} elements on the last axis, found {} in the view {:?}",
                    self.last(),
                    self.dims()
                ),
            ));
        }
        if self.last_stride() != 1 {
            return Err(Error::argument(
                operator,
                format!(
                    "expected a unit stride on the last axis, found {} in the view {:?}",
                    self.last_stride(),
                    self.dims()
                ),
            ));
        }
        Ok(())
    }

    /// Check that this view has the extents `dims`.
    pub fn require_shape(&self, operator: &'static str, dims: &[u64]) -> Result<()> {
        if !self.has_dims(dims) {
            return Err(Error::argument(
                operator,
                format!("expected shape {dims:?}, found {:?}", self.dims()),
            ));
        }
        Ok(())
    }

    /// Whether this view has the extents `dims`.
    pub fn has_dims(&self, dims: &[u64]) -> bool {
        self.rank() == dims.len()
            && self
                .dims()
                .iter()
                .zip(dims)
                .all(|(&ours, &theirs)| ours as u64 == theirs)
    }

    /// Check that this view has `rank` axes.
    pub fn require_rank(&self, operator: &'static str, rank: usize) -> Result<()> {
        if self.rank() != rank {
            return Err(Error::argument(
                operator,
                format!("expected {rank} axes, found {}", self.rank()),
            ));
        }
        Ok(())
    }
}

impl fmt::Debug for Operand {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("Operand")
            .field("ptr", &format_args!("{:#x}", self.ptr.address()))
            .field("dtype", &self.dtype)
            .field("shape", &self.dims())
            .field("strides", &self.strides())
            .finish()
    }
}

/// The extents or strides `values` as the tensor library's words.
fn words(values: &[u64]) -> Vec<usize> {
    values.iter().map(|&value| value as usize).collect()
}

#[cfg(test)]
mod operand_tests {
    use super::*;

    fn view(shape: &[u64], strides: &[u64]) -> Operand {
        Operand::meta_strided(DevicePtr::from_address(0x1000), DType::BF16, shape, strides)
    }

    #[test]
    fn a_reshape_of_a_packed_view_is_packed_at_its_new_extents() {
        // `[tokens, heads * head_dim]` refined to `[tokens, heads, head_dim]`: the elements do not
        // move, so the refined axes are row-major at the new extents. Carrying the packed pair over
        // left the head axis at stride one, which read a token's four heads as one element.
        let packed = view(&[15, 512], &[512, 1]);
        let refined = packed.reshape(&[15, 4, 128]);
        assert_eq!(refined.stride(0), 512);
        assert_eq!(refined.stride(1), 128);
        assert_eq!(refined.last_stride(), 1);
    }

    #[test]
    fn a_narrowed_view_moves_its_address_and_keeps_its_strides() {
        // Frames 1..3 of a `[3, 4, 8, 16]` raster: one frame is 128 BF16 elements, 256 bytes.
        let raster = view(&[3, 4, 8, 16], &[512, 128, 16, 1]);
        let frames = raster.narrow(1, 1, 2).unwrap();
        assert_eq!(frames.dims(), &[3, 2, 8, 16]);
        assert_eq!(frames.strides(), raster.strides());
        assert_eq!(frames.ptr().address(), 0x1000 + 256);
        // Rows of a matrix are the leading axis.
        let rows = view(&[6, 4], &[4, 1]).narrow(0, 5, 1).unwrap();
        assert_eq!(rows.ptr().address(), 0x1000 + 40);
        assert!(raster.narrow(1, 3, 2).is_err());
        assert!(raster.narrow(4, 0, 1).is_err());
    }

    #[test]
    fn a_reshape_of_a_strided_view_keeps_the_layout_it_cannot_move() {
        // A last axis that is not unit-strided cannot be repacked without a copy, so the strides are
        // the caller's and only the extents change.
        let strided = view(&[8, 16], &[512, 8]);
        let reshaped = strided.reshape(&[8, 2, 8]);
        assert_eq!(reshaped.stride(0), 512);
        assert_eq!(reshaped.stride(1), 8);
    }
}

// ---------------------------------------------------------------------------
// Operator registry
// ---------------------------------------------------------------------------

/// The identity a launch table names a kernel of the deployment's module by
/// ([`end_call`]): the module's instance resolved the call, so the registry of a generation holds
/// no entry for it.
pub const PACKAGE: &str = "package";

/// An operator: its name and the arguments of one call.
pub trait Op: 'static {
    /// The operator's name, the first segment of its kernels' keys.
    const NAME: &'static str;

    /// The tensors and values of one call. A call's arguments are cloned when two kernels compute
    /// the same call, as an update's comparison does, and the tensors it writes are marked
    /// (`#[derive(ops::Args)]`, `#[written]`) so the comparison lends the second kernel others.
    type Args<'a>: Args;

    /// The path under [`Self::NAME`] one call resolves its kernel at: what the operator's kernels
    /// specialize on, such as the phase of an attention or the element type of a weight. `NAME`
    /// and this path, joined by `/`, are the call's whole key; an operator that does not
    /// specialize returns nothing and its key is its name.
    fn key(_arguments: &Self::Args<'_>) -> String {
        String::new()
    }
}

/// The arguments of an operator's call: the tensors it writes.
///
/// Derived (`#[derive(ops::Args)]`) with every output, and every operand the call updates in
/// place, marked `#[written]`: a kernel's launch writes exactly those, so two kernels compute one
/// call on the same inputs when the second is lent other tensors in their place.
pub trait Args: Clone {
    /// Every tensor the call writes, in field order.
    fn written(&mut self) -> Vec<&mut crate::Operand>;

    /// The call's arguments as a package's kernel takes them ([`Packages::launch`]), in field
    /// order; `None` for an operator only a kernel of the process's base computes.
    ///
    /// Derived for the arguments of an operator marked `#[listed]`.
    fn list(&self) -> Option<Vec<Argument<'_>>> {
        None
    }
}

// ---------------------------------------------------------------------------
// The packages a call resolves in
// ---------------------------------------------------------------------------

/// One argument of a call as a package's kernel takes it: a tensor by its view, or a value.
///
/// A call's arguments are listed in the order its operator's arguments declare them
/// ([`Args::list`]), the order the package's declaration of the operator reads them in
/// (`evoserve::kernel::Op::from_arguments`).
#[derive(Clone, Debug)]
pub enum Argument<'a> {
    /// A tensor the call reads.
    Read(&'a crate::Operand),
    /// A tensor the call writes in place: an output the caller allocated, or an operand it
    /// updates.
    Write(&'a crate::Operand),
    /// An integer: a count, an extent, a flag, an enumerator's number, an element type's ABI
    /// number, or an element's bit pattern; wide enough for any `u64` and any `i64`.
    Integer(i128),
    /// A floating value, which the kernel converts to the type it computes in.
    Float(f64),
    /// A text, as a package names a block or states extents.
    Text(String),
}

/// A field of an operator's arguments as the package's kernel takes it ([`Argument`]).
pub trait Listed {
    /// Appends the field's arguments to `into`: a tensor the call writes when `written`
    /// (`#[written]`).
    fn list<'a>(&'a self, written: bool, into: &mut Vec<Argument<'a>>);
}

impl Listed for crate::Operand {
    fn list<'a>(&'a self, written: bool, into: &mut Vec<Argument<'a>>) {
        into.push(match written {
            true => Argument::Write(self),
            false => Argument::Read(self),
        });
    }
}

impl Listed for Vec<crate::Operand> {
    fn list<'a>(&'a self, written: bool, into: &mut Vec<Argument<'a>>) {
        self.as_slice().list(written, into);
    }
}

impl<const N: usize> Listed for [crate::Operand; N] {
    fn list<'a>(&'a self, written: bool, into: &mut Vec<Argument<'a>>) {
        self.as_slice().list(written, into);
    }
}

/// An optional tensor crosses as a list of none or one ([`Listed for [Operand]`](Listed)).
impl Listed for Option<crate::Operand> {
    fn list<'a>(&'a self, written: bool, into: &mut Vec<Argument<'a>>) {
        self.as_slice().list(written, into);
    }
}

/// A list of tensors crosses as its length and then each tensor, so the kernel takes as many as
/// the call passes.
impl Listed for [crate::Operand] {
    fn list<'a>(&'a self, written: bool, into: &mut Vec<Argument<'a>>) {
        into.push(Argument::Integer(self.len() as i128));
        for operand in self {
            operand.list(written, into);
        }
    }
}

/// An integer crosses as its value.
macro_rules! listed_integers {
    ($($integer:ty),*) => {
        $(impl Listed for $integer {
            fn list<'a>(&'a self, _: bool, into: &mut Vec<Argument<'a>>) {
                into.push(Argument::Integer(*self as i128));
            }
        })*
    };
}

listed_integers!(u8, u16, u32, u64, usize, i32, i64);

impl Listed for bool {
    fn list<'a>(&'a self, _: bool, into: &mut Vec<Argument<'a>>) {
        into.push(Argument::Integer(i128::from(*self)));
    }
}

impl Listed for f32 {
    fn list<'a>(&'a self, _: bool, into: &mut Vec<Argument<'a>>) {
        into.push(Argument::Float(f64::from(*self)));
    }
}

impl Listed for f64 {
    fn list<'a>(&'a self, _: bool, into: &mut Vec<Argument<'a>>) {
        into.push(Argument::Float(*self));
    }
}

/// A fixed number of values crosses as each value.
macro_rules! listed_arrays {
    ($($value:ty),*) => {
        $(impl<const N: usize> Listed for [$value; N] {
            fn list<'a>(&'a self, written: bool, into: &mut Vec<Argument<'a>>) {
                for value in self {
                    value.list(written, into);
                }
            }
        })*
    };
}

listed_arrays!(u32, u64, f32, f64);

/// A set of axes crosses as one word, bit `k` set for axis `k` (`evoserve::primitives`).
impl Listed for &[usize] {
    fn list<'a>(&'a self, _: bool, into: &mut Vec<Argument<'a>>) {
        let word = self
            .iter()
            .filter(|&&axis| axis < u64::BITS as usize)
            .fold(0_u64, |word, &axis| word | (1 << axis));
        into.push(Argument::Integer(i128::from(word)));
    }
}

/// An element type crosses as its ABI number ([`crate::abi::ElementType`]).
impl Listed for tensor::DType {
    fn list<'a>(&'a self, _: bool, into: &mut Vec<Argument<'a>>) {
        // An element type the ABI numbers none of crosses as a number no element type has, which
        // the kernel refuses.
        let number = crate::abi::ElementType::try_from(*self).map_or(-1, |element| element as i128);
        into.push(Argument::Integer(number));
    }
}

/// Implements [`Listed`] for fieldless enumerations: an enumerator crosses as its number, its
/// position in the enumeration's declaration, which the package's declaration of the operator
/// numbers alike.
#[macro_export]
macro_rules! listed_enumerations {
    ($($enumeration:ty),* $(,)?) => {
        $(impl $crate::Listed for $enumeration {
            fn list<'a>(&'a self, _: bool, into: &mut Vec<$crate::Argument<'a>>) {
                into.push($crate::Argument::Integer(*self as i128));
            }
        })*
    };
}

/// The kernels of the packages a computation in progress computes with, in which a call of the
/// base resolves its kernel ([`crate::call`]): the module registry of a generation's deployment
/// module over its built-in packages' module, the registry the computation's model resolves its
/// own calls in.
///
/// The base computes every operator through it, so a kernel is a package's and an edit of it is a
/// change of module, whichever side of the module boundary calls it.
pub trait Packages: Send + Sync {
    /// Launches the kernel registered at the most specific path that covers `key` over
    /// `arguments`, the tensors lent to the kernel for the call alone, and returns the path the
    /// kernel is registered at.
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] when no kernel covers `key`, or the kernel's refusal.
    fn launch(&self, key: &str, arguments: &[Argument<'_>]) -> Result<String>;
}

thread_local! {
    /// The packages the computation in progress on this thread computes with, innermost last.
    static PACKAGES: std::cell::RefCell<Vec<Arc<dyn Packages>>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

/// Keeps the packages [`enter`] entered current on this thread; dropping it returns the ones
/// current before.
#[must_use = "the packages are current only until the guard drops"]
pub struct Entered {
    /// The guard stays on the thread whose stack it pops (a raw pointer is neither `Send` nor
    /// `Sync`).
    _thread: std::marker::PhantomData<*const ()>,
}

impl Drop for Entered {
    fn drop(&mut self) {
        PACKAGES.with(|entered| {
            entered.borrow_mut().pop();
        });
    }
}

/// Makes `packages` the packages the calls on this thread resolve in until the guard drops: what a
/// computation (a model's forward, its loading) enters for the calls it and the base make on its
/// behalf. Guards nest as scopes do, so a computation inside another (the reference side of a
/// compared call) resolves in its own packages and returns the outer one's.
pub fn enter(packages: Arc<dyn Packages>) -> Entered {
    PACKAGES.with(|entered| entered.borrow_mut().push(packages));
    Entered {
        _thread: std::marker::PhantomData,
    }
}

/// The packages calls on this thread resolve in, innermost first entered last ([`enter`]).
pub(crate) fn current_packages() -> Option<Arc<dyn Packages>> {
    PACKAGES.with(|entered| entered.borrow().last().cloned())
}

/// `name` and `path` joined by `/`, or `name` alone for an empty path.
pub(crate) fn join(name: &str, path: &str) -> String {
    if path.is_empty() {
        name.to_owned()
    } else {
        format!("{name}/{path}")
    }
}

#[cfg(test)]
mod native_positional_tests {
    use std::process::Command;

    use crate::compute::Arg;

    use super::*;

    /// Compiles a minimal C native library with `metadata.json`, loads it via
    /// [`Image::load_native_with_metadata`], and verifies unified positional packing (matching
    /// cubin launches) for both successful execution and error-buffer propagation.
    #[test]
    fn native_so_launches_via_unified_positional_arguments() {
        let dir = std::env::temp_dir().join(format!(
            "evoserve_native_positional_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("temp dir");

        let c_src = r#"
#include <stdint.h>
#include <string.h>

typedef struct {
    void* out;
    uint32_t count;
    int32_t fail;
    float scale;
    char error[128];
} TestCall;

int32_t evoserve_launch(TestCall* call, void* stream) {
    (void)stream;
    if (call->fail != 0) {
        strncpy(call->error, "intentional native failure", sizeof(call->error) - 1);
        call->error[sizeof(call->error) - 1] = '\0';
        return 7;
    }
    float* data = (float*)call->out;
    for (uint32_t i = 0; i < call->count; ++i) {
        data[i] = (float)(i + 1) * call->scale;
    }
    return 0;
}
"#;
        let c_path = dir.join("test_mod.c");
        let so_path = dir.join("module.so");
        std::fs::write(&c_path, c_src).expect("write C source");

        let compiled = Command::new("cc")
            .args(["-shared", "-fPIC", "-O2"])
            .arg(&c_path)
            .arg("-o")
            .arg(&so_path)
            .output()
            .expect("cc runs");
        assert!(
            compiled.status.success(),
            "cc failed: {}",
            String::from_utf8_lossy(&compiled.stderr)
        );

        let metadata: NativeMetadata = serde_json::from_str(
            r#"{
                "name": "evoserve_launch",
                "signature": {
                    "out": "*fp32",
                    "count": "u32",
                    "fail": "i32",
                    "scale": "fp32"
                },
                "error_bytes": 128
            }"#,
        )
        .expect("parse metadata");

        let library = platform::NativeLibrary::open(&so_path).expect("open native so");
        let image = Image::load_native_with_metadata(library, "evoserve_launch", Some(metadata))
            .expect("load native so");
        let mut output = [0.0f32; 4];
        // The host array the native entry writes, as a view of no lease: no capture reads it.
        let written = crate::Operand::meta(
            DevicePtr::from_address(output.as_mut_ptr() as u64),
            tensor::DType::F32,
            &[4],
        );

        // 1. Success path: positional arguments packed into C-aligned struct fields.
        let args = [
            Arg::Pointer(&written),
            Arg::U32(4),
            Arg::I32(0),
            Arg::F32(2.5),
        ];
        image
            .native_positional(&args, None)
            .expect("positional native launch succeeds");
        assert_eq!(output, [2.5, 5.0, 7.5, 10.0]);

        // 2. Error path: non-zero return reads trailing C error buffer.
        let fail_args = [
            Arg::Pointer(&written),
            Arg::U32(4),
            Arg::I32(1),
            Arg::F32(2.5),
        ];
        let err = image
            .native_positional(&fail_args, None)
            .expect_err("nonzero status fails");
        let msg = err.to_string();
        assert!(
            msg.contains("intentional native failure"),
            "unexpected error: {msg}"
        );

        // 3. Missing metadata must return an explicit Metadata error rather than blindly casting
        // raw 8-byte words into a C struct (UB).
        let library_no_meta = platform::NativeLibrary::open(&so_path).expect("reopen native so");
        let image_no_meta = Image::load_native(library_no_meta, "evoserve_launch")
            .expect("load native without meta");
        let no_meta_err = image_no_meta
            .native_positional(&args, None)
            .expect_err("missing metadata must be refused");
        assert!(
            matches!(no_meta_err, Error::Metadata(_)),
            "expected Error::Metadata, got {no_meta_err:?}"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Verifies inline `"char[512]"` error buffers (such as `evoserve_moe_sort_call`), fixed
    /// signed fields (`"i64=-1"`), and lossless `f32 -> f64` widening (`evoserve_dense_attention_call`).
    #[test]
    fn native_metadata_packs_inline_error_fixed_fields_and_f32_to_f64() {
        let moe_sort_meta: NativeMetadata = serde_json::from_str(
            r#"{
                "name": "evoserve_launch",
                "signature": {
                    "ids": "*i32",
                    "scales": "*u8",
                    "tile_to_expert": "*i32",
                    "tile_to_limit": "*i32",
                    "expanded_to_permuted": "*i32",
                    "permuted_to_expanded": "*i32",
                    "total_padded_tokens": "*i32",
                    "num_non_exiting_tiles": "*i32",
                    "tokens": "i64",
                    "top": "i64",
                    "experts": "i64",
                    "local_experts": "i64",
                    "local_offset": "i64",
                    "tile_tokens": "i64",
                    "scales_dtype": "i64",
                    "error": "char[512]",
                    "live_tokens": "*i32",
                    "permuted_to_token": "*i32"
                },
                "error_bytes": 0
            }"#,
        )
        .expect("parse moe_sort metadata");

        // Views of no lease at the addresses the packed fields state, by address: no capture
        // reads them.
        let views: Vec<crate::Operand> = (1..=9_u64)
            .map(|index| {
                crate::Operand::meta(
                    DevicePtr::from_address(index * 0x1000),
                    tensor::DType::U8,
                    &[1],
                )
            })
            .collect();
        let ptr = |address: u64| Arg::Pointer(&views[(address / 0x1000 - 1) as usize]);
        let (buf, span) = moe_sort_meta
            .pack_positional(&[
                ptr(0x1000),
                ptr(0x2000),
                ptr(0x3000),
                ptr(0x4000),
                ptr(0x5000),
                ptr(0x6000),
                ptr(0x7000),
                ptr(0x8000),
                Arg::U64(16),
                Arg::U64(8),
                Arg::U64(128),
                Arg::U64(128),
                Arg::U64(0),
                Arg::U64(128),
                Arg::U64(5),
                Arg::U64(0), // null live_tokens
                ptr(0x9000),
            ])
            .expect("pack moe_sort");
        assert_eq!(buf.len(), 648);
        assert_eq!(span, Some((120, 512)));
        assert_eq!(u64::from_le_bytes(buf[632..640].try_into().unwrap()), 0);
        assert_eq!(
            u64::from_le_bytes(buf[640..648].try_into().unwrap()),
            0x9000
        );

        let dense_meta: NativeMetadata = serde_json::from_str(
            r#"{
                "name": "evoserve_launch",
                "signature": {
                    "out": "*u8",
                    "scale": "fp64",
                    "window_left": "i64=-1",
                    "causal": "i64"
                },
                "error_bytes": 512
            }"#,
        )
        .expect("parse dense metadata");
        let (buf, span) = dense_meta
            .pack_positional(&[ptr(0x1000), Arg::F32(0.125), Arg::U64(0)])
            .expect("pack dense");
        assert_eq!(buf.len(), 32 + 512);
        assert_eq!(span, Some((32, 512)));
        assert_eq!(
            f64::from_le_bytes(buf[8..16].try_into().unwrap()),
            0.125_f64
        );
        assert_eq!(i64::from_le_bytes(buf[16..24].try_into().unwrap()), -1_i64);
        assert_eq!(i64::from_le_bytes(buf[24..32].try_into().unwrap()), 0_i64);
    }

    #[test]
    fn cubin_arguments_accept_zero_as_null_pointer_and_refuse_nonzero_scalar() {
        let meta = CubinMetadata::parse(
            serde_json::json!({
                "name": "_nullable",
                "num_warps": 4,
                "shared": 0,
                "num_ctas": 1,
                "launch_pdl": false,
                "launch_cooperative_grid": false,
                "signature": { "opt": "*i32" },
                "global_scratch_size": 0,
                "global_scratch_align": 1,
                "profile_scratch_size": 0,
                "profile_scratch_align": 1,
                "definitions": {}
            })
            .to_string()
            .as_bytes(),
        )
        .expect("metadata");
        let mut null_args = Arguments::new("test");
        null_args.u64("opt", 0);
        assert!(null_args.parameters(&meta).is_ok());

        let mut bad_args = Arguments::new("test");
        bad_args.u64("opt", 0x1000);
        assert!(bad_args.parameters(&meta).is_err());
    }
}
