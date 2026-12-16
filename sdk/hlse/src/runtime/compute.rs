//! `compute`: the device, collectives, kernel launches, and runner graph capture/replay.
//!
//! A model's `forward` calls operators ([`crate::kernel::call`]) and collectives. A kernel's
//! `launch` compiles its source for the host's device ([`module`]) and launches it
//! ([`launch`]). A runner executes a call on every rank ([`execute`]), or captures it once and
//! replays it ([`capture`], [`replay`]).

use serde::{Deserialize, Serialize};

use crate::Result;
use crate::abi::{self, Argument};
use crate::base;
pub use crate::boundary::Properties;
pub use crate::kernel::Arg;
use crate::model::{Batch, Forward};
pub use crate::runtime::collective;
use crate::schedule::Bucket;
use crate::tensor::{DType, Tensor};

/// One file of a kernel's source: a file of a package's kernel sources, the files of the
/// package's `kernels` directory, which the base reads and compiles. A module names the file and
/// never holds its text, so an edit of a kernel source leaves the module as it is and changes only
/// the modules the base compiles for the calls whose sources name the file. Written
/// [`crate::kernel_file!`], which names the file of the calling package.
///
/// Packages instantiate `File` with the default `'static` strings so descriptors stay `const` and
/// `Copy`; the host instantiates it with owned `String` when decoding module messages.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct File<S = &'static str> {
    /// The file's path in the compile job's workspace, as the source's modules name it.
    pub path: S,
    /// The package whose `kernels` directory holds the file, by its name.
    pub package: S,
    /// The file's path in that directory.
    pub file: S,
}

/// The directories of a package's tree that hold no source: build products — cargo's `target`,
/// and Python's bytecode cache `__pycache__`, which importing a kernel's module writes beside it —
/// and the repository's database `.git`. The base reads none of their files as a package's source
/// or as a file of its `kernels` directory.
pub const UNSOURCED: [&str; 3] = ["target", ".git", "__pycache__"];

/// The [`File`] of a kernel's source at `$file` in the calling package's `kernels` directory,
/// which the compile job's workspace holds at `$path`:
///
/// ```ignore
/// const RULE: Source = Source::Cuda {
///     files: &[
///         hlse::kernel_file!("build.py", "recurrent/gdn_cuda_build.py"),
///         hlse::kernel_file!("gdn_cuda.cu", "recurrent/gdn_cuda.cu"),
///     ],
///     module: "build",
/// };
/// ```
#[macro_export]
macro_rules! kernel_file {
    ($path:literal, $file:literal) => {
        $crate::compute::File {
            path: $path,
            package: env!("CARGO_PKG_NAME"),
            file: $file,
        }
    };
}

/// The source of a kernel, in the language of its toolchain: each variant names one compiler of
/// the compile environment (`Triton`, `CuteDsl`, `Cuda`).
///
/// Packages use the default borrowed `'static` representation (`&'static str`, `&'static [File]`)
/// so source declarations remain `const` and `Copy`. The host, operator dispatch, and compile
/// cache instantiate `Source` with owned strings (`String`) and their file collections (`Vec`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Source<S = &'static str, F = &'static [File<S>]> {
    /// A Triton program: the `@triton.jit` function `kernel` of the Python module `module`.
    Triton { files: F, module: S, kernel: S },
    /// A CuTe DSL program: the build module `module`, whose `spec(request)` states the
    /// compilation.
    CuteDsl { files: F, module: S },
    /// CUDA C++ compiled by nvcc: the build module `module`, whose `compile(request)` compiles it.
    Cuda { files: F, module: S },
}

impl<S: AsRef<str>, F> Source<S, F> {
    /// The module the compilation imports from the workspace.
    pub fn module(&self) -> &str {
        match self {
            Self::Triton { module, .. }
            | Self::CuteDsl { module, .. }
            | Self::Cuda { module, .. } => module.as_ref(),
        }
    }

    /// The Triton function a Triton program compiles; `None` for another kind.
    pub fn kernel(&self) -> Option<&str> {
        match self {
            Self::Triton { kernel, .. } => Some(kernel.as_ref()),
            Self::CuteDsl { .. } | Self::Cuda { .. } => None,
        }
    }

    /// A name for the source in logs and refusals: its module and, for Triton, its kernel.
    pub fn name(&self) -> String {
        match self.kernel() {
            Some(kernel) => format!("{}.{kernel}", self.module()),
            None => self.module().to_owned(),
        }
    }
}

impl<S, F> Source<S, F> {
    /// The source's files as a slice.
    pub fn files<T>(&self) -> &[T]
    where
        F: AsRef<[T]>,
    {
        match self {
            Self::Triton { files, .. } | Self::CuteDsl { files, .. } | Self::Cuda { files, .. } => {
                files.as_ref()
            }
        }
    }

    /// Transforms this source's strings and files while preserving its toolchain variant.
    pub fn map<S2, F2>(
        &self,
        map_str: impl Fn(&S) -> S2,
        map_files: impl FnOnce(&F) -> F2,
    ) -> Source<S2, F2> {
        match self
            .try_map::<S2, F2, core::convert::Infallible>(map_str, |files| Ok(map_files(files)))
        {
            Ok(source) => source,
            Err(never) => match never {},
        }
    }

    /// Fallibly transforms this source's strings and files while preserving its toolchain variant.
    pub fn try_map<S2, F2, E>(
        &self,
        map_str: impl Fn(&S) -> S2,
        map_files: impl FnOnce(&F) -> std::result::Result<F2, E>,
    ) -> std::result::Result<Source<S2, F2>, E> {
        match self {
            Self::Triton {
                files,
                module,
                kernel,
            } => Ok(Source::Triton {
                files: map_files(files)?,
                module: map_str(module),
                kernel: map_str(kernel),
            }),
            Self::CuteDsl { files, module } => Ok(Source::CuteDsl {
                files: map_files(files)?,
                module: map_str(module),
            }),
            Self::Cuda { files, module } => Ok(Source::Cuda {
                files: map_files(files)?,
                module: map_str(module),
            }),
        }
    }
}

/// A value compiled into a kernel.
///
/// Variant declaration order defines the `postcard` wire discriminant across the module boundary
/// and must stay aligned with guest encoding and host decoding.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum Value<S = &'static str> {
    Integer(i64),
    Float(f64),
    Bool(bool),
    /// A name: an element type as the compile environment spells it (`bf16`), a variant, or a
    /// definition's token sequence.
    Text(S),
    /// The launch type of a Triton argument (`*bf16`, `i32`, `fp32`), aligned when it is a
    /// multiple of sixteen.
    Type {
        name: S,
        aligned: bool,
    },
    /// Extents, such as rotary sections or tiles.
    List(Vec<i64>),
}

impl<S> Value<S> {
    /// The launch type `name` of an argument Triton may not assume aligned.
    pub fn of(name: impl Into<S>) -> Self {
        Self::Type {
            name: name.into(),
            aligned: false,
        }
    }

    /// The launch type `name` of an argument that is a multiple of sixteen.
    pub fn aligned(name: impl Into<S>) -> Self {
        Self::Type {
            name: name.into(),
            aligned: true,
        }
    }
}

impl<S: AsRef<str>> Value<S> {
    /// Converts this value into an owned [`Value<String>`].
    pub fn to_owned_value(&self) -> Value<String> {
        match self {
            Self::Integer(value) => Value::Integer(*value),
            Self::Float(value) => Value::Float(*value),
            Self::Bool(value) => Value::Bool(*value),
            Self::Text(text) => Value::Text(text.as_ref().to_owned()),
            Self::Type { name, aligned } => Value::Type {
                name: name.as_ref().to_owned(),
                aligned: *aligned,
            },
            Self::List(values) => Value::List(values.clone()),
        }
    }
}

impl<S> From<i64> for Value<S> {
    fn from(value: i64) -> Self {
        Self::Integer(value)
    }
}

impl<S> From<u32> for Value<S> {
    fn from(value: u32) -> Self {
        Self::Integer(i64::from(value))
    }
}

impl<S> From<i32> for Value<S> {
    fn from(value: i32) -> Self {
        Self::Integer(i64::from(value))
    }
}

impl<S> From<u64> for Value<S> {
    /// An extent or a count; one beyond `i64::MAX` is no extent a device has.
    fn from(value: u64) -> Self {
        Self::Integer(i64::try_from(value).unwrap_or(i64::MAX))
    }
}

impl<S> From<usize> for Value<S> {
    fn from(value: usize) -> Self {
        Self::from(value as u64)
    }
}

impl<S> From<f32> for Value<S> {
    fn from(value: f32) -> Self {
        Self::Float(f64::from(value))
    }
}

impl<S> From<f64> for Value<S> {
    fn from(value: f64) -> Self {
        Self::Float(value)
    }
}

impl<S> From<bool> for Value<S> {
    fn from(value: bool) -> Self {
        Self::Bool(value)
    }
}

impl<S> From<Vec<i64>> for Value<S> {
    fn from(values: Vec<i64>) -> Self {
        Self::List(values)
    }
}

impl<S> From<&[i64]> for Value<S> {
    fn from(values: &[i64]) -> Self {
        Self::List(values.to_vec())
    }
}

impl<S: From<&'static str>> From<DType> for Value<S> {
    fn from(dtype: DType) -> Self {
        Self::Text(dtype.name().into())
    }
}

impl<'a> From<&'a str> for Value<&'a str> {
    fn from(value: &'a str) -> Self {
        Self::Text(value)
    }
}

impl From<String> for Value<String> {
    fn from(value: String) -> Self {
        Self::Text(value)
    }
}

impl From<&str> for Value<String> {
    fn from(value: &str) -> Self {
        Self::Text(value.to_owned())
    }
}

/// A named value a kernel is compiled for.
pub type Constant<S = &'static str> = (S, Value<S>);

/// The properties of the rank's device ([`Properties`]).
///
/// # Errors
///
/// A process that serves no GPU states none.
pub fn properties() -> Result<Properties> {
    base::properties()
}

/// A kernel's source compiled for the host's device with one set of constants. The base
/// compiles each (source, constants, toolchain) once and keeps the result in its cache.
#[derive(Debug)]
pub struct Module {
    pub(crate) id: u32,
}

/// The launch grid of a kernel.
#[derive(Clone, Copy, Debug)]
pub struct Grid {
    pub blocks: [usize; 3],
}

impl Grid {
    /// A 3-D launch grid `[x, y, z]`.
    pub const fn new(blocks: [usize; 3]) -> Self {
        Self { blocks }
    }

    /// `count` programs along one axis.
    pub fn linear(count: usize) -> Self {
        Self {
            blocks: [count, 1, 1],
        }
    }
}

/// Compiles `source` with `constants` for the host's device, or finds it in the cache.
pub fn module(source: Source, constants: &[Constant]) -> Result<Module> {
    let message = crate::abi::encode(&(source, constants))?;
    Ok(Module {
        id: base::module(&message)?,
    })
}

/// Launches a compiled kernel over `grid`, as the rank's own work.
///
/// # Errors
///
/// The base's refusal, among them an argument in a [`collective::Symmetric`] buffer: the
/// other ranks read and write that memory, so a kernel that takes it meets them and is launched
/// as a collective of their axis ([`collective::launch`], [`collective::start`]).
/// [`start`] refuses one alike.
pub fn launch(module: &Module, grid: Grid, arguments: &mut [Arg<'_>]) -> Result<()> {
    base::launch(module.id, grid.extents(), &listed(arguments))
}

/// Whether the forward computing now loads modules on a device: a launching forward's, and a
/// planning walk's, whose module calls reach the modules the device loaded. A forward over
/// extents alone (a profile's, a meta model's) loads none, and [`plan`] has no device to answer
/// on there: a layer asks this before it asks [`plan`], and sizes nothing for such a forward,
/// whose allocations are counted by the device's planning walk instead.
///
/// # Errors
///
/// The base's refusal.
pub fn loads_modules() -> Result<bool> {
    base::loads_modules()
}

/// Rank-uniform step token capacity class of the active expert-parallel union
/// (`bucket.capacity`, identical across every co-executing rank including `expert_join`), or
/// `None` outside an expert-union forward.
///
/// # Errors
///
/// The base's refusal.
pub fn expert_capacity() -> Result<Option<usize>> {
    Ok(base::expert_capacity()?.map(|rows| rows as usize))
}

/// What a native module's plan entry states of one call before its launch ([`plan`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LaunchPlan {
    /// The bytes of device workspace the launch takes, which the caller allocates (a
    /// [`Tensor::temporary`] of them) and passes in the call's workspace operand; zero for a
    /// call that takes none.
    pub workspace_bytes: u64,
}

/// Asks a compiled native module what a launch of it over `arguments` takes, before launching
/// it: the arguments are those of the launch, with the workspace operand empty. The module's
/// plan entry answers for the call's shape on the rank's device and runs nothing there: outside
/// a capture it does its host work for the shape, under one it reads what the planning before
/// the capture recorded. A module without a plan entry takes no workspace.
///
/// # Errors
///
/// The base's refusal, among them a forward that loads no module (a profile's, a meta model's),
/// which has no device to size the workspace on, and the entry's refusal of the shape.
pub fn plan(module: &Module, arguments: &mut [Arg<'_>]) -> Result<LaunchPlan> {
    Ok(LaunchPlan {
        workspace_bytes: base::plan(module.id, &listed(arguments))?,
    })
}

/// The device state a compiled native module's calls keep from one launch to the next, which a
/// call takes in its state operand: a `[bytes]` U8 tensor over a zeroed block the runner
/// computing the forward holds for as long as it lives, as large as the most any call of its
/// planned buckets stated through its plan entry. Unlike a [`Tensor::temporary`], whose bytes
/// another call of the step reuses, the block keeps its values between launches; each launch
/// leaves the bytes it used zero again, and the runner's launches are ordered on its stream, so
/// they take it in turn. A call that keeps state is therefore launched on the forward's stream
/// ([`launch`]), never started beside it ([`start`]).
///
/// `None` where the forward launches nothing (a forward over extents alone, a planning walk), and
/// where the runner holds no state; a launch entry refuses a call whose state operand holds fewer
/// bytes than the call keeps.
///
/// # Errors
///
/// The base's refusal.
pub fn state(module: &Module) -> Result<Option<Tensor>> {
    Ok(match base::state(module.id)? {
        0 => None,
        handle => Some(Tensor::from_handle(handle)),
    })
}

/// Starts a compiled kernel over `grid` beside the forward, which goes on at once, as a
/// `torch.cuda.Stream` side stream joined by an event: the base runs it on a stream of the
/// forward's own after everything the forward issued so far, and [`Started::wait`] orders the
/// forward after it. A kernel independent of the work the forward issues meanwhile (a shared
/// expert's product beside the routed experts' sort) runs on the device beside that work.
///
/// The returned launch holds `arguments`, and with them the borrows of their tensors, until it
/// is waited for: the tensors it reads stay alive and unwritten, and what it writes is read
/// after [`Started::wait`]. Dropping it waits for it too.
///
/// The base may run it in the forward's order instead, where running it beside would break
/// that order's guarantees (a step cut into parts, a launch reading a layer
/// streamed from the host): the numbers are the same either way.
pub fn start<'a>(module: &Module, grid: Grid, arguments: Vec<Arg<'a>>) -> Result<Started<'a>> {
    let id = base::start(module.id, grid.extents(), &listed(&arguments))?;
    Ok(Started::holding(id, arguments))
}

/// A kernel started beside the forward ([`start`]), holding its arguments' tensors until it is
/// waited for.
#[must_use = "a started kernel is waited for before what it writes is read"]
pub struct Started<'a> {
    id: Option<u32>,
    _held: Vec<Arg<'a>>,
}

impl<'a> Started<'a> {
    /// The launch the base named `id`, holding `arguments` until it is waited for.
    pub(crate) fn holding(id: u32, arguments: Vec<Arg<'a>>) -> Self {
        Self {
            id: Some(id),
            _held: arguments,
        }
    }

    /// Orders the forward after the kernel: what it wrote is readable from here on, and its
    /// tensors are the caller's again.
    pub fn wait(mut self) -> Result<()> {
        match self.id.take() {
            Some(id) => base::finish(id),
            None => Ok(()),
        }
    }
}

impl Drop for Started<'_> {
    /// Waits for a kernel dropped unwaited, so no forward goes on past its tensors' release
    /// while it runs. The forward's next call reports a stream the base could not order.
    fn drop(&mut self) {
        if let Some(id) = self.id.take() {
            let _ = base::finish(id);
        }
    }
}

impl Grid {
    /// The grid as the boundary states it.
    pub(crate) fn extents(self) -> [u64; 3] {
        self.blocks.map(|blocks| blocks as u64)
    }
}

/// A launch's arguments as the boundary states them: each tensor by its handle.
pub(crate) fn listed(arguments: &[Arg<'_>]) -> Vec<Argument> {
    arguments
        .iter()
        .map(|arg| match arg {
            Arg::Read(tensor) => Argument::Read(tensor.id),
            Arg::Write(tensor) => Argument::Write(tensor.id),
            Arg::Clobber(tensor) => Argument::Clobber(tensor.id),
            Arg::Float(value) => Argument::Float(*value),
            Arg::Integer(value) => Argument::Integer(*value),
            Arg::Output(_) => Argument::Output,
            Arg::Text(text) => Argument::Text((*text).to_owned()),
            Arg::Borrow(handle) => Argument::Borrow(*handle),
        })
        .collect()
}

/// Copies between a host page and a device page.
pub fn copy(to: &mut Tensor, from: &Tensor) -> Result<()> {
    base::copy(to.id, from.id)
}

/// What the step in progress lends a kernel of how many of its token rows hold a token: `[1]`
/// u32 on the device, the count of leading rows that do. A graph captured at one shape replays
/// for every batch it holds, so the rows after the count pad the shape, and a kernel may skip
/// their work; their outputs are never read. Unbound where every row holds a token (an open, a
/// forward outside a step, a rank whose rows are a sequence split).
///
/// # Errors
///
/// The base's refusal of the lending.
pub fn live_rows() -> Result<Tensor> {
    let handle = base::live_rows()?;
    Ok(match handle {
        0 => Tensor::unbound(),
        handle => Tensor::from_handle(handle),
    })
}

/// The expert load of routed block `block` the step in progress counts: `[experts]` I64 on the
/// device, the routes each expert of the block took, in the model's own expert ids, which a
/// router adds its live rows' routes into in place. The base reads and clears it behind the
/// stream (the forward's expert-load statistics). Unbound where the step counts none (a
/// planning walk, a compared forward, a rank whose tensor group another rank counts for).
///
/// # Errors
///
/// The base's refusal of the lending.
pub fn expert_load(block: &str) -> Result<Tensor> {
    let handle = base::expert_load(block)?;
    Ok(match handle {
        0 => Tensor::unbound(),
        handle => Tensor::from_handle(handle),
    })
}

/// A function of a model captured at one shape, on the devices that record graphs.
#[derive(Debug)]
pub struct Graph {
    pub(crate) id: u32,
}

/// Runs the batch's function on every rank of its group, now.
pub fn execute(batch: &mut Batch) -> Result<()> {
    let message = abi::encode(&Forward::named(batch.function.to_owned(), batch.tokens))?;
    base::execute(&message, batch.id)
}

/// Runs the function at the shape of `bucket` once on every rank of the runner's group and
/// records it as a graph. The base captures only shapes it prepared (its profile runs compiled
/// their kernels and sized their memory) and refuses any other.
pub fn capture(bucket: &Bucket) -> Result<Graph> {
    let message = abi::encode(bucket)?;
    Ok(Graph {
        id: base::capture(&message)?,
    })
}

/// Replays a captured graph on `batch`.
pub fn replay(graph: &Graph, batch: &mut Batch) -> Result<()> {
    base::replay(graph.id, batch.id)
}

#[cfg(test)]
mod tests {
    use super::{Constant, File, Source, Value};
    use crate::abi;

    /// A static `(Source, &[Constant])` encoded by a package decodes directly into the owned
    /// generic instantiation without intermediate wire types, across all toolchain variants and
    /// all constant value variants.
    #[test]
    fn static_source_and_values_round_trip_to_owned_over_postcard() {
        const FILES: &[File] = &[
            File {
                path: "kernel.py",
                package: "builtin-kernels",
                file: "core/kernel.py",
            },
            File {
                path: "helper.py",
                package: "builtin-kernels",
                file: "core/helper.py",
            },
        ];
        let constants: Vec<Constant> = vec![
            ("INT", Value::Integer(-42)),
            ("FLT", Value::Float(0.25)),
            ("BOOL", Value::Bool(true)),
            ("TEXT", Value::Text("bf16")),
            ("TYPE_ALIGNED", Value::aligned("*bf16")),
            ("TYPE_RAW", Value::of("i32")),
            ("LIST", Value::List(vec![16, 32, 64])),
        ];
        let expected_constants: Vec<Constant<String>> = constants
            .iter()
            .map(|(name, value)| ((*name).to_owned(), value.to_owned_value()))
            .collect();
        let expected_files: Vec<File<String>> = FILES
            .iter()
            .map(|file| File {
                path: file.path.to_owned(),
                package: file.package.to_owned(),
                file: file.file.to_owned(),
            })
            .collect();

        let cases = [
            (
                Source::Triton {
                    files: FILES,
                    module: "kernel",
                    kernel: "run",
                },
                Source::Triton {
                    files: expected_files.clone(),
                    module: "kernel".to_owned(),
                    kernel: "run".to_owned(),
                },
            ),
            (
                Source::CuteDsl {
                    files: FILES,
                    module: "spec",
                },
                Source::CuteDsl {
                    files: expected_files.clone(),
                    module: "spec".to_owned(),
                },
            ),
            (
                Source::Cuda {
                    files: FILES,
                    module: "build",
                },
                Source::Cuda {
                    files: expected_files,
                    module: "build".to_owned(),
                },
            ),
        ];

        type Decoded = (Source<String, Vec<File<String>>>, Vec<Constant<String>>);
        for (static_source, expected_source) in cases {
            let encoded = abi::encode(&(static_source, constants.as_slice())).unwrap();
            let (decoded_source, decoded_constants): Decoded = abi::decode(&encoded).unwrap();
            assert_eq!(decoded_source, expected_source);
            assert_eq!(decoded_constants, expected_constants);
            assert_eq!(decoded_source.name(), static_source.name());
            assert_eq!(decoded_source.module(), static_source.module());
            assert_eq!(decoded_source.kernel(), static_source.kernel());
        }
    }
}
