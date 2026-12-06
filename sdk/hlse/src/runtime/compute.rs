//! `compute`: the device, collectives, kernel launches, and runner graph capture/replay.
//!
//! A model's `forward` calls operators ([`crate::kernel::call`]) and collectives. A kernel's
//! `launch` compiles its source for the host's device ([`module`]) and launches it
//! ([`launch`]). A runner executes a call on every rank ([`execute`]), or captures it once and
//! replays it ([`capture`], [`replay`]).

use serde::Serialize;

use crate::Result;
pub use crate::boundary::Properties;
use crate::abi::{self, Argument};
use crate::base;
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
#[derive(Clone, Copy, Debug, Serialize)]
pub struct File {
    /// The file's path in the compile job's workspace, as the source's modules name it.
    pub path: &'static str,
    /// The package whose `kernels` directory holds the file, by its name.
    pub package: &'static str,
    /// The file's path in that directory.
    pub file: &'static str,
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

/// The source of a kernel, in the language of its toolchain: what the base's compile cache
/// compiles (`builder::Source`), each kind a compiler of its compile environment.
#[derive(Clone, Copy, Debug, Serialize)]
pub enum Source {
    /// A Triton program: the `@triton.jit` function `kernel` of the Python module `module`.
    Triton {
        files: &'static [File],
        module: &'static str,
        kernel: &'static str,
    },
    /// A CuTe DSL program: the build module `module`, whose `spec(request)` states the
    /// compilation.
    CuteDsl {
        files: &'static [File],
        module: &'static str,
    },
    /// CUDA C++ compiled by nvcc: the build module `module`, whose `compile(request)` compiles it.
    Cuda {
        files: &'static [File],
        module: &'static str,
    },
}

/// A value compiled into a kernel.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub enum Value {
    Integer(i64),
    Float(f64),
    Bool(bool),
    /// A name: an element type as the compile environment spells it, a variant.
    Text(&'static str),
    /// A Triton argument's launch type (`*bf16`, `i32`), aligned when it is a multiple of
    /// sixteen.
    Type {
        name: &'static str,
        aligned: bool,
    },
    /// Extents, such as rotary sections or tiles.
    List(Vec<i64>),
}

impl From<Vec<i64>> for Value {
    fn from(values: Vec<i64>) -> Self {
        Self::List(values)
    }
}

impl From<&[i64]> for Value {
    fn from(values: &[i64]) -> Self {
        Self::List(values.to_vec())
    }
}

impl From<DType> for Value {
    fn from(dtype: DType) -> Self {
        Self::Text(dtype.name())
    }
}

impl From<usize> for Value {
    fn from(value: usize) -> Self {
        Self::Integer(value as i64)
    }
}

impl From<f32> for Value {
    fn from(value: f32) -> Self {
        Self::Float(f64::from(value))
    }
}

impl From<bool> for Value {
    fn from(value: bool) -> Self {
        Self::Bool(value)
    }
}

/// A named value a kernel is compiled for.
pub type Constant = (&'static str, Value);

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

/// What a native module's plan entry states of one call before its launch ([`plan`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Planned {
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
pub fn plan(module: &Module, arguments: &mut [Arg<'_>]) -> Result<Planned> {
    Ok(Planned {
        workspace_bytes: base::plan(module.id, &listed(arguments))?,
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
