//! `compute`: the device and the communication between a group's ranks.
//!
//! A model's `forward` calls operators ([`crate::ops::call`]) and collectives. A kernel's
//! `launch` compiles its source for the host's device ([`module`]) and launches it
//! ([`launch`]). A runner executes a call on every rank ([`execute`]), or captures it once and
//! replays it ([`capture`], [`replay`]).

use serde::Serialize;

use crate::Result;
use crate::base;
use crate::model::{Batch, Call};
use crate::schedule::Bucket;
use crate::tensor::{DType, Tensor};

/// One file of a kernel's source, as its package compiles it in (`include_str!`).
#[derive(Clone, Copy, Debug, Serialize)]
pub struct File {
    /// The file's path in the compile job's workspace, as the source's modules name it.
    pub path: &'static str,
    /// The file's text.
    pub text: &'static str,
}

/// The source of a kernel, in the language of its toolchain: what the base's compile cache
/// compiles (`compile::Source`), each kind a compiler of its compile environment.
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
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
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
    /// `count` programs along one axis.
    pub fn linear(count: usize) -> Self {
        Self {
            blocks: [count, 1, 1],
        }
    }
}

/// An argument of a launch. A tensor the kernel writes is passed by `&mut`, so the base knows
/// what every launch wrote.
#[derive(Debug)]
pub enum Arg<'a> {
    Read(&'a Tensor),
    Write(&'a mut Tensor),
    Float(f32),
    Integer(usize),
    /// A tensor the kernel makes, of the shape and element type it chooses: the base binds the
    /// [`Tensor::unbound`] it is passed.
    Output(&'a mut Tensor),
    /// A name the kernel reads, such as the function a range marker belongs to.
    Text(&'a str),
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

impl From<f32> for Arg<'_> {
    fn from(value: f32) -> Self {
        Self::Float(value)
    }
}

/// An argument read back as the field of an operator's arguments it was listed from
/// ([`crate::ops::Op::from_arguments`]): each fails for an argument of another kind.
impl<'a> Arg<'a> {
    /// The tensor a [`Arg::Read`] names.
    pub fn read(self) -> Result<&'a Tensor> {
        match self {
            Self::Read(tensor) => Ok(tensor),
            other => Err(listed("a tensor read", &other)),
        }
    }

    /// The tensor a [`Arg::Write`] names.
    pub fn write(self) -> Result<&'a mut Tensor> {
        match self {
            Self::Write(tensor) => Ok(tensor),
            other => Err(listed("a tensor written", &other)),
        }
    }

    /// The unbound tensor an [`Arg::Output`] names.
    pub fn output(self) -> Result<&'a mut Tensor> {
        match self {
            Self::Output(tensor) => Ok(tensor),
            other => Err(listed("a tensor made", &other)),
        }
    }

    /// The value of an [`Arg::Float`].
    pub fn float(self) -> Result<f32> {
        match self {
            Self::Float(value) => Ok(value),
            other => Err(listed("a float", &other)),
        }
    }

    /// The value of an [`Arg::Integer`].
    pub fn integer(self) -> Result<usize> {
        match self {
            Self::Integer(value) => Ok(value),
            other => Err(listed("an integer", &other)),
        }
    }

    /// The text of an [`Arg::Text`].
    pub fn text(self) -> Result<&'a str> {
        match self {
            Self::Text(text) => Ok(text),
            other => Err(listed("a text", &other)),
        }
    }
}

/// The failure of reading `argument` as `expected`.
fn listed(expected: &str, argument: &Arg<'_>) -> crate::Error {
    crate::Error::new(format!(
        "an operator's argument list holds {argument:?} where its arguments take {expected}"
    ))
}

impl From<usize> for Arg<'_> {
    fn from(value: usize) -> Self {
        Self::Integer(value)
    }
}

/// The arguments of a launch, in the kernel's parameter order.
#[macro_export]
macro_rules! args {
    ($($argument:expr),* $(,)?) => {
        &mut [$($crate::compute::Arg::from($argument)),*]
    };
}

/// Compiles `source` with `constants` for the host's device, or finds it in the cache.
pub fn module(source: Source, constants: &[Constant]) -> Result<Module> {
    base::module(&source, constants)
}

/// Launches a compiled kernel over `grid`.
pub fn launch(module: &Module, grid: Grid, arguments: &mut [Arg<'_>]) -> Result<()> {
    base::launch(module, grid, arguments)
}

/// Copies between a host page and a device page.
pub fn copy(to: &mut Tensor, from: &Tensor) -> Result<()> {
    base::copy(to, from)
}

/// Communication between the ranks of a group: each collective runs along one axis of the mesh
/// ([`crate::mesh::Axis`]), among the ranks that share this rank's place on every other axis.
pub mod collective {
    use crate::mesh::Axis;
    use crate::tensor::Tensor;
    use crate::{Result, base};

    /// Sums `tensor` over the ranks of `axis`, in place on each.
    pub fn all_reduce(axis: Axis, tensor: &mut Tensor) -> Result<()> {
        base::all_reduce(axis, tensor)
    }

    /// Gathers the `send` of each rank of `axis` into every rank's `receive`, in rank order
    /// along the first axis.
    pub fn all_gather(axis: Axis, send: &Tensor, receive: &mut Tensor) -> Result<()> {
        base::all_gather(axis, send, receive)
    }

    /// Exchanges each rank's `send`, split by destination into equal blocks along the first
    /// axis, with every rank of `axis` into `receive`: block `j` to and from rank `j`.
    pub fn all_to_all(axis: Axis, send: &Tensor, receive: &mut Tensor) -> Result<()> {
        base::all_to_all(axis, send, receive)
    }

    /// A collective started beside the forward, which goes on computing
    /// (`torch.distributed`'s `Work` of an `async_op`): its tensors belong to it until
    /// [`Work::wait`], so the caller keeps them until then, and what it received is readable
    /// after that.
    #[derive(Debug)]
    #[must_use = "a started collective is waited for before its tensors are read"]
    pub struct Work {
        axis: Axis,
        id: u32,
    }

    impl Work {
        /// Orders the forward after the collective: what it received is readable from here on.
        pub fn wait(self) -> Result<()> {
            base::wait(self.axis, self.id)
        }
    }

    /// Starts [`all_to_all`] beside the forward.
    pub fn start_all_to_all(axis: Axis, send: &Tensor, receive: &mut Tensor) -> Result<Work> {
        let id = base::start_all_to_all(axis, send, receive)?;
        Ok(Work { axis, id })
    }

    /// Starts delivering rows `rows` of this rank's `own` rows to every rank of `axis`, and
    /// theirs here, in place in `gathered`: the whole sequence `[ranks · own, ...]`, rank by
    /// rank, whose own block already holds this rank's rows of the interval. The sequence is
    /// whole once the work of every interval is waited for.
    pub fn start_gather_rows(
        axis: Axis,
        gathered: &mut Tensor,
        own: usize,
        rows: std::ops::Range<usize>,
    ) -> Result<Work> {
        let id = base::start_gather_rows(axis, gathered, own, (rows.start, rows.len()))?;
        Ok(Work { axis, id })
    }

    /// Rank `root`'s `tensor` on every rank of `axis`: `tensor` itself on `root`, and on every
    /// other rank a new tensor of its shape and element type holding `root`'s elements. Every
    /// rank passes a tensor of the same shape and element type, which only `root` reads: how a
    /// pipeline stage hands its rows to the stages after it.
    pub fn broadcast(axis: Axis, tensor: &Tensor, root: usize) -> Result<Tensor> {
        base::broadcast(axis, tensor, root)
    }
}

/// A function of a model captured at one shape, on the devices that record graphs.
#[derive(Debug)]
pub struct Graph {
    pub(crate) id: u32,
}

/// Runs the function `call` names on every rank of the batch's group, now.
pub fn execute(call: &Call, batch: &mut Batch) -> Result<()> {
    base::execute(call, batch.id)
}

/// Runs the function at the shape of `bucket` once on every rank of the runner's group and
/// records it as a graph. The base captures only shapes it prepared (its profile runs compiled
/// their kernels and sized their memory) and refuses any other.
pub fn capture(bucket: &Bucket) -> Result<Graph> {
    base::capture(bucket)
}

/// Replays a captured graph on `batch`.
pub fn replay(graph: &Graph, batch: &mut Batch) -> Result<()> {
    base::replay(graph, batch.id)
}
