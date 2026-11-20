//! `compute`: the device, collectives, kernel launches, and runner graph capture/replay.
//!
//! A model's `forward` calls operators ([`crate::kernel::call`]) and collectives. A kernel's
//! `launch` compiles its source for the host's device ([`module`]) and launches it
//! ([`launch`]). A runner executes a call on every rank ([`execute`]), or captures it once and
//! replays it ([`capture`], [`replay`]).

use serde::Serialize;

use crate::Result;
use crate::abi::{self, Argument};
use crate::base;
pub use crate::kernel::Arg;
use crate::model::{Batch, Call};
pub use crate::runtime::collective;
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

/// Launches a compiled kernel over `grid`.
pub fn launch(module: &Module, grid: Grid, arguments: &mut [Arg<'_>]) -> Result<()> {
    let args: Vec<Argument> = arguments
        .iter()
        .map(|arg| match arg {
            Arg::Read(tensor) => Argument::Read(tensor.id),
            Arg::Write(tensor) => Argument::Write(tensor.id),
            Arg::Float(value) => Argument::Float(*value),
            Arg::Integer(value) => Argument::Integer(*value as u64),
            Arg::Output(_) => Argument::Output,
            Arg::Text(text) => Argument::Text((*text).to_owned()),
        })
        .collect();
    let grid = grid.blocks.map(|blocks| blocks as u64);
    base::launch(module.id, grid, &args)
}

/// Copies between a host page and a device page.
pub fn copy(to: &mut Tensor, from: &Tensor) -> Result<()> {
    base::copy(to.id, from.id)
}

/// A function of a model captured at one shape, on the devices that record graphs.
#[derive(Debug)]
pub struct Graph {
    pub(crate) id: u32,
}

/// Runs the function `call` names on every rank of the batch's group, now.
pub fn execute(call: &Call, batch: &mut Batch) -> Result<()> {
    let message = abi::encode(call)?;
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
