//! `compute`: the device and the communication between a group's ranks.
//!
//! A model's `forward` calls operators ([`crate::ops::call`]) and collectives. A kernel's
//! `launch` compiles its source for the host's device ([`module`]) and launches it
//! ([`launch`]). A runner executes a call on every rank ([`execute`]), or captures it once and
//! replays it ([`capture`], [`replay`]).

use serde::{Deserialize, Serialize};

use crate::Result;
use crate::base;
use crate::model::{Batch, Call};
use crate::tensor::{DType, Tensor};

/// The source of a kernel, in the language of its toolchain.
#[derive(Clone, Copy, Debug, Serialize)]
pub enum Source {
    /// A Triton program.
    Triton(&'static str),
    /// CUDA C++.
    Cuda(&'static str),
}

/// A value compiled into a kernel.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum Value {
    DType(DType),
    Integer(usize),
    Float(f32),
}

impl From<DType> for Value {
    fn from(dtype: DType) -> Self {
        Self::DType(dtype)
    }
}

impl From<usize> for Value {
    fn from(value: usize) -> Self {
        Self::Integer(value)
    }
}

impl From<f32> for Value {
    fn from(value: f32) -> Self {
        Self::Float(value)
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

/// Communication between the ranks of a group.
pub mod collective {
    use crate::tensor::Tensor;
    use crate::{Result, base};

    /// Sums `tensor` over the ranks, in place on each.
    pub fn all_reduce(tensor: &mut Tensor) -> Result<()> {
        base::all_reduce(tensor)
    }

    /// Gathers each rank's `send` into every rank's `receive`.
    pub fn all_gather(send: &Tensor, receive: &mut Tensor) -> Result<()> {
        base::all_gather(send, receive)
    }

    /// Exchanges each rank's `send`, split by destination, into `receive`.
    pub fn all_to_all(send: &Tensor, receive: &mut Tensor) -> Result<()> {
        base::all_to_all(send, receive)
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

/// Runs the function `call` names once and records it as a graph.
pub fn capture(call: &Call) -> Result<Graph> {
    base::capture(call)
}

/// Replays a captured graph on `batch`.
pub fn replay(graph: &Graph, batch: &mut Batch) -> Result<()> {
    base::replay(graph, batch.id)
}
