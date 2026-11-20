//! The base's objects as `#[interface]` traits (`specs/core.md` §3.2).
//!
//! Every base object a package reaches across the module boundary (`Checkpoint`, `Tensor`,
//! `Device`, `Module`, `RunnerHost`, `Graph`, `Queue`, `RequestStore`, `Stats`, `Series`,
//! `SpanStore`, `HandlerHost`, `Log`, `Clock`) is declared here as an ordinary `#[interface]`
//! trait. The macro generates both sides:
//!
//! - On the package side, `Proxy<dyn Trait>` encodes arguments and calls the single `object`
//!   boundary import with the receiver handle.
//! - On the base side, `Interface::ACCESS` records `&self` as `Access::Read` and `&mut self` as
//!   `Access::Write`, and `Interface::dispatch` decodes arguments and calls the native registered
//!   implementation only after `uniserve_core::Handles` verifies handle existence, interface type,
//!   and access rights.

use crate::abi::{Argument, Part};
use crate::interface;
use crate::mesh::{DeviceMesh, Split};
use crate::Result;

/// A checkpoint lent to `Model::open` or `Video::open` / `Video::compose`.
#[interface(name = "Checkpoint")]
pub trait CheckpointObject: Send {
    fn file(&self, name: &str) -> Result<Vec<u8>>;
    fn holds(&self, name: &str) -> Result<bool>;
    fn tensor(&self, name: &str, axis: u32, split: Split) -> Result<u32>;
    fn select(&self, parts: &[Part]) -> Result<u32>;
    fn mesh(&self, component: &str) -> Result<DeviceMesh>;
}

/// A tensor handle in the instance's handle table.
///
/// Read-only methods (`&self`) require `Access::Read`; mutating methods (`&mut self`) require
/// `Access::Write`, so weights, `past` contexts, and published `open` tensors cannot be written.
#[interface(name = "Tensor")]
pub trait TensorObject: Send {
    fn shape(&self) -> Result<Vec<u64>>;
    fn dtype(&self) -> Result<u32>;
    fn reshape(&self, shape: &[u64]) -> Result<u32>;
    fn narrow(&self, axis: u32, start: u64, len: u64) -> Result<u32>;
    fn release(&self);
    fn copy_from(&mut self, from: u32) -> Result<()>;
    fn all_reduce(&mut self, axis: u32) -> Result<()>;
    fn all_gather_into(&mut self, axis: u32, send: u32) -> Result<()>;
    fn all_to_all_into(&mut self, axis: u32, send: u32) -> Result<()>;
    fn start_all_to_all_into(&mut self, axis: u32, send: u32) -> Result<u32>;
    fn start_gather_rows(&mut self, axis: u32, own: u64, first: u64, count: u64) -> Result<u32>;
    fn broadcast(&self, axis: u32, root: u32) -> Result<u32>;
    fn context_field(&mut self, layer: u64, operator: &str) -> Result<Vec<u32>>;
}

/// A rank's device capability: allocating tensors, compiling kernel modules, reading expert
/// placement order, and waiting on asynchronous collectives. Held only by rank/model instances.
#[interface(name = "Device")]
pub trait DeviceObject: Send {
    fn tensor_temporary(&mut self, shape: &[u64], dtype: u32) -> Result<u32>;
    fn tensor_new(&mut self, shape: &[u64], dtype: u32) -> Result<u32>;
    fn tensor_host(&mut self, shape: &[u64], dtype: u32, bytes: &[u8]) -> Result<u32>;
    fn compile_module(&mut self, source: &[u8]) -> Result<u32>;
    fn expert_order(&self, block: &str) -> Vec<u32>;
    fn wait(&mut self, axis: u32, work: u32) -> Result<()>;
}

/// A compiled kernel module (`compute::module`), launched over tensor handles.
#[interface(name = "Module")]
pub trait ModuleObject: Send {
    fn launch(&self, grid: [u64; 3], arguments: &[Argument]) -> Result<()>;
}

/// The runner backend: capturing prepared shapes into graphs and executing steps.
#[interface(name = "RunnerHost")]
pub trait RunnerHostObject: Send {
    fn capture(&mut self, bucket: &[u8]) -> Result<u32>;
    fn execute(&mut self, call: &[u8], batch: u32) -> Result<()>;
}

/// A captured graph (`compute::capture`), replayed on a batch.
#[interface(name = "Graph")]
pub trait GraphObject: Send {
    fn replay(&self, batch: u32) -> Result<()>;
}

/// The scheduling queue's read-only view of serving options and prefix cache hits.
#[interface(name = "Queue")]
pub trait QueueObject: Send {
    fn options(&self) -> Vec<u8>;
    fn group_hit(&self, group: u32, request: u64) -> u32;
}

/// Request record fields, named outputs, and handler extras read by schedules, models, and probes.
#[interface(name = "RequestStore")]
pub trait RequestStoreObject: Send {
    fn field(&self, request: u64, field: u32) -> u64;
    fn output(&self, request: u64, name: &str) -> Vec<f32>;
    fn extra(&self, request: u64, name: &str) -> Option<String>;
}

/// Time-series lookup and metric recording for schedules, controllers, and probes.
#[interface(name = "Stats")]
pub trait StatsObject: Send {
    fn series(&mut self, name: &str) -> u32;
    fn metric(&mut self, kind: u32, message: &[u8], value: f64);
}

/// One time series handle returned by [`StatsObject::series`].
#[interface(name = "Series")]
pub trait SeriesObject: Send {
    fn quantile(&self, window_ns: u64, quantile: f64) -> f64;
    fn rate(&self, window_ns: u64) -> f64;
}

/// The span currently closing during `Probe::on_close`.
#[interface(name = "SpanStore")]
pub trait SpanStoreObject: Send {
    fn field(&self, span: u64, field: u32) -> Vec<u8>;
}

/// Served model names and video capabilities read by API handlers.
#[interface(name = "HandlerHost")]
pub trait HandlerHostObject: Send {
    fn models(&self) -> Vec<String>;
    fn capabilities(&self) -> Vec<u8>;
}

/// Structured logging sink.
#[interface(name = "Log")]
pub trait LogObject: Send {
    fn log(&mut self, level: u32, message: &str);
}

/// The base's clock.
#[interface(name = "Clock")]
pub trait ClockObject: Send {
    fn now(&self) -> u64;
}
