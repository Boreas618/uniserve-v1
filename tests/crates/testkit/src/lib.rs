//! Test support for the engine's scheduler and for its callers.
//!
//! The engine's scheduler (`engine::scheduler`) is tested over two doubles of what lies below it:
//! the executors of its worker groups, [`FakeExecutor`], and the Storage Server's buffer pool
//! behind real queue pairs, [`InProcessPool`].
//!
//! - [`executor`]: the fake executor, its output rule and its records of what it was passed.
//! - [`assets`]: released checkpoints by Hugging Face repository and commit, read from the cache.
//! - [`builtins`]: the built-in packages of the source tree, as a test's configuration names them.
//! - [`buffer_pool`]: the in-process buffer pool and the knobs a case paces it with.
//! - [`layouts`]: the worker-group layouts the engine's media tests place a pipeline in.
//! - [`text`]: what a fake's text model samples, and where its text ends.
//! - [`process`]: a fake engine at the process interface, and a fake node daemon behind it.
//! - [`serving`]: what the engine's own tests serve from: a Storage Server on a thread of the
//!   test's process, the launch of the Qwen3-MoE fixture, and the bound of a test's waits.

#[cfg(feature = "engine-fakes")]
pub mod assets;
#[cfg(feature = "engine-fakes")]
pub mod buffer_pool;
#[cfg(feature = "engine-fakes")]
pub mod builtins;
#[cfg(feature = "engine-fakes")]
pub mod executor;
pub mod fixtures;
#[cfg(feature = "engine-fakes")]
pub mod layouts;
pub mod process;
#[cfg(feature = "engine-fakes")]
pub mod serving;
#[cfg(feature = "engine-fakes")]
pub mod text;

#[cfg(feature = "engine-fakes")]
pub use buffer_pool::InProcessPool;
#[cfg(feature = "engine-fakes")]
pub use executor::{FakeExecutor, numerics};
#[cfg(feature = "engine-fakes")]
pub use serving::{LONG, StorageServer};
#[cfg(feature = "engine-fakes")]
pub use text::{EOS, EndOfText, SAMPLED, draw_token};
