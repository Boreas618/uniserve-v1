//! Test support for the engine's scheduler and control thread, and for their callers.
//!
//! The engine's scheduler (`engine::scheduler`) is tested over two doubles of what lies below it:
//! the executors of its worker groups, [`FakeExecutor`], and the Storage Server's buffer pool
//! behind real queue pairs, [`InProcessPool`]. A fake engine ([`engine`]) runs the engine's own
//! control thread and request interface over them, which the daemon's tests serve their requests
//! with.
//!
//! - [`executor`]: the fake executor, its output rule and its records of what it was passed.
//! - [`assets`]: released checkpoints by Hugging Face repository and commit, read from the cache.
//! - [`builtins`]: the built-in packages of the source tree, as a test's configuration names them.
//! - [`buffer_pool`]: the in-process buffer pool and the knobs a case paces it with.
//! - [`engine`]: the fake engine's start over both, and the thread that runs its control thread.
//! - [`layouts`]: the worker-group layouts the engine's media tests place a pipeline in.
//! - [`pools`]: the launch a fake engine is started with and what its worker groups serve.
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
pub mod engine;
#[cfg(feature = "engine-fakes")]
pub mod executor;
pub mod fixtures;
#[cfg(feature = "engine-fakes")]
pub mod layouts;
#[cfg(feature = "engine-fakes")]
pub mod pools;
pub mod process;
#[cfg(feature = "engine-fakes")]
pub mod serving;
#[cfg(feature = "engine-fakes")]
pub mod text;

#[cfg(feature = "engine-fakes")]
pub use self::engine::{Fixture, Pace, UNITS, fake_start, spawn};
#[cfg(feature = "engine-fakes")]
pub use buffer_pool::InProcessPool;
#[cfg(feature = "engine-fakes")]
pub use executor::FakeExecutor;
#[cfg(feature = "engine-fakes")]
pub use pools::{ARENA_UNIT, BLOCK_TOKENS, args, cache, capacity, launch, numerics};
#[cfg(feature = "engine-fakes")]
pub use serving::{LONG, StorageServer};
#[cfg(feature = "engine-fakes")]
pub use text::{EOS, EndOfText, SAMPLED, draw_token};
