//! Test support of the neural-network library (`nn`) and the model families (`models`): what
//! their integration tests share, stated once.
//!
//! - [`checkpoint`]: checkpoints a test writes, in the names the transformers and diffusers
//!   formats declare (`model.safetensors`, or shards listed by `model.safetensors.index.json`),
//!   and the adapter container the tests declare ([`TestFormat`]).
//! - [`release`]: released checkpoints by Hugging Face repository id and pinned commit,
//!   resolved through the standard Hugging Face cache.
//! - [`forward`]: meta tensors and forwards recorded under a meta context.
//! - [`text`]: what a causal language model's forward is lent: its batch, its state, and the
//!   model itself, loaded as execution loads it.
//! - [`values`](mod@values): CPU tensors of stated values, their elements, and comparisons of them.
//! - [`weights`]: CPU weights a test binds a model's layers to.
//!
//! Every helper fails the calling test with a message naming what failed: a checkpoint that
//! cannot be written or a release that cannot be resolved is the test's failure, not a value to
//! handle.

pub mod checkpoint;
pub mod forward;
pub mod release;
pub mod text;
pub mod values;
pub mod weights;

pub use checkpoint::{Stored, TestFormat, stored, write_checkpoint, write_file};
pub use forward::{Launch, Recording, meta, record};
pub use release::Release;
pub use text::PAGE_TOKENS;
pub use values::{assert_close, encode, sequence, tensor, values};
pub use weights::CpuWeights;
