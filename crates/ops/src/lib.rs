//! The device side of the tensor library: operators, the registry that resolves a call's kernel by
//! its path, the generations of kernels a runner serves, and the CUDA and meta devices the tensor
//! library computes on (`specs/design.md` §5.1).
//!
//! ## The chain this crate sits in
//!
//! `runner → model → layer → operator → kernel`. An operator is a Rust type with a name and the
//! arguments of one call ([`Op`]); a kernel is one implementation of it on a device ([`Kernel`]),
//! registered in a [`Registry`] at a path under the operator's name. The built-in kernels are the
//! package `crates/kernels`; a deployment's module registers its own the same way. A kernel's
//! `launch` compiles its source for the constants the call fixes through the compile cache
//! ([`compute::module`]) and launches the module ([`compute::launch`]). `ops` depends on
//! `platform`, which makes every driver call, on the compile cache, and on the tensor library,
//! whose device backend it is and whose element type an operand carries, with the number and
//! spelling in the native ABI [`abi`] states. It owns no model and knows no layer.
//!
//! ## What a model sees
//!
//! Tensors. A model computes with the tensor library's operations on tensors whose device is
//! [`cuda`] or [`meta`], and each operation is one call of an operator with an output from the
//! context's allocator. A tensor is freed when its last reference drops, which returns its block
//! to the allocator it came from.
//!
//! ## What execution does
//!
//! The context is the thread's: execution builds one [`Context`] per runner and installs it
//! around a model call ([`Context::enter`]), and a model never holds, receives or names it. What
//! a forward does follows from the context and from the capture state of its stream:
//!
//! - under a context that launches, calls issue kernels on its stream, and while the stream is
//!   being captured they become the nodes of the graph;
//! - under a **meta context** nothing is launched. Every call checks its operands, states the
//!   key of every module its kernel would launch and takes its output from the meta context's
//!   allocator, so a profile run yields a forward's launch table and memory peak, and the
//!   forward of `prepare_inputs` writes a replay's host values into the input buffer at the
//!   offsets the capture recorded.
//!
//! Execution makes the tensors a forward starts from: [`retained`] over a weight, [`external`]
//! over memory it lends for the call (KV pages, state, latents, a graph's inputs), and
//! [`empty`] for a new tensor of the installed context. A tensor that has no data, the input of
//! a profile run or of a `prepare_inputs` forward, is [`retained`] or [`external`] over the
//! [`meta`] device: it takes no block of any allocator and its address is never read.
//!
//! ## What a call does
//!
//! Every kernel reaches the device through [`call()`], the one dispatch of an operator, so kernel
//! updates, profile runs, graph rebinding and an update's comparison ([`comparison`]) cover every
//! call alike. A fused operator of `nn` allocates its output with [`empty`], states its
//! arguments and calls [`call()`]. A partitioned forward meets the other ranks of its group
//! through [`collective`], a module states the range its forward runs in through
//! [`profiler::range`], and a forward states host work between two of its calls through
//! [`graph_break()`].
//!
//! ## Keys
//!
//! A call's key is the operator's name followed by the path its arguments specialize on
//! ([`Op::key`]), joined by `/`; the kernel registered at the most specific path that covers it
//! computes the call. A module's key is the compile cache's ([`compile::Key`]): the digest of its
//! source, what it includes, its constants, the toolchain and the device. A launch table entry of
//! a call names both: the path the call resolved to, its kernel's identity and the key of every
//! module its launch reached.
//!
//! ## Tolerances
//!
//! [`Tolerance`] states how far two correct implementations of a computation may be; the bound is
//! derived from the reduction length, the accumulation dtype and the output dtype, and never from
//! a measurement of the pair being compared. The kernels' device checks hold a kernel to its
//! reference with it.

// The derives name `::ops`, which the operator crate's own structures reach as this crate.
extern crate self as ops;

pub mod abi;
pub mod activation;
pub mod activation1d;
pub mod adaptive_pool;
pub mod allocator;
pub mod attention;
pub mod block_copy;
pub mod breaks;
mod capture;
pub mod cast;
pub mod channel_affine;
pub mod collective;
pub mod commit;
pub mod comparison;
pub mod compute;
pub mod context;
pub mod conv;
pub mod copy_block;
pub mod copy_strided;
pub mod cross_fade;
pub mod dequant;
mod device;
pub mod dynamic_scale;
pub mod elementwise;
pub mod embedding;
pub mod error;
pub mod fill;
pub mod fp4;
pub mod fp8;
pub mod frame;
pub mod gemm;
pub mod generation;
pub mod index;
mod input;
pub mod kernel;
pub mod kv;
pub mod logits;
pub mod modulation;
pub mod moe;
pub mod noise;
pub mod norm;
mod operand;
pub mod patch;
pub mod pcm;
pub mod position;
pub mod posterior;
mod primitives;
pub mod profiler;
pub mod recurrent;
pub mod reduce;
pub mod registry;
pub mod residual;
pub mod rgb;
pub mod rope;
pub mod rows;
pub mod sampler;
pub mod snake;
mod storage;
pub mod tile_stitch;
pub mod tolerance;
pub mod transpose;
pub mod unpatchify;
pub mod values;
pub mod vsa;

pub use allocator::Allocator;
pub use breaks::graph_break;
pub use collective::Group;
pub use comparison::Comparison;
pub use compute::LOAD_ENTRY;
pub use context::{Context, ContextGuard};
pub use device::{cuda, meta};
pub use error::{Error, Result};
pub use fp4::{Nvfp4Gemm, Nvfp4Quantize, ScaleLayout};
pub use generation::{Generation, has_base, set_base};
pub use kernel::{
    Arguments, CubinMetadata, Entry, Image, LaunchGrid, LoadCall, NativeCall, NativeEntry,
};
pub use operand::Operand;
pub use ops_derive::Args;
pub use primitives::GENERIC_OPERATORS;
pub use profiler::Profiler;
pub use registry::{Args, Kernel, Op, PACKAGE, Registry, begin_call, call, end_call};
pub use storage::{empty, external, meta_tensor, operand, retained};
pub use tolerance::Tolerance;
