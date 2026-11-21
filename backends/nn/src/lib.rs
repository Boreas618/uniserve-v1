//! The neural-network library: fused operators, weight loading and the capability traits
//! execution serves a model through, over the tensor library.
//!
//! ## Where this crate sits
//!
//! Three layers, as in PyTorch: the tensor library (`tensor`: tensors, views, the CPU
//! device), its device side (`ops`: the operators and their kernels, the CUDA and meta devices,
//! the execution context, the one dispatch point of every kernel) and this crate, the `torch.nn`
//! of the tree.
//!
//! `nn` owns no runtime object: it never creates a context, a stream or a graph, and it
//! allocates only through the tensor operations and fused operators it computes with. Which
//! stream, kernels and memory a forward uses is the execution context installed on the thread
//! by execution, which a model never names.
//!
//! ## What a forward does
//!
//! There are no execution modes. On CPU tensors a function computes its formula with tensor
//! operations; on tensors of a GPU it launches kernels through the context; on meta tensors,
//! under a meta context, it checks its arguments, states the kernel it would launch and
//! computes nothing, which is a profile run.
//!
//! ## The parts
//!
//! | Module | Holds |
//! | --- | --- |
//! | [`var_builder`], [`weights`], [`checkpoint`], [`quantization`], [`adapter`] | [`VarBuilder`], [`WeightLoader`] and retained storage, safetensors shards, the quantization a checkpoint declares and its packed representations, adapter fusion |
//! | [`functional`] | The fused operators and stateless functions |
//! | [`capability`] | The traits execution calls and the input values of their methods |
//! | [`family`] | Model family metadata and parallel partition shapes |
//! | [`collective`] | The model-facing forms of the device side's collectives |

pub mod capability;
pub mod collective;
pub mod error;
pub mod family;
pub mod functional;
mod load;

pub use load::{adapter, checkpoint, var_builder, weights};

pub use adapter::{Adapter, Fusion};
pub use capability::{
    ExpertExchange, ImageRows, NO_SLOT, PatchFormat, PixelNorm, Step, TokenBatch, spans,
};
pub use checkpoint::{
    Checkpoint, CheckpointFile, FileIdentity, Library, PipelineIndex, RootFile, Snapshot, Source,
    Sources, TensorLocation,
};
pub use collective::Split;
pub use error::{Error, ModelId, Refusal, Result};
pub use proto::module::Phase;
pub use proto::video::{ConditionRole, LatentShape, VisionGrid};
pub use tensor::{D, DType, Device, IndexOp, Module, Shape, Tensor};
pub use var_builder::VarBuilder;
pub use weights::{
    Layout, MetaWeights, PartBlock, Provenance, RetainedWeights, Rows, Tiles, WeightKey,
    WeightLoader, WeightSource, arrange, check_arrange,
};
