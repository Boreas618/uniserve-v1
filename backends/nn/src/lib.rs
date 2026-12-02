//! The neural-network library: fused operators, weight loading and the batch values execution
//! passes a model, over the tensor library.
//!
//! ## Where this crate sits
//!
//! Three layers, as in PyTorch: the tensor library (`tensor`: tensors, views, the CPU
//! device), its device side (`ops`: the operators and their kernels, the CUDA and meta devices,
//! the execution context, the one dispatch point of every kernel) and this crate, which holds
//! what the layers above them share: weight loading and fused operators.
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
//! | [`weights`], [`checkpoint`], [`adapter`] | [`VarBuilder`], [`WeightLoader`] and retained storage; safetensors shards and the quantization a checkpoint declares; adapter fusion |
//! | [`functional`] | The fused operators and stateless functions |
//! | [`capability`] | The input values execution passes a model: a batch's index columns |
//! | [`family`] | How a deployment splits a model across ranks and places its routed experts |
//! | [`collective`] | The model-facing forms of the device side's collectives |

pub mod capability;
pub mod collective;
pub mod error;
pub mod family;
pub mod functional;
mod load;

pub use load::{adapter, checkpoint, weights};

pub use adapter::{Adapter, Fusion};
pub use capability::{ContentBatch, ExpertExchange, NO_PAGE, NO_SLOT, TokenBatch, spans};
pub use checkpoint::{
    Checkpoint, CheckpointFile, FileIdentity, Library, PipelineIndex, Snapshot, Source, Sources,
    TensorLocation,
};
pub use collective::Split;
pub use error::{Error, Result};
pub use tensor::{DType, Device, Shape, Tensor};
pub use weights::{
    Layout, MetaWeights, Padding, PartBlock, Provenance, Region, RetainedWeights, Rows, Runs,
    Tiles, VarBuilder, WeightKey, WeightLoader, WeightSource, arrange, arrange_runs, canonical,
    canonical_runs, check_arrange,
};
