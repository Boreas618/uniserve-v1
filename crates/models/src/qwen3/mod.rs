//! The Qwen3 family: its checkpoint configuration, the decoder layer the Qwen3-VL encoder
//! composes, the encoder and its vision tower, and the Qwen text families' registrations.
//!
//! - [`config`]: [`Config`], read once from a checkpoint's sidecars;
//! - [`decoder`]: [`DecoderLayer`], Hugging Face's `Qwen3DecoderLayer` with the feed-forward
//!   block of `Qwen3MoeDecoderLayer` and the token mixers of `Qwen3_5MoeDecoderLayer`;
//! - [`vision`]: [`VisionTower`], the Qwen3-VL vision tower ([`nn::Vision`]);
//! - [`vl`]: [`Qwen3VlModel`], `Qwen3VLModel` as an encoder over a prefix of its layers
//!   ([`nn::Encoder`]);
//! - [`positions`]: the M-RoPE coordinates of a prompt and the tower's position tables, as CPU
//!   tensor expressions;
//! - [`family`]: the Qwen text families' registrations, whose causal language models are the
//!   base's built-in model packages.
//!
//! The Qwen-VL processor rules that size media to the tower's patch grid (`smart_resize`, frame
//! sampling) are request processing's ([`processing::qwen_vl`]).
//!
//! A model computes on tensors and calls `nn`: a module here is a struct of `nn` modules and
//! weight tensors with a `load` over a [`nn::VarBuilder`] and a `forward` over tensors. The
//! values a forward needs beyond its inputs (positions, row indices, sequence offsets) are CPU
//! tensors moved to the device of the tensor they meet, their shapes following from the batch's
//! extents alone.
//!
//! ## References
//!
//! A citation `name:path:lines` names a file of a reference implementation at the commit
//! this table pins, its path below the directory the table states, and the lines a rule is
//! read from:
//!
//! | Name | Repository | Commit | Paths below |
//! | --- | --- | --- | --- |
//! | `vllm` | <https://github.com/vllm-project/vllm> | `cdd09707378563a4228270bd0bb5b83bcb0d1acc` | the repository |
//! | `sglang` | <https://github.com/sgl-project/sglang> | `505120f0c3026b198ee0dd81a486389a9f82ce27` | the repository |

pub mod config;
pub mod decoder;
pub mod family;
#[cfg(test)]
pub(crate) mod fixtures;
pub mod positions;
pub mod vision;
pub mod vl;

pub use config::{Config, TextConfig, VisionConfig};
pub use decoder::DecoderLayer;
pub use vision::VisionTower;
pub use vl::Qwen3VlModel;

/// The id this family's refusals name it by ([`nn::Error::Model`]): its registration's.
pub(crate) const ID: nn::ModelId = nn::ModelId(processing::qwen::QWEN3.id);
