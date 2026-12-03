//! The rotation every attention layer turns its queries and keys by, which the decoder stack
//! and the multi-token-prediction drafter share.

use layers::nn::Rotary;
use layers::prelude::*;

use crate::config::TextConfig;

/// Qwen3.6's rotary embedding over the leading channels of each head
/// ([`TextConfig::rotary_dim`]).
pub struct Rope {
    /// The rotation of a step whose every token sits at one position on every axis: the
    /// default spectrum over the rotated channels, which interleaved M-RoPE is for such a step.
    rotary: Rotary,
    /// The rotation of a step that places image rows, each token at its own coordinates.
    mrope: Rotary,
}

impl Rope {
    /// The default and interleaved M-RoPE rotary tables of `config`.
    pub fn new(config: &TextConfig) -> Result<Self> {
        let rope = &config.rope_parameters;
        let dim = config.rotary_dim();
        Ok(Self {
            rotary: Rotary::new(rope.rope_theta, dim)?,
            mrope: Rotary::interleaved(rope.rope_theta, dim, &rope.mrope_section)?,
        })
    }

    /// The rotation factors of each token's position, `[tokens]`, or of its coordinates on the
    /// three M-RoPE axes, `[3, tokens]`, for a step that places image rows.
    pub fn forward(&self, positions: &Tensor) -> Result<(Tensor, Tensor)> {
        match positions.shape().len() {
            1 => self.rotary.forward(positions),
            _ => self.mrope.forward(positions),
        }
    }
}
