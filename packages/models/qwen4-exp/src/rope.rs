//! The rotation every attention layer turns its queries and keys by, which the decoder stack and
//! the multi-token-prediction drafter share.

use layers::nn::Rotary;
use layers::prelude::*;

use crate::config::TextConfig;

/// Qwen3.8 Flash Next's sectioned interleaved M-RoPE over the time, row and column coordinates
/// ([`TextConfig::rotary`]).
pub struct Rope {
    rotary: Rotary,
    /// The coordinate axes the rotation is sectioned over ([`TextConfig::mrope_axes`]).
    axes: usize,
}

impl Rope {
    /// The rotation `config` states.
    pub fn new(config: &TextConfig) -> Result<Self> {
        Ok(Self {
            rotary: config.rotary()?,
            axes: config.mrope_axes(),
        })
    }

    /// The rotary table, which the attention layers and fused operators read their inverse
    /// frequencies from.
    pub fn rotary(&self) -> &Rotary {
        &self.rotary
    }

    /// The coordinate axes the rotation is sectioned over.
    pub fn axes(&self) -> usize {
        self.axes
    }

    /// The step's rotary coordinates, `[axes, tokens]` I32: `positions` when a step of image
    /// tokens states them, and each token's position on every axis otherwise.
    pub fn coordinates(&self, positions: &Tensor) -> Result<Tensor> {
        if positions.shape().len() == 2 {
            return positions.reshape(&positions.shape());
        }
        let tokens = positions.len();
        let row = positions.reshape(&[1, tokens])?;

        concat(&vec![&row; self.axes], 0)
    }

    /// The rotation factors `(cos, sin)` of the step's `positions`, over their coordinates.
    pub fn forward(&self, positions: &Tensor) -> Result<(Tensor, Tensor)> {
        self.rotary.forward(&self.coordinates(positions)?)
    }
}
