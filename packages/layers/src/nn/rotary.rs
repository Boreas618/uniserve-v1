//! Rotary position embeddings (`Rotary`) and shared checkpoint rotary parameters
//! (`RopeParameters`), including single-axis and interleaved M-RoPE support.

use hlse::Result;
use hlse::kernel::call;
use hlse::tensor::{DType, Tensor};
use serde::Deserialize;

use crate::ops::{
    InvFreq, InvFreqArgs, RopeFrequencies, RopeFrequenciesArgs, Rotary as RotaryOp, RotaryArgs,
    RotaryFactors, RotaryFactorsArgs, concat, made,
};

/// Rotary embedding parameters as Hugging Face Transformers states them (`rope_parameters`).
#[derive(Clone, Debug, PartialEq, Deserialize)]
pub struct RopeParameters {
    pub rope_theta: f32,
    /// Share of a head's channels the embedding rotates (`1.0` when omitted).
    #[serde(default = "whole_rotary")]
    pub partial_rotary_factor: f32,
    /// Frequencies of the rotated channels each M-RoPE axis (time, row, column) turns by, dealt
    /// to the axes in turn (`mrope_interleaved`); empty for single-axis RoPE.
    #[serde(default)]
    pub mrope_section: Vec<usize>,
}

fn whole_rotary() -> f32 {
    1.0
}

impl RopeParameters {
    /// Channels of a head of width `head_dim` that the rotary embedding rotates.
    #[must_use]
    pub fn rotary_dim(&self, head_dim: usize) -> usize {
        (head_dim as f32 * self.partial_rotary_factor) as usize
    }

    /// Number of M-RoPE coordinate axes declared in [`Self::mrope_section`].
    #[must_use]
    pub fn mrope_axes(&self) -> usize {
        self.mrope_section.len()
    }

    /// Builds the rotary table for a head of width `head_dim`: interleaved M-RoPE when
    /// [`Self::mrope_section`] is non-empty, or single-axis RoPE otherwise.
    pub fn rotary(&self, head_dim: usize) -> Result<Rotary> {
        let dim = self.rotary_dim(head_dim);
        if self.mrope_section.is_empty() {
            Rotary::new(self.rope_theta, dim)
        } else {
            Rotary::interleaved(self.rope_theta, dim, &self.mrope_section)
        }
    }
}

/// Rotary position embedding and its `(cos, sin)` factor tables.
pub struct Rotary {
    inv_freq: Tensor,
    sections: Vec<usize>,
    interleaved: bool,
}

impl Rotary {
    pub fn new(theta: f32, dim: usize) -> Result<Self> {
        let mut inv_freq = Tensor::unbound();

        call::<InvFreq>(InvFreqArgs {
            theta,
            dim,
            out: &mut inv_freq,
        })?;

        Ok(Self {
            inv_freq,
            sections: Vec::new(),
            interleaved: false,
        })
    }

    pub fn repeated(theta: f32, dim: usize, axes: usize) -> Result<Self> {
        let inv_freq = made(|out| {
            call::<RopeFrequencies>(RopeFrequenciesArgs {
                theta,
                dim,
                axes,
                out,
            })
        })?;

        Ok(Self {
            inv_freq,
            sections: vec![dim / axes.max(1); axes],
            interleaved: false,
        })
    }

    pub fn interleaved(theta: f32, dim: usize, widths: &[usize]) -> Result<Self> {
        let Self { inv_freq, .. } = Self::new(theta, dim)?;

        Ok(Self {
            inv_freq,
            sections: widths.iter().map(|width| 2 * width).collect(),
            interleaved: true,
        })
    }

    /// The inverse frequencies the factors are computed from, F32: for a table of one axis
    /// ([`Self::new`], [`Self::interleaved`]) `[pairs]`, pair `i` of a token at position `p`
    /// turned by `p · inv_freq[i]` (on every axis, for a text token of a sectioned table). A
    /// kernel that turns its own channels reads them here rather than recomputing them.
    pub fn inv_freq(&self) -> &Tensor {
        &self.inv_freq
    }

    /// Number of coordinate axes this rotary table spans (`1` for single-axis RoPE).
    #[must_use]
    pub fn axes(&self) -> usize {
        self.sections.len().max(1)
    }

    /// Expands 1D `[tokens]` positions across all [`Self::axes`] axes as `[axes, tokens]`, or
    /// returns already-2D `[axes, tokens]` coordinates as a view of the same shape.
    pub fn coordinates(&self, positions: &Tensor) -> Result<Tensor> {
        if positions.shape().len() == 2 {
            return positions.reshape(&positions.shape());
        }
        let row = positions.reshape(&[1, positions.len()])?;
        concat(&vec![&row; self.axes()], 0)
    }

    /// Evaluates `(cos, sin)` rotation factor tables for `positions`.
    ///
    /// For interleaved M-RoPE ([`Self::interleaved`]), 1D `[tokens]` positions evaluate on the
    /// fast 1D [`RotaryOp`] kernel directly — mathematically identical to repeating the same
    /// coordinate across every interleaved axis — while 2D `[axes, tokens]` positions dispatch to
    /// [`RotaryFactors`].
    pub fn forward(&self, positions: &Tensor) -> Result<(Tensor, Tensor)> {
        if !self.sections.is_empty() && !(self.interleaved && positions.shape().len() == 1) {
            let sections = self
                .sections
                .iter()
                .map(usize::to_string)
                .collect::<Vec<_>>()
                .join(",");
            let mut cos = Tensor::unbound();
            let mut sin = Tensor::unbound();
            call::<RotaryFactors>(RotaryFactorsArgs {
                positions,
                inv_freq: &self.inv_freq,
                sections: &sections,
                interleaved: usize::from(self.interleaved),
                cos: &mut cos,
                sin: &mut sin,
            })?;
            return Ok((cos, sin));
        }

        let pairs = self.inv_freq.len();
        let mut cos = Tensor::temporary(&[positions.len(), pairs], DType::F32);
        let mut sin = Tensor::temporary(&[positions.len(), pairs], DType::F32);

        call::<RotaryOp>(RotaryArgs {
            positions,
            inv_freq: &self.inv_freq,
            cos: &mut cos,
            sin: &mut sin,
        })?;

        Ok((cos, sin))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rope_parameters_defaults_and_rotary_dim_match_hf_configs() {
        let minimal: RopeParameters = serde_json::from_str(r#"{"rope_theta": 1000000.0}"#).unwrap();
        assert_eq!(minimal.rope_theta, 1_000_000.0);
        assert_eq!(minimal.partial_rotary_factor, 1.0);
        assert!(minimal.mrope_section.is_empty());
        assert_eq!(minimal.rotary_dim(128), 128);
        assert_eq!(minimal.mrope_axes(), 0);

        let mrope: RopeParameters = serde_json::from_str(
            r#"{"rope_theta": 10000000.0, "partial_rotary_factor": 0.25, "mrope_section": [11, 11, 10]}"#,
        )
        .unwrap();
        assert_eq!(mrope.rotary_dim(256), 64);
        assert_eq!(mrope.mrope_axes(), 3);
    }
}
