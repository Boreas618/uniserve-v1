//! Activations used by the mixture-of-experts operators.

pub use ops::activation::Activation;
use tensor::Tensor;

use crate::error::Result;

/// `activation` of the FP32 tensor `x`, elementwise.
pub(crate) fn activate(x: &Tensor, activation: Activation) -> Result<Tensor> {
    Ok(match activation {
        Activation::Silu => x.silu()?,
        Activation::Gelu => x.gelu_erf()?,
        Activation::GeluTanh => x.gelu()?,
        Activation::Sigmoid => x.sigmoid()?,
    })
}
