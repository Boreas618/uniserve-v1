//! The solver formulas a flow-matching trajectory advances with, and the sinusoidal embedding of
//! a time.
//!
//! A model states its schedule to execution as [`Step`]s, and each step's forward computes the
//! solver formula on the latents:
//!
//! ```text
//! euler_step         x + v · (sigma_i − sigma_{i+1})
//! scale_noise        x + x · (sigma − 1)                        a fresh draw at the first level
//! add_noise          t · x + (1 − t) · noise                    a condition's anchor
//! sinusoidal         [cos(t · f_i) …, sin(t · f_i) …]            f_i = 10000^(−i / half)
//! ```
//!
//! ## Precision
//!
//! Every solver formula forms its products and its sum in FP32 and rounds once into the sample's
//! element type.
//!
//! ## Host values in a step
//!
//! A step's coefficient is a host value of the schedule. Each solver function moves it to the
//! sample's device as a one-element tensor, a host-to-device copy, so a captured forward reads
//! it as an input and one capture serves every step of the trajectory. The functions return the
//! advanced sample; a model writes it into the latents execution lends with `slice_set`.

use tensor::{DType, Device, Tensor};

use crate::capability::Step;
use crate::error::{Error, Result};

/// The base of the sinusoidal embedding's frequencies: `10000^(−i / half)`.
const MAX_PERIOD: f32 = 10_000.0;

/// `value` as a one-element FP32 tensor on `like`'s device: a host value a forward reads.
fn host_scalar(value: f32, like: &Tensor) -> Result<Tensor> {
    Ok(Tensor::new(&[value], &Device::Cpu)?.to_device(like.device())?)
}

/// Checks that `other`, the tensor `name`, covers `sample` element for element.
fn covers(owner: &'static str, name: &str, other: &Tensor, sample: &Tensor) -> Result<()> {
    if other.dims() != sample.dims() || other.dtype() != sample.dtype() {
        return Err(Error::shape(
            owner,
            format!(
                "a {name} of {} {:?} does not cover a sample of {} {:?}",
                ops::abi::name(other.dtype()),
                other.dims(),
                ops::abi::name(sample.dtype()),
                sample.dims()
            ),
        ));
    }
    Ok(())
}

/// The Euler step of one trajectory: `sample + velocity · (sigma − sigma_next)`, in `sample`'s
/// shape and element type.
///
/// The coefficient is the FP32 difference of `step`'s two levels. The clean-sample form of the
/// released solvers, `x · r + (x + v · sigma) · (1 − r)` with `r = sigma_next / sigma`, closes
/// algebraically to this step.
///
/// # Errors
///
/// A velocity of another shape or element type than the sample.
pub fn euler_step(sample: &Tensor, velocity: &Tensor, step: Step) -> Result<Tensor> {
    covers("euler_step", "velocity", velocity, sample)?;
    let coefficient = host_scalar(step.sigma - step.sigma_next, sample)?;

    let advanced = (sample.to_dtype(DType::F32)?
        + velocity.to_dtype(DType::F32)?.broadcast_mul(&coefficient)?)?;
    Ok(advanced.to_dtype(sample.dtype())?)
}

/// A fresh draw scaled to the schedule's first level `sigma`: `sample + sample · (sigma − 1)`,
/// for a schedule that does not start from unit noise.
///
/// # Errors
///
/// What a tensor operation refuses.
pub fn scale_noise(sample: &Tensor, sigma: f32) -> Result<Tensor> {
    let coefficient = host_scalar(sigma - 1.0, sample)?;
    let sample32 = sample.to_dtype(DType::F32)?;

    let scaled = (&sample32 + sample32.broadcast_mul(&coefficient)?)?;
    Ok(scaled.to_dtype(sample.dtype())?)
}

/// A clean `sample` noised to the flow-matching level `t`: `t · sample + (1 − t) · noise`.
///
/// `t` is the clean fraction (`1` is the clean sample), the coordinate a condition anchored at
/// a fixed level is stated in. The coefficients are `t` and the FP32 difference `1 − t`.
///
/// # Errors
///
/// Noise of another shape or element type than the sample.
pub fn add_noise(sample: &Tensor, noise: &Tensor, t: f32) -> Result<Tensor> {
    covers("add_noise", "noise", noise, sample)?;
    let (clean, noisy) = (host_scalar(t, sample)?, host_scalar(1.0 - t, sample)?);

    let mixed = (sample.to_dtype(DType::F32)?.broadcast_mul(&clean)?
        + noise.to_dtype(DType::F32)?.broadcast_mul(&noisy)?)?;
    Ok(mixed.to_dtype(sample.dtype())?)
}

/// The sinusoidal embedding of each time: `[times, dim]` in FP32 on the CPU device.
///
/// `times` is a CPU tensor of one axis. Row `r`, element `i` is `cos(t_r · f_i)` for `i < half`
/// and the sine of the same angle for `i ≥ half`, `half = dim / 2`, with
/// `f_i = exp(−ln(10000) · i / half)`: every cosine and then every sine (the GLIDE/DiT order,
/// not an interleaving). Every step is FP32, as the diffusion references evaluate it.
///
/// # Errors
///
/// No time, times of more than one axis, or a width with no cosine half.
pub fn sinusoidal(times: &Tensor, dim: u32) -> Result<Tensor> {
    const OWNER: &str = "sinusoidal";

    let &[count] = times.dims() else {
        return Err(Error::shape(
            OWNER,
            format!("the times are one axis, not {:?}", times.dims()),
        ));
    };
    if count == 0 {
        return Err(Error::shape(
            OWNER,
            "an embedding needs at least one time".to_owned(),
        ));
    }
    if dim == 0 || !dim.is_multiple_of(2) {
        return Err(Error::shape(
            OWNER,
            format!("a {dim}-wide embedding has no cosine half"),
        ));
    }
    let half = dim / 2;
    let scalar = |value: f32| Tensor::new(value, &Device::Cpu);

    // `exp(−ln(10000) · i / half)`: the product, then the quotient, then the exponential.
    let frequencies = Tensor::arange(0_f32, half as f32, &Device::Cpu)?
        .broadcast_mul(&scalar(-MAX_PERIOD.ln())?)?
        .broadcast_div(&scalar(half as f32)?)?
        .exp()?;
    let angles = times
        .to_dtype(DType::F32)?
        .unsqueeze(1)?
        .broadcast_mul(&frequencies.unsqueeze(0)?)?;

    Ok(Tensor::cat(&[angles.cos()?, angles.sin()?], 1)?)
}

#[cfg(test)]
mod tests {
    #[test]
    fn the_clean_sample_form_closes_to_the_euler_step() {
        let (sigma, sigma_next) = (0.75_f32, 0.25_f32);
        let ratio = sigma_next / sigma;

        for (x, v) in [(0.5_f32, 1.25_f32), (-2.0, 0.125), (0.0, -3.0)] {
            let released = x * ratio + (x + v * sigma) * (1.0 - ratio);
            let euler = x + v * (sigma - sigma_next);
            assert!((released - euler).abs() < 1e-6);
        }
    }
}
