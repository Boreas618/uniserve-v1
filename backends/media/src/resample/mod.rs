//! Host resampling that reproduces the reference implementations' mathematics.
//!
//! Pillow's LANCZOS resize (`lanczos_resize`) runs in-process in every build;
//! torchaudio's bandlimited sinc resample (`sinc_resample`) is internal to the
//! `ffmpeg` build's audio reader. Each reproduces its reference's arithmetic,
//! not merely a similar filter, so the results agree with the reference on the
//! media check set.
//!
//! Every buffer a resample allocates (its output, its intermediate pass, its filter bank) is
//! sized from its caller's extents with checked arithmetic and refused with
//! [`crate::Error::Invalid`] when it overflows or exceeds [`crate::limits::OUTPUT_BYTES`], before
//! anything is allocated.

mod lanczos;
#[cfg(feature = "ffmpeg")]
mod sinc;

use crate::Result;
use crate::limits::ChildLimits;

pub(crate) use lanczos::lanczos_resize_in_pool;

/// Resizes an RGB24 image with Pillow's LANCZOS filter using default host [`ChildLimits`].
///
/// `src` is `[height, width, 3]` uint8, row-major; the result is
/// `[out_height, out_width, 3]`. Reproduces `PIL.Image.resize(size,
/// Image.Resampling.LANCZOS)` for an RGB image: the same precomputed
/// coefficients, the same fixed-point quantization and the same two-pass
/// clipping.
///
/// # Errors
///
/// [`crate::Error::Invalid`] when the dimensions are zero or `src` does not hold
/// `height * width * 3` bytes.
pub fn lanczos_resize(
    src: &[u8],
    width: u32,
    height: u32,
    out_width: u32,
    out_height: u32,
) -> Result<Vec<u8>> {
    lanczos_resize_with_limits(
        src,
        width,
        height,
        out_width,
        out_height,
        &ChildLimits::for_host(),
    )
}

/// Resizes an RGB24 image with Pillow's LANCZOS filter bounded by caller-supplied [`ChildLimits`]
/// (`limits.output_bytes` and `limits.effective_threads()`).
///
/// # Errors
///
/// [`crate::Error::Invalid`] when the dimensions are zero, `src` does not hold
/// `height * width * 3` bytes, or any intermediate/output buffer exceeds `limits.output_bytes`.
pub fn lanczos_resize_with_limits(
    src: &[u8],
    width: u32,
    height: u32,
    out_width: u32,
    out_height: u32,
    limits: &ChildLimits,
) -> Result<Vec<u8>> {
    lanczos::lanczos_resize_with_limits(src, width, height, out_width, out_height, limits)
}

/// Resamples planar float audio with torchaudio's sinc interpolation, bounded by `max_bytes`.
///
/// `input` is `channels` planes of `length` samples each, contiguous, float32;
/// the result has the same layout at `new_freq`. Reproduces
/// `torchaudio.transforms.Resample(orig_freq, new_freq)` with its default
/// parameters (`lowpass_filter_width = 6`, `rolloff = 0.99`, Hann-windowed
/// sinc), including the zero padding and the output length
/// `ceil(new_freq * length / orig_freq)`.
///
/// # Errors
///
/// [`crate::Error::Invalid`] when a rate is zero, `input` is not `channels *
/// length` samples, or a filter bank or output buffer exceeds `max_bytes`.
#[cfg(feature = "ffmpeg")]
pub(crate) fn sinc_resample_with_limits(
    input: &[f32],
    channels: usize,
    length: usize,
    orig_freq: u32,
    new_freq: u32,
    max_bytes: usize,
    deadline: crate::limits::CallDeadline,
) -> Result<Vec<f32>> {
    sinc::sinc_resample_with_limits(
        input, channels, length, orig_freq, new_freq, max_bytes, deadline,
    )
}

#[cfg(all(test, feature = "ffmpeg"))]
pub(crate) fn sinc_resample(
    input: &[f32],
    channels: usize,
    length: usize,
    orig_freq: u32,
    new_freq: u32,
) -> Result<Vec<f32>> {
    sinc_resample_with_limits(
        input,
        channels,
        length,
        orig_freq,
        new_freq,
        crate::limits::OUTPUT_BYTES,
        crate::limits::CallDeadline::after(crate::limits::CALL_DEADLINE),
    )
}

#[cfg(test)]
mod tests;
