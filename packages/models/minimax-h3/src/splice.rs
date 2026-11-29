//! The clip splice: each decoded clip's kept frames placed on the timeline, its leading frames
//! faded against its predecessor's decode of the frames the two share.
//!
//! A clip of the frame rule decodes `padding + body + overlap` frames of its own (3, 17 and 5):
//! the decoder's raster leads with frames beyond them, which are cropped; a clip keeps its body,
//! and the clip that ends the timeline its tail too. A clip after the first fades its first
//! `overlap` frames against its predecessor's tail.

use layers::ops::{Blend, BlendArgs};
use layers::prelude::*;

use crate::config::FRAMES;

/// Frames of a clip's own the timeline keeps before its tail, and the frames its tail overlaps
/// the next clip by.
const BODY: usize = FRAMES.clip_frames as usize;
pub(crate) const OVERLAP: usize = (FRAMES.min_frames - FRAMES.clip_frames) as usize;

/// Frames a clip decodes beyond its body and its tail, which the timeline never shows.
const PADDING: usize = (FRAMES.clip_latent_frames - FRAMES.tail_latent_frames) as usize;

/// The frames of `clip` (`[3, frames, rows, columns]`) its successor shares: its own decode of
/// the frames after its body, which the successor's splice fades its head against.
///
/// # Errors
///
/// A clip of fewer frames than the frame rule decodes.
pub(crate) fn shared(clip: &Tensor) -> Result<Tensor> {
    let native = PADDING + BODY + OVERLAP;
    let decoded = clip.shape()[1];
    if decoded < native {
        return Err(Error::new(format!(
            "a decoded clip holds at least {native} frames, not {decoded}"
        )));
    }
    clip.narrow(1, decoded - native + BODY + PADDING, OVERLAP)
}

/// The runs of `clip` (`[3, frames, rows, columns]`) a splice that keeps `keep` frames places,
/// each with the destination frame of its first frame counted from the splice's first;
/// `previous` is the predecessor's own decode of the frames the two share.
pub(crate) fn splice(
    previous: Option<&Tensor>,
    clip: &Tensor,
    keep: usize,
) -> Result<Vec<(Tensor, u32)>> {
    let native = PADDING + BODY + OVERLAP;
    let decoded = clip.shape()[1];
    if decoded < native {
        return Err(Error::new(format!(
            "a decoded clip holds at least {native} frames, not {decoded}"
        )));
    }
    let clip = clip.narrow(1, decoded - native, native)?;

    let mut runs = Vec::with_capacity(3);
    match previous {
        None => runs.push((clip.narrow(1, 0, BODY)?, 0)),
        Some(previous) => {
            let head = clip.narrow(1, 0, OVERLAP)?;
            let mut faded = Tensor::unbound();
            call::<Blend>(BlendArgs {
                previous,
                current: &head,
                extent: OVERLAP,
                axis: 1,
                out: &mut faded,
            })?;
            runs.push((faded, 0));
            runs.push((clip.narrow(1, OVERLAP, BODY - OVERLAP)?, OVERLAP as u32));
        }
    }

    // The clip that ends the timeline keeps its tail after its body.
    if keep == BODY + OVERLAP {
        runs.push((clip.narrow(1, BODY + PADDING, OVERLAP)?, BODY as u32));
    }
    Ok(runs)
}
