//! Causal padding of a video convolution's input.
//!
//! A causal video convolution reads an input padded beyond what a zero padding states: the
//! spatial border mirrored or replicated ([`Padding`]) and zero frames in front, so no output
//! frame reads a later input frame. [`causal_pad`] is that padding as a concatenation of views.

use tensor::Tensor;

use crate::error::{Error, Result};

/// How a causal pad fills the rows and columns beyond a frame's edge: torch's `padding_mode`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Padding {
    /// Mirror the rows and columns inside the edge (`reflect`).
    Reflect,
    /// Repeat the edge row and column (`replicate`).
    Replicate,
}

/// `x` padded along `axis` by `before` and `after` elements filled as `padding` states: the
/// elements inside the edge mirrored, or the edge element repeated.
fn pad_edge(
    x: &Tensor,
    axis: usize,
    before: usize,
    after: usize,
    padding: Padding,
) -> Result<Tensor> {
    if before == 0 && after == 0 {
        return Ok(x.clone());
    }

    let length = x.dims()[axis];
    if padding == Padding::Reflect && before.max(after) >= length {
        return Err(Error::shape(
            "causal_pad",
            format!(
                "an axis of {length} elements mirrors fewer than {} beyond its edge",
                before.max(after)
            ),
        ));
    }

    // Element `i` before the edge is the mirror of element `i` inside it, or the edge itself.
    let leading = (0..before).map(|index| match padding {
        Padding::Reflect => before - index,
        Padding::Replicate => 0,
    });
    let trailing = (0..after).map(|index| match padding {
        Padding::Reflect => length - 2 - index,
        Padding::Replicate => length - 1,
    });

    let mut pieces = Vec::with_capacity(before + after + 1);
    for index in leading {
        pieces.push(x.narrow(axis, index, 1)?);
    }
    pieces.push(x.clone());
    for index in trailing {
        pieces.push(x.narrow(axis, index, 1)?);
    }
    Ok(Tensor::cat(&pieces, axis)?)
}

/// The causal padding of a video convolution's input: `x`, `[n, c, d, h, w]`, with `top`,
/// `bottom`, `left` and `right` (`spatial`, in that order) rows and columns around each frame,
/// filled as `padding` states, and `front` zero frames before the first.
///
/// The frames in front are zeros and none follow the source, so no output frame of the
/// convolution that reads the padded input depends on a later input frame. The result is
/// `[n, c, d + front, h + top + bottom, w + left + right]` in `x`'s element type: a
/// concatenation of views of `x`, on the CPU and on a device alike.
///
/// # Errors
///
/// When `x` is not a frame, or a mirrored border is as wide as the frame.
pub fn causal_pad(
    x: &Tensor,
    spatial: [usize; 4],
    front: usize,
    padding: Padding,
) -> Result<Tensor> {
    if x.rank() != 5 {
        return Err(Error::shape(
            "causal_pad",
            format!("a frame is rank 5, not {:?}", x.dims()),
        ));
    }
    let [top, bottom, left, right] = spatial;

    let rows = pad_edge(x, 3, top, bottom, padding)?;
    let columns = pad_edge(&rows, 4, left, right, padding)?;
    Ok(columns.pad_with_zeros(2, front, 0)?)
}
