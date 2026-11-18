//! `patch`: the diffusion transformer's latent, packed into its rows.
//!
//! A diffusion transformer reads packed rows, of which a latent's are one run, and one row is one
//! `1×2×2` patch of the latent's `channels` channels, so a row is `channels · 4` values wide. The
//! capability boundary hands the diffuser a latent `[channels, frames, height, width]`, so every
//! evaluation converts rows to latent and back:
//!
//! ```text
//! x [channels, frames, height, width] -> r [rows, channels · 4]
//! row    = ((f · height/2) + i) · (width/2) + j      f, i, j in raster order
//! column = ((c · 2) + a) · 2 + b                     c major, then the patch's (a, b)
//! r[row, column] = x[c, f, 2·i + a, 2·j + b]
//! ```
//!
//! One direction, because it is the only one the transformer's input needs: the latent is packed
//! once per evaluation before the denoiser reads it. The inverse — the sampler's result or a
//! decoder's raster — is `unpatchify_video` at `1×2×2`, the generic operator both rasters use, so
//! there is one inverse in the tree rather than a `2×2`-only one beside it. The arguments carry the
//! geometry and no index table, so a captured step replays it and no host-side permutation is
//! needed. The move is elementwise and exact.
//!
//! The geometry is a launch value: `channels`, `height`, `width` and `frames` are words, so one
//! compiled module serves every request of every raster. `rows` — the packed row count — is the
//! derived value `frames · height/2 · width/2`.

use crate::Operator;
use crate::operand::Operand;

/// The arguments of one mapping.
#[derive(Clone, crate::Args)]
pub struct Args {
    /// The latent `[channels, frames, height, width]`.
    pub x: Operand,
    /// The packed rows `[rows, channels · 4]`, `rows = frames · height/2 · width/2`.
    #[written]
    pub out: Operand,
    /// Frames in the latent; the packed row count is `frames · rows_per_frame`.
    pub frames: u32,
    /// The latent's channels: `channels · 4` is a row's width.
    pub channels: u32,
    /// The latent's height, which must be even: a patch is `2` tall.
    pub height: u32,
    /// The latent's width, which must be even: a patch is `2` wide.
    pub width: u32,
}

impl Args {
    /// Values per packed row: `channels · 4`.
    pub fn row_width(&self) -> u64 {
        u64::from(self.channels) * 4
    }

    /// Packed rows per frame: `height/2 · width/2`.
    ///
    /// A launch's row count is exactly `frames · rows_per_frame()`; a destination with more rows
    /// would leave its tail untouched, which reads as stale latents rather than as an error, so the
    /// shape check is an equality and not a lower bound.
    pub fn rows_per_frame(&self) -> u64 {
        u64::from(self.height / 2) * u64::from(self.width / 2)
    }
}

/// The latent-to-rows mapping.
pub struct Patch;

impl Operator for Patch {
    const NAME: &'static str = proto::module::operator::PATCH;

    type Args<'a> = Args;
}

#[cfg(test)]
mod tests {
    use super::*;
    use platform::DevicePtr;
    use tensor::DType;

    #[test]
    fn a_row_is_the_channels_patch_and_a_frame_is_one_raster_of_them() {
        let view =
            |shape: &[u64]| Operand::new(DevicePtr::from_address(0x1000), DType::BF16, shape);
        let args = Args {
            x: view(&[24, 3, 32, 48]),
            out: view(&[72, 96]),
            frames: 3,
            channels: 24,
            height: 32,
            width: 48,
        };
        assert_eq!(args.row_width(), 96);
        assert_eq!(args.rows_per_frame(), 16 * 24);
    }
}
