//! `unpatchify_video`: packed latent tokens into a planar raster, and back out again.
//!
//! A latent decoder does not read a diffusion transformer's packed rows: it reads a
//! `[channels, frames, height, width]` raster, and the decoder's own output is the same kind of
//! raster with a wider patch. One operator covers both directions the model needs, because they are one index arithmetic
//! with different patch shapes:
//!
//! ```text
//! tokens [(frames·height·width), channels · patch_volume]
//! out    [channels, frames · patch_frames, height · patch_height, width · patch_width]
//!
//! token (t, y, x), element c · pf·ph·pw + pt·ph·pw + ph_i·pw + pw_i
//!   -> out[c, t·pf + pt, y·ph + ph_i, x·pw + pw_i]
//!
//! with `affine`:  out = value · scale[c] + bias[c]
//! ```
//!
//! Every product and sum is FP32 and the result rounds once into the element type. Tokens past the
//! grid are never read: the launch walks the *output*, so a token buffer with spare rows is not an
//! error but its spare rows are invisible.
//!
//! The channels, the token grid and the patch are launch words, so one compiled module serves every
//! raster of an element type and form.
//!
//! Scale and bias are the checkpoint's `latents_std` and `latents_mean`, uploaded once as constants;
//! the decoder's output has neither because `proj_out`'s epilogue already adds the bias. They are
//! `Option` views rather than null pointers, given together or both absent.
//!
//! The destination may be a block inside a larger raster, as a decoder's tile is inside its clip:
//! its three outer strides travel as launch words and its rows stay contiguous.

use crate::Operator;
use crate::operand::Operand;

/// The arguments of one unpatchify.
#[derive(Clone, crate::Args)]
pub struct Args {
    /// `[tokens, channels · patch_volume]` the packed token rows.
    pub tokens: Operand,
    /// `[channels]` the per-channel scale, present exactly when the bias is.
    pub scale: Option<Operand>,
    /// `[channels]` the per-channel bias, present exactly when the scale is.
    pub bias: Option<Operand>,
    /// `[channels, frames · patch_frames, height · patch_height, width · patch_width]` the raster.
    #[written]
    pub out: Operand,
    /// The token grid: frames, rows and columns. A request's grid varies — a clip's length and its
    /// canvas are the request's — so it is a launch value and not a compiled one.
    pub frames: u32,
    /// Token grid rows.
    pub height: u32,
    /// Token grid columns.
    pub width: u32,
    /// Channels of the raster.
    pub channels: u32,
    /// Voxels one token carries along frames.
    pub patch_frames: u32,
    /// Rows one token carries.
    pub patch_height: u32,
    /// Columns one token carries.
    pub patch_width: u32,
}

impl Args {
    /// Voxels one token carries: `patch_frames · patch_height · patch_width`.
    pub fn patch_volume(&self) -> u64 {
        u64::from(self.patch_frames) * u64::from(self.patch_height) * u64::from(self.patch_width)
    }

    /// Values one token row holds: `channels · patch_volume`.
    pub fn token_width(&self) -> u64 {
        u64::from(self.channels) * self.patch_volume()
    }

    /// Tokens in a grid of `frames × height × width` token rows.
    pub fn tokens(&self) -> u64 {
        u64::from(self.frames) * u64::from(self.height) * u64::from(self.width)
    }

    /// The planar raster a launch writes: `[channels, frames, height, width]`, each spatial axis
    /// multiplied by the patch it replaces.
    ///
    /// The channels are the **outer** axis and the width the **innermost**, so the contiguous row a
    /// launch may write is `width · patch_width` values — not `channels`. The two differ in every
    /// geometry this operator serves (`24` against `84` for the transformer's latents, `3` against
    /// `160` for the decoder's raster), and a launch check that reads the outer axis for the row
    /// refuses each of them.
    pub fn raster(&self) -> [u64; 4] {
        [
            u64::from(self.channels),
            u64::from(self.frames) * u64::from(self.patch_frames),
            u64::from(self.height) * u64::from(self.patch_height),
            u64::from(self.width) * u64::from(self.patch_width),
        ]
    }

    /// Values on the raster's innermost axis, which is the row a launch writes.
    pub fn raster_row(&self) -> u64 {
        u64::from(self.width) * u64::from(self.patch_width)
    }
}

/// The packed-token to planar-raster mapping, with an optional per-channel denormalization.
pub struct Unpatchify;

impl Operator for Unpatchify {
    const NAME: &'static str = proto::module::operator::UNPATCHIFY_VIDEO;

    type Args<'a> = Args;
}

#[cfg(test)]
mod tests {
    use super::*;
    use tensor::DType;

    fn grid() -> Args {
        let view = Operand::with_strides(
            platform::DevicePtr::from_address(0x1000),
            DType::F16,
            &[1, 1],
            &[1, 1],
        );
        Args {
            tokens: view.clone(),
            scale: None,
            bias: None,
            out: view,
            frames: 37,
            height: 24,
            width: 42,
            channels: 24,
            patch_frames: 1,
            patch_height: 2,
            patch_width: 2,
        }
    }

    #[test]
    fn the_patch_volume_and_the_token_width_follow_the_patch() {
        assert_eq!(grid().patch_volume(), 4);
        assert_eq!(grid().token_width(), 96);
        assert_eq!(grid().tokens(), 37 * 24 * 42);
        // The decoder's own output: three channels and a 4x16x16 patch, in the same compiled module.
        let decoded = Args {
            channels: 3,
            patch_frames: 4,
            patch_height: 16,
            patch_width: 16,
            frames: 9,
            height: 8,
            width: 10,
            ..grid()
        };
        assert_eq!(decoded.patch_volume(), 1024);
        assert_eq!(decoded.token_width(), 3 * 1024);
        assert_eq!(decoded.tokens(), 9 * 8 * 10);
    }

    #[test]
    fn the_raster_row_is_the_width_and_not_the_channels() {
        // The transformer's latents: 24 channels out of a `1x2x2` patch, so the raster is
        // `[24, 37, 48, 84]` and its innermost axis is 84 values — the row a launch writes.
        let latents = grid();
        assert_eq!(latents.raster(), [24, 37, 48, 84]);
        assert_eq!(latents.raster_row(), 84);
        assert_ne!(latents.raster_row(), u64::from(latents.channels));

        // The decoder's raster from the same compiled module: 3 channels and a `4x16x16` patch.
        let decoded = Args {
            channels: 3,
            patch_frames: 4,
            patch_height: 16,
            patch_width: 16,
            frames: 9,
            height: 8,
            width: 10,
            ..latents
        };
        assert_eq!(decoded.raster(), [3, 36, 128, 160]);
        assert_eq!(decoded.raster_row(), 160);

        // Neither geometry has a raster row equal to its channel count, which is why a launch check
        // reading the outer axis refuses every real raster instead of admitting it.
        assert_ne!(decoded.raster_row(), u64::from(decoded.channels));
    }
}
