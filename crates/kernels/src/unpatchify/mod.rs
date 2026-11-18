//! The packed-token to planar-raster mapping's kernels: one Triton program per block of the
//! raster, with or without the per-channel denormalization.

use ops::compute::{self, Arg, File, Source, Value};
use ops::unpatchify::{Args, Unpatchify};
use ops::{Error, Kernel, LaunchGrid, Operand, Operator, Registry, Result};
use tensor::DType;

use crate::raster::{row_strides, word};
use crate::triton::pointer;

/// The source both forms' programs are in.
const FILES: &[File] = &[File {
    path: "unpatchify_video.py",
    text: include_str!("unpatchify_video.py"),
}];

/// The plain form: one lane per raster voxel, copied from its token.
const PLAIN: Source = Source::Triton {
    files: FILES,
    module: "unpatchify_video",
    kernel: "_unpatchify_video_kernel",
};

/// The affine form: each voxel scaled and shifted by its channel's constants in FP32, rounded
/// once. Its own program because its launch carries two more pointers.
const AFFINE: Source = Source::Triton {
    files: FILES,
    module: "unpatchify_video",
    kernel: "_unpatchify_video_affine_kernel",
};

/// The raster voxels one program writes.
const BLOCK: u64 = 1024;

pub(crate) fn register(registry: &mut Registry) {
    registry.kernel::<Unpatchify, _>(crate::PACKAGE, "", UnpatchifyTriton);
}

/// The per-channel scale and bias of an affine call, or nothing.
type Affine<'a> = Option<(&'a Operand, &'a Operand)>;

/// The checks of one call: the operands' shapes and element types, the affine pair's presence
/// and the destination's row layout. Answers the affine pair, when given, and the destination's
/// outer strides.
fn check(args: &Args) -> Result<(Affine<'_>, Vec<u64>)> {
    const NAME: &str = Unpatchify::NAME;

    let dtype = args.tokens.dtype;
    if !matches!(dtype, DType::BF16 | DType::F16 | DType::F32) {
        return Err(Error::argument(
            NAME,
            format!("{} tokens are not bf16, f16 or f32", ops::abi::name(dtype)),
        ));
    }
    let channels = u64::from(args.channels);
    if channels == 0
        || args.frames == 0
        || args.height == 0
        || args.width == 0
        || args.patch_volume() == 0
    {
        return Err(Error::argument(
            NAME,
            "a grid with no tokens, no channels or a patch with no voxels has no raster".to_owned(),
        ));
    }
    args.out.require_shape(NAME, &args.raster())?;
    args.out.require_row(NAME, dtype, args.raster_row())?;
    args.tokens
        .require_shape(NAME, &[args.tokens(), args.token_width()])?;

    // The two denormalization operands arrive together or not at all: one alone would write a
    // raster nobody asked for.
    let affine = match (&args.scale, &args.bias) {
        (Some(scale), Some(bias)) => Some((scale, bias)),
        (None, None) => None,
        _ => {
            return Err(Error::argument(
                NAME,
                "the scale and the bias are given together or both absent".to_owned(),
            ));
        }
    };
    if let Some((scale, bias)) = affine {
        for (name, view) in [("scale", scale), ("bias", bias)] {
            view.require_shape(NAME, &[channels])?;
            if view.dtype != dtype {
                return Err(Error::argument(
                    NAME,
                    format!(
                        "expected {} {name}, found {}",
                        ops::abi::name(dtype),
                        ops::abi::name(view.dtype)
                    ),
                ));
            }
        }
    }

    // A row is written contiguously and no two rows overlap: the three outer strides are launch
    // words, so a tile inside a larger raster is a block like any other.
    let strides = row_strides(&args.out, NAME, "destination")?;
    for (what, value) in [
        ("a channel count", channels),
        ("a frame count", u64::from(args.frames)),
        ("a grid height", u64::from(args.height)),
        ("a grid width", u64::from(args.width)),
        ("a patch's frames", u64::from(args.patch_frames)),
        ("a patch's height", u64::from(args.patch_height)),
        ("a patch's width", u64::from(args.patch_width)),
    ] {
        if word(NAME, what, value)? > i32::MAX as u32 {
            return Err(Error::argument(
                NAME,
                format!("{what} of {value} exceeds an i32"),
            ));
        }
    }
    Ok((affine, strides))
}

/// `unpatchify_video` on its Triton programs.
struct UnpatchifyTriton;

impl Kernel<Unpatchify> for UnpatchifyTriton {
    fn launch(&self, args: Args) -> Result<()> {
        let (affine, strides) = check(&args)?;
        let dtype = args.tokens.dtype;

        let narrow = Value::of("i32");
        let wide = Value::of("i64");
        let mut constants = vec![("tokens_ptr", pointer(dtype, false))];
        if affine.is_some() {
            constants.push(("scale_ptr", pointer(dtype, false)));
            constants.push(("bias_ptr", pointer(dtype, false)));
        }
        constants.push(("out_ptr", pointer(dtype, false)));
        for name in [
            "channels",
            "frames",
            "height",
            "width",
            "patch_frames",
            "patch_height",
            "patch_width",
        ] {
            constants.push((name, narrow.clone()));
        }
        for name in ["out_stride0", "out_stride1", "out_stride2"] {
            constants.push((name, wide.clone()));
        }
        constants.extend([
            ("block", narrow),
            ("BLOCK", BLOCK.into()),
            ("num_warps", 8_i64.into()),
        ]);
        let source = if affine.is_some() { &AFFINE } else { &PLAIN };
        let module = compute::module(source, &constants)?;

        let mut arguments = vec![Arg::Read(&args.tokens)];
        if let Some((scale, bias)) = affine {
            arguments.push(Arg::Read(scale));
            arguments.push(Arg::Read(bias));
        }
        arguments.extend([
            Arg::Write(&args.out),
            Arg::U32(args.channels),
            Arg::U32(args.frames),
            Arg::U32(args.height),
            Arg::U32(args.width),
            Arg::U32(args.patch_frames),
            Arg::U32(args.patch_height),
            Arg::U32(args.patch_width),
            Arg::U64(strides[0]),
            Arg::U64(strides[1]),
            Arg::U64(strides[2]),
            Arg::U64(BLOCK),
        ]);

        // The grid walks the raster's voxels: one lane writes one voxel, so a token's voxels are
        // written by the lanes that own them and no lane waits for another.
        compute::launch(
            &module,
            LaunchGrid::linear(args.out.numel().div_ceil(BLOCK))?,
            &mut arguments,
        )
    }
}

#[cfg(test)]
mod tests {
    use platform::DevicePtr;

    use super::*;

    /// A contiguous view of `dims`.
    fn contiguous(dims: &[u64]) -> Operand {
        Operand::new(DevicePtr::from_address(0x2000), DType::F16, dims)
    }

    /// The transformer's latents: a `37 × 24 × 42` grid of 24-channel `1×2×2` tokens, with the
    /// checkpoint's affine pair.
    fn latents() -> Args {
        let per_channel = contiguous(&[24]);
        let mut args = Args {
            tokens: contiguous(&[1]),
            scale: Some(per_channel.clone()),
            bias: Some(per_channel),
            out: contiguous(&[1]),
            frames: 37,
            height: 24,
            width: 42,
            channels: 24,
            patch_frames: 1,
            patch_height: 2,
            patch_width: 2,
        };
        args.tokens = contiguous(&[args.tokens(), args.token_width()]);
        args
    }

    #[test]
    fn a_raster_whose_row_is_its_channel_count_is_refused() {
        // `[channels, frames, height, width]`: the innermost axis is the width, so the raster the
        // operator writes is admitted.
        let mut launch = latents();
        launch.out = contiguous(&[24, 37, 48, 84]);
        check(&launch).expect("the raster the operator writes is admitted");

        // The raster rowed by its channel count is refused, naming the raster the operator writes.
        launch.out = contiguous(&[24, 37, 48, 24]);
        let text = check(&launch)
            .expect_err("a raster rowed by its channels")
            .to_string();
        assert!(text.contains("[24, 37, 48, 84]"), "{text}");

        // The right shape written column-major would address the wrong voxels.
        launch.out = Operand::with_strides(
            DevicePtr::from_address(0x3000),
            DType::F16,
            &[24, 37, 48, 84],
            &[1, 24, 24 * 37, 24 * 37 * 48],
        );
        let text = check(&launch)
            .expect_err("a raster written column-major")
            .to_string();
        assert!(text.contains("last axis"), "{text}");
    }

    #[test]
    fn a_tile_inside_a_larger_raster_is_admitted_with_its_strides() {
        // The tile placed in a clip three times as wide and as tall: its rows are contiguous and
        // its outer strides are the clip's.
        let mut launch = latents();
        let tile = launch.raster();
        let (rows, columns) = (3 * tile[2], 3 * tile[3]);
        let strides = [tile[1] * rows * columns, rows * columns, columns, 1];
        launch.out =
            Operand::with_strides(DevicePtr::from_address(0x3000), DType::F16, &tile, &strides);
        let (_, outer) = check(&launch).expect("a tile of a clip");
        assert_eq!(outer, strides[..3]);
    }

    #[test]
    fn a_scale_without_its_bias_is_refused() {
        let mut launch = latents();
        launch.out = contiguous(&launch.raster());
        launch.bias = None;
        assert!(check(&launch).is_err());
    }
}
