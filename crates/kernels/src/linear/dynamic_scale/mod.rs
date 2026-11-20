//! `dynamic_scale`'s kernel: one Triton program that reads every partial, a tile at a time, and
//! writes the two factors.

use ops::compute::{self, Arg, File, Source, Value};
use ops::dynamic_scale::{Args, DynamicScale};
use ops::{Error, Kernel, LaunchGrid, Registry, Result, abi};
use tensor::DType;

use crate::triton::pointer;

/// `dynamic_scale`'s Triton program.
const DYNAMIC_SCALE: Source = Source::Triton {
    files: &[File {
        path: "dynamic_scale.py",
        text: include_str!("dynamic_scale.py"),
    }],
    module: "dynamic_scale",
    kernel: "_dynamic_scale_kernel",
};

pub(crate) fn register(registry: &mut Registry) {
    registry.kernel::<DynamicScale, _>(crate::PACKAGE, "", DynamicScaleTriton);
}

/// The partials the one program reads at a time: the count is a row count, a few tens of
/// thousands at most.
const TILE: u64 = 1024;

/// The warps of the program over a [`TILE`] of partials.
const WARPS: i64 = 4;

/// `dynamic_scale` on its Triton program.
struct DynamicScaleTriton;

impl Kernel<DynamicScale> for DynamicScaleTriton {
    fn launch(&self, args: Args) -> Result<()> {
        const NAME: &str = "dynamic_scale";

        let dtype = args.partials.dtype;
        if !matches!(dtype, DType::BF16 | DType::F16 | DType::F32) {
            return Err(Error::argument(
                NAME,
                format!(
                    "{} partials; the magnitudes are BF16, FP16 or FP32",
                    abi::name(dtype)
                ),
            ));
        }
        let count = args.partials.numel();
        if args.partials.rank() != 1 || count == 0 {
            return Err(Error::argument(
                NAME,
                format!(
                    "the partials are one axis of at least one magnitude, not {:?}",
                    args.partials.dims()
                ),
            ));
        }
        args.partials.require_row(NAME, dtype, count)?;
        for scalar in [&args.weight_amax, &args.encode, &args.alpha] {
            scalar.require_shape(NAME, &[1])?;
            scalar.require_row(NAME, DType::F32, 1)?;
        }
        for (what, value) in [("range", args.range), ("floor", args.floor)] {
            if !(value.is_finite() && value > 0.0) {
                return Err(Error::argument(
                    NAME,
                    format!("a {what} of {value} is not a positive number"),
                ));
            }
        }
        if !(args.range / args.floor).is_finite() {
            return Err(Error::argument(
                NAME,
                format!(
                    "a range of {} over a floor of {} has no finite multiplier",
                    args.range, args.floor
                ),
            ));
        }

        let module = compute::module(
            &DYNAMIC_SCALE,
            &[
                ("partials", pointer(dtype, false)),
                ("weight_amax", Value::of("*fp32")),
                ("encode", Value::of("*fp32")),
                ("alpha", Value::of("*fp32")),
                ("count", Value::of("i64")),
                ("range_", Value::of("fp32")),
                ("floor", Value::of("fp32")),
                ("TILE", TILE.into()),
                ("PDL", false.into()),
                ("num_warps", WARPS.into()),
            ],
        )?;

        // One program: the result is one pair of words.
        compute::launch(
            &module,
            LaunchGrid::linear(1)?,
            &mut [
                Arg::Read(&args.partials),
                Arg::Read(&args.weight_amax),
                Arg::Write(&args.encode),
                Arg::Write(&args.alpha),
                Arg::I64(count as i64),
                Arg::F32(args.range),
                Arg::F32(args.floor),
            ],
        )
    }
}

#[cfg(test)]
mod tests {
    use ops::Operand;
    use platform::DevicePtr;

    use super::*;

    fn operand(address: u64, dtype: DType, shape: &[u64]) -> Operand {
        Operand::new(DevicePtr::from_address(address), dtype, shape)
    }

    fn args(partials: Operand) -> Args {
        Args {
            partials,
            weight_amax: operand(0x2000, DType::F32, &[1]),
            encode: operand(0x3000, DType::F32, &[1]),
            alpha: operand(0x4000, DType::F32, &[1]),
            range: 448.0,
            floor: 1e-12,
        }
    }

    #[test]
    fn partials_of_no_element_or_another_shape_and_scales_of_another_shape_are_refused() {
        let call = |args: Args| crate::testing::meta(|| ops::call::<DynamicScale>(args));
        call(args(operand(0x1000, DType::BF16, &[37]))).unwrap();

        for refused in [
            args(operand(0x1000, DType::F16, &[0])),
            args(operand(0x1000, DType::I32, &[8])),
            args(operand(0x1000, DType::F16, &[2, 4])),
            Args {
                alpha: operand(0x4000, DType::F32, &[2]),
                ..args(operand(0x1000, DType::F16, &[8]))
            },
            Args {
                range: 0.0,
                ..args(operand(0x1000, DType::F16, &[8]))
            },
            Args {
                floor: f32::MIN_POSITIVE,
                range: 2688.0,
                ..args(operand(0x1000, DType::F16, &[8]))
            },
        ] {
            assert!(call(refused).is_err());
        }
    }
}
