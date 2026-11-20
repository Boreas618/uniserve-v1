//! `activation1d`'s kernel: one Triton program per block of a channel's samples, the upsampled
//! signal kept inside the block that produced it.

use ops::activation1d::{Activation1d, Args, output_length};
use ops::compute::{self, Arg, File, Source, Value};
use ops::{Error, Kernel, LaunchGrid, Registry, Result, abi};
use tensor::DType;

use crate::triton::pointer;

/// `activation1d`'s Triton program.
const ACTIVATION1D: Source = Source::Triton {
    files: &[File {
        path: "activation1d.py",
        text: include_str!("activation1d.py"),
    }],
    module: "activation1d",
    kernel: "_activation1d_kernel",
};

pub(crate) fn register(registry: &mut Registry) {
    registry.kernel::<Activation1d, _>(crate::PACKAGE, "", Activation1dTriton);
}

/// The samples of one channel a program handles.
const BLOCK: u64 = 256;

/// The warps of a program over [`BLOCK`] samples: four, eight from a block of 1024.
const WARPS: i64 = 4;

/// `activation1d` on its Triton program.
struct Activation1dTriton;

impl Kernel<Activation1d> for Activation1dTriton {
    fn launch(&self, args: Args) -> Result<()> {
        const NAME: &str = "activation1d";

        let dtype = args.values.dtype;
        if !matches!(dtype, DType::F32 | DType::BF16 | DType::F16) {
            return Err(Error::argument(
                NAME,
                format!("{} signals are none of f32, bf16 and f16", abi::name(dtype)),
            ));
        }
        args.values.require_rank(NAME, 2)?;
        let (channels, length) = (args.values.dim(0), args.values.dim(1));
        let taps = args.filter_up.last();
        let ratio = u64::from(args.ratio);
        if taps == 0 || ratio == 0 || length == 0 {
            return Err(Error::argument(
                NAME,
                "a filter with no taps, a ratio of zero or a signal of no samples has no activation"
                    .to_owned(),
            ));
        }
        // The reference pads `kernel/2 - 1` and `kernel/2`, which needs an even kernel of at least
        // two taps and a kernel no shorter than the ratio; an odd kernel would put the pads off by
        // half a tap and shift the phase.
        if taps < 2 || !taps.is_multiple_of(2) || taps < ratio {
            return Err(Error::argument(
                NAME,
                format!(
                    "expected an even kernel of at least two taps and no shorter than the ratio \
                     {ratio}, found {taps}"
                ),
            ));
        }
        let out_length = output_length(length, taps, ratio)?;
        args.out.require_shape(NAME, &[channels, out_length])?;
        for (name, view) in [
            ("out", &args.out),
            ("filter_up", &args.filter_up),
            ("filter_down", &args.filter_down),
        ] {
            if view.dtype != dtype {
                return Err(Error::argument(
                    NAME,
                    format!(
                        "expected {} {name}, found {}",
                        abi::name(dtype),
                        abi::name(view.dtype)
                    ),
                ));
            }
        }
        for view in [&args.filter_up, &args.filter_down] {
            view.require_shape(NAME, &[1, 1, taps])?;
        }
        for (name, view) in [("alpha", &args.alpha), ("beta", &args.beta)] {
            view.require_shape(NAME, &[channels])?;
            if view.dtype != DType::F32 {
                return Err(Error::argument(
                    NAME,
                    format!("expected f32 {name}, found {}", abi::name(view.dtype)),
                ));
            }
        }
        let word = |name: &str, value: u64| {
            i32::try_from(value)
                .map_err(|_| Error::argument(NAME, format!("{value} {name} do not fit an i32")))
        };
        let words = [
            word("channels", channels)?,
            word("taps", taps)?,
            word("ratio", ratio)?,
            word("samples", length)?,
            word("output samples", out_length)?,
            BLOCK as i32,
        ];

        let mut constants = vec![
            ("values_ptr", pointer(dtype, true)),
            ("alpha_ptr", Value::of("*fp32")),
            ("beta_ptr", Value::of("*fp32")),
            ("filter_up_ptr", pointer(dtype, true)),
            ("filter_down_ptr", pointer(dtype, true)),
            ("out_ptr", pointer(dtype, true)),
            ("KERNEL", taps.into()),
            ("RATIO", ratio.into()),
            ("BLOCK", BLOCK.into()),
            ("num_warps", WARPS.into()),
        ];
        for name in [
            "channels",
            "kernel",
            "ratio",
            "length",
            "out_length",
            "block",
        ] {
            constants.push((name, Value::of("i32")));
        }
        let module = compute::module(&ACTIVATION1D, &constants)?;

        // One block owns a block of a channel's samples: the upsampled signal between stages never
        // leaves the block, so no intermediate buffer exists to allocate, and the low-pass's sum
        // order is fixed by the block's own traversal.
        let mut arguments = vec![
            Arg::Read(&args.values),
            Arg::Read(&args.alpha),
            Arg::Read(&args.beta),
            Arg::Read(&args.filter_up),
            Arg::Read(&args.filter_down),
            Arg::Write(&args.out),
        ];
        arguments.extend(words.map(Arg::I32));
        compute::launch(
            &module,
            LaunchGrid::new([channels, length.div_ceil(BLOCK), 1])?,
            &mut arguments,
        )
    }
}
