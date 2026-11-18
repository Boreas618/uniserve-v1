//! The PCM interleave's kernel: one Triton program per range of samples.

use ops::compute::{self, Arg, File, Source, Value};
use ops::pcm::{Args, PcmInterleave};
use ops::{Error, Kernel, LaunchGrid, Operator, Registry, Result};
use tensor::DType;

use crate::triton::pointer;

/// `pcm_interleave`'s Triton program: one program quantizes [`BLOCK`] samples of both channels and
/// stores each sample's two values beside each other.
const PCM_INTERLEAVE: Source = Source::Triton {
    files: &[File {
        path: "pcm_interleave.py",
        text: include_str!("pcm_interleave.py"),
    }],
    module: "pcm_interleave",
    kernel: "_pcm_interleave_kernel",
};

/// The samples one program converts.
const BLOCK: u64 = 1024;

/// The warps of a program: one for every 512 samples, two loads and two stores each.
const WARPS: i64 = 2;

pub(crate) fn register(registry: &mut Registry) {
    registry.kernel::<PcmInterleave, _>(crate::PACKAGE, "", PcmInterleaveTriton);
}

/// `pcm_interleave` on its Triton program.
struct PcmInterleaveTriton;

impl Kernel<PcmInterleave> for PcmInterleaveTriton {
    fn launch(&self, args: Args) -> Result<()> {
        const NAME: &str = PcmInterleave::NAME;

        let samples = u64::from(args.samples);
        if samples == 0 || i32::try_from(args.samples).is_err() {
            return Err(Error::argument(
                NAME,
                format!("a clip of {samples} samples is not one launch word of samples"),
            ));
        }
        for (name, view) in [("left", &args.left), ("right", &args.right)] {
            view.require_shape(NAME, &[samples])?;
            if view.dtype != DType::F32 {
                return Err(Error::argument(
                    NAME,
                    format!(
                        "expected f32 {name}, the decoder's output, found {}",
                        ops::abi::name(view.dtype)
                    ),
                ));
            }
        }
        args.out.require_shape(NAME, &[samples, 2])?;
        if args.out.dtype != DType::I16 {
            return Err(Error::argument(
                NAME,
                format!(
                    "expected i16 output, found {}",
                    ops::abi::name(args.out.dtype)
                ),
            ));
        }

        let module = compute::module(
            &PCM_INTERLEAVE,
            &[
                ("left", pointer(DType::F32, false)),
                ("right", pointer(DType::F32, false)),
                ("out", Value::of("*i16")),
                ("samples", Value::of("i32")),
                ("block", Value::of("i32")),
                ("BLOCK", BLOCK.into()),
                ("PDL", false.into()),
                ("num_warps", WARPS.into()),
            ],
        )?;

        // One program per range of samples: a sample's two outputs are written by the same
        // program beside each other, so the interleaving needs no second pass.
        compute::launch(
            &module,
            LaunchGrid::new([samples.div_ceil(BLOCK), 1, 1])?,
            &mut [
                Arg::Read(&args.left),
                Arg::Read(&args.right),
                Arg::Write(&args.out),
                Arg::U32(args.samples),
                Arg::U64(BLOCK),
            ],
        )
    }
}
