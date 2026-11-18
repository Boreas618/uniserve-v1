//! The kernel of `ops::posterior`'s operator: the encoder's moments to the sample, one Triton
//! program per block of elements.

use ops::compute::{self, Arg, File, Source, Value};
use ops::posterior::{Args, Posterior};
use ops::{Error, Kernel, LaunchGrid, Operand, Registry, Result};
use tensor::DType;

/// `posterior`'s Triton program: one lane per element, each operand addressed through its own
/// row and channel strides.
const POSTERIOR: Source = Source::Triton {
    files: &[File {
        path: "posterior.py",
        text: include_str!("posterior.py"),
    }],
    module: "posterior",
    kernel: "_posterior_kernel",
};

/// The elements one program produces: one element is four loads, five roundings and a store, so
/// a block of 1024 at four warps keeps eight elements a thread.
const BLOCK: u64 = 1024;

pub(crate) fn register(registry: &mut Registry) {
    registry.kernel::<Posterior, _>(crate::PACKAGE, "", PosteriorTriton);
}

/// `posterior` on its Triton program.
struct PosteriorTriton;

impl Kernel<Posterior> for PosteriorTriton {
    fn launch(&self, args: Args) -> Result<()> {
        const NAME: &str = "posterior";

        if args.mean.rank() != 2 {
            return Err(Error::argument(
                NAME,
                format!(
                    "expected [positions, channels] moments, found the extents {:?}",
                    args.mean.dims()
                ),
            ));
        }
        let positions = args.mean.dim(0);
        let channels = args.mean.dim(1);
        if channels == 0 || positions == 0 {
            return Err(Error::argument(
                NAME,
                format!(
                    "a sample of {positions} positions by {channels} channels computes nothing"
                ),
            ));
        }

        let views: [(&str, &Operand); 4] = [
            ("mean", &args.mean),
            ("log_variance", &args.log_variance),
            ("noise", &args.noise),
            ("out", &args.out),
        ];
        let mut strides = Vec::with_capacity(8);
        for (name, view) in views {
            // The element type and the extents, but not the innermost stride: a channel-major
            // caller advances by the position count between channels.
            view.require_dims(NAME, args.mean.dims())?;
            if view.dtype != DType::F32 {
                return Err(Error::argument(
                    NAME,
                    format!("expected f32 {name}, found {}", ops::abi::name(view.dtype)),
                ));
            }

            // Either the channels are packed inside a position or the positions inside a
            // channel; a stride pair that overlaps would leave which write won to the block's
            // order.
            let (row, channel) = (view.stride(0), view.stride(1));
            if row < channels * channel && channel < positions * row {
                return Err(Error::argument(
                    NAME,
                    format!(
                        "the {name} advances by {row} elements per position and {channel} per \
                         channel over {positions} positions and {channels} channels: two of its \
                         elements would share an address"
                    ),
                ));
            }
            for stride in [row, channel] {
                strides.push(u32::try_from(stride).map_err(|_| {
                    Error::argument(
                        NAME,
                        format!("the {name}'s stride {stride} does not fit a kernel parameter"),
                    )
                })?);
            }
        }
        let narrow = u32::try_from(channels).map_err(|_| {
            Error::argument(
                NAME,
                format!("{channels} channels do not fit a kernel parameter"),
            )
        })?;

        let mut constants = vec![
            ("mean_ptr", Value::of("*fp32")),
            ("log_variance_ptr", Value::of("*fp32")),
            ("noise_ptr", Value::of("*fp32")),
            ("out_ptr", Value::of("*fp32")),
            ("channels", Value::of("u32")),
        ];
        for name in [
            "mean_row",
            "mean_channel",
            "log_variance_row",
            "log_variance_channel",
            "noise_row",
            "noise_channel",
            "out_row",
            "out_channel",
        ] {
            constants.push((name, Value::of("u32")));
        }
        constants.extend([
            ("total", Value::of("u64")),
            ("BLOCK", BLOCK.into()),
            ("PDL", false.into()),
            ("num_warps", 4_i64.into()),
        ]);
        let module = compute::module(&POSTERIOR, &constants)?;

        let total = positions * channels;
        let mut arguments = vec![
            Arg::Read(&args.mean),
            Arg::Read(&args.log_variance),
            Arg::Read(&args.noise),
            Arg::Write(&args.out),
            Arg::U32(narrow),
        ];
        arguments.extend(strides.into_iter().map(Arg::U32));
        arguments.push(Arg::U64(total));
        compute::launch(&module, LaunchGrid::covering(total, BLOCK)?, &mut arguments)
    }
}
