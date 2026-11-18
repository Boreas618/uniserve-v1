//! The kernel of `ops::conv`: every convolution through cuDNN 9's backend API, a native module.
//!
//! One module computes every rank and direction: the call names the spatial extents as three axes
//! and says whether the pass is transposed, so a 1-d convolution is `[l, 1, 1]` and a transposed
//! one is cuDNN's backward-data pass of the convolution it transposes. The module is compiled for
//! the operands' element types alone; the window, the groups, the bias, the TF32 permission and the
//! storage order travel in the call ([`Call`]), whose C declaration is generated into
//! `uniserve_conv.h`. The grid is the library's.

use std::ffi::{c_char, c_void};

use ops::abi::{self, MESSAGE};
use ops::compute::{self, Arg, File, Source};
use ops::conv::{Args, Conv, ProductPrecision};
use ops::{Error, Kernel, LaunchGrid, NativeCall, Operand, Operator, Registry, Result};
use tensor::DType;

/// `conv`'s cuDNN module: its host code and the build module that compiles it.
const CUDNN: Source = Source::Cuda {
    files: &[
        File {
            path: "build.py",
            text: include_str!("build.py"),
        },
        File {
            path: "conv.cu",
            text: include_str!("conv.cu"),
        },
    ],
    module: "build",
};

pub(crate) fn register(registry: &mut Registry) {
    registry.kernel::<Conv, _>(crate::PACKAGE, "", Cudnn);
}

/// The call structure the module's entry receives, declared to it as `uniserve_conv_call`
/// (`uniserve_conv.h`, generated with its layout asserted: `headers`).
///
/// The spatial extents are passed as three axes, so one structure serves a 1-d and a 3-d
/// convolution and the unused axes are 1, and `transposed` says which pass the library runs.
#[repr(C)]
#[derive(abi::Layout)]
pub(crate) struct Call {
    pub(crate) out: *mut c_void,
    pub(crate) input: *const c_void,
    pub(crate) weight: *const c_void,
    /// Null when the operation has no bias.
    pub(crate) bias: *const c_void,
    /// `[n, c, d, h, w]` of the input; `c` is the input's channel count.
    pub(crate) input_shape: [i64; 5],
    /// `[k, c/groups, t, h, w]` of the filter.
    pub(crate) weight_shape: [i64; 5],
    /// `[n, k, d, h, w]` of the output.
    pub(crate) out_shape: [i64; 5],
    pub(crate) kernel: [i32; 3],
    pub(crate) stride: [i32; 3],
    pub(crate) padding: [i32; 3],
    pub(crate) dilation: [i32; 3],
    pub(crate) groups: i32,
    /// 0 for a plain convolution, 1 for a transposed one.
    pub(crate) transposed: i32,
    /// 1 when the library may use TF32 for an FP32 convolution. With 0 the module uses only an
    /// engine that does not narrow its inputs; a convolution whose inputs are not FP32 may not
    /// set it, and is refused if it does.
    pub(crate) tf32: i32,
    /// 0 for channels-first activations (NCDHW), 1 for channels-last (NDHWC). The shapes stay
    /// logical `[n, c, d, h, w]` either way: only the strides the entry derives for the input and
    /// the output change, and the filter stays packed.
    pub(crate) channels_last: i32,
    /// The entry's message on a nonzero return.
    pub(crate) error: [c_char; MESSAGE],
}

impl NativeCall for Call {
    fn message(&self) -> Option<&str> {
        abi::message(&self.error)
    }
}

/// cuDNN's data type of an operand's elements.
fn data_type(dtype: DType) -> Result<&'static str> {
    match dtype {
        DType::BF16 => Ok("CUDNN_DATA_BFLOAT16"),
        DType::F32 => Ok("CUDNN_DATA_FLOAT"),
        other => Err(Error::argument(
            Conv::NAME,
            format!(
                "{} operands; the convolution reads and writes bf16 or f32",
                abi::name(other)
            ),
        )),
    }
}

/// Whether `view` is stored channels-last: the channel axis innermost and the other axes row-major
/// outside it, `[n, c, s…]` with strides `[c·Π s, 1, …, c]`, and not the row-major order itself.
///
/// The view's vector decides, as `ops::frame::is_channels_last` states for a frame: a unit channel
/// axis describes one memory order with two vectors, and the one the caller built is the one that
/// runs.
fn channels_last(view: &Operand) -> bool {
    let rank = view.rank();
    if rank < 3 {
        return false;
    }

    let channels = view.dim(1);
    let mut expected = vec![0_u64; rank];
    expected[1] = 1;
    let mut inner = channels;
    for axis in (2..rank).rev() {
        expected[axis] = inner;
        inner *= view.dim(axis);
    }
    expected[0] = inner;

    view.strides()
        .iter()
        .map(|&stride| stride as u64)
        .eq(expected)
        && !view.is_row_major()
}

/// Whether `view`'s elements follow each other in row-major order from its address; an axis of one
/// element may carry any stride, since no step is ever taken along it.
fn contiguous(view: &Operand) -> bool {
    let mut expected = 1;
    for axis in (0..view.rank()).rev() {
        let extent = view.dim(axis);
        if extent != 1 && view.stride(axis) != expected {
            return false;
        }
        expected *= extent;
    }
    true
}

/// Refuses the operand `name` unless it is contiguous.
fn require_contiguous(name: &str, view: &Operand) -> Result<()> {
    if contiguous(view) {
        return Ok(());
    }
    Err(Error::argument(
        Conv::NAME,
        format!(
            "{name} must be contiguous: its strides are {:?} over {:?}",
            view.strides(),
            view.dims()
        ),
    ))
}

/// The layout obligations a convolution's arguments carry, given the activations' order.
///
/// The entry receives an address and a shape for each operand and derives the strides itself,
/// so an operand laid out any other way is read at the wrong offsets while the numbers still
/// look like a convolution.
///
/// **The filter is not an operand a channels-last memory format reorders.** A checkpoint stores
/// every module's weight packed in `[out, in, kd, kh, kw]` — the KCRS form the filter descriptor
/// wants — and no framework's channels-last format touches module weights, so the entry derives
/// row-major strides for the filter whatever the activations' order is.
///
/// **The activations and the output are.** Channels-last activations get channels-last strides
/// for both, so an output allocated in the other order is misread for the same reason. A unit
/// channel axis has no order to disagree about and is exempt.
///
/// **Channels-first activations and output are contiguous.** The entry then derives row-major
/// strides for both, so a permuted, stepped or broadcast view, and a block of a larger tensor, are
/// refused: the caller makes such an operand contiguous first. An axis of one element carries any
/// stride.
///
/// **The bias is contiguous**: the entry reads its elements one after the other.
fn check_layouts(args: &Args, channels_last: bool) -> Result<()> {
    if !args.weight.is_row_major() {
        return Err(Error::argument(
            Conv::NAME,
            "the filter is not packed row-major: a convolution reads `[out, in, kd, kh, kw]` in \
             the order a checkpoint stores it, in either activation layout"
                .to_owned(),
        ));
    }
    if channels_last {
        // A unit channel axis carries any stride's order and no other, so only an axis with more
        // than one element can be misread.
        if args.out.dim(1) > 1 && args.out.stride(1) != 1 {
            return Err(Error::argument(
                Conv::NAME,
                format!(
                    "the input is stored channels-last, and the out's channel axis has stride {} \
                     rather than 1: the entry derives channels-last strides for both, so the \
                     output must be allocated in that order",
                    args.out.stride(1)
                ),
            ));
        }
    } else {
        require_contiguous("input", &args.input)?;
        require_contiguous("out", &args.out)?;
    }
    if let Some(bias) = &args.bias {
        require_contiguous("bias", bias)?;
    }
    Ok(())
}

/// Refuses arguments the module does not compute; the spatial rank when they are computed.
fn check(args: &Args) -> Result<usize> {
    const NAME: &str = Conv::NAME;

    let rank = args.input.rank().saturating_sub(2);
    if !matches!(rank, 1 | 3) || args.weight.rank() != rank + 2 {
        return Err(Error::argument(
            NAME,
            format!(
                "an input of {:?} and a filter of {:?} are no convolution over one or three axes",
                args.input.dims(),
                args.weight.dims()
            ),
        ));
    }
    args.out.require_rank(NAME, rank + 2)?;
    for dtype in [args.input.dtype, args.weight.dtype, args.out.dtype] {
        data_type(dtype)?;
    }
    if let Some(bias) = &args.bias
        && bias.dtype != args.out.dtype
    {
        return Err(Error::argument(
            NAME,
            format!(
                "a {} bias of a {} output; the bias is the output's type",
                abi::name(bias.dtype),
                abi::name(args.out.dtype)
            ),
        ));
    }
    check_layouts(args, channels_last(&args.input))?;

    let groups = u64::from(args.groups);
    let (channels, out_channels) = (args.input.dim(1), args.out.dim(1));
    if groups == 0 || !channels.is_multiple_of(groups) || !out_channels.is_multiple_of(groups) {
        return Err(Error::argument(
            NAME,
            format!("{channels} input and {out_channels} output channels in {groups} groups"),
        ));
    }
    // A filter holds one kernel axis per spatial axis: a 1-d one is `[out, in, k]`, as a checkpoint
    // stores it, and the call structure's five slots pad it with ones below.
    let (first, second) = if args.transposed {
        (channels, out_channels / groups)
    } else {
        (out_channels, channels / groups)
    };
    if args.weight.dim(0) != first || args.weight.dim(1) != second {
        return Err(Error::argument(
            NAME,
            format!(
                "a filter of {:?} for {channels} input and {out_channels} output channels in \
                 {groups} groups{}: its leading axes are [{first}, {second}]",
                args.weight.dims(),
                if args.transposed { ", transposed" } else { "" }
            ),
        ));
    }
    if let Some(bias) = &args.bias {
        bias.require_shape(NAME, &[out_channels])?;
    }
    for (name, values, least) in [
        ("stride", args.stride, 1),
        ("dilation", args.dilation, 1),
        ("padding", args.padding, 0),
    ] {
        if values
            .iter()
            .take(rank)
            .any(|&value| value < least || value > i32::MAX as u32)
        {
            return Err(Error::argument(
                NAME,
                format!("a {name} of {values:?} along {rank} axes"),
            ));
        }
    }
    Ok(rank)
}

/// `value` as the call structure's `i64`.
fn wide(value: u64) -> Result<i64> {
    i64::try_from(value).map_err(|_| Error::argument(Conv::NAME, "an extent above i64::MAX"))
}

/// The three spatial slots of a window value: the call's own along the rank's axes, `unit` past
/// them.
fn slots(values: [u32; 3], rank: usize, unit: i32) -> [i32; 3] {
    std::array::from_fn(|axis| {
        if axis < rank {
            values[axis] as i32
        } else {
            unit
        }
    })
}

/// A device address as the call structure's pointer.
fn pointer(view: &Operand) -> *const c_void {
    view.ptr.address() as usize as *const c_void
}

/// `conv` on cuDNN.
struct Cudnn;

impl Kernel<Conv> for Cudnn {
    fn launch(&self, args: Args) -> Result<()> {
        let rank = check(&args)?;

        let module = compute::module(
            &CUDNN,
            &[
                ("UNISERVE_CONV_INPUT", data_type(args.input.dtype)?.into()),
                ("UNISERVE_CONV_WEIGHT", data_type(args.weight.dtype)?.into()),
                ("UNISERVE_CONV_OUTPUT", data_type(args.out.dtype)?.into()),
            ],
        )?;

        // The spatial axes are the last `rank` axes; the structure orders them as [d, h, w] and a
        // 1-d one as [l, 1, 1], so the trailing slots of the shorter rank stay 1.
        let shape = |view: &Operand| -> Result<[i64; 5]> {
            let mut shape = [1_i64; 5];
            for (axis, extent) in shape.iter_mut().enumerate().take(rank + 2) {
                *extent = wide(view.dim(axis))?;
            }
            Ok(shape)
        };
        let weight_shape = shape(&args.weight)?;
        let mut kernel = [1_i32; 3];
        for (axis, taps) in kernel.iter_mut().enumerate().take(rank) {
            *taps = i32::try_from(args.weight.dim(axis + 2)).map_err(|_| {
                Error::argument(Conv::NAME, format!("a filter of {:?}", args.weight.dims()))
            })?;
        }

        let mut call = Call {
            out: pointer(&args.out).cast_mut(),
            input: pointer(&args.input),
            weight: pointer(&args.weight),
            bias: args.bias.as_ref().map_or(std::ptr::null(), pointer),
            input_shape: shape(&args.input)?,
            weight_shape,
            out_shape: shape(&args.out)?,
            kernel,
            stride: slots(args.stride, rank, 1),
            padding: slots(args.padding, rank, 0),
            dilation: slots(args.dilation, rank, 1),
            groups: args.groups as i32,
            transposed: i32::from(args.transposed),
            // The precision bears on FP32 products alone: a product of 16-bit operands is exact in
            // FP32, so the permission is passed for FP32 inputs only.
            tf32: i32::from(
                args.precision == ProductPrecision::Tf32 && args.input.dtype == DType::F32,
            ),
            channels_last: i32::from(channels_last(&args.input)),
            error: [0; MESSAGE],
        };
        compute::launch(
            &module,
            LaunchGrid::linear(1)?,
            &mut [Arg::Native(&mut call)],
        )
    }
}

#[cfg(test)]
mod tests {
    use platform::DevicePtr;

    use super::*;

    fn view(shape: &[u64], strides: &[u64]) -> Operand {
        Operand::with_strides(DevicePtr::from_address(0x1000), DType::BF16, shape, strides)
    }

    /// `[n, c, d, h, w]` with the channels innermost.
    fn stored_last(shape: &[u64]) -> Operand {
        let (c, d, h, w) = (shape[1], shape[2], shape[3], shape[4]);
        view(shape, &[d * h * w * c, 1, h * w * c, w * c, c])
    }

    /// A 3-d convolution of four channels into eight over a 3x3x3 window.
    fn volume(input: Operand, out: Operand) -> Args {
        Args {
            input,
            weight: view(&[8, 4, 3, 3, 3], &[108, 27, 9, 3, 1]),
            bias: None,
            out,
            transposed: false,
            stride: [1; 3],
            padding: [1; 3],
            dilation: [1; 3],
            groups: 1,
            precision: ProductPrecision::Exact,
        }
    }

    /// `[n, c, l]` operands of a one-dimensional convolution of four channels into eight.
    fn line(input: Operand, out: Operand) -> Args {
        Args {
            weight: view(&[8, 4, 3], &[12, 3, 1]),
            padding: [1, 0, 0],
            ..volume(input, out)
        }
    }

    fn refusal(args: &Args) -> String {
        check(args).expect_err("the call is refused").to_string()
    }

    /// A channels-last input with a channel-first output is refused, not misread.
    #[test]
    fn a_channels_last_input_refuses_a_channel_first_output() {
        let shape = [1, 4, 2, 2, 2];
        let args = volume(
            stored_last(&shape),
            view(&[1, 8, 2, 2, 2], &[64, 8, 4, 2, 1]),
        );
        assert!(
            refusal(&args).contains("the out's channel axis has stride 8"),
            "{}",
            refusal(&args)
        );

        let args = volume(stored_last(&shape), stored_last(&[1, 8, 2, 2, 2]));
        assert_eq!(check(&args).unwrap(), 3);
    }

    /// The filter stays packed in the order a checkpoint stores it, in either layout.
    #[test]
    fn a_channels_last_convolution_keeps_the_filter_packed() {
        let shape = [1, 4, 2, 2, 2];
        let reordered = Args {
            weight: view(&[8, 4, 3, 3, 3], &[27, 1, 9, 3, 3]),
            ..volume(stored_last(&shape), stored_last(&[1, 8, 2, 2, 2]))
        };
        assert!(refusal(&reordered).contains("not packed row-major"));
    }

    /// The entry derives row-major strides for channels-first operands, so any other view of
    /// the input or the output is refused, in either direction.
    #[test]
    fn a_channels_first_convolution_refuses_an_input_or_an_output_that_is_not_contiguous() {
        let input = view(&[2, 4, 16], &[64, 16, 1]);
        let out = view(&[2, 8, 16], &[128, 16, 1]);
        assert_eq!(check(&line(input.clone(), out.clone())).unwrap(), 1);

        // Every other sample of a longer signal, one sample repeated over the batch, and sixteen
        // samples of rows that are twenty long.
        for strided in [
            view(&[2, 4, 16], &[128, 32, 2]),
            view(&[2, 4, 16], &[0, 16, 1]),
            view(&[2, 4, 16], &[80, 20, 1]),
        ] {
            let message = refusal(&line(strided, out.clone()));
            assert!(message.contains("input must be contiguous"), "{message}");
        }
        let message = refusal(&line(input.clone(), view(&[2, 8, 16], &[160, 20, 1])));
        assert!(message.contains("out must be contiguous"), "{message}");

        // An axis of one element is never stepped along, whatever stride it carries.
        let single = view(&[1, 4, 16], &[7, 16, 1]);
        check(&line(single, view(&[1, 8, 16], &[0, 16, 1]))).unwrap();
    }

    /// `[n, l, c]` storage read as `[n, c, l]` is a channels-last signal, whose output must be
    /// stored the same way.
    #[test]
    fn a_signal_stored_channels_last_is_read_in_its_order() {
        let input = view(&[2, 4, 16], &[64, 1, 4]);
        assert!(channels_last(&input));
        check(&line(input.clone(), view(&[2, 8, 16], &[128, 1, 8]))).unwrap();
        let message = refusal(&line(input, view(&[2, 8, 16], &[128, 16, 1])));
        assert!(message.contains("channel axis has stride 16"), "{message}");
    }

    #[test]
    fn a_strided_bias_and_a_mismatched_filter_are_refused() {
        let shape = [1, 4, 2, 2, 2];
        let args = volume(
            view(&shape, &[32, 8, 4, 2, 1]),
            view(&[1, 8, 2, 2, 2], &[64, 8, 4, 2, 1]),
        );
        check(&args).unwrap();

        let stepped = Args {
            bias: Some(view(&[8], &[2])),
            ..args.clone()
        };
        assert!(refusal(&stepped).contains("bias must be contiguous"));
        let packed = Args {
            bias: Some(view(&[8], &[1])),
            ..args.clone()
        };
        check(&packed).unwrap();

        // A transposed pass reads its filter as `[in, out, taps]`.
        let transposed = Args {
            transposed: true,
            ..args
        };
        assert!(refusal(&transposed).contains("its leading axes are [4, 8]"));
    }
}
