//! The gated activations' kernels: Triton programs that tile the flattened contiguous output and
//! read each half's rows through their row stride.

use ops::activation::{
    ActAndMul, ActAndMulArgs, Swiglu, SwigluArgs, ValueFirstSwiglu, ValueFirstSwigluArgs,
};
use ops::compute::{self, Arg, File, Source, Value};
use ops::{Error, Kernel, LaunchGrid, Operand, Registry, Result};
use tensor::DType;

use crate::triton::{extent, pointer};

/// `act_and_mul`'s Triton program.
const ACT_AND_MUL: Source = Source::Triton {
    files: &[File {
        path: "act_and_mul.py",
        text: include_str!("act_and_mul.py"),
    }],
    module: "act_and_mul",
    kernel: "_act_and_mul_kernel",
};

/// `value_first_swiglu`'s Triton program.
const VALUE_FIRST_SWIGLU: Source = Source::Triton {
    files: &[File {
        path: "value_first_swiglu.py",
        text: include_str!("value_first_swiglu.py"),
    }],
    module: "value_first_swiglu",
    kernel: "_value_first_swiglu_kernel",
};

/// `swiglu`'s Triton program.
const SWIGLU: Source = Source::Triton {
    files: &[File {
        path: "swiglu.py",
        text: include_str!("swiglu.py"),
    }],
    module: "swiglu",
    kernel: "_swiglu_kernel",
};

pub(crate) fn register(registry: &mut Registry) {
    registry.kernel::<ActAndMul, _>(crate::PACKAGE, "", ActAndMulTriton);
    registry.kernel::<ValueFirstSwiglu, _>(crate::PACKAGE, "", ValueFirstSwigluTriton);
    registry.kernel::<Swiglu, _>(crate::PACKAGE, "", SwigluTriton);
}

/// The elements one program of a gated activation over a strided pair traverses (`act_and_mul`,
/// `value_first_swiglu`): wide enough that each lane moves a whole vector of a half-precision
/// row, which is what this memory-bound step runs at.
const PACKED_BLOCK: u64 = 4096;

/// The warps of every gated activation's program.
const WARPS: i64 = 8;

/// The element types a gated activation computes on.
const FLOATS: [DType; 3] = [DType::BF16, DType::F16, DType::F32];

/// Whether an operand starts on a sixteen-byte bound, which its program may then assume.
fn aligned(view: &Operand) -> bool {
    view.ptr.address().is_multiple_of(16)
}

/// The launch type `word` of an integer argument of `value`, aligned when it is a multiple of
/// sixteen.
fn word_of(word: &'static str, value: u64) -> Value {
    if value.is_multiple_of(16) {
        Value::aligned(word)
    } else {
        Value::of(word)
    }
}

/// Check that `dtype`, the output's, is one a gated activation computes on.
fn require_float(operator: &'static str, dtype: DType) -> Result<()> {
    if FLOATS.contains(&dtype) {
        return Ok(());
    }
    Err(Error::argument(
        operator,
        format!("{dtype:?} elements are none of {FLOATS:?}"),
    ))
}

/// Check that the half `name` holds `rows` rows of `width` unit-strided `dtype` elements, and
/// return the elements between its rows (none for a single row, which has no leading axis to
/// stride over).
fn half(
    operator: &'static str,
    name: &str,
    view: &Operand,
    (dtype, rows, width): (DType, u64, u64),
) -> Result<u64> {
    view.require_row(operator, dtype, width)?;
    if view.rows() != rows {
        return Err(Error::argument(
            operator,
            format!(
                "the {name} half holds {} rows, the output {rows}",
                view.rows()
            ),
        ));
    }
    Ok(if view.rank() > 1 {
        view.stride(0)
    } else {
        width
    })
}

/// Check that an optional operand is present as `[width]` of `dtype`, or absent.
fn require_vector(
    operator: &'static str,
    vector: Option<&Operand>,
    dtype: DType,
    width: u64,
) -> Result<()> {
    if let Some(vector) = vector {
        vector.require_shape(operator, &[width])?;
        vector.require_row(operator, dtype, width)?;
    }
    Ok(())
}

/// Check that the magnitude buffer, when present, holds one FP32 element per program.
fn require_partials(
    operator: &'static str,
    partials: Option<&Operand>,
    programs: u64,
) -> Result<()> {
    if let Some(partials) = partials {
        partials.require_shape(operator, &[programs])?;
        partials.require_row(operator, DType::F32, programs)?;
    }
    Ok(())
}

/// `act_and_mul` on its Triton program.
struct ActAndMulTriton;

impl Kernel<ActAndMul> for ActAndMulTriton {
    fn launch(&self, args: ActAndMulArgs) -> Result<()> {
        const NAME: &str = "act_and_mul";

        let dtype = args.out.dtype;
        require_float(NAME, dtype)?;
        let width = args.out.last();
        if width == 0 {
            return Err(Error::argument(
                NAME,
                "a row of zero elements has no activation".to_owned(),
            ));
        }
        args.out.require_row(NAME, dtype, width)?;
        let rows = args.out.rows();
        let gate_stride = half(NAME, "gate", &args.gate, (dtype, rows, width))?;
        let value_stride = half(NAME, "value", &args.value, (dtype, rows, width))?;

        // The extents are 64-bit once the furthest element either half's rows reach passes
        // `2³¹`; below it the program indexes in 32 bits.
        let elements = rows * width;
        let widest = elements.max(rows.saturating_mul(gate_stride.max(value_stride)));
        let wide = widest >= 1 << 31;
        let word = if wide { "i64" } else { "i32" };
        let n_cols = i64::try_from(width)
            .map_err(|_| Error::argument(NAME, format!("rows of {width} elements")))?;
        // Each operand and word is stated aligned where it is, so the rows of a width of whole
        // sixteen-element vectors are loaded a vector at a time.
        let module = compute::module(
            &ACT_AND_MUL,
            &[
                ("gate_ptr", pointer(dtype, aligned(&args.gate))),
                ("value_ptr", pointer(dtype, aligned(&args.value))),
                ("out_ptr", pointer(dtype, aligned(&args.out))),
                ("elements", word_of(word, elements)),
                ("gate_row_stride", word_of(word, gate_stride)),
                ("value_row_stride", word_of(word, value_stride)),
                ("n_cols", n_cols.into()),
                ("ACTIVATION", args.activation.as_str().into()),
                ("BLOCK", PACKED_BLOCK.into()),
                ("WIDE", wide.into()),
                ("PDL", false.into()),
                ("stepwise", args.stepwise.into()),
                ("num_warps", WARPS.into()),
            ],
        )?;

        let words = [elements, gate_stride, value_stride].map(|value| {
            if wide {
                Arg::I64(value as i64)
            } else {
                Arg::I32(value as i32)
            }
        });
        let [elements_word, gate_word, value_word] = words;
        compute::launch(
            &module,
            LaunchGrid::covering(elements, PACKED_BLOCK)?,
            &mut [
                Arg::Read(&args.gate),
                Arg::Read(&args.value),
                Arg::Write(&args.out),
                elements_word,
                gate_word,
                value_word,
            ],
        )
    }
}

/// `value_first_swiglu` on its Triton program.
struct ValueFirstSwigluTriton;

impl Kernel<ValueFirstSwiglu> for ValueFirstSwigluTriton {
    fn launch(&self, args: ValueFirstSwigluArgs) -> Result<()> {
        const NAME: &str = "value_first_swiglu";

        let dtype = args.out.dtype;
        require_float(NAME, dtype)?;
        let width = args.out.last();
        if width == 0 {
            return Err(Error::argument(
                NAME,
                "a row of zero elements computes nothing".to_owned(),
            ));
        }
        args.out.require_row(NAME, dtype, width)?;
        let rows = args.out.rows();
        let stride = half(NAME, "packed", &args.value_gate, (dtype, rows, 2 * width))?;
        require_vector(NAME, args.bias.as_ref(), dtype, 2 * width)?;
        let elements = rows * width;
        let programs = elements.div_ceil(PACKED_BLOCK);
        require_partials(NAME, args.partials.as_ref(), programs)?;
        let narrow = |name: &str, value: u64| {
            i32::try_from(value).map_err(|_| {
                Error::argument(
                    NAME,
                    format!("the {name} {value} does not fit the kernel's int32"),
                )
            })
        };
        let (elements_word, stride_word) = (
            narrow("element count", elements)?,
            narrow("packed row stride", stride)?,
        );

        // The count and the packed row stride are stated aligned together, when the rows start on
        // whole sixteen-element vectors.
        let whole_rows = width.is_multiple_of(16) && stride.is_multiple_of(16);
        let word = if whole_rows {
            Value::aligned("i32")
        } else {
            Value::of("i32")
        };
        let module = compute::module(
            &VALUE_FIRST_SWIGLU,
            &[
                ("value_gate_ptr", pointer(dtype, aligned(&args.value_gate))),
                ("bias_ptr", pointer(dtype, false)),
                ("output_ptr", pointer(dtype, aligned(&args.out))),
                ("partials_ptr", Value::of("*fp32")),
                ("elements", word.clone()),
                ("input_row_stride", word),
                ("width", width.into()),
                ("HAS_BIAS", args.bias.is_some().into()),
                ("RETURN_ABSMAX", args.partials.is_some().into()),
                ("BLOCK", PACKED_BLOCK.into()),
                ("num_warps", WARPS.into()),
            ],
        )?;

        // An absent operand's slot is never dereferenced; the program still takes an address.
        let bias = args.bias.as_ref().unwrap_or(&args.out);
        let partials = args.partials.as_ref().unwrap_or(&args.out);
        compute::launch(
            &module,
            LaunchGrid::linear(programs)?,
            &mut [
                Arg::Read(&args.value_gate),
                Arg::Read(bias),
                Arg::Write(&args.out),
                Arg::Write(partials),
                Arg::I32(elements_word),
                Arg::I32(stride_word),
            ],
        )
    }
}

/// `swiglu` on its Triton program.
struct SwigluTriton;

impl Kernel<Swiglu> for SwigluTriton {
    fn launch(&self, args: SwigluArgs) -> Result<()> {
        const NAME: &str = "swiglu";

        let dtype = args.out.dtype;
        require_float(NAME, dtype)?;
        let width = args.out.last();
        if width == 0 {
            return Err(Error::argument(
                NAME,
                "a row of zero elements computes nothing".to_owned(),
            ));
        }
        args.out.require_row(NAME, dtype, width)?;
        let rows = args.out.rows();
        let value_stride = half(NAME, "value", &args.value, (dtype, rows, width))?;
        let gate_stride = half(NAME, "gate", &args.gate, (dtype, rows, width))?;
        require_vector(NAME, args.value_bias.as_ref(), dtype, width)?;
        require_vector(NAME, args.gate_bias.as_ref(), dtype, width)?;

        // One program holds a whole row in one tile.
        let block = width.next_power_of_two();
        let elements = rows * width;
        let elements_word = i32::try_from(elements).map_err(|_| {
            Error::argument(
                NAME,
                format!("{elements} elements do not fit the kernel's int32 count"),
            )
        })?;
        let programs = elements.div_ceil(block);
        require_partials(NAME, args.partials.as_ref(), programs)?;
        let module = compute::module(
            &SWIGLU,
            &[
                ("value_ptr", pointer(dtype, false)),
                ("gate_ptr", pointer(dtype, false)),
                ("value_bias_ptr", pointer(dtype, false)),
                ("gate_bias_ptr", pointer(dtype, false)),
                ("output_ptr", pointer(dtype, false)),
                ("partials_ptr", Value::of("*fp32")),
                ("elements", extent(elements)),
                ("width", width.into()),
                ("value_row_stride", value_stride.into()),
                ("gate_row_stride", gate_stride.into()),
                ("HAS_VALUE_BIAS", args.value_bias.is_some().into()),
                ("HAS_GATE_BIAS", args.gate_bias.is_some().into()),
                ("RETURN_ABSMAX", args.partials.is_some().into()),
                ("BLOCK", block.into()),
                ("num_warps", WARPS.into()),
            ],
        )?;

        // An absent operand's slot is never dereferenced; the program still takes an address.
        let value_bias = args.value_bias.as_ref().unwrap_or(&args.out);
        let gate_bias = args.gate_bias.as_ref().unwrap_or(&args.out);
        let partials = args.partials.as_ref().unwrap_or(&args.out);
        compute::launch(
            &module,
            LaunchGrid::linear(programs)?,
            &mut [
                Arg::Read(&args.value),
                Arg::Read(&args.gate),
                Arg::Read(value_bias),
                Arg::Read(gate_bias),
                Arg::Write(&args.out),
                Arg::Write(partials),
                Arg::I32(elements_word),
            ],
        )
    }
}
