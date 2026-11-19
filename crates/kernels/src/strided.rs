//! What the tensor primitives' kernels share: the rules their strided operands meet, the axes a
//! program traverses, and the launch words that carry extents and strides.
//!
//! The primitives — `elementwise_unary`, `elementwise_binary`, `elementwise_where`, `cast`,
//! `copy_strided`, `reduce`, `index` and `fill` — are the operators a tensor library's device
//! backend computes with. Each reads its inputs through strides: element `[i0, .., ir-1]` of an
//! operand is `Σ iₖ·strideₖ` elements from its address, a zero stride repeats an axis (which is
//! how a broadcast operand is stated), and an output is contiguous unless its operator says
//! otherwise. Extents and strides are words of the launch: a program is compiled for a number of
//! axes (its `RANK`) and serves every shape that has them.
//!
//! ## The axes a program traverses
//!
//! A run of adjacent axes that every operand of a call steps through as one — the outer stride is
//! the inner extent times the inner stride, in each operand — is one axis as far as the address
//! arithmetic goes, and an axis of one element is none at all. [`merge_axes`] folds such runs, and
//! the number of axes left is the rank a program is compiled for: a call over contiguous operands
//! of any shape is rank 1, a bias broadcast over the leading axes is rank 2, and only a permuted
//! operand needs as many axes as it has.
//!
//! ## The words
//!
//! A program takes [`SLOTS`] strides per strided operand (`s0` to `s5`) and `SLOTS − 1` extents
//! per index space (`d1` to `d5`), right-aligned: axis `k` of `rank` axes is slot
//! `SLOTS − rank + k`, and the slots before it are unit extents and zero strides that a program
//! compiled for `rank` never reads. The extent of slot 0 does not travel: only an outermost axis
//! can sit there, and a row-major index needs no modulus on its outermost axis. Every word is an
//! `i64` (`uniserve_kernels.strided`, the address arithmetic the sources share).

use ops::compute::{Arg, Constant, Value};
use ops::{Error, Operand, Result, abi};
use tensor::nditer::merge_axes as fold;
use tensor::{DType, Layout, Shape};

use crate::triton;

/// The axes a primitive's program addresses: the stride words it takes per strided operand.
pub(crate) const SLOTS: usize = 6;

/// The elements one program of a block-traversing primitive covers: wide enough to spread a
/// program's index arithmetic and its launch over a thousand elements, and narrow enough that a
/// tensor of a few thousand elements still spans several programs.
pub(crate) const BLOCK: u64 = 1024;

/// The warps of a program over [`BLOCK`] elements: four, eight from a block of 2048.
pub(crate) const WARPS: i64 = 4;

/// The element types the primitives compute with.
pub(crate) const ELEMENTS: [DType; 9] = [
    DType::U8,
    DType::U32,
    DType::I16,
    DType::I32,
    DType::I64,
    DType::F16,
    DType::BF16,
    DType::F32,
    DType::F64,
];

/// The element types the primitives move without computing: `fill`, `copy_strided`,
/// `elementwise_where`, and the `gather` and `scatter_set` of `index`.
///
/// They are the types of [`ELEMENTS`] and `f8e4m3`, whose elements travel as the byte each one
/// is: a program addresses the operand as `u8` ([`address`]) and stores the bits it loaded, so
/// an FP8 tensor is zeroed, copied, concatenated, gathered and selected with no conversion to
/// round. No primitive computes with an FP8 element; arithmetic on one is a fused operator's.
///
/// The NVFP4 element (`f4`) is not among them. Two of its elements share a byte, so no strided
/// program can address one: a caller that moves NVFP4 storage states it as the `u8` tensor of
/// its packed bytes, and the operators that decode it name its packed layout themselves.
pub(crate) const MOVED: [DType; 10] = [
    DType::U8,
    DType::U32,
    DType::I16,
    DType::I32,
    DType::I64,
    DType::F16,
    DType::BF16,
    DType::F32,
    DType::F64,
    DType::F8E4M3,
];

/// The element types an index or a condition is read in.
pub(crate) const INDICES: [DType; 3] = [DType::U8, DType::U32, DType::I64];

/// The element type a program addresses `dtype` elements as: an element type that only moves is
/// addressed as its byte.
pub(crate) fn address(dtype: DType) -> DType {
    if dtype == DType::F8E4M3 {
        DType::U8
    } else {
        dtype
    }
}

/// The type a program computes `dtype` elements in (`uniserve_kernels.strided`'s `COMPUTE`): a
/// half-precision element widens to FP32, FP32 and FP64 compute in themselves and an integer in
/// its own type, wrapping.
pub(crate) fn compute(dtype: DType) -> &'static str {
    match dtype {
        DType::F64 => "fp64",
        DType::F16 | DType::BF16 | DType::F32 => "fp32",
        _ => "int",
    }
}

/// The launch type of a pointer to `dtype` elements as a primitive addresses them ([`address`]).
///
/// A strided operand may start at any element of its storage, so no primitive's pointer is stated
/// aligned.
pub(crate) fn pointer(dtype: DType) -> Value {
    triton::pointer(address(dtype), false)
}

/// Check that `dtype`, what the call's operand `name` holds, is one of `allowed`.
pub(crate) fn require_element(
    operator: &'static str,
    name: &str,
    dtype: DType,
    allowed: &[DType],
) -> Result<()> {
    if allowed.contains(&dtype) {
        return Ok(());
    }
    Err(Error::argument(
        operator,
        format!(
            "the {name} is {}, which is none of {allowed:?}",
            abi::name(dtype)
        ),
    ))
}

/// Check that the operand `name` holds `dtype` elements.
pub(crate) fn require_dtype(
    operator: &'static str,
    name: &str,
    operand: &Operand,
    dtype: DType,
) -> Result<()> {
    if operand.dtype == dtype {
        return Ok(());
    }
    Err(Error::argument(
        operator,
        format!(
            "expected {} {name}, found {}",
            abi::name(dtype),
            abi::name(operand.dtype)
        ),
    ))
}

/// Check that the operand `name` has the extents `dims`.
pub(crate) fn require_shape(
    operator: &'static str,
    name: &str,
    operand: &Operand,
    dims: &[usize],
) -> Result<()> {
    if operand.dims() == dims {
        return Ok(());
    }
    Err(Error::argument(
        operator,
        format!(
            "expected {name} of shape {dims:?}, found {:?} with strides {:?}",
            operand.dims(),
            operand.strides()
        ),
    ))
}

/// Check that the operand `name` has an element to compute and that its strides fit the signed
/// 64-bit words a program reads them as.
///
/// A call over no element launches nothing: the grid would be empty, and a launch that is not
/// issued is not a node of a captured graph either. Its caller handles it without an operator.
pub(crate) fn require_elements(
    operator: &'static str,
    name: &str,
    operand: &Operand,
) -> Result<()> {
    if operand.numel() == 0 {
        return Err(Error::argument(
            operator,
            format!(
                "{name} of shape {:?} has no element, so there is nothing to launch",
                operand.dims()
            ),
        ));
    }
    require_words(operator, name, operand)
}

/// Check that the strides of the operand `name` fit the signed 64-bit words a program reads them
/// as.
pub(crate) fn require_words(operator: &'static str, name: &str, operand: &Operand) -> Result<()> {
    if let Some(stride) = operand
        .strides()
        .iter()
        .find(|&&stride| i64::try_from(stride).is_err())
    {
        return Err(Error::argument(
            operator,
            format!("a stride of {stride} elements in {name} does not fit a launch word"),
        ));
    }
    Ok(())
}

/// Whether an operand is contiguous: its elements follow each other in row-major order from its
/// address.
///
/// An axis of one element may carry any stride, since no step is ever taken along it.
pub(crate) fn is_contiguous(operand: &Operand) -> bool {
    let mut expected = 1;
    for axis in (0..operand.rank()).rev() {
        let extent = operand.dim(axis);
        if extent != 1 && operand.stride(axis) != expected {
            return false;
        }
        expected *= extent;
    }
    true
}

/// Check that the operand `name` is contiguous ([`is_contiguous`]).
pub(crate) fn require_contiguous(
    operator: &'static str,
    name: &str,
    operand: &Operand,
) -> Result<()> {
    if is_contiguous(operand) {
        return Ok(());
    }
    Err(Error::argument(
        operator,
        format!(
            "{name} must be contiguous: its strides are {:?} over {:?}",
            operand.strides(),
            operand.dims()
        ),
    ))
}

/// Check that the operand `name` is a row-major window: a destination whose elements keep their
/// row-major order and never share an address.
///
/// Each axis steps past everything the axes inside it reach, which is what a contiguous tensor
/// does and what a block of a larger contiguous tensor does with the larger tensor's strides. A
/// permuted destination and a broadcast one are refused: the first has no caller, and the second
/// would be written once per repetition.
pub(crate) fn require_window(operator: &'static str, name: &str, operand: &Operand) -> Result<()> {
    // The largest offset the axes inside the current one reach.
    let mut reach = 0_u64;
    for axis in (0..operand.rank()).rev() {
        let extent = operand.dim(axis);
        if extent <= 1 {
            continue;
        }
        let stride = operand.stride(axis);
        if stride <= reach {
            return Err(Error::argument(
                operator,
                format!(
                    "axis {axis} of {name} advances by {stride} elements while the axes inside it \
                     reach {reach}: its strides {:?} over {:?} are no row-major window",
                    operand.strides(),
                    operand.dims()
                ),
            ));
        }
        reach = reach.saturating_add((extent - 1).saturating_mul(stride));
    }
    Ok(())
}

/// The operands with every run of adjacent axes they all step through as one merged into one axis,
/// by the tensor library's folding ([`merge_axes`](tensor::nditer::merge_axes)).
///
/// The operands share one shape, which the caller has checked. The result names the same elements
/// at the same addresses in the same row-major order, with at least one axis.
pub(crate) fn merge_axes<const N: usize>(operands: [&Operand; N]) -> [Operand; N] {
    let Some(first) = operands.first() else {
        return operands.map(Operand::clone);
    };
    let (extents, strides) = fold(first.dims(), operands.map(Operand::strides));
    let shape = Shape::from(extents);

    std::array::from_fn(|operand| {
        let layout = Layout::new(shape.clone(), strides[operand].clone(), 0);
        Operand::with_layout(operands[operand].ptr, operands[operand].dtype, &layout)
    })
}

/// The view of `operand` along the axes `keep` selects, at index zero of every other axis.
pub(crate) fn select_axes(operand: &Operand, keep: impl Fn(usize) -> bool) -> Operand {
    let (dims, strides): (Vec<usize>, Vec<usize>) = (0..operand.rank())
        .filter(|&axis| keep(axis))
        .map(|axis| (operand.dims()[axis], operand.strides()[axis]))
        .unzip();

    let layout = Layout::new(Shape::from(dims), strides, 0);
    Operand::with_layout(operand.ptr, operand.dtype, &layout)
}

/// The rank a program is compiled for over the merged `operand`, as its `RANK` constant; more
/// axes than [`SLOTS`] are refused.
pub(crate) fn rank(operator: &'static str, operand: &Operand) -> Result<Value> {
    if operand.rank() > SLOTS {
        return Err(Error::argument(
            operator,
            format!(
                "the operands traverse {} axes and a program addresses {SLOTS}",
                operand.rank()
            ),
        ));
    }
    Ok(Value::from(operand.rank().max(1)))
}

/// An index space's extents as `d1` to `d5` take them: slots 1 to `SLOTS − 1`, right-aligned,
/// unit before its first axis. The operand has at most [`SLOTS`]
/// axes ([`rank`]).
pub(crate) fn extents<'a>(operand: &Operand) -> [Arg<'a>; SLOTS - 1] {
    let pad = SLOTS.saturating_sub(operand.rank());
    std::array::from_fn(|index| {
        let slot = index + 1;
        let extent = if slot < pad {
            1
        } else {
            operand.dim(slot - pad)
        };
        Arg::I64(extent as i64)
    })
}

/// An operand's strides as `s0` to `s5` take them: one word per slot, right-aligned, zero before
/// its first axis. The operand has at most [`SLOTS`] axes ([`rank`]) and its strides fit a word
/// ([`require_words`]).
pub(crate) fn strides<'a>(operand: &Operand) -> [Arg<'a>; SLOTS] {
    let pad = SLOTS.saturating_sub(operand.rank());
    std::array::from_fn(|slot| {
        let stride = if slot < pad {
            0
        } else {
            operand.stride(slot - pad)
        };
        Arg::I64(stride as i64)
    })
}

/// The `i64` launch types of `names`, one constant each: the words every primitive's extents,
/// strides and counts travel in.
pub(crate) fn words(names: &'static [&'static str]) -> impl Iterator<Item = (&'static str, Value)> {
    names.iter().map(|&name| (name, Value::of("i64")))
}

/// The constants every block-traversing primitive is compiled with: the rank it traverses
/// ([`rank`]), the block, the warps and no dependent launch.
pub(crate) fn traversal(rank: Value) -> [Constant; 4] {
    [
        ("RANK", rank),
        ("BLOCK", BLOCK.into()),
        ("PDL", false.into()),
        ("num_warps", WARPS.into()),
    ]
}
