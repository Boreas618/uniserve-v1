//! The tensor primitives' kernels (`evoserve::primitives`): the operators a tensor library's
//! device backend computes with, which the base calls for every device operation of its tensors
//! and a model calls as any other operator.
//!
//! Each kernel is one Triton program per block of the elements it writes, every operand addressed
//! through its strides. A run of adjacent axes that every operand of a call steps through as one
//! — the outer stride is the inner extent times the inner stride, in each operand — is one axis as
//! far as the address arithmetic goes, and an axis of one element is none at all ([`merge`]); the
//! axes left are the rank a program is compiled for, so a call over contiguous operands of any
//! shape is rank 1. A program takes [`SLOTS`] strides per strided operand (`s0` to `s5`) and
//! `SLOTS − 1` extents (`d1` to `d5`), right-aligned, each an `i64` word (`evoserve_kernels.strided`,
//! the address arithmetic the programs share).

use evoserve::compute::{self, Arg, Constant, File, Grid, Source, Value};
use evoserve::kernel::Kernel;
use evoserve::primitives::{
    Arange, ArangeArgs, Binary, Cast, CastArgs, CopyStrided, CopyStridedArgs, Difference,
    DifferenceArgs, ElementwiseBinary, ElementwiseBinaryArgs, ElementwiseUnary,
    ElementwiseUnaryArgs, ElementwiseWhere, ElementwiseWhereArgs, Fill, FillArgs, Index, IndexArgs,
    Indexing, Reduce, ReduceArgs, Reduction,
};
use evoserve::tensor::{DType, Tensor};
use evoserve::{Error, Result, kernel_file, register};

/// The axes a program addresses: the stride words it takes per strided operand.
const SLOTS: usize = 6;

/// The elements one program of a block-traversing primitive covers.
const BLOCK: usize = 1024;

/// The warps of a program over [`BLOCK`] elements.
const WARPS: i64 = 4;

/// The element types the primitives compute with.
const ELEMENTS: [DType; 9] = [
    DType::U8,
    DType::U32,
    DType::I16,
    DType::I32,
    DType::I64,
    DType::F16,
    DType::Bf16,
    DType::F32,
    DType::F64,
];

/// The element types the primitives move without computing: those of [`ELEMENTS`] and FP8, whose
/// elements travel as the byte each one is.
const MOVED: [DType; 10] = [
    DType::U8,
    DType::U32,
    DType::I16,
    DType::I32,
    DType::I64,
    DType::F16,
    DType::Bf16,
    DType::F32,
    DType::F64,
    DType::Fp8,
];

/// The element types a position is stored in ([`Arange`]): the integers, each exact up to its
/// largest value.
const POSITIONS: [DType; 5] = [DType::U8, DType::I16, DType::U32, DType::I32, DType::I64];

/// The element types an index or a condition is read in.
const INDICES: [DType; 3] = [DType::U8, DType::U32, DType::I64];

const COPY: Source = Source::Triton {
    files: &[kernel_file!(
        "copy_strided.py",
        "sequence/copy_strided/copy_strided.py"
    )],
    module: "copy_strided",
    kernel: "_copy_strided_kernel",
};

/// The copy of a view whose innermost axis is contiguous on both sides, a row at a time
/// (`copy_strided.py`'s `_copy_rows_kernel`).
const COPY_ROWS: Source = Source::Triton {
    files: &[kernel_file!(
        "copy_strided.py",
        "sequence/copy_strided/copy_strided.py"
    )],
    module: "copy_strided",
    kernel: "_copy_rows_kernel",
};

/// The fewest elements of a contiguous innermost axis a copy moves a row at a time
/// ([`COPY_ROWS`]): below it a row is too short to fill a program.
const ROW_COPY: usize = 256;

const FILL: Source = Source::Triton {
    files: &[kernel_file!("fill.py", "element/fill/fill.py")],
    module: "fill",
    kernel: "_fill_kernel",
};

const ARANGE: Source = Source::Triton {
    files: &[kernel_file!("arange.py", "element/arange/arange.py")],
    module: "arange",
    kernel: "_arange_kernel",
};

const CAST: Source = Source::Triton {
    files: &[kernel_file!("cast.py", "element/cast/cast.py")],
    module: "cast",
    kernel: "_cast_kernel",
};

const UNARY: Source = Source::Triton {
    files: &[kernel_file!(
        "elementwise_unary.py",
        "element/elementwise/elementwise_unary.py"
    )],
    module: "elementwise_unary",
    kernel: "_elementwise_unary_kernel",
};

const BINARY: Source = Source::Triton {
    files: &[kernel_file!(
        "elementwise_binary.py",
        "element/elementwise/elementwise_binary.py"
    )],
    module: "elementwise_binary",
    kernel: "_elementwise_binary_kernel",
};

const WHERE: Source = Source::Triton {
    files: &[kernel_file!(
        "elementwise_where.py",
        "element/elementwise/elementwise_where.py"
    )],
    module: "elementwise_where",
    kernel: "_elementwise_where_kernel",
};

const INDEX_FILES: &[File] = &[kernel_file!("index.py", "sequence/index/index.py")];

/// The gather: one program per block of destination elements.
const GATHER: Source = Source::Triton {
    files: INDEX_FILES,
    module: "index",
    kernel: "_gather_kernel",
};

/// The scatter: one program per block of columns, each traversing the axis in order.
const SCATTER: Source = Source::Triton {
    files: INDEX_FILES,
    module: "index",
    kernel: "_scatter_kernel",
};

const REDUCE: Source = Source::Triton {
    files: &[kernel_file!("reduce.py", "element/reduce/reduce.py")],
    module: "reduce",
    kernel: "_reduce_kernel",
};

const DIFFERENCE: Source = Source::Triton {
    files: &[kernel_file!(
        "difference.py",
        "element/difference/difference.py"
    )],
    module: "difference",
    kernel: "_difference_kernel",
};

// ---------------------------------------------------------------------------
// Strided views
// ---------------------------------------------------------------------------

/// The index space one operand of a call is traversed over: its extents and its element strides.
/// A program reads the operand from its tensor's own address, so a view of it needs no tensor.
#[derive(Clone, Debug, PartialEq)]
struct View {
    dims: Vec<usize>,
    strides: Vec<usize>,
}

impl View {
    /// The view `tensor` is.
    fn of(tensor: &Tensor) -> Self {
        Self {
            dims: tensor.shape(),
            strides: tensor.strides(),
        }
    }

    /// The elements the view covers.
    fn numel(&self) -> usize {
        self.dims.iter().product()
    }

    /// The view along the axes `keep` selects, at index zero of every other axis.
    fn select(&self, keep: impl Fn(usize) -> bool) -> Self {
        let (dims, strides) = (0..self.dims.len())
            .filter(|&axis| keep(axis))
            .map(|axis| (self.dims[axis], self.strides[axis]))
            .unzip();
        Self { dims, strides }
    }

    /// Whether the view's elements follow each other in row-major order; an axis of one element
    /// may carry any stride.
    fn contiguous(&self) -> bool {
        let mut expected = 1;
        for (&extent, &stride) in self.dims.iter().zip(&self.strides).rev() {
            if extent != 1 && stride != expected {
                return false;
            }
            expected *= extent;
        }
        true
    }

    /// Whether the view is a row-major window: each axis steps past everything the axes inside it
    /// reach, so its elements keep their row-major order and never share an address.
    fn window(&self) -> bool {
        let mut reach = 0_usize;
        for (&extent, &stride) in self.dims.iter().zip(&self.strides).rev() {
            if extent <= 1 {
                continue;
            }
            if stride <= reach {
                return false;
            }
            reach = reach.saturating_add((extent - 1).saturating_mul(stride));
        }
        true
    }

    /// The `RANK` a program over the merged view is compiled for.
    fn rank(&self, operator: &str) -> Result<Value> {
        if self.dims.len() > SLOTS {
            return Err(refused(
                operator,
                format!(
                    "the operands traverse {} axes and a program addresses {SLOTS}",
                    self.dims.len()
                ),
            ));
        }
        Ok(Value::from(self.dims.len().max(1)))
    }

    /// The extents as `d1` to `d5` take them: right-aligned, unit before the first axis.
    fn extents(&self) -> [Arg<'static>; SLOTS - 1] {
        let pad = SLOTS.saturating_sub(self.dims.len());
        std::array::from_fn(|index| {
            let slot = index + 1;
            let extent = if slot < pad { 1 } else { self.dims[slot - pad] };
            Arg::from(extent)
        })
    }

    /// The strides as `s0` to `s5` take them: right-aligned, zero before the first axis.
    fn strides(&self) -> [Arg<'static>; SLOTS] {
        let pad = SLOTS.saturating_sub(self.dims.len());
        std::array::from_fn(|slot| {
            let stride = if slot < pad {
                0
            } else {
                self.strides[slot - pad]
            };
            Arg::from(stride)
        })
    }
}

/// The views with every run of adjacent axes they all step through as one merged into one axis:
/// the tensor library's folding (`tensor::nditer::merge_axes`), built from the innermost axis
/// outward. The views share one shape; the result names the same elements in the same order, with
/// at least one axis.
fn merge<const N: usize>(views: [&View; N]) -> [View; N] {
    let dims = &views[0].dims;
    let mut extents: Vec<usize> = Vec::with_capacity(dims.len().max(1));
    let mut runs: [Vec<usize>; N] = std::array::from_fn(|_| Vec::with_capacity(dims.len().max(1)));

    for axis in (0..dims.len()).rev() {
        let extent = dims[axis];
        if let Some(&inner_extent) = extents.last() {
            let together = extent == 1
                || inner_extent == 1
                || views.iter().zip(&runs).all(|(view, run)| {
                    run.last()
                        .and_then(|&inner| inner_extent.checked_mul(inner))
                        == Some(view.strides[axis])
                });
            if together {
                if inner_extent == 1 {
                    // A run of one element takes no step of its own: it takes this axis's.
                    for (view, run) in views.iter().zip(&mut runs) {
                        if let Some(inner) = run.last_mut() {
                            *inner = view.strides[axis];
                        }
                    }
                }
                if let Some(inner) = extents.last_mut() {
                    *inner = extent.saturating_mul(inner_extent);
                }
                continue;
            }
        }
        extents.push(extent);
        for (view, run) in views.iter().zip(&mut runs) {
            run.push(view.strides[axis]);
        }
    }

    if extents.is_empty() {
        extents.push(1);
        for run in &mut runs {
            run.push(0);
        }
    }
    extents.reverse();
    runs.map(|mut run| {
        run.reverse();
        View {
            dims: extents.clone(),
            strides: run,
        }
    })
}

// ---------------------------------------------------------------------------
// What a call must meet
// ---------------------------------------------------------------------------

fn refused(operator: &str, reason: String) -> Error {
    Error::new(format!("{operator}: {reason}"))
}

/// Check that `dtype`, what the call's operand `name` holds, is one of `allowed`.
fn require_element(operator: &str, name: &str, dtype: DType, allowed: &[DType]) -> Result<()> {
    if allowed.contains(&dtype) {
        return Ok(());
    }
    Err(refused(
        operator,
        format!(
            "the {name} is {}, which is none of {allowed:?}",
            dtype.name()
        ),
    ))
}

/// Check that the operand `name` holds `dtype` elements.
fn require_dtype(operator: &str, name: &str, tensor: &Tensor, dtype: DType) -> Result<()> {
    if tensor.dtype() == dtype {
        return Ok(());
    }
    Err(refused(
        operator,
        format!(
            "expected {} {name}, found {}",
            dtype.name(),
            tensor.dtype().name()
        ),
    ))
}

/// Check that the operand `name` has the extents `dims`.
fn require_shape(operator: &str, name: &str, view: &View, dims: &[usize]) -> Result<()> {
    if view.dims == dims {
        return Ok(());
    }
    Err(refused(
        operator,
        format!(
            "expected {name} of shape {dims:?}, found {:?} with strides {:?}",
            view.dims, view.strides
        ),
    ))
}

/// Check that the operand `name` has an element to compute: a call over no element launches
/// nothing, and its caller handles it without the operator.
fn require_elements(operator: &str, name: &str, view: &View) -> Result<()> {
    if view.numel() == 0 {
        return Err(refused(
            operator,
            format!(
                "{name} of shape {:?} has no element, so there is nothing to launch",
                view.dims
            ),
        ));
    }
    Ok(())
}

fn require_contiguous(operator: &str, name: &str, view: &View) -> Result<()> {
    if view.contiguous() {
        return Ok(());
    }
    Err(refused(
        operator,
        format!(
            "{name} must be contiguous: its strides are {:?} over {:?}",
            view.strides, view.dims
        ),
    ))
}

fn require_window(operator: &str, name: &str, view: &View) -> Result<()> {
    if view.window() {
        return Ok(());
    }
    Err(refused(
        operator,
        format!(
            "{name}'s strides {:?} over {:?} are no row-major window",
            view.strides, view.dims
        ),
    ))
}

fn is_float(dtype: DType) -> bool {
    matches!(
        dtype,
        DType::F16 | DType::Bf16 | DType::F32 | DType::F64 | DType::Fp8
    )
}

// ---------------------------------------------------------------------------
// Launch words
// ---------------------------------------------------------------------------

/// The launch type of a pointer to `dtype` elements as a primitive addresses them: an element type
/// that only moves is addressed as its byte, and no strided operand's pointer is stated aligned.
fn pointer(dtype: DType) -> Value {
    let name = match dtype {
        DType::Fp8 | DType::U8 => "*u8",
        DType::U32 => "*u32",
        DType::I16 => "*i16",
        DType::I32 => "*i32",
        DType::I64 => "*i64",
        DType::F16 => "*fp16",
        DType::Bf16 => "*bf16",
        DType::F32 => "*fp32",
        DType::F64 => "*fp64",
    };
    Value::Type {
        name,
        aligned: false,
    }
}

/// The type a program computes `dtype` elements in (`evoserve_kernels.strided`'s `COMPUTE`).
fn computes(dtype: DType) -> &'static str {
    match dtype {
        DType::F64 => "fp64",
        DType::F16 | DType::Bf16 | DType::F32 => "fp32",
        _ => "int",
    }
}

/// The `i64` launch types of `names`: the words every primitive's extents, strides and counts
/// travel in.
fn words<'n>(names: &'n [&'static str]) -> impl Iterator<Item = Constant> + 'n {
    names.iter().map(|&name| {
        (
            name,
            Value::Type {
                name: "i64",
                aligned: false,
            },
        )
    })
}

/// The constants every block-traversing primitive is compiled with.
fn traversal(rank: Value) -> [Constant; 4] {
    [
        ("RANK", rank),
        ("BLOCK", Value::from(BLOCK)),
        ("PDL", Value::Bool(false)),
        ("num_warps", Value::Integer(WARPS)),
    ]
}

/// The launch grid covering `elements` in programs of `per_program`.
fn covering(elements: usize, per_program: usize) -> Grid {
    Grid::linear(elements.div_ceil(per_program))
}

// ---------------------------------------------------------------------------
// The kernels
// ---------------------------------------------------------------------------

struct CopyTriton;

impl Kernel<CopyStrided> for CopyTriton {
    fn launch(&self, args: CopyStridedArgs<'_>) -> Result<()> {
        const NAME: &str = "copy_strided";
        let dtype = args.source.dtype();
        let (source, destination) = (View::of(args.source), View::of(args.destination));
        require_element(NAME, "dtype", dtype, &MOVED)?;
        require_dtype(NAME, "destination", args.destination, dtype)?;
        require_shape(NAME, "destination", &destination, &source.dims)?;
        require_elements(NAME, "source", &source)?;
        require_window(NAME, "destination", &destination)?;

        let [source, destination] = merge([&source, &destination]);
        let elements = destination.numel();

        // A view whose innermost axis is contiguous on both sides moves a row at a time: each
        // program finds its row's first element once instead of taking every element's index
        // apart, a 64-bit division and modulus per axis.
        let inner = destination.dims.last().copied().unwrap_or(1);
        let contiguous = |view: &View| view.strides.last() == Some(&1);
        if destination.dims.len() > 1
            && inner >= ROW_COPY
            && contiguous(&source)
            && contiguous(&destination)
        {
            let outer = |view: &View| view.select(|axis| axis + 1 < view.dims.len());
            let (rows_source, rows_destination) = (outer(&source), outer(&destination));
            let rows = rows_destination.numel();
            let chunks = inner.div_ceil(BLOCK);
            let mut constants = vec![("source", pointer(dtype)), ("destination", pointer(dtype))];
            constants.extend(words(&[
                "inner", "chunks", "d1", "d2", "d3", "d4", "d5", "s0", "s1", "s2", "s3", "s4",
                "s5", "t0", "t1", "t2", "t3", "t4", "t5",
            ]));
            constants.extend(traversal(rows_destination.rank(NAME)?));
            let module = compute::module(COPY_ROWS, &constants)?;

            let mut arguments = vec![
                Arg::Read(args.source),
                Arg::Write(args.destination),
                Arg::from(inner),
                Arg::from(chunks),
            ];
            arguments.extend(rows_destination.extents());
            arguments.extend(rows_source.strides());
            arguments.extend(rows_destination.strides());
            return compute::launch(&module, Grid::linear(rows * chunks), &mut arguments);
        }

        let mut constants = vec![("source", pointer(dtype)), ("destination", pointer(dtype))];
        constants.extend(words(&[
            "elements", "d1", "d2", "d3", "d4", "d5", "s0", "s1", "s2", "s3", "s4", "s5", "t0",
            "t1", "t2", "t3", "t4", "t5",
        ]));
        constants.extend(traversal(destination.rank(NAME)?));
        let module = compute::module(COPY, &constants)?;

        let mut arguments = vec![
            Arg::Read(args.source),
            Arg::Write(args.destination),
            Arg::from(elements),
        ];
        arguments.extend(destination.extents());
        arguments.extend(source.strides());
        arguments.extend(destination.strides());
        compute::launch(&module, covering(elements, BLOCK), &mut arguments)
    }
}

struct FillTriton;

impl Kernel<Fill> for FillTriton {
    fn launch(&self, args: FillArgs<'_>) -> Result<()> {
        const NAME: &str = "fill";
        let dtype = args.destination.dtype();
        let destination = View::of(args.destination);
        require_element(NAME, "dtype", dtype, &MOVED)?;
        require_elements(NAME, "destination", &destination)?;
        require_window(NAME, "destination", &destination)?;

        // Every element type of a fill is a whole number of bytes, and its bits travel in the
        // unsigned word as wide as it is.
        let width = dtype.size() * 8;
        if width < 64 && args.bits >> width != 0 {
            return Err(refused(
                NAME,
                format!(
                    "the bits {:#x} do not fit a {} element of {width} bits",
                    args.bits,
                    dtype.name()
                ),
            ));
        }

        let [destination] = merge([&destination]);
        let elements = destination.numel();
        let bits = match width {
            8 => "u8",
            16 => "u16",
            32 => "u32",
            _ => "u64",
        };
        let mut constants = vec![
            ("destination", pointer(dtype)),
            (
                "bits",
                Value::Type {
                    name: bits,
                    aligned: false,
                },
            ),
            ("WIDTH", Value::from(width)),
        ];
        constants.extend(words(&[
            "elements", "d1", "d2", "d3", "d4", "d5", "t0", "t1", "t2", "t3", "t4", "t5",
        ]));
        constants.extend(traversal(destination.rank(NAME)?));
        let module = compute::module(FILL, &constants)?;

        let mut arguments = vec![Arg::Write(args.destination), Arg::from(elements)];
        arguments.extend(destination.extents());
        arguments.extend(destination.strides());
        arguments.push(Arg::from(args.bits));
        compute::launch(&module, covering(elements, BLOCK), &mut arguments)
    }
}

struct ArangeTriton;

impl Kernel<Arange> for ArangeTriton {
    fn launch(&self, args: ArangeArgs<'_>) -> Result<()> {
        const NAME: &str = "arange";
        let dtype = args.destination.dtype();
        let destination = View::of(args.destination);
        require_element(NAME, "dtype", dtype, &POSITIONS)?;
        require_elements(NAME, "destination", &destination)?;
        require_window(NAME, "destination", &destination)?;

        // Merging keeps the window's row-major order, so the program's linear index of an element
        // is its position in the window.
        let [destination] = merge([&destination]);
        let elements = destination.numel();
        let mut constants = vec![("destination", pointer(dtype))];
        constants.extend(words(&[
            "elements", "d1", "d2", "d3", "d4", "d5", "t0", "t1", "t2", "t3", "t4", "t5",
        ]));
        constants.extend(traversal(destination.rank(NAME)?));
        let module = compute::module(ARANGE, &constants)?;

        let mut arguments = vec![Arg::Write(args.destination), Arg::from(elements)];
        arguments.extend(destination.extents());
        arguments.extend(destination.strides());
        compute::launch(&module, covering(elements, BLOCK), &mut arguments)
    }
}

/// The width in bits of a floating element type, or `None` for an integer.
fn float_width(dtype: DType) -> Option<u32> {
    match dtype {
        DType::F16 | DType::Bf16 => Some(16),
        DType::F32 => Some(32),
        DType::F64 => Some(64),
        _ => None,
    }
}

/// The steps a conversion from `input` to `output` takes: whether it passes FP32 first
/// (`THROUGH`), which a half-precision type on either side makes the middle of the conversion
/// unless FP32 is already the other side, and whether its last step takes a float to a narrower
/// float (`NARROWS`), the one conversion that names its rounding.
fn steps(input: DType, output: DType) -> (bool, bool) {
    let half = |dtype| matches!(dtype, DType::F16 | DType::Bf16);
    let through = (half(input) && output != DType::F32) || (half(output) && input != DType::F32);
    let last = if through { DType::F32 } else { input };
    let narrows = matches!(
        (float_width(last), float_width(output)),
        (Some(from), Some(to)) if to < from
    );
    (through, narrows)
}

struct CastTriton;

impl Kernel<Cast> for CastTriton {
    fn launch(&self, args: CastArgs<'_>) -> Result<()> {
        const NAME: &str = "cast";
        let (input, output) = (args.x.dtype(), args.out.dtype());
        let (x, out) = (View::of(args.x), View::of(args.out));
        require_element(NAME, "input", input, &ELEMENTS)?;
        require_element(NAME, "output", output, &ELEMENTS)?;
        if input == output {
            return Err(refused(
                NAME,
                format!(
                    "a conversion from {} to itself moves elements, which copy_strided does",
                    input.name()
                ),
            ));
        }
        require_shape(NAME, "out", &out, &x.dims)?;
        require_elements(NAME, "x", &x)?;
        require_contiguous(NAME, "out", &out)?;

        let [x, out] = merge([&x, &out]);
        let elements = out.numel();
        let (through, narrows) = steps(input, output);
        let mut constants = vec![
            ("x", pointer(input)),
            ("out", pointer(output)),
            ("THROUGH", Value::Bool(through)),
            ("NARROWS", Value::Bool(narrows)),
        ];
        constants.extend(words(&[
            "elements", "d1", "d2", "d3", "d4", "d5", "s0", "s1", "s2", "s3", "s4", "s5",
        ]));
        constants.extend(traversal(out.rank(NAME)?));
        let module = compute::module(CAST, &constants)?;

        let mut arguments = vec![Arg::Read(args.x), Arg::Write(args.out), Arg::from(elements)];
        arguments.extend(out.extents());
        arguments.extend(x.strides());
        compute::launch(&module, covering(elements, BLOCK), &mut arguments)
    }
}

/// The launch type of a unary function's scalars, the type it computes in.
fn scalar_type(compute: &str) -> Value {
    let name = match compute {
        "fp64" => "fp64",
        "fp32" => "fp32",
        _ => "i64",
    };
    Value::Type {
        name,
        aligned: false,
    }
}

/// One of a unary function's scalars as the type its function evaluates in: an integer element
/// takes the scalar converted as a host cast converts it, saturating at the element type's bounds.
fn scalar(dtype: DType, value: f64) -> Arg<'static> {
    match dtype {
        DType::U8 => Arg::from(value as u8),
        DType::U32 => Arg::from(value as u32),
        DType::I16 => Arg::from(value as i16),
        DType::I32 => Arg::from(value as i32),
        DType::I64 => Arg::from(value as i64),
        _ => Arg::from(value),
    }
}

struct UnaryTriton;

impl Kernel<ElementwiseUnary> for UnaryTriton {
    fn launch(&self, args: ElementwiseUnaryArgs<'_>) -> Result<()> {
        const NAME: &str = "elementwise_unary";
        let dtype = args.x.dtype();
        let (x, out) = (View::of(args.x), View::of(args.out));
        require_element(NAME, "dtype", dtype, &ELEMENTS)?;
        if !is_float(dtype) && !args.function.integral() {
            return Err(refused(
                NAME,
                format!(
                    "{} is not closed over the integers and the dtype is {}",
                    args.function.name(),
                    dtype.name()
                ),
            ));
        }
        require_dtype(NAME, "out", args.out, dtype)?;
        require_shape(NAME, "out", &out, &x.dims)?;
        require_elements(NAME, "x", &x)?;
        require_contiguous(NAME, "out", &out)?;

        let [x, out] = merge([&x, &out]);
        let elements = out.numel();
        let compute = computes(dtype);
        let mut constants = vec![
            ("x", pointer(dtype)),
            ("out", pointer(dtype)),
            ("a", scalar_type(compute)),
            ("b", scalar_type(compute)),
            ("FUNCTION", Value::Text(args.function.name())),
            ("COMPUTE", Value::Text(compute)),
        ];
        constants.extend(words(&[
            "elements", "d1", "d2", "d3", "d4", "d5", "s0", "s1", "s2", "s3", "s4", "s5",
        ]));
        constants.extend(traversal(out.rank(NAME)?));
        let module = compute::module(UNARY, &constants)?;

        let mut arguments = vec![Arg::Read(args.x), Arg::Write(args.out), Arg::from(elements)];
        arguments.extend(out.extents());
        arguments.extend(x.strides());
        arguments.push(scalar(dtype, args.a));
        arguments.push(scalar(dtype, args.b));
        compute::launch(&module, covering(elements, BLOCK), &mut arguments)
    }
}

/// The element type `function` writes over inputs of `dtype`.
fn binary_output(function: Binary, dtype: DType) -> DType {
    if function.compares() {
        DType::U8
    } else {
        dtype
    }
}

struct BinaryTriton;

impl Kernel<ElementwiseBinary> for BinaryTriton {
    fn launch(&self, args: ElementwiseBinaryArgs<'_>) -> Result<()> {
        const NAME: &str = "elementwise_binary";
        let (dtype, function) = (args.lhs.dtype(), args.function);
        let (lhs, rhs, out) = (View::of(args.lhs), View::of(args.rhs), View::of(args.out));
        require_element(NAME, "dtype", dtype, &ELEMENTS)?;
        if is_float(dtype) && function.integral() {
            return Err(refused(
                NAME,
                format!(
                    "{} exists on the integer element types alone and the dtype is {}",
                    function.name(),
                    dtype.name()
                ),
            ));
        }
        let output = binary_output(function, dtype);
        require_dtype(NAME, "rhs", args.rhs, dtype)?;
        require_dtype(NAME, "out", args.out, output)?;
        require_shape(NAME, "rhs", &rhs, &lhs.dims)?;
        require_shape(NAME, "out", &out, &lhs.dims)?;
        require_elements(NAME, "lhs", &lhs)?;
        require_contiguous(NAME, "out", &out)?;

        let [lhs, rhs, out] = merge([&lhs, &rhs, &out]);
        let elements = out.numel();
        let mut constants = vec![
            ("lhs", pointer(dtype)),
            ("rhs", pointer(dtype)),
            ("out", pointer(output)),
            ("FUNCTION", Value::Text(function.name())),
            ("COMPARES", Value::Bool(function.compares())),
            ("COMPUTE", Value::Text(computes(dtype))),
            (
                "SIGNED",
                Value::Bool(matches!(dtype, DType::I16 | DType::I32 | DType::I64)),
            ),
        ];
        constants.extend(words(&[
            "elements", "d1", "d2", "d3", "d4", "d5", "l0", "l1", "l2", "l3", "l4", "l5", "r0",
            "r1", "r2", "r3", "r4", "r5",
        ]));
        constants.extend(traversal(out.rank(NAME)?));
        let module = compute::module(BINARY, &constants)?;

        let mut arguments = vec![
            Arg::Read(args.lhs),
            Arg::Read(args.rhs),
            Arg::Write(args.out),
            Arg::from(elements),
        ];
        arguments.extend(out.extents());
        arguments.extend(lhs.strides());
        arguments.extend(rhs.strides());
        compute::launch(&module, covering(elements, BLOCK), &mut arguments)
    }
}

struct WhereTriton;

impl Kernel<ElementwiseWhere> for WhereTriton {
    fn launch(&self, args: ElementwiseWhereArgs<'_>) -> Result<()> {
        const NAME: &str = "elementwise_where";
        let (dtype, condition_dtype) = (args.on_true.dtype(), args.condition.dtype());
        let condition = View::of(args.condition);
        let (on_true, on_false, out) = (
            View::of(args.on_true),
            View::of(args.on_false),
            View::of(args.out),
        );
        require_element(NAME, "dtype", dtype, &MOVED)?;
        require_element(NAME, "condition", condition_dtype, &INDICES)?;
        require_dtype(NAME, "on_false", args.on_false, dtype)?;
        require_dtype(NAME, "out", args.out, dtype)?;
        for (name, view) in [
            ("on_true", &on_true),
            ("on_false", &on_false),
            ("out", &out),
        ] {
            require_shape(NAME, name, view, &condition.dims)?;
        }
        require_elements(NAME, "condition", &condition)?;
        require_contiguous(NAME, "out", &out)?;

        let [condition, on_true, on_false, out] = merge([&condition, &on_true, &on_false, &out]);
        let elements = out.numel();
        let mut constants = vec![
            ("condition", pointer(condition_dtype)),
            ("on_true", pointer(dtype)),
            ("on_false", pointer(dtype)),
            ("out", pointer(dtype)),
        ];
        constants.extend(words(&[
            "elements", "d1", "d2", "d3", "d4", "d5", "c0", "c1", "c2", "c3", "c4", "c5", "t0",
            "t1", "t2", "t3", "t4", "t5", "f0", "f1", "f2", "f3", "f4", "f5",
        ]));
        constants.extend(traversal(out.rank(NAME)?));
        let module = compute::module(WHERE, &constants)?;

        let mut arguments = vec![
            Arg::Read(args.condition),
            Arg::Read(args.on_true),
            Arg::Read(args.on_false),
            Arg::Write(args.out),
            Arg::from(elements),
        ];
        arguments.extend(out.extents());
        arguments.extend(condition.strides());
        arguments.extend(on_true.strides());
        arguments.extend(on_false.strides());
        compute::launch(&module, covering(elements, BLOCK), &mut arguments)
    }
}

/// The index that names no element, by the indices' type: its largest value.
fn absent(indices: DType) -> i64 {
    match indices {
        DType::U8 => i64::from(u8::MAX),
        DType::U32 => i64::from(u32::MAX),
        _ => i64::MAX,
    }
}

struct IndexTriton;

impl Kernel<Index> for IndexTriton {
    fn launch(&self, args: IndexArgs<'_>) -> Result<()> {
        const NAME: &str = "index";
        let (dtype, indices_dtype, function, axis) = (
            args.source.dtype(),
            args.indices.dtype(),
            args.function,
            args.axis,
        );
        let (source, indices, destination) = (
            View::of(args.source),
            View::of(args.indices),
            View::of(args.destination),
        );
        // An addition computes; the other two functions move elements.
        let elements: &[DType] = match function {
            Indexing::Gather | Indexing::ScatterSet => &MOVED,
            Indexing::ScatterAdd => &ELEMENTS,
        };
        require_element(NAME, "dtype", dtype, elements)?;
        require_element(NAME, "indices", indices_dtype, &INDICES)?;
        require_dtype(NAME, "destination", args.destination, dtype)?;
        if axis >= destination.dims.len() {
            return Err(refused(
                NAME,
                format!(
                    "axis {axis} is none of the destination's {} axes",
                    destination.dims.len()
                ),
            ));
        }
        let alike = source.dims.len() == destination.dims.len()
            && (0..source.dims.len())
                .all(|other| other == axis || source.dims[other] == destination.dims[other]);
        if !alike {
            return Err(refused(
                NAME,
                format!(
                    "source of shape {:?} and destination of shape {:?} differ off axis {axis}",
                    source.dims, destination.dims
                ),
            ));
        }
        // The indices have the shape of the side a program traverses.
        let side = match function {
            Indexing::Gather => &destination,
            Indexing::ScatterSet | Indexing::ScatterAdd => &source,
        };
        require_shape(NAME, "indices", &indices, &side.dims)?;
        require_elements(NAME, "source", &source)?;
        require_elements(NAME, "destination", &destination)?;
        require_contiguous(NAME, "destination", &destination)?;

        // Fast native Blackwell-PDL CUDA paths for `Indexing::Gather`:
        // 1. Contiguous 1-D element gather along axis 0 (`evoserve_elem_gather_*`),
        // 2. Contiguous 16-byte-aligned row gather along any axis (`[outer, src_rows, inner]` ->
        //    `[outer, count, inner]`) with broadcast 1-D indices (`evoserve_batched_row_gather_*`,
        //    serving both `Tensor::take(&ids, 0)` and `tables.index_select(&rows, 1)`).
        if function == Indexing::Gather {
            let count = destination.dims[axis];
            let src_rows = source.dims[axis];
            let absent_fits = match indices_dtype {
                DType::U32 => src_rows < u32::MAX as usize,
                DType::I64 => (src_rows as u64) < i64::MAX as u64,
                _ => false,
            };
            if count == 0 || destination.numel() == 0 {
                return Ok(());
            }
            if axis == 0
                && absent_fits
                && destination.dims.len() == 1
                && (src_rows <= 1 || source.strides[0] == 1)
                && (count <= 1 || indices.strides[0] == 1)
                && let Some(kernel) = crate::core::elem_gather_kernel(indices_dtype, dtype.size())
            {
                let program = compute::module(
                    crate::core::ROW_GATHER_CUDA_SOURCE,
                    &[("KERNEL", Value::Text(kernel))],
                )?;
                return compute::launch(
                    &program,
                    Grid::linear(count.div_ceil(256)),
                    &mut [
                        Arg::Read(args.indices),
                        Arg::Read(args.source),
                        Arg::Write(args.destination),
                        Arg::from(count),
                        Arg::from(src_rows),
                    ],
                );
            }
            if absent_fits
                && axis + 1 < destination.dims.len()
                && (count <= 1 || indices.strides[axis] == 1)
                && indices
                    .strides
                    .iter()
                    .enumerate()
                    .all(|(dim, &stride)| dim == axis || stride == 0)
                && crate::core::is_row_major_contiguous(&source.dims, &source.strides)
                && let Some(kernel) = crate::core::batched_row_gather_kernel(indices_dtype)
            {
                let outer: usize = destination.dims[..axis].iter().product();
                let row_elems: usize = destination.dims[axis + 1..].iter().product();
                let row_bytes = row_elems.saturating_mul(dtype.size());
                if row_bytes > 0 && row_bytes.is_multiple_of(16) {
                    let total_pairs = outer.saturating_mul(count);
                    let max_tiles = (row_bytes / 4096).max(1);
                    let tiles_per_row = if total_pairs >= 296 {
                        1
                    } else {
                        296usize.div_ceil(total_pairs).min(max_tiles).max(1)
                    };
                    let program = compute::module(
                        crate::core::ROW_GATHER_CUDA_SOURCE,
                        &[("KERNEL", Value::Text(kernel))],
                    )?;
                    return compute::launch(
                        &program,
                        Grid::linear(total_pairs * tiles_per_row),
                        &mut [
                            Arg::Read(args.indices),
                            Arg::Read(args.source),
                            Arg::Write(args.destination),
                            Arg::from(outer),
                            Arg::from(count),
                            Arg::from(src_rows),
                            Arg::from(row_bytes),
                            Arg::from(tiles_per_row),
                        ],
                    );
                }
            }
        }

        let pointers = [
            ("source", pointer(dtype)),
            ("indices", pointer(indices_dtype)),
            ("destination", pointer(dtype)),
            ("ABSENT", Value::Integer(absent(indices_dtype))),
        ];
        let mut arguments = vec![
            Arg::Read(args.source),
            Arg::Read(args.indices),
            Arg::Write(args.destination),
        ];
        // One program gathers a block of destination elements, or scatters a block of columns.
        let (module, work) = match function {
            Indexing::Gather => {
                // An element's source offset is the source row index zero selects, repeated along
                // the axis, plus its index times the source's step along the axis: the three
                // traverse the destination's shape together.
                let mut repeated = source.clone();
                repeated.dims.clone_from(&destination.dims);
                repeated.strides[axis] = 0;
                let [destination, repeated, indices] = merge([&destination, &repeated, &indices]);
                let mut constants = pointers.to_vec();
                constants.extend(words(&[
                    "elements", "d1", "d2", "d3", "d4", "d5", "s0", "s1", "s2", "s3", "s4", "s5",
                    "i0", "i1", "i2", "i3", "i4", "i5", "step",
                ]));
                constants.extend(traversal(destination.rank(NAME)?));
                let elements = destination.numel();
                arguments.push(Arg::from(elements));
                arguments.extend(destination.extents());
                arguments.extend(repeated.strides());
                arguments.extend(indices.strides());
                arguments.push(Arg::from(source.strides[axis]));
                (compute::module(GATHER, &constants)?, elements)
            }
            Indexing::ScatterSet | Indexing::ScatterAdd => {
                // The columns: every axis but the indexed one, at index zero of it.
                let off_axis = |other: usize| other != axis;
                let [columns, column_indices, column_destination] = merge([
                    &source.select(off_axis),
                    &indices.select(off_axis),
                    &destination.select(off_axis),
                ]);
                let adds = function == Indexing::ScatterAdd;
                let mut constants = pointers.to_vec();
                constants.push(("ADDS", Value::Bool(adds)));
                constants.push((
                    "COMPUTE",
                    Value::Text(if adds { computes(dtype) } else { "int" }),
                ));
                constants.extend(words(&[
                    "columns",
                    "length",
                    "c1",
                    "c2",
                    "c3",
                    "c4",
                    "c5",
                    "s0",
                    "s1",
                    "s2",
                    "s3",
                    "s4",
                    "s5",
                    "i0",
                    "i1",
                    "i2",
                    "i3",
                    "i4",
                    "i5",
                    "t0",
                    "t1",
                    "t2",
                    "t3",
                    "t4",
                    "t5",
                    "source_step",
                    "indices_step",
                    "destination_step",
                ]));
                constants.extend(traversal(columns.rank(NAME)?));
                let count = columns.numel();
                arguments.push(Arg::from(count));
                arguments.push(Arg::from(source.dims[axis]));
                arguments.extend(columns.extents());
                arguments.extend(columns.strides());
                arguments.extend(column_indices.strides());
                arguments.extend(column_destination.strides());
                for step in [
                    source.strides[axis],
                    indices.strides[axis],
                    destination.strides[axis],
                ] {
                    arguments.push(Arg::from(step));
                }
                (compute::module(SCATTER, &constants)?, count)
            }
        };
        compute::launch(&module, covering(work, BLOCK), &mut arguments)
    }
}

/// The type a reduction over `dtype` elements accumulates in.
fn accumulates(dtype: DType) -> &'static str {
    match dtype {
        DType::F64 => "fp64",
        DType::F16 | DType::Bf16 | DType::F32 => "fp32",
        _ => "i64",
    }
}

struct ReduceTriton;

impl Kernel<Reduce> for ReduceTriton {
    fn launch(&self, args: ReduceArgs<'_>) -> Result<()> {
        const NAME: &str = "reduce";
        let (dtype, function, axes) = (args.x.dtype(), args.function, &args.axes);
        let (x, out) = (View::of(args.x), View::of(args.out));
        require_element(NAME, "dtype", dtype, &ELEMENTS)?;
        let rank = x.dims.len();
        if axes.is_empty() || axes.iter().any(|&axis| axis >= rank) {
            return Err(refused(
                NAME,
                format!("the axes {axes:?} do not each name one axis of a rank-{rank} input"),
            ));
        }
        if function == Reduction::AbsMax && !is_float(dtype) {
            return Err(refused(
                NAME,
                format!(
                    "a largest magnitude is taken of floating elements, not of {}",
                    dtype.name()
                ),
            ));
        }
        if function.indexes() && axes.len() != 1 {
            return Err(refused(
                NAME,
                format!(
                    "{} returns an index along one axis, and the call names {axes:?}",
                    function.name()
                ),
            ));
        }
        // The shape of `x` with every reduced extent one.
        let folded: Vec<usize> = x
            .dims
            .iter()
            .enumerate()
            .map(|(axis, &extent)| if axes.contains(&axis) { 1 } else { extent })
            .collect();
        let output = if function.indexes() {
            DType::U32
        } else {
            dtype
        };
        require_dtype(NAME, "out", args.out, output)?;
        require_shape(NAME, "out", &out, &folded)?;
        require_elements(NAME, "out", &out)?;
        require_contiguous(NAME, "out", &out)?;

        // The kept axes and the reduced axes are two index spaces, each merged on its own.
        let [kept] = merge([&x.select(|axis| !axes.contains(&axis))]);
        let [reduced] = merge([&x.select(|axis| axes.contains(&axis))]);
        let length = reduced.numel();
        if length == 0 && function != Reduction::Sum {
            return Err(refused(
                NAME,
                format!(
                    "{} over the axes {axes:?} of {:?} has no element to return",
                    function.name(),
                    x.dims
                ),
            ));
        }
        // A program reads `tile` elements of the reduction for each of `rows` outputs at a time:
        // the reduction's class, the least power of two that holds its length, capped at the
        // block.
        let tile = length.max(1).next_power_of_two().min(BLOCK);
        let rows = BLOCK / tile;
        let mut constants = vec![
            ("x", pointer(dtype)),
            ("out", pointer(output)),
            ("FUNCTION", Value::Text(function.name())),
            ("ACCUMULATE", Value::Text(accumulates(dtype))),
            ("KEPT", kept.rank(NAME)?),
            ("REDUCED", reduced.rank(NAME)?),
            ("ROWS", Value::from(rows)),
            ("TILE", Value::from(tile)),
            ("PDL", Value::Bool(false)),
            ("num_warps", Value::Integer(WARPS)),
        ];
        constants.extend(words(&[
            "outputs", "length", "k1", "k2", "k3", "k4", "k5", "ks0", "ks1", "ks2", "ks3", "ks4",
            "ks5", "r1", "r2", "r3", "r4", "r5", "rs0", "rs1", "rs2", "rs3", "rs4", "rs5",
        ]));
        let module = compute::module(REDUCE, &constants)?;

        let outputs = kept.numel();
        let mut arguments = vec![
            Arg::Read(args.x),
            Arg::Write(args.out),
            Arg::from(outputs),
            Arg::from(length),
        ];
        arguments.extend(kept.extents());
        arguments.extend(kept.strides());
        arguments.extend(reduced.extents());
        arguments.extend(reduced.strides());
        compute::launch(&module, covering(outputs, rows), &mut arguments)
    }
}

/// The launch type of a pointer to `dtype` elements a program reads as the numbers they denote:
/// an FP8 element is an E4M3 number rather than the byte it moves as.
fn numbers(dtype: DType) -> Value {
    match dtype {
        DType::Fp8 => Value::Type {
            name: "*fp8e4nv",
            aligned: false,
        },
        other => pointer(other),
    }
}

struct DifferenceTriton;

impl Kernel<Difference> for DifferenceTriton {
    fn launch(&self, args: DifferenceArgs<'_>) -> Result<()> {
        const NAME: &str = "difference";
        let dtype = args.reference.dtype();
        let (reference, candidate) = (View::of(args.reference), View::of(args.candidate));
        require_element(NAME, "dtype", dtype, &MOVED)?;
        require_dtype(NAME, "candidate", args.candidate, dtype)?;
        require_shape(NAME, "candidate", &candidate, &reference.dims)?;
        require_elements(NAME, "reference", &reference)?;
        require_elements(NAME, "candidate", &candidate)?;
        require_dtype(NAME, "out", args.out, DType::F32)?;
        require_shape(NAME, "out", &View::of(args.out), &[2])?;

        // Every program folds its block into `out` by an atomic maximum over the results' bits,
        // which zero is the least of.
        FillTriton.launch(FillArgs {
            destination: &mut *args.out,
            bits: 0,
        })?;
        let [reference, candidate] = merge([&reference, &candidate]);
        let elements = reference.numel();
        let mut constants = vec![
            ("reference", numbers(dtype)),
            ("candidate", numbers(dtype)),
            ("out", pointer(DType::F32)),
        ];
        constants.extend(words(&[
            "elements", "d1", "d2", "d3", "d4", "d5", "s0", "s1", "s2", "s3", "s4", "s5", "t0",
            "t1", "t2", "t3", "t4", "t5",
        ]));
        constants.extend(traversal(reference.rank(NAME)?));
        let module = compute::module(DIFFERENCE, &constants)?;

        let mut arguments = vec![
            Arg::Read(args.reference),
            Arg::Read(args.candidate),
            Arg::Write(args.out),
            Arg::from(elements),
        ];
        arguments.extend(reference.extents());
        arguments.extend(reference.strides());
        arguments.extend(candidate.strides());
        compute::launch(&module, covering(elements, BLOCK), &mut arguments)
    }
}

/// Registers the primitives' kernels at their operators' names.
pub(crate) fn register() {
    register::kernel::<CopyStrided>("", CopyTriton);
    register::kernel::<Fill>("", FillTriton);
    register::kernel::<Arange>("", ArangeTriton);
    register::kernel::<Cast>("", CastTriton);
    register::kernel::<ElementwiseUnary>("", UnaryTriton);
    register::kernel::<ElementwiseBinary>("", BinaryTriton);
    register::kernel::<ElementwiseWhere>("", WhereTriton);
    register::kernel::<Index>("", IndexTriton);
    register::kernel::<Reduce>("", ReduceTriton);
    register::kernel::<Difference>("", DifferenceTriton);
}

#[cfg(test)]
mod tests {
    use super::{View, merge};

    fn view(dims: &[usize], strides: &[usize]) -> View {
        View {
            dims: dims.to_vec(),
            strides: strides.to_vec(),
        }
    }

    /// Contiguous operands of any shape traverse one axis; a bias broadcast over the leading
    /// axes traverses two; an axis of one element is none at all.
    #[test]
    fn axes_every_operand_steps_through_as_one_merge() {
        let [a, b] = merge([
            &view(&[2, 3, 4], &[12, 4, 1]),
            &view(&[2, 3, 4], &[12, 4, 1]),
        ]);
        assert_eq!((a.dims, b.strides), (vec![24], vec![1]));

        let [out, bias] = merge([
            &view(&[2, 3, 4], &[12, 4, 1]),
            &view(&[2, 3, 4], &[0, 0, 1]),
        ]);
        assert_eq!((out.dims, out.strides), (vec![6, 4], vec![4, 1]));
        assert_eq!(bias.strides, vec![0, 1]);

        let [one] = merge([&view(&[1, 5, 1], &[7, 3, 9])]);
        assert_eq!((one.dims, one.strides), (vec![5], vec![3]));
    }

    /// A destination whose axes overlap or reorder is no row-major window.
    #[test]
    fn a_window_keeps_row_major_order() {
        assert!(view(&[4, 8], &[16, 1]).window());
        assert!(!view(&[4, 8], &[1, 4]).window());
        assert!(!view(&[4, 8], &[0, 1]).window());
    }
}
