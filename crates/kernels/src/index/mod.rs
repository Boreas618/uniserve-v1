//! `index`'s kernels: a gather over the destination's elements and a scatter over its columns,
//! the source and the indices read through their strides ([`crate::strided`]).

use ops::compute::{self, Arg, File, Source, Value};
use ops::index::{Args, Function, Index};
use ops::{Error, Kernel, LaunchGrid, Operand, Registry, Result};
use tensor::{DType, Layout};

use crate::strided::{self, BLOCK, ELEMENTS, INDICES, MOVED};

/// The files of `index`'s Triton programs.
const FILES: &[File] = &[File {
    path: "index.py",
    text: include_str!("index.py"),
}];

/// The gather: one program per block of destination elements.
const GATHER: Source = Source::Triton {
    files: FILES,
    module: "index",
    kernel: "_gather_kernel",
};

/// The scatter: one program per block of columns, each traversing the axis in order.
const SCATTER: Source = Source::Triton {
    files: FILES,
    module: "index",
    kernel: "_scatter_kernel",
};

pub(crate) fn register(registry: &mut Registry) {
    registry.kernel::<Index, _>(crate::PACKAGE, "", IndexTriton);
}

/// The index that names no element, by the indices' type: its largest value.
fn absent(indices: DType) -> i64 {
    match indices {
        DType::U8 => i64::from(u8::MAX),
        DType::U32 => i64::from(u32::MAX),
        _ => i64::MAX,
    }
}

/// The operands of a `gather` as one index space, merged: the destination, the source row that
/// index zero selects repeated along the axis, and the indices.
///
/// An element's source offset is the repeated row's offset plus its index times the source's step
/// along the axis, so the three traverse the destination's shape together and the axis needs no
/// special place among the others. The source has the destination's rank ([`require_alike`]).
fn gathered(args: &Args) -> [Operand; 3] {
    let mut steps = args.source.strides().to_vec();
    steps[args.axis] = 0;

    let layout = Layout::new(args.destination.shape().clone(), steps, 0);
    let repeated = Operand::with_layout(args.source.ptr, args.source.dtype, &layout);
    strided::merge_axes([&args.destination, &repeated, &args.indices])
}

/// The columns of a scatter, merged: the source, the indices and the destination along every
/// axis but the indexed one, at index zero of it.
fn columns(args: &Args) -> [Operand; 3] {
    let off_axis = |axis: usize| axis != args.axis;
    strided::merge_axes([
        &strided::select_axes(&args.source, off_axis),
        &strided::select_axes(&args.indices, off_axis),
        &strided::select_axes(&args.destination, off_axis),
    ])
}

/// Check that the source and the destination have one rank and one extent on every axis but the
/// indexed one.
fn require_alike(args: &Args) -> Result<()> {
    let (source, destination) = (&args.source, &args.destination);
    let alike = source.rank() == destination.rank()
        && (0..source.rank())
            .all(|other| other == args.axis || source.dim(other) == destination.dim(other));
    if alike {
        return Ok(());
    }
    Err(Error::argument(
        "index",
        format!(
            "source of shape {:?} and destination of shape {:?} differ off axis {}",
            source.dims(),
            destination.dims(),
            args.axis
        ),
    ))
}

/// `index` on its Triton programs.
struct IndexTriton;

impl Kernel<Index> for IndexTriton {
    fn launch(&self, args: Args) -> Result<()> {
        const NAME: &str = "index";

        let (dtype, indices, function) = (args.source.dtype, args.indices.dtype, args.function);
        // An addition computes; the other two functions move elements.
        let elements: &[DType] = match function {
            Function::Gather | Function::ScatterSet => &MOVED,
            Function::ScatterAdd => &ELEMENTS,
        };
        strided::require_element(NAME, "dtype", dtype, elements)?;
        strided::require_element(NAME, "indices", indices, &INDICES)?;
        strided::require_dtype(NAME, "destination", &args.destination, dtype)?;
        if args.axis >= args.destination.rank() {
            return Err(Error::argument(
                NAME,
                format!(
                    "axis {} is none of the destination's {} axes",
                    args.axis,
                    args.destination.rank()
                ),
            ));
        }
        require_alike(&args)?;
        // The indices have the shape of the side a program traverses.
        let side = match function {
            Function::Gather => &args.destination,
            Function::ScatterSet | Function::ScatterAdd => &args.source,
        };
        strided::require_shape(NAME, "indices", &args.indices, side.dims())?;
        strided::require_elements(NAME, "source", &args.source)?;
        strided::require_elements(NAME, "destination", &args.destination)?;
        strided::require_words(NAME, "indices", &args.indices)?;
        strided::require_contiguous(NAME, "destination", &args.destination)?;

        let pointers = [
            ("source", strided::pointer(dtype)),
            ("indices", strided::pointer(indices)),
            ("destination", strided::pointer(dtype)),
            ("ABSENT", absent(indices).into()),
        ];
        let mut arguments = vec![
            Arg::Read(&args.source),
            Arg::Read(&args.indices),
            Arg::Write(&args.destination),
        ];

        // One program gathers a block of destination elements, or scatters a block of columns.
        let (module, work) = match function {
            Function::Gather => {
                let [destination, repeated, indices] = gathered(&args);
                let mut constants = pointers.to_vec();
                constants.extend(strided::words(&[
                    "elements", "d1", "d2", "d3", "d4", "d5", "s0", "s1", "s2", "s3", "s4", "s5",
                    "i0", "i1", "i2", "i3", "i4", "i5", "step",
                ]));
                constants.extend(strided::traversal(strided::rank(NAME, &destination)?));

                let elements = destination.numel();
                arguments.push(Arg::I64(elements as i64));
                arguments.extend(strided::extents(&destination));
                arguments.extend(strided::strides(&repeated));
                arguments.extend(strided::strides(&indices));
                arguments.push(Arg::I64(args.source.stride(args.axis) as i64));
                (compute::module(&GATHER, &constants)?, elements)
            }
            Function::ScatterSet | Function::ScatterAdd => {
                let [source, indices, destination] = columns(&args);
                let adds = function == Function::ScatterAdd;
                let mut constants = pointers.to_vec();
                constants.push(("ADDS", adds.into()));
                constants.push((
                    "COMPUTE",
                    Value::from(if adds { strided::compute(dtype) } else { "int" }),
                ));
                constants.extend(strided::words(&[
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
                constants.extend(strided::traversal(strided::rank(NAME, &source)?));

                let count = source.numel();
                arguments.push(Arg::I64(count as i64));
                arguments.push(Arg::I64(args.source.dim(args.axis) as i64));
                arguments.extend(strided::extents(&source));
                arguments.extend(strided::strides(&source));
                arguments.extend(strided::strides(&indices));
                arguments.extend(strided::strides(&destination));
                for step in [
                    args.source.stride(args.axis),
                    args.indices.stride(args.axis),
                    args.destination.stride(args.axis),
                ] {
                    arguments.push(Arg::I64(step as i64));
                }
                (compute::module(&SCATTER, &constants)?, count)
            }
        };
        compute::launch(&module, LaunchGrid::covering(work, BLOCK)?, &mut arguments)
    }
}
