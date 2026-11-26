//! Token history, top-k, and scatter built-in kernels.

use evoserve::compute::{Arg, Constant, Grid, Source, Value};
use evoserve::kernel::Kernel;
use evoserve::tensor::{DType, Tensor};
use evoserve::{Error, Result, compute, register};
use layers::ops::{IndexPut, IndexPutArgs, TopK, TopKArgs};

use crate::triton::{I32_ARG, I32_PTR_UNALIGNED, I64_ARG, U32_ARG, ptr_unaligned};

const TOP_K_SOURCE: Source = Source::Triton {
    files: &[evoserve::kernel_file!(
        "top_k.py",
        "linear/sampler/top_k.py"
    )],
    module: "top_k",
    kernel: "_top_k_kernel",
};

const ROWS_SOURCE: Source = Source::Triton {
    files: &[evoserve::kernel_file!("rows.py", "sequence/rows/rows.py")],
    module: "rows",
    kernel: "_rows_kernel",
};

const ROWS_MAX_BLOCK: usize = 1024;
const TOP_K_TILE: usize = 2048;
const TOP_K_BINS: usize = 16;

struct BuiltinTopK;
impl Kernel<TopK> for BuiltinTopK {
    fn launch(&self, a: TopKArgs<'_>) -> Result<()> {
        let num_rows = a.scores.len();
        let cols = a.scores.width();
        let mut values = Tensor::temporary(&[num_rows, a.k], DType::F32);
        let mut ids = Tensor::temporary(&[num_rows, a.k], DType::I32);
        if num_rows > 0 && cols > 0 && a.k > 0 {
            let mut workspace =
                Tensor::temporary(&[num_rows, 4 * a.k + 2 * TOP_K_BINS], DType::I32);
            let constants: [Constant; 10] = [
                ("logits_ptr", ptr_unaligned(a.scores.dtype())),
                ("values_ptr", ptr_unaligned(DType::F32)),
                ("ids_ptr", ptr_unaligned(DType::I32)),
                ("workspace_ptr", ptr_unaligned(DType::I32)),
                ("rows", I64_ARG),
                ("vocabulary", I32_ARG),
                ("width", I32_ARG),
                ("TILE", Value::from(TOP_K_TILE)),
                ("PDL", Value::Bool(false)),
                ("num_warps", Value::Integer(8)),
            ];
            let program = compute::module(TOP_K_SOURCE, &constants)?;
            compute::launch(
                &program,
                Grid::linear(num_rows),
                &mut [
                    Arg::Read(a.scores),
                    Arg::Write(&mut values),
                    Arg::Write(&mut ids),
                    Arg::Write(&mut workspace),
                    Arg::from(num_rows),
                    Arg::from(cols),
                    Arg::from(a.k),
                ],
            )?;
        }
        *a.values = values;
        *a.ids = ids;
        Ok(())
    }
}

struct BuiltinIndexPut;
impl Kernel<IndexPut> for BuiltinIndexPut {
    fn launch(&self, a: IndexPutArgs<'_>) -> Result<()> {
        let src_shape = a.source.shape();
        let [count, columns] = src_shape.as_slice() else {
            return Err(Error::new(format!(
                "index_put expects 2-D source [count, columns], got {src_shape:?}"
            )));
        };
        let (shape, strides) = (a.into.shape(), a.into.strides());
        // The destination's rows: `(inner, outer_stride, row_stride)` of its leading axes.
        let (inner, outer_stride, row_stride) = match (&shape[..], &strides[..]) {
            ([_, width], [stride, 1]) if width == columns => (1, *stride, 0),
            ([_, inner, width], [outer, row, 1]) if width == columns => (*inner, *outer, *row),
            _ => {
                return Err(Error::new(format!(
                    "index_put writes rows of {columns} contiguous columns into [rows, columns] or \
                     [outer, inner, columns], not {shape:?} at strides {strides:?}"
                )));
            }
        };
        if a.source.strides() != [*columns, 1] || a.source.dtype() != a.into.dtype() {
            return Err(Error::new(format!(
                "index_put reads contiguous {:?} rows of the destination's {:?}, not {:?} {:?} at \
                 strides {:?}",
                [*count, *columns],
                a.into.dtype(),
                src_shape,
                a.source.dtype(),
                a.source.strides()
            )));
        }
        if *count == 0 || *columns == 0 {
            return Ok(());
        }
        let dtype = a.source.dtype();
        let block = columns.next_power_of_two().clamp(16, ROWS_MAX_BLOCK);
        let constants: [Constant; 15] = [
            ("source_ptr", ptr_unaligned(dtype)),
            ("destination_ptr", ptr_unaligned(dtype)),
            ("indices_ptr", I32_PTR_UNALIGNED),
            ("count", U32_ARG),
            ("columns", U32_ARG),
            ("block", U32_ARG),
            ("inner", I64_ARG),
            ("outer_stride", I64_ARG),
            ("row_stride", I64_ARG),
            ("COLUMNS", Value::from(*columns)),
            ("REPLACE", Value::Bool(true)),
            ("BLOCK", Value::from(block)),
            ("PDL", Value::Bool(false)),
            ("SKIP", Value::Bool(true)),
            (
                "num_warps",
                Value::Integer(if block >= 1024 { 8 } else { 4 }),
            ),
        ];
        let program = compute::module(ROWS_SOURCE, &constants)?;
        compute::launch(
            &program,
            Grid::new([*count, columns.div_ceil(block), 1]),
            &mut [
                Arg::Read(a.source),
                Arg::Write(a.into),
                Arg::Read(a.at),
                Arg::from(*count),
                Arg::from(*columns),
                Arg::from(block),
                Arg::from(inner),
                Arg::from(outer_stride),
                Arg::from(row_stride),
            ],
        )
    }
}

pub(crate) fn register() {
    register::kernel::<TopK>("", BuiltinTopK);
    register::kernel::<IndexPut>("", BuiltinIndexPut);
}
