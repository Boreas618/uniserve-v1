//! Run both NVFP4 projections between routing and the shared expert using the fused layer's weights.

use hlse::compute::{self, Arg, Grid, Source, Value};
use hlse::kernel::Kernel;
use hlse::tensor::{DType, Tensor};
use hlse::{Error, Result, kernel_file, register};

use super::{expect_contiguous, require_sm10x};
use crate::fused::ops::{
    DeltaShape, PackedExperts, PackedExpertsArgs, SPARSE_HIDDEN as HIDDEN, SparseShape,
};

const EXPERTS: usize = 512;
const TOP: usize = 10;

const PREFILL: Source = Source::Cuda {
    files: &[
        kernel_file!("build.py", "prefill_build.py"),
        kernel_file!("prefill.cu", "prefill.cu"),
        kernel_file!("swiglu.cuh", "swiglu.cuh"),
        kernel_file!("experts.cuh", "gdn/experts.cuh"),
        kernel_file!("common.cuh", "gdn/common.cuh"),
        kernel_file!("tc.cuh", "gdn/tc.cuh"),
        kernel_file!("weights.cuh", "gdn/weights.cuh"),
        kernel_file!("fp4.h", "qsa/fp4.h"),
        kernel_file!("shape.h", "qsa/shape.h"),
        kernel_file!("fp4_fused.cu", "qsa/fp4_fused.cu"),
    ],
    module: "build",
};

/// Both products group scales by 64 columns. The last delta tile may hold only 32 value columns.
pub(super) fn check_stacks(
    name: &str,
    columns: usize,
    indexed: bool,
    [up_gate, up_scales, down, down_scales]: [&Tensor; 4],
) -> Result<()> {
    let values = columns.next_multiple_of(if indexed { 64 } else { 32 });
    let scales = columns.next_multiple_of(64);
    for (field, tensor, dims, dtype) in [
        (
            "up_gate",
            up_gate,
            [EXPERTS, 2 * values, HIDDEN / 2],
            DType::U8,
        ),
        (
            "up_gate_scales",
            up_scales,
            [EXPERTS, 2 * scales, HIDDEN / 16],
            DType::Fp8,
        ),
        ("down", down, [EXPERTS, HIDDEN, values / 2], DType::U8),
        (
            "down_scales",
            down_scales,
            [EXPERTS, HIDDEN, scales / 16],
            DType::Fp8,
        ),
    ] {
        expect_contiguous(name, field, tensor, &dims, dtype)?;
    }
    Ok(())
}

struct Products;

impl Kernel<PackedExperts> for Products {
    fn launch(&self, a: PackedExpertsArgs<'_>) -> Result<()> {
        const NAME: &str = "packed_experts";
        let sms = require_sm10x(NAME)?.multiprocessors as usize;
        let rows = a.hidden.len();
        let (Some(delta), Some(sparse)) = (
            DeltaShape::of_ranks(a.ranks),
            SparseShape::of_ranks(a.ranks),
        ) else {
            return Err(Error::new(format!(
                "the two expert projections cannot be sharded across {} ranks",
                a.ranks
            )));
        };
        check_stacks(
            NAME,
            delta.columns,
            a.indexed != 0,
            [a.up_gate, a.up_gate_scales, a.down, a.down_scales],
        )?;
        for (name, tensor, dims, dtype) in [
            ("hidden", a.hidden, [rows, HIDDEN], DType::Bf16),
            ("ids", a.ids, [rows, TOP], DType::U32),
            ("weights", a.weights, [rows, TOP], DType::F32),
            ("up_gate_scale", a.up_gate_scale, [2, EXPERTS], DType::F32),
        ] {
            expect_contiguous(NAME, name, tensor, &dims, dtype)?;
        }
        for (name, tensor, size) in [
            ("hidden_scale", a.hidden_scale, 1),
            ("gated_scale", a.gated_scale, 1),
            ("down_scale", a.down_scale, EXPERTS),
        ] {
            expect_contiguous(NAME, name, tensor, &[size], DType::F32)?;
        }
        let live = if a.live.is_bound() {
            expect_contiguous(NAME, "live", a.live, &[1], DType::U32)?;
            Arg::Read(a.live)
        } else {
            Arg::from(0_usize)
        };
        if rows == 0 {
            return Ok(());
        }
        let program = compute::module(
            PREFILL,
            &[
                ("ranks", Value::from(a.ranks)),
                ("key_heads", Value::from(delta.key_heads)),
                ("value_heads", Value::from(delta.value_heads)),
                ("heads", Value::from(sparse.heads)),
                ("columns", Value::from(delta.columns)),
            ],
        )?;

        // Both projections reuse the quantized inputs. Each expert input row has two 32-bit routing
        // fields. Store outputs by route slot to keep accumulation independent of expert scheduling.
        let mut quantized = Tensor::temporary(&[rows, HIDDEN / 2 + HIDDEN / 16], DType::U8);
        let mut scales = Tensor::temporary(&[3 * EXPERTS + 2], DType::F32);
        let mut counts = Tensor::temporary(&[EXPERTS + 1], DType::U32);
        let mut active = Tensor::temporary(&[EXPERTS], DType::U32);
        let mut routes = Tensor::temporary(&[EXPERTS, rows, 2], DType::U32);
        let mut routed = Tensor::temporary(&[rows, TOP, HIDDEN], DType::F32);
        compute::launch(
            &program,
            Grid::linear(1),
            &mut [
                Arg::Read(a.hidden),
                Arg::Read(a.hidden_scale),
                Arg::Read(a.up_gate),
                Arg::Read(a.up_gate_scales),
                Arg::Read(a.up_gate_scale),
                Arg::Read(a.gated_scale),
                Arg::Read(a.down),
                Arg::Read(a.down_scales),
                Arg::Read(a.down_scale),
                Arg::Read(a.ids),
                Arg::Read(a.weights),
                live,
                Arg::Clobber(&mut quantized),
                Arg::Clobber(&mut scales),
                Arg::Clobber(&mut counts),
                Arg::Clobber(&mut active),
                Arg::Clobber(&mut routes),
                Arg::Clobber(&mut routed),
                Arg::Write(a.out),
                Arg::from(rows),
                Arg::from(sms),
                Arg::from(a.indexed),
            ],
        )
    }
}

pub(super) fn register() {
    register::kernel::<PackedExperts>("", Products);
}
