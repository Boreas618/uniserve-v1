//! A prompt step's routed experts, both NVFP4 projections between routing and the shared expert,
//! over the weights the fused decoder layers read. A gated delta layer and a sparse attention layer
//! store their experts in one layout, that of the routed-expert kernel (`gdn/experts.cuh`), so one
//! module of a rank shape serves both.

use hlse::compute::{self, Arg, Grid, Source, Value};
use hlse::kernel::Kernel;
use hlse::tensor::{DType, Tensor};
use hlse::{Error, Result, kernel_file, register};

use super::{expect_contiguous, require_tcgen05_sm10x};
use crate::fused::ops::{DeltaShape, PackedExperts, PackedExpertsArgs, SPARSE_HIDDEN as HIDDEN};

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
    ],
    module: "build",
};

/// Refuses a rank's routed-expert stacks unless they hold `columns` intermediate columns of every
/// expert in the routed-expert kernel's layout. The values are padded to a multiple of 32
/// columns, because a rank's last part of an expert's channels may hold only 32 of them. The block
/// scales are padded to a multiple of 64 columns, because the 128x4 scale atom covers 128 gate and
/// up rows (64 channels of each) and four 16-value blocks of the down projection's columns.
/// `up_gate` holds an expert's gate and up rows, `down` its output rows.
pub(super) fn check_stacks(
    name: &str,
    columns: usize,
    [up_gate, up_scales, down, down_scales]: [&Tensor; 4],
) -> Result<()> {
    let values = columns.next_multiple_of(32);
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
        let sms = require_tcgen05_sm10x(NAME)?.multiprocessors as usize;
        let rows = a.hidden.len();
        let Some(delta) = DeltaShape::of_ranks(a.ranks) else {
            return Err(Error::new(format!(
                "the two expert projections cannot be sharded across {} ranks",
                a.ranks
            )));
        };
        check_stacks(
            NAME,
            delta.columns,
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
                ("columns", Value::from(delta.columns)),
            ],
        )?;

        // Each token is quantized once, its NVFP4 codes then their block scales, for every expert
        // it routes to. `scales` holds each expert's (gate, up) GEMM1 output scales, the two
        // activation scales and each expert's GEMM2 output scale; `counts` each expert's tokens and
        // the kernel's next task; `routes` each expert's list of route slots, two 32-bit fields an
        // entry. Outputs are stored by route slot, so their sum is independent of the experts'
        // schedule.
        let mut quantized = Tensor::temporary(&[rows, HIDDEN / 2 + HIDDEN / 16], DType::U8);
        let mut scales = Tensor::temporary(&[3 * EXPERTS + 2], DType::F32);
        let mut counts = Tensor::temporary(&[EXPERTS + 1], DType::U32);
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
                Arg::Clobber(&mut routes),
                Arg::Clobber(&mut routed),
                Arg::Write(a.out),
                Arg::from(rows),
                Arg::from(sms),
            ],
        )
    }
}

pub(super) fn register() {
    register::kernel::<PackedExperts>("", Products);
}
