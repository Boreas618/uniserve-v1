//! Local, distributed, and fused LM-head vocabulary argmax kernels (`local_argmax`,
//! `reduce_argmax`, `all_reduce_argmax`, `lm_head_argmax`).

use hlse::compute::{Arg, Grid, Source, Value, collective};
use hlse::kernel::Kernel;
use hlse::mesh::Axis;
use hlse::tensor::{DType, Tensor};
use hlse::{Error, Result, compute, register};
use layers::ops::{
    AllReduceArgmax, AllReduceArgmaxArgs, LmHeadArgmax, LmHeadArgmaxArgs, LocalArgmax,
    LocalArgmaxArgs, ReduceArgmax, ReduceArgmaxArgs,
};

use crate::gemm::launch_gemm;
use crate::triton::row_major;

use super::collective::ALL_REDUCE_ARGMAX_BUFFER;

const LOCAL_ARGMAX_CUDA_SOURCE: Source = Source::Cuda {
    files: &[
        hlse::kernel_file!("local_argmax_cuda.cu", "collective/local_argmax_cuda.cu"),
        hlse::kernel_file!("local_argmax_build.py", "collective/local_argmax_build.py"),
    ],
    module: "local_argmax_build",
};

const ALL_REDUCE_ARGMAX_SOURCE: Source = Source::Cuda {
    files: &[
        hlse::kernel_file!("build.py", "collective/all_reduce_argmax_build.py"),
        hlse::kernel_file!("all_reduce_argmax.cu", "collective/all_reduce_argmax.cu"),
        hlse::kernel_file!("all_reduce_argmax.h", "collective/all_reduce_argmax.h"),
        hlse::kernel_file!("lamport.cuh", "collective/lamport.cuh"),
    ],
    module: "build",
};

const LM_HEAD_ARGMAX_SOURCE: Source = Source::Cuda {
    files: &[
        hlse::kernel_file!("build.py", "collective/lm_head_argmax_build.py"),
        hlse::kernel_file!("lm_head_argmax.cu", "collective/lm_head_argmax.cu"),
        hlse::kernel_file!("lm_head_argmax.h", "collective/lm_head_argmax.h"),
    ],
    module: "build",
};

struct BuiltinLocalArgmax;
impl Kernel<LocalArgmax> for BuiltinLocalArgmax {
    fn launch(&self, a: LocalArgmaxArgs<'_>) -> Result<()> {
        let rows = a.out_best.len();
        if rows == 0 {
            return Ok(());
        }
        let kernel = match a.local_logits.dtype() {
            DType::Bf16 => "hlse_local_argmax_bf16",
            DType::F16 => "hlse_local_argmax_fp16",
            DType::F32 => "hlse_local_argmax_fp32",
            other => {
                return Err(Error::new(format!(
                    "local_argmax supports bf16/f16/f32 logits, got {}",
                    other.name()
                )));
            }
        };
        let shard_stride = a.local_logits.width();
        let program =
            compute::module(LOCAL_ARGMAX_CUDA_SOURCE, &[("KERNEL", Value::Text(kernel))])?;
        compute::launch(
            &program,
            Grid::linear(rows),
            &mut [
                Arg::Read(a.local_logits),
                Arg::Write(a.out_best),
                Arg::from(shard_stride),
                Arg::from(a.valid_cols),
                Arg::from(a.rank_base),
            ],
        )
    }
}

struct BuiltinReduceArgmax;
impl Kernel<ReduceArgmax> for BuiltinReduceArgmax {
    fn launch(&self, a: ReduceArgmaxArgs<'_>) -> Result<()> {
        let rows = a.out_tok.len();
        if rows == 0 {
            return Ok(());
        }
        let program = compute::module(
            LOCAL_ARGMAX_CUDA_SOURCE,
            &[("KERNEL", Value::Text("hlse_reduce_argmax"))],
        )?;
        compute::launch(
            &program,
            Grid::linear(rows.div_ceil(32)),
            &mut [
                Arg::Read(a.all_best),
                Arg::Write(a.out_tok),
                Arg::from(rows),
                Arg::from(a.ranks),
                Arg::from(a.vocab),
            ],
        )
    }
}

struct BuiltinAllReduceArgmax;
impl Kernel<AllReduceArgmax> for BuiltinAllReduceArgmax {
    fn launch(&self, a: AllReduceArgmaxArgs<'_>) -> Result<()> {
        const MAX_MULTICAST_ROWS: usize = 65_536;
        let rows = a.out_tok.len();
        if rows == 0 {
            return Ok(());
        }
        let axis = Axis::of(a.axis as u32)
            .ok_or_else(|| Error::new(format!("all_reduce_argmax: unknown axis {}", a.axis)))?;
        let dtype_code = match a.local_logits.dtype() {
            dtype @ (DType::Bf16 | DType::F16 | DType::F32 | DType::I32) => {
                Some(crate::triton::native_dtype_code(dtype))
            }
            _ => None,
        };
        let pairs_input = a.local_logits.dtype() == DType::I32;
        // The buffer is reserved whenever the device could launch the kernel, whatever the
        // call's rows and logits, so every forward of the model reserves alike.
        let buffer = ALL_REDUCE_ARGMAX_BUFFER.reserve_if_multicast(axis)?;
        let fits = dtype_code.is_some()
            && rows <= MAX_MULTICAST_ROWS
            && (!pairs_input || a.local_logits.width() == 2);

        if let Some(mut buffer) = buffer.filter(|_| fits) {
            let program = compute::module(ALL_REDUCE_ARGMAX_SOURCE, &[])?;
            let (region, local) = (buffer.unicast.len(), buffer.local.len());
            let shard_stride = a.local_logits.width();
            return collective::launch(
                axis,
                &program,
                Grid::linear(1),
                &mut [
                    Arg::Read(a.local_logits),
                    Arg::Write(a.out_tok),
                    Arg::Write(&mut buffer.unicast),
                    Arg::Write(&mut buffer.multicast),
                    Arg::Write(&mut buffer.local),
                    Arg::from(region),
                    Arg::from(local),
                    Arg::from(buffer.rank),
                    Arg::from(buffer.ranks),
                    Arg::from(rows),
                    Arg::from(shard_stride),
                    Arg::from(a.valid_cols),
                    Arg::from(a.rank_base),
                    Arg::from(a.vocab),
                    Arg::from(dtype_code.unwrap_or(0)),
                ],
            );
        }

        let ranks = a.ranks;
        if pairs_input {
            if ranks <= 1 {
                return BuiltinReduceArgmax.launch(ReduceArgmaxArgs {
                    all_best: a.local_logits,
                    out_tok: a.out_tok,
                    ranks: 1,
                    vocab: a.vocab,
                });
            }
            let mut all_best = Tensor::temporary(&[rows, 2 * ranks], DType::I32);
            collective::all_gather(axis, a.local_logits, &mut all_best)?;
            return BuiltinReduceArgmax.launch(ReduceArgmaxArgs {
                all_best: &all_best,
                out_tok: a.out_tok,
                ranks,
                vocab: a.vocab,
            });
        }

        let mut local_best = Tensor::temporary(&[rows, 2], DType::I32);
        BuiltinLocalArgmax.launch(LocalArgmaxArgs {
            local_logits: a.local_logits,
            out_best: &mut local_best,
            valid_cols: a.valid_cols,
            rank_base: a.rank_base,
        })?;
        if ranks <= 1 {
            BuiltinReduceArgmax.launch(ReduceArgmaxArgs {
                all_best: &local_best,
                out_tok: a.out_tok,
                ranks: 1,
                vocab: a.vocab,
            })
        } else {
            let mut all_best = Tensor::temporary(&[rows, 2 * ranks], DType::I32);
            collective::all_gather(axis, &local_best, &mut all_best)?;
            BuiltinReduceArgmax.launch(ReduceArgmaxArgs {
                all_best: &all_best,
                out_tok: a.out_tok,
                ranks,
                vocab: a.vocab,
            })
        }
    }
}

struct BuiltinLmHeadArgmax;
impl Kernel<LmHeadArgmax> for BuiltinLmHeadArgmax {
    fn launch(&self, a: LmHeadArgmaxArgs<'_>) -> Result<()> {
        const MAX_FUSED_ROWS: usize = 8;
        const MAX_LOCAL_CTAS: usize = 1024;
        let rows = a.out_tok.len();
        if rows == 0 {
            return Ok(());
        }
        let axis = Axis::of(a.axis as u32)
            .ok_or_else(|| Error::new(format!("lm_head_argmax: unknown axis {}", a.axis)))?;
        let hidden_shape = a.hidden.shape();
        let weight_shape = a.weight.shape();
        let hidden_size = a.hidden.width();

        // Reserve `ALL_REDUCE_ARGMAX_BUFFER` unconditionally on multicast-capable multi-rank
        // devices so every forward of the model reserves identically across batch sizes.
        let buffer = if a.ranks > 1 {
            ALL_REDUCE_ARGMAX_BUFFER.reserve_if_multicast(axis)?
        } else {
            None
        };

        let blackwell = compute::properties()?.capability >= (10, 0);
        let fits = blackwell
            && rows <= MAX_FUSED_ROWS
            && a.hidden.dtype() == DType::Bf16
            && a.weight.dtype() == DType::Bf16
            && hidden_size >= 64
            && hidden_size.is_multiple_of(64)
            && a.valid_cols > 0
            && a.weight.width() == hidden_size
            && a.weight.len() >= a.valid_cols
            && row_major(&hidden_shape, &a.hidden.strides())
            && row_major(&weight_shape, &a.weight.strides());

        if fits && a.ranks == 1 {
            let program = compute::module(LM_HEAD_ARGMAX_SOURCE, &[])?;
            let mut cta_keys = Tensor::temporary(&[MAX_LOCAL_CTAS * rows * 8], DType::U8);
            return compute::launch(
                &program,
                Grid::linear(1),
                &mut [
                    Arg::Read(a.hidden),
                    Arg::Read(a.weight),
                    Arg::Write(&mut cta_keys),
                    Arg::Write(a.out_tok),
                    Arg::from(0usize),
                    Arg::from(0usize),
                    Arg::from(0usize),
                    Arg::from(0usize),
                    Arg::from(0usize),
                    Arg::from(0usize),
                    Arg::from(1usize),
                    Arg::from(rows),
                    Arg::from(hidden_size),
                    Arg::from(a.valid_cols),
                    Arg::from(a.rank_base),
                    Arg::from(a.vocab),
                ],
            );
        }

        if fits
            && matches!(a.ranks, 2 | 4 | 8)
            && let Some(mut buffer) = buffer
        {
            let program = compute::module(LM_HEAD_ARGMAX_SOURCE, &[])?;
            let (region, local) = (buffer.unicast.len(), buffer.local.len());
            return collective::launch(
                axis,
                &program,
                Grid::linear(1),
                &mut [
                    Arg::Read(a.hidden),
                    Arg::Read(a.weight),
                    Arg::from(0usize),
                    Arg::Write(a.out_tok),
                    Arg::Write(&mut buffer.unicast),
                    Arg::Write(&mut buffer.multicast),
                    Arg::Write(&mut buffer.local),
                    Arg::from(region),
                    Arg::from(local),
                    Arg::from(buffer.rank),
                    Arg::from(buffer.ranks),
                    Arg::from(rows),
                    Arg::from(hidden_size),
                    Arg::from(a.valid_cols),
                    Arg::from(a.rank_base),
                    Arg::from(a.vocab),
                ],
            );
        }

        // Fallback: materialize local logits via standard GEMM and reduce via AllReduceArgmax /
        // LocalArgmax + ReduceArgmax.
        let mut local_logits = Tensor::temporary(&[rows, a.weight.len()], a.hidden.dtype());
        launch_gemm(
            a.hidden,
            a.weight,
            None,
            None,
            &mut local_logits,
            false,
            1.0,
        )?;
        if a.ranks <= 1 {
            let mut local_best = Tensor::temporary(&[rows, 2], DType::I32);
            BuiltinLocalArgmax.launch(LocalArgmaxArgs {
                local_logits: &local_logits,
                out_best: &mut local_best,
                valid_cols: a.valid_cols,
                rank_base: a.rank_base,
            })?;
            BuiltinReduceArgmax.launch(ReduceArgmaxArgs {
                all_best: &local_best,
                out_tok: a.out_tok,
                ranks: 1,
                vocab: a.vocab,
            })
        } else {
            BuiltinAllReduceArgmax.launch(AllReduceArgmaxArgs {
                axis: a.axis,
                local_logits: &local_logits,
                out_tok: a.out_tok,
                valid_cols: a.valid_cols,
                rank_base: a.rank_base,
                ranks: a.ranks,
                vocab: a.vocab,
            })
        }
    }
}

pub(super) fn register() {
    register::kernel::<LocalArgmax>("", BuiltinLocalArgmax);
    register::kernel::<ReduceArgmax>("", BuiltinReduceArgmax);
    register::kernel::<AllReduceArgmax>("", BuiltinAllReduceArgmax);
    register::kernel::<LmHeadArgmax>("", BuiltinLmHeadArgmax);
}
