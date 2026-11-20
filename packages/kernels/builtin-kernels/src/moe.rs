//! Mixture-of-experts built-in kernels compiled into `uniserve-builtins`.

use layers::ops::{
    ExpertExchange, ExpertExchangeArgs, Experts, ExpertsArgs, GatherGemm, GatherGemmArgs, MoeSort,
    MoeSortArgs, MoeUnpermute, MoeUnpermuteArgs, RouteGemm, RouteGemmArgs, SigmoidGatedAdd,
    SigmoidGatedAddArgs, SmallMoe, SmallMoeArgs, TopkSoftmax, TopkSoftmaxArgs,
};
use uniserve::compute::{Arg, Constant, File, Grid, Source, Value};
use uniserve::kernel::Kernel;
use uniserve::tensor::{DType, Tensor};
use uniserve::{Error, Result, base, compute, register};

use crate::triton::{dtype_of, launch_fill, native_dtype_code, numel, ptr, ptr_name, row_stride};

/// MMA tile rows per expert group in `moe_sort` (`ops::moe::TILE.0`).
const MOE_TILE: usize = 128;

/// Worst-case tile count over `local_experts` (`ops::moe::max_tiles`).
pub(crate) fn moe_max_tiles(tokens: usize, top: usize, local_experts: usize, tile: usize) -> usize {
    let expanded = tokens * top;
    if expanded <= local_experts || tile == 0 {
        expanded
    } else {
        (expanded + (tile - 1) * local_experts) / tile
    }
}

/// Worst-case permuted row count (`ops::moe::max_permuted_rows`).
pub(crate) fn moe_max_permuted_rows(
    tokens: usize,
    top: usize,
    local_experts: usize,
    tile: usize,
) -> usize {
    moe_max_tiles(tokens, top, local_experts, tile) * tile
}

fn topk_storage_kind(dtype: DType) -> Result<usize> {
    match dtype {
        DType::F32 => Ok(0),
        DType::Bf16 => Ok(1),
        DType::F16 => Ok(2),
        other => Err(Error::new(format!(
            "topk_softmax expects f32, bf16, or f16 scores, not {}",
            other.name()
        ))),
    }
}

const SIGMOID_GATED_ADD_SOURCE: Source = Source::Triton {
    files: &[File {
        path: "sigmoid_gated_add.py",
        text: include_str!(
            "../../../../backends/kernels/src/element/residual/sigmoid_gated_add.py"
        ),
    }],
    module: "sigmoid_gated_add",
    kernel: "_sigmoid_gated_add_kernel",
};

const TOPK_SOFTMAX_SOURCE: Source = Source::Cuda {
    files: &[
        File {
            path: "build.py",
            text: include_str!("../../../../backends/kernels/src/moe/routing/build.py"),
        },
        File {
            path: "topk_softmax.cu",
            text: include_str!("../../../../backends/kernels/src/moe/routing/topk_softmax.cu"),
        },
    ],
    module: "build",
};

const MOE_SORT_SOURCE: Source = Source::Cuda {
    files: &[
        File {
            path: "build.py",
            text: include_str!("../../../../backends/kernels/src/moe/sort/build.py"),
        },
        File {
            path: "entry.cpp",
            text: include_str!("../../../../backends/kernels/src/moe/sort/entry.cpp"),
        },
        File {
            path: "routing.cu",
            text: include_str!("../../../../backends/kernels/src/moe/sort/routing.cu"),
        },
    ],
    module: "build",
};

const MOE_COMBINE_SOURCE: Source = Source::Cuda {
    files: &[
        File {
            path: "build.py",
            text: include_str!("../../../../backends/kernels/src/moe/combine/build.py"),
        },
        File {
            path: "entry.cpp",
            text: include_str!("../../../../backends/kernels/src/moe/combine/entry.cpp"),
        },
    ],
    module: "build",
};

struct BuiltinTopkSoftmax;
impl Kernel<TopkSoftmax> for BuiltinTopkSoftmax {
    fn launch(&self, a: TopkSoftmaxArgs<'_>) -> Result<()> {
        const WARPS: usize = 4;

        let handled = base::device_step_tensors(
            &format!("topk_softmax:{}", a.block),
            &[
                a.scores.handle() as u64,
                a.top as u64,
                u64::from(a.renormalize),
                a.ids.handle() as u64,
                a.weights.handle() as u64,
            ],
        )?;
        if !handled.is_empty() {
            return Ok(());
        }
        let tokens = a.scores.len();
        let experts = a.scores.width();
        if tokens == 0 || experts == 0 {
            return Ok(());
        }
        let score_kind = topk_storage_kind(a.scores.dtype())?;
        // Without a per-expert scale vector, supply a unit FP32 scale (`weight * 1.0 == weight`
        // bit-for-bit) so `scale_kind = 0` avoids needing a signed `-1` sentinel over WASM's
        // unsigned integer argument channel.
        let mut unit_scale = Tensor::temporary(&[experts], DType::F32);
        launch_fill(&mut unit_scale, 1.0)?;

        let constants: [Constant; 5] = [
            ("experts", Value::from(experts)),
            ("top", Value::from(a.top)),
            ("warps", Value::from(WARPS)),
            ("scores", Value::Text(ptr_name(a.scores.dtype()))),
            ("scale", Value::Text("*fp32")),
        ];
        let program = compute::module(TOPK_SOFTMAX_SOURCE, &constants)?;
        compute::launch(
            &program,
            Grid::linear(tokens.div_ceil(WARPS)),
            &mut [
                Arg::Read(a.scores),
                Arg::Integer(score_kind),
                Arg::Integer(row_stride(a.scores)),
                Arg::Integer(tokens),
                Arg::Integer(experts),
                Arg::Integer(a.top),
                Arg::Integer(usize::from(a.renormalize)),
                Arg::Read(&unit_scale),
                Arg::Integer(0),
                Arg::Write(a.ids),
                Arg::Write(a.weights),
                Arg::Integer(0),
                Arg::Integer(0),
                Arg::Integer(0),
            ],
        )
    }
}

struct BuiltinMoeSort;
impl Kernel<MoeSort> for BuiltinMoeSort {
    fn launch(&self, a: MoeSortArgs<'_>) -> Result<()> {
        let handled = base::device_step_tensors(
            "moe_sort",
            &[
                a.ids.handle() as u64,
                a.weights.handle() as u64,
                a.experts as u64,
                a.first as u64,
                a.held as u64,
            ],
        )?;
        if let Some(&handle) = handled.first() {
            *a.maps = Tensor::from_handle_raw(handle);
            return Ok(());
        }
        let tokens = a.ids.len();
        let top = a.ids.width();
        let tiles = moe_max_tiles(tokens, top, a.held, MOE_TILE).max(1);
        let permuted = moe_max_permuted_rows(tokens, top, a.held, MOE_TILE).max(1);

        let mut tile_to_expert = Tensor::temporary(&[tiles], DType::U32);
        let mut tile_to_limit = Tensor::temporary(&[tiles], DType::U32);
        let mut expanded_to_permuted = Tensor::temporary(&[tokens, top], DType::U32);
        let mut permuted_to_expanded = Tensor::temporary(&[permuted], DType::U32);
        let mut total_padded_tokens = Tensor::temporary(&[1], DType::U32);
        let mut num_non_exiting_tiles = Tensor::temporary(&[1], DType::U32);
        let mut permuted_to_token = Tensor::temporary(&[permuted], DType::U32);

        if tokens > 0 && top > 0 {
            let program = compute::module(MOE_SORT_SOURCE, &[])?;
            compute::launch(
                &program,
                Grid::linear(1),
                &mut [
                    Arg::Read(a.ids),
                    Arg::Read(a.weights),
                    Arg::Write(&mut tile_to_expert),
                    Arg::Write(&mut tile_to_limit),
                    Arg::Write(&mut expanded_to_permuted),
                    Arg::Write(&mut permuted_to_expanded),
                    Arg::Write(&mut total_padded_tokens),
                    Arg::Write(&mut num_non_exiting_tiles),
                    Arg::Integer(tokens),
                    Arg::Integer(top),
                    Arg::Integer(a.experts),
                    Arg::Integer(a.held),
                    Arg::Integer(a.first),
                    Arg::Integer(MOE_TILE),
                    Arg::Integer(native_dtype_code(a.weights.dtype())),
                    Arg::Integer(0),
                    Arg::Write(&mut permuted_to_token),
                ],
            )?;
        }
        *a.maps = expanded_to_permuted;
        Ok(())
    }
}

struct BuiltinGatherGemm;
impl Kernel<GatherGemm> for BuiltinGatherGemm {
    fn launch(&self, a: GatherGemmArgs<'_>) -> Result<()> {
        let handled = base::device_step_tensors(
            "gather_gemm",
            &[
                a.hidden.handle() as u64,
                a.up_gate.handle() as u64,
                a.ids.handle() as u64,
                a.maps.handle() as u64,
                a.activation as u64,
            ],
        )?;
        if let Some(&handle) = handled.first() {
            *a.out = Tensor::from_handle_raw(handle);
            return Ok(());
        }
        let up_shape = a.up_gate.shape();
        let width = up_shape.get(1).copied().unwrap_or(2) / 2;
        let routes = numel(&a.ids.shape()).max(1);
        *a.out = Tensor::temporary(&[routes, width.max(1)], a.hidden.dtype());
        Ok(())
    }
}

struct BuiltinRouteGemm;
impl Kernel<RouteGemm> for BuiltinRouteGemm {
    fn launch(&self, a: RouteGemmArgs<'_>) -> Result<()> {
        let handled = base::device_step_tensors(
            "route_gemm",
            &[
                a.gated.handle() as u64,
                a.down.handle() as u64,
                a.ids.handle() as u64,
                a.maps.handle() as u64,
            ],
        )?;
        if let Some(&handle) = handled.first() {
            *a.out = Tensor::from_handle_raw(handle);
            return Ok(());
        }
        let down_shape = a.down.shape();
        let hidden = down_shape.get(1).copied().unwrap_or(1);
        let routes = numel(&a.ids.shape()).max(1);
        *a.out = Tensor::temporary(&[routes, hidden], a.gated.dtype());
        Ok(())
    }
}

struct BuiltinMoeUnpermute;
impl Kernel<MoeUnpermute> for BuiltinMoeUnpermute {
    fn launch(&self, a: MoeUnpermuteArgs<'_>) -> Result<()> {
        let handled = base::device_step_tensors(
            "moe_unpermute",
            &[
                a.products.handle() as u64,
                a.maps.handle() as u64,
                a.weights.handle() as u64,
                a.out.handle() as u64,
            ],
        )?;
        if !handled.is_empty() {
            return Ok(());
        }
        let tokens = a.out.len();
        let hidden = a.out.width();
        let routes_rows = a.products.len();
        let top = a.weights.width();
        if tokens == 0 || hidden == 0 {
            return Ok(());
        }
        let in_dtype = native_dtype_code(a.products.dtype());
        let scale_dtype = native_dtype_code(a.weights.dtype());
        let out_dtype = native_dtype_code(a.out.dtype());
        let program = compute::module(MOE_COMBINE_SOURCE, &[])?;
        compute::launch(
            &program,
            Grid::linear(1),
            &mut [
                Arg::Read(a.products),
                Arg::Write(a.out),
                Arg::Read(a.maps),
                Arg::Read(a.weights),
                Arg::Integer(tokens),
                Arg::Integer(top),
                Arg::Integer(hidden),
                Arg::Integer(routes_rows),
                Arg::Integer(in_dtype),
                Arg::Integer(scale_dtype),
                Arg::Integer(out_dtype),
                Arg::Integer(0),
            ],
        )
    }
}

struct BuiltinExpertExchange;
impl Kernel<ExpertExchange> for BuiltinExpertExchange {
    fn launch(&self, a: ExpertExchangeArgs<'_>) -> Result<()> {
        let _ = base::device_step_tensors(
            "expert_exchange",
            &[
                a.hidden.handle() as u64,
                a.ids.handle() as u64,
                a.weights.handle() as u64,
                a.up_gate.handle() as u64,
                a.down.handle() as u64,
                a.experts as u64,
                a.activation as u64,
                a.out.handle() as u64,
            ],
        )?;
        Ok(())
    }
}

struct BuiltinSigmoidGatedAdd;
impl Kernel<SigmoidGatedAdd> for BuiltinSigmoidGatedAdd {
    fn launch(&self, a: SigmoidGatedAddArgs<'_>) -> Result<()> {
        const MAX_BLOCK: usize = 1024;
        let shape = a.target.shape();
        let rows = a.target.len();
        let columns = a.target.width();
        let count = numel(&shape);
        if count == 0 {
            return Ok(());
        }
        let block = columns.max(1).next_power_of_two().min(MAX_BLOCK);
        let columns_type = if columns.is_multiple_of(16) {
            Value::Type {
                name: "i32",
                aligned: true,
            }
        } else {
            Value::Type {
                name: "i32",
                aligned: false,
            }
        };
        let constants: [Constant; 7] = [
            ("target_ptr", ptr(a.target.dtype())),
            ("update_ptr", ptr(a.update.dtype())),
            (
                "gate_ptr",
                Value::Type {
                    name: crate::triton::ptr_name(a.gate.dtype()),
                    aligned: false,
                },
            ),
            ("columns", columns_type),
            ("gate_stride", crate::triton::I64_ARG),
            ("BLOCK", Value::from(block)),
            ("num_warps", Value::Integer(4)),
        ];
        let program = compute::module(SIGMOID_GATED_ADD_SOURCE, &constants)?;
        compute::launch(
            &program,
            Grid::new([columns.div_ceil(block), rows, 1]),
            &mut [
                Arg::Write(a.target),
                Arg::Read(a.update),
                Arg::Read(a.gate),
                Arg::Integer(columns),
                Arg::Integer(row_stride(a.gate)),
            ],
        )
    }
}

struct BuiltinExperts;
impl Kernel<Experts> for BuiltinExperts {
    fn launch(&self, a: ExpertsArgs<'_>) -> Result<()> {
        let tag = format!("experts:{}|{}|{}", a.list, a.projections, a.block);
        let handles = base::device_step_tensors(
            &tag,
            &[
                a.experts as u64,
                a.first as u64,
                a.held as u64,
                a.first_column as u64,
                a.columns as u64,
                a.hidden as u64,
                a.dtype as u64,
            ],
        )?;
        if let [up_gate, down] = handles.as_slice() {
            *a.up_gate = Tensor::from_handle_raw(*up_gate);
            *a.down = Tensor::from_handle_raw(*down);
            return Ok(());
        }
        let dtype = dtype_of(a.dtype)?;
        if a.held == 0 || a.columns == 0 || a.hidden == 0 {
            return Err(Error::new("experts stack requires positive dimensions"));
        }
        *a.up_gate = Tensor::new(&[a.held, 2 * a.columns, a.hidden], dtype);
        *a.down = Tensor::new(&[a.held, a.hidden, a.columns], dtype);
        Ok(())
    }
}

const SMALL_MOE_CUDA_SOURCE: Source = Source::Cuda {
    files: &[
        File {
            path: "small_moe_build.py",
            text: include_str!("small_moe_build.py"),
        },
        File {
            path: "small_moe_cuda.cu",
            text: include_str!("small_moe_cuda.cu"),
        },
    ],
    module: "small_moe_build",
};

struct BuiltinSmallMoe;
impl Kernel<SmallMoe> for BuiltinSmallMoe {
    fn launch(&self, a: SmallMoeArgs<'_>) -> Result<()> {
        let tokens = a.hidden.len();
        let hidden = a.hidden.width();
        let top = a.ids.width();
        let down_shape = a.down.shape();
        let intermediate = down_shape.get(2).copied().unwrap_or(0);
        if tokens == 0 || hidden == 0 || top == 0 || intermediate == 0 {
            return Ok(());
        }

        let total_routes = tokens * top;
        let mut gated = Tensor::temporary(&[total_routes, intermediate], DType::Bf16);
        let fc1_shared = hidden * 2;
        let fc1_mod = compute::module(
            SMALL_MOE_CUDA_SOURCE,
            &[
                ("KERNEL", Value::Text("uniserve_small_moe_fc1_bf16")),
                ("SHARED", Value::from(fc1_shared)),
            ],
        )?;
        compute::launch(
            &fc1_mod,
            Grid::new([intermediate.div_ceil(8), total_routes, 1]),
            &mut [
                Arg::Read(a.hidden),
                Arg::Read(a.up_gate),
                Arg::Read(a.ids),
                Arg::Write(&mut gated),
                Arg::Integer(tokens),
                Arg::Integer(top),
                Arg::Integer(hidden),
                Arg::Integer(intermediate),
                Arg::Integer(a.first),
                Arg::Integer(a.held),
            ],
        )?;

        let fc2_shared = (top * intermediate * 2 + top * 8 + 15) & !15;
        let fc2_mod = compute::module(
            SMALL_MOE_CUDA_SOURCE,
            &[
                ("KERNEL", Value::Text("uniserve_small_moe_fc2_bf16")),
                ("SHARED", Value::from(fc2_shared)),
            ],
        )?;
        compute::launch(
            &fc2_mod,
            Grid::new([hidden.div_ceil(16), tokens, 1]),
            &mut [
                Arg::Read(&gated),
                Arg::Read(a.down),
                Arg::Read(a.ids),
                Arg::Read(a.weights),
                Arg::Write(a.out),
                Arg::Integer(tokens),
                Arg::Integer(top),
                Arg::Integer(hidden),
                Arg::Integer(intermediate),
                Arg::Integer(a.first),
                Arg::Integer(a.held),
            ],
        )
    }
}

pub(crate) fn register() {
    register::kernel::<TopkSoftmax>("", BuiltinTopkSoftmax);
    register::kernel::<MoeSort>("", BuiltinMoeSort);
    register::kernel::<GatherGemm>("", BuiltinGatherGemm);
    register::kernel::<RouteGemm>("", BuiltinRouteGemm);
    register::kernel::<MoeUnpermute>("", BuiltinMoeUnpermute);
    register::kernel::<ExpertExchange>("", BuiltinExpertExchange);
    register::kernel::<SigmoidGatedAdd>("", BuiltinSigmoidGatedAdd);
    register::kernel::<SmallMoe>("", BuiltinSmallMoe);
    register::kernel::<Experts>("", BuiltinExperts);
}
