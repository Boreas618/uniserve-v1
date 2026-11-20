//! Mixture-of-experts built-in kernels compiled into `uniserve-builtins`.

use layers::ops::{
    ExpertExchange, ExpertExchangeArgs, Experts, ExpertsArgs, GatherGemm, GatherGemmArgs, MoeSort,
    MoeSortArgs, MoeUnpermute, MoeUnpermuteArgs, RouteGemm, RouteGemmArgs, SigmoidGatedAdd,
    SigmoidGatedAddArgs, TopkSoftmax, TopkSoftmaxArgs,
};
use uniserve::compute::{Arg, Constant, File, Grid, Source, Value};
use uniserve::kernel::Kernel;
use uniserve::tensor::{DType, Tensor};
use uniserve::{Error, Result, base, compute, register};

use crate::triton::{dtype_of, numel, ptr};

const SIGMOID_GATED_ADD_SOURCE: Source = Source::Triton {
    files: &[File {
        path: "sigmoid_gated_add.py",
        text: include_str!("../../../crates/kernels/src/element/residual/sigmoid_gated_add.py"),
    }],
    module: "sigmoid_gated_add",
    kernel: "_sigmoid_gated_add_kernel",
};

const TOPK_SOFTMAX_SOURCE: Source = Source::Cuda {
    files: &[
        File {
            path: "build.py",
            text: include_str!("../../../crates/kernels/src/moe/routing/build.py"),
        },
        File {
            path: "topk_softmax.cu",
            text: include_str!("../../../crates/kernels/src/moe/routing/topk_softmax.cu"),
        },
    ],
    module: "build",
};

const MOE_SORT_SOURCE: Source = Source::Cuda {
    files: &[
        File {
            path: "build.py",
            text: include_str!("../../../crates/kernels/src/moe/sort/build.py"),
        },
        File {
            path: "entry.cpp",
            text: include_str!("../../../crates/kernels/src/moe/sort/entry.cpp"),
        },
        File {
            path: "routing.cu",
            text: include_str!("../../../crates/kernels/src/moe/sort/routing.cu"),
        },
    ],
    module: "build",
};

const MOE_COMBINE_SOURCE: Source = Source::Cuda {
    files: &[
        File {
            path: "build.py",
            text: include_str!("../../../crates/kernels/src/moe/combine/build.py"),
        },
        File {
            path: "entry.cpp",
            text: include_str!("../../../crates/kernels/src/moe/combine/entry.cpp"),
        },
    ],
    module: "build",
};

struct BuiltinTopkSoftmax;
impl Kernel<TopkSoftmax> for BuiltinTopkSoftmax {
    fn launch(&self, a: TopkSoftmaxArgs<'_>) -> Result<()> {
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
        let constants: [Constant; 3] = [
            ("EXPERTS", Value::from(experts)),
            ("TOP_K", Value::from(a.top)),
            ("RENORMALIZE", Value::Bool(a.renormalize)),
        ];
        let program = compute::module(TOPK_SOFTMAX_SOURCE, &constants)?;
        compute::launch(
            &program,
            Grid::linear(tokens),
            &mut [
                Arg::Read(a.scores),
                Arg::Write(a.ids),
                Arg::Write(a.weights),
                Arg::Integer(tokens),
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
        let routes = numel(&a.ids.shape()).max(1);
        let mut maps = Tensor::temporary(&[routes], DType::I32);
        let program = compute::module(MOE_SORT_SOURCE, &[])?;
        compute::launch(
            &program,
            Grid::linear(1),
            &mut [
                Arg::Read(a.ids),
                Arg::Read(a.weights),
                Arg::Write(&mut maps),
                Arg::Integer(a.experts),
                Arg::Integer(a.first),
                Arg::Integer(a.held),
            ],
        )?;
        *a.maps = maps;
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
        if tokens == 0 {
            return Ok(());
        }
        let program = compute::module(MOE_COMBINE_SOURCE, &[])?;
        compute::launch(
            &program,
            Grid::linear(tokens),
            &mut [
                Arg::Read(a.products),
                Arg::Read(a.maps),
                Arg::Read(a.weights),
                Arg::Write(a.out),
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
        let constants: [Constant; 6] = [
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

pub(crate) fn register() {
    register::kernel::<TopkSoftmax>("", BuiltinTopkSoftmax);
    register::kernel::<MoeSort>("", BuiltinMoeSort);
    register::kernel::<GatherGemm>("", BuiltinGatherGemm);
    register::kernel::<RouteGemm>("", BuiltinRouteGemm);
    register::kernel::<MoeUnpermute>("", BuiltinMoeUnpermute);
    register::kernel::<ExpertExchange>("", BuiltinExpertExchange);
    register::kernel::<SigmoidGatedAdd>("", BuiltinSigmoidGatedAdd);
    register::kernel::<Experts>("", BuiltinExperts);
}
