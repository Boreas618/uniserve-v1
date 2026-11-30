"""Build module of the gated hyper-connection PDL CUDA kernels."""

from evoserve_compile import cuda


def compile(request):
    kernel_name = str(request.field("KERNEL"))
    unit = cuda.Unit(
        source=request.package / "hyper.cu",
        standard="c++20",
    )
    constant: tuple[str, ...] = ()
    ptr = "*bf16" if kernel_name.endswith("_bf16") else "*fp32"
    if kernel_name in (
        "evoserve_hyper_combine_bf16",
        "evoserve_hyper_combine_f32",
    ):
        signature = {
            "streams": ptr,
            "output": ptr,
            "logits": ptr,
            "out": ptr,
            "tokens": "i32",
            "count": "i32",
            "hidden": "i32",
        }
    elif kernel_name in (
        "evoserve_hyper_combine_norm_bf16",
        "evoserve_hyper_combine_norm_f32",
    ):
        signature = {
            "streams": ptr,
            "output": ptr,
            "logits": ptr,
            "norm_weight": ptr,
            "streams_out": ptr,
            "normed_out": ptr,
            "tokens": "i32",
            "count": "i32",
            "hidden": "i32",
            "eps": "fp32",
        }
        constant = ("norm_weight",)
    elif kernel_name in (
        "evoserve_hyper_low_act_bf16",
        "evoserve_hyper_low_act_f32",
    ):
        signature = {
            "both": ptr,
            "low_out": ptr,
            "logits_out": ptr,
            "tokens": "i32",
            "rank": "i32",
            "count": "i32",
            "injects": "i32",
        }
    elif kernel_name in (
        "evoserve_hyper_mix_gate_bf16",
        "evoserve_hyper_mix_gate_f32",
    ):
        signature = {
            "normed": ptr,
            "gate": ptr,
            "mixed_out": ptr,
            "tokens": "i32",
            "count": "i32",
            "hidden": "i32",
        }
    elif kernel_name in (
        "evoserve_hyper_add_broadcast_bf16",
        "evoserve_hyper_add_broadcast_f32",
    ):
        signature = {
            "streams": ptr,
            "addend": ptr,
            "out": ptr,
            "tokens": "i32",
            "count": "i32",
            "hidden": "i32",
        }
    else:
        raise SystemExit(f"unsupported hyper kernel {kernel_name!r}")

    cuda.cubin(
        request,
        unit,
        cuda.Kernel(
            name=kernel_name,
            warps=8,
            signature=signature,
            pdl=True,
            constant=constant,
        ),
    )
