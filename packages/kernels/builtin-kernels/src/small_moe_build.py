"""Build module for small-batch fused BF16 MoE sm_100a CUDA kernels."""

from uniserve_compile import cuda

KERNELS = {
    "uniserve_small_moe_fc1_bf16": (
        8,
        {
            "hidden": "*bf16",
            "up_gate": "*bf16",
            "ids": "*u32",
            "gated": "*bf16",
            "tokens": "i32",
            "top": "i32",
            "hidden_size": "i32",
            "intermediate": "i32",
            "first_expert": "i32",
            "held_experts": "i32",
        },
    ),
    "uniserve_small_moe_fc2_bf16": (
        8,
        {
            "gated": "*bf16",
            "down": "*bf16",
            "ids": "*u32",
            "weights": "*fp32",
            "out": "*bf16",
            "tokens": "i32",
            "top": "i32",
            "hidden_size": "i32",
            "intermediate": "i32",
            "first_expert": "i32",
            "held_experts": "i32",
        },
    ),
}


def compile(request):
    name = str(request.field("KERNEL"))
    shared = int(request.field("SHARED"))
    warps, signature = KERNELS[name]
    unit = cuda.Unit(
        source=request.package / "small_moe_cuda.cu",
        standard="c++20",
    )
    cuda.cubin(
        request,
        unit,
        cuda.Kernel(name=name, warps=warps, signature=signature, shared=shared),
    )
