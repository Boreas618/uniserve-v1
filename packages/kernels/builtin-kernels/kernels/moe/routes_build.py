"""The build module of `fused_moe`'s per-route BF16 products (`routes.cu`).

One kernel of the unit a module: `KERNEL` names it and `SHARED` its dynamic
shared memory, which the launch sizes from the step's shape (`moe.rs`).
"""

from evoserve_compile import cuda

#: Each kernel's warps and parameter list, in its order.
KERNELS = {
    "evoserve_routes_up_gate_bf16": (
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
    "evoserve_routes_down_bf16": (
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
    "evoserve_routes_down_shared_bf16": (
        8,
        {
            "gated": "*bf16",
            "down": "*bf16",
            "ids": "*u32",
            "weights": "*fp32",
            "shared_gate": "*bf16",
            "shared_up": "*bf16",
            "router_gate": "*bf16",
            "shared_down": "*bf16",
            "out": "*bf16",
            "tokens": "i32",
            "top": "i32",
            "hidden_size": "i32",
            "intermediate": "i32",
            "shared_k": "i32",
            "first_expert": "i32",
            "held_experts": "i32",
            "shared_gate_stride": "i64",
            "shared_up_stride": "i64",
            "router_gate_stride": "i64",
        },
    ),
}


#: Each kernel's expert weight stacks, model parameters no kernel of a step
#: writes.
CONSTANT = {
    "evoserve_routes_up_gate_bf16": ("up_gate",),
    "evoserve_routes_down_bf16": ("down",),
    "evoserve_routes_down_shared_bf16": ("down", "shared_down"),
}


def compile(request):
    name = str(request.field("KERNEL"))
    shared = int(request.field("SHARED"))
    warps, signature = KERNELS[name]
    unit = cuda.Unit(
        source=request.package / "routes.cu",
        standard="c++20",
    )
    cuda.cubin(
        request,
        unit,
        cuda.Kernel(
            name=name,
            warps=warps,
            signature=signature,
            shared=shared,
            pdl=True,
            constant=CONSTANT[name],
        ),
    )
