"""The build module of `fused_moe`'s per-route BF16 and FP16 products.

One kernel of the unit (`routes.cu`) a module: `KERNEL` names it and `SHARED`
its dynamic shared memory, which the launch sizes from the step's shape
(`moe.rs`).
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

# The FP16 first and second products take the BF16 ones' parameters in FP16.
for _element in ("up_gate", "down"):
    _warps, _signature = KERNELS[f"evoserve_routes_{_element}_bf16"]
    KERNELS[f"evoserve_routes_{_element}_f16"] = (
        _warps,
        {
            name: "*fp16" if kind == "*bf16" else kind
            for name, kind in _signature.items()
        },
    )
    CONSTANT[f"evoserve_routes_{_element}_f16"] = CONSTANT[
        f"evoserve_routes_{_element}_bf16"
    ]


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
