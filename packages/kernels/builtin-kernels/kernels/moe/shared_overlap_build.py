"""Build module of the shared expert computed beside the routed experts.

Source: `shared_overlap.cu`. One kernel per module, `KERNEL` naming it: the
shared expert's FP32 product in 32- or 64-wide tiles, which the operator
starts beside the forward, or the combine that adds it to the routed products
with a programmatic dependent launch.
"""

from evoserve_compile import cuda

#: The shared expert's product: its gate, up and router-gate columns, its
#: down weight, the FP32 output, and the extents and row strides.
WRITE = {
    "gate": "*bf16",
    "up": "*bf16",
    "router_gate": "*bf16",
    "weight": "*bf16",
    "shared_out": "*fp32",
    "tokens": "i32",
    "k": "i32",
    "n": "i32",
    "gate_stride": "i64",
    "up_stride": "i64",
    "router_gate_stride": "i64",
}

#: Each kernel's warps, signature and whether it launches dependent on the
#: kernel before it.
KERNELS = {
    "evoserve_shared_expert_write_f32_32": (4, WRITE, False),
    "evoserve_shared_expert_write_f32_64": (4, WRITE, False),
    "evoserve_combine_add_f32_bf16": (
        2,
        {
            "products": "*bf16",
            "expanded_to_permuted": "*i32",
            "route_weights": "*fp32",
            "shared_out": "*fp32",
            "out": "*bf16",
            "tokens": "i32",
            "n": "i32",
            "top": "i32",
        },
        True,
    ),
}


def compile(request):
    name = str(request.field("KERNEL"))
    if name not in KERNELS:
        raise SystemExit(f"shared_overlap has no kernel {name!r}")
    warps, signature, pdl = KERNELS[name]
    unit = cuda.Unit(
        source=request.package / "shared_overlap.cu",
        standard="c++17",
    )
    cuda.cubin(
        request,
        unit,
        cuda.Kernel(
            name=name, warps=warps, signature=signature, shared=0, pdl=pdl
        ),
    )
