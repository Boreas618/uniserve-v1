"""Build module of `shared_expert_add`'s BF16 CUDA kernels (`shared_expert.cu`).

One kernel of the unit per module: `KERNEL` names it and `SHARED` its dynamic
shared memory in bytes (`0` for the static-smem tensor-core kernel).
"""

from evoserve_compile import cuda

ADD_SIGNATURE = {
    "gate": "*bf16",
    "up": "*bf16",
    "router_gate": "*bf16",
    "weight": "*bf16",
    "target": "*bf16",
    "tokens": "i32",
    "k": "i32",
    "n": "i32",
    "gate_stride": "i64",
    "up_stride": "i64",
    "router_gate_stride": "i64",
}

COMBINE_SIGNATURE = {
    "gate": "*bf16",
    "up": "*bf16",
    "router_gate": "*bf16",
    "weight": "*bf16",
    "products": "*bf16",
    "expanded_to_permuted": "*i32",
    "route_weights": "*f32",
    "out": "*bf16",
    "tokens": "i32",
    "k": "i32",
    "n": "i32",
    "top": "i32",
    "gate_stride": "i64",
    "up_stride": "i64",
    "router_gate_stride": "i64",
}

KERNELS = {
    "evoserve_shared_expert_small_bf16": (8, ADD_SIGNATURE),
    "evoserve_shared_expert_narrow_bf16": (4, ADD_SIGNATURE),
    "evoserve_shared_expert_med_bf16": (4, ADD_SIGNATURE),
    "evoserve_shared_expert_large_bf16": (4, ADD_SIGNATURE),
    "evoserve_combine_shared_expert_narrow_bf16": (4, COMBINE_SIGNATURE),
    "evoserve_combine_shared_expert_med_bf16": (4, COMBINE_SIGNATURE),
    "evoserve_combine_shared_expert_large_bf16": (4, COMBINE_SIGNATURE),
}


def compile(request):
    name = str(request.field("KERNEL"))
    shared = int(request.field("SHARED"))
    warps, signature = KERNELS[name]
    unit = cuda.Unit(
        source=request.package / "shared_expert.cu",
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
            # The shared expert's down weight, a model parameter no kernel of
            # a step writes.
            constant=("weight",),
        ),
    )
