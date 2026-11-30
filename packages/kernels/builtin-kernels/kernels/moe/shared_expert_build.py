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

COMBINE_NORMED_SIGNATURE = {
    "products": "*bf16",
    "expanded": "*i32",
    "weights": "*fp32",
    "tile_to_expert": "*i32",
    "norm": "*fp32",
    "out": "*bf16",
    "tokens": "i32",
    "hidden": "i32",
    "top": "i32",
    "tile": "i32",
    "eps": "fp32",
}

MXFP8_ROWS_SIGNATURE = {
    "x": "*bf16",
    "codes": "*u8",
    "scales": "*u8",
    "rows": "i32",
    "columns": "i32",
    "x_stride": "i32",
}

RELU2_DOWN_KN_SIGNATURE = {
    "up": "*bf16",
    "weight": "*bf16",
    "out": "*bf16",
    "tokens": "i32",
    "k": "i32",
    "n": "i32",
    "up_stride": "i64",
    "out_stride": "i64",
}

RELU2_SIGNATURE = {
    "x": "*bf16",
    "out": "*bf16",
    "elements": "i64",
}

KERNELS = {
    "evoserve_shared_expert_small_bf16": (8, ADD_SIGNATURE, ("weight",)),
    "evoserve_shared_expert_narrow_bf16": (4, ADD_SIGNATURE, ("weight",)),
    "evoserve_shared_expert_med_bf16": (4, ADD_SIGNATURE, ("weight",)),
    "evoserve_shared_expert_large_bf16": (4, ADD_SIGNATURE, ("weight",)),
    "evoserve_combine_shared_expert_narrow_bf16": (4, COMBINE_SIGNATURE, ("weight",)),
    "evoserve_combine_shared_expert_med_bf16": (4, COMBINE_SIGNATURE, ("weight",)),
    "evoserve_combine_shared_expert_large_bf16": (4, COMBINE_SIGNATURE, ("weight",)),
    "evoserve_combine_normed_w8_bf16": (8, COMBINE_NORMED_SIGNATURE, ("norm",)),
    "evoserve_combine_normed_w16_bf16": (16, COMBINE_NORMED_SIGNATURE, ("norm",)),
    "evoserve_combine_normed_w16c2_bf16": (16, COMBINE_NORMED_SIGNATURE, ("norm",)),
    "evoserve_mxfp8_rows_bf16": (8, MXFP8_ROWS_SIGNATURE, ()),
    "evoserve_relu2_down_kn_32x64_bf16": (4, RELU2_DOWN_KN_SIGNATURE, ("weight",)),
    "evoserve_relu2_bf16": (8, RELU2_SIGNATURE, ()),
}


def compile(request):
    name = str(request.field("KERNEL"))
    shared = int(request.field("SHARED"))
    warps, signature, constant = KERNELS[name]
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
            constant=constant,
        ),
    )
