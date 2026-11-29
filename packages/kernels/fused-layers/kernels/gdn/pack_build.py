"""The build module of the gated delta + routed experts layer's packing.

One unit, the packing kernels and their C entry (``pack.cu``), compiled into
a native module whose entry writes one layer's packed weights from its
checkpoint shards. The module takes no constant.
"""

import json

from evoserve_compile import cuda

#: The fields of ``evoserve_gdn_pack_call`` (``pack.h``) in order.
SIGNATURE = {
    "attn_down": "*bf16",
    "attn_up": "*bf16",
    "attn_norm": "*fp32",
    "mlp_down": "*bf16",
    "mlp_up": "*bf16",
    "mlp_norm": "*fp32",
    "in_proj": "*bf16",
    "conv": "*fp32",
    "a_log": "*fp32",
    "dt_bias": "*fp32",
    "norm": "*fp32",
    "out_proj": "*bf16",
    "router": "*bf16",
    "shared_down": "*bf16",
    "up_gate": "*u8",
    "up_gate_scales": "*u8",
    "down": "*u8",
    "down_scales": "*u8",
    "up_gate_scale": "*fp32",
    "down_scale": "*fp32",
    "hidden_scale": "*fp32",
    "gated_scale": "*fp32",
    "packed": "*u8",
    "packed_bytes": "i64",
}


def compile(request):
    # nvcc also emits portable compute_100 PTX, whose pass compiles the kernel
    # bodies away (`tc.cuh`) and leaves their constants unused (#177).
    unit = cuda.Unit(
        source=request.package / "pack.cu", standard="c++17", suppressed=[177]
    )
    cuda.native(request, [unit])
    metadata = {
        "name": "evoserve_launch",
        "signature": SIGNATURE,
        "error_bytes": 512,
    }
    (request.output / "metadata.json").write_text(
        json.dumps(metadata, indent=2)
    )
