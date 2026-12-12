"""Compile the prompt step's routed experts over the fused decoders' weights.

One unit, ``prefill.cu``, which runs the routed-expert kernel of
``gdn/experts.cuh`` over a prompt step. The module is compiled once per rank
shape of the tensor split (``layers::ops::DeltaShape``): its constants
``ranks``, ``key_heads``, ``value_heads`` and ``columns`` become ``GDN_RANKS``,
``GDN_KEY_HEADS``, ``GDN_VALUE_HEADS`` and ``GDN_EXPERT_COLUMNS``
(``gdn/weights.cuh``). Both fused layer kinds store their experts in that
kernel's layout, so one object of a shape serves every layer.
"""

import json

from hlse_compile import cuda

#: The fields of ``prefill::Call`` (``prefill.cu``) in declaration order.
SIGNATURE = {
    "hidden": "*bf16",
    "hidden_scale": "*fp32",
    "up_gate": "*u8",
    "up_gate_scales": "*u8",
    "up_gate_scale": "*fp32",
    "gated_scale": "*fp32",
    "down": "*u8",
    "down_scales": "*u8",
    "down_scale": "*fp32",
    "ids": "*u32",
    "weights": "*fp32",
    "live": "*u32",
    "quantized": "*u8",
    "scales": "*fp32",
    "counts": "*u32",
    "routes": "*u32",
    "routed": "*fp32",
    "out": "*bf16",
    "rows": "i64",
    "sms": "i64",
}


def compile(request):
    # nvcc also emits portable compute_100 PTX, whose pass compiles the kernel
    # bodies away (`gdn/tc.cuh`) and leaves their constants unused (#177).
    definitions = {
        "GDN_RANKS": int(request.field("ranks")),
        "GDN_KEY_HEADS": int(request.field("key_heads")),
        "GDN_VALUE_HEADS": int(request.field("value_heads")),
        "GDN_EXPERT_COLUMNS": int(request.field("columns")),
    }
    unit = cuda.Unit(
        source=request.package / "prefill.cu",
        standard="c++17",
        definitions=definitions,
        suppressed=[177],
    )
    cuda.native(request, [unit])
    metadata = {
        "name": "hlse_launch",
        "signature": SIGNATURE,
        "error_bytes": 512,
    }
    (request.output / "metadata.json").write_text(
        json.dumps(metadata, indent=2)
    )
