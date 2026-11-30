"""The build module of the gated delta + routed experts layer's chain.

One unit, the chain's kernels and their C entry (``chain.cu``), compiled into
a native module whose entry launches the chain on the stream it is given. The
module takes no constant: one object serves every layer and step shape.
"""

import json

from evoserve_compile import cuda

#: The fields of ``evoserve_gdn_layer_call`` (``gdn_layer.h``) in order.
SIGNATURE = {
    "streams": "*bf16",
    "output": "*bf16",
    "logits": "*bf16",
    "weights": "*u8",
    "plan": "*u8",
    "window": "*bf16",
    "matrices": "*fp32",
    "window_pages": "*i64",
    "window_checkpoint_pages": "*i64",
    "window_token_pages": "*i64",
    "matrix_pages": "*i64",
    "matrix_checkpoint_pages": "*i64",
    "matrix_token_pages": "*i64",
    "lengths": "*u32",
    "queries": "*u32",
    "checkpoints": "*u32",
    "unicast": "*u8",
    "multicast": "*u8",
    "peers": "*u8",
    "local": "*u8",
    "scratch": "*u8",
    "streams_out": "*bf16",
    "output_out": "*bf16",
    "logits_out": "*bf16",
    "weight_bytes": "i64",
    "plan_bytes": "i64",
    "region_bytes": "i64",
    "local_bytes": "i64",
    "scratch_bytes": "i64",
    "rank": "i64",
    "ranks": "i64",
    "tokens": "i64",
    "requests": "i64",
    "span": "i64",
    "per_token": "i64",
    "multiprocessors": "i64",
    "part": "i64",
}


def compile(request):
    # nvcc also emits portable compute_100 PTX, whose pass compiles the kernel
    # bodies away (`tc.cuh`) and leaves their constants unused (#177).
    unit = cuda.Unit(
        source=request.package / "chain.cu", standard="c++17", suppressed=[177]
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
