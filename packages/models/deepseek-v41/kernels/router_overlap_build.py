"""Build module for DeepSeek-V4.1's SM100 PDL MoE router.

One native module (`router_overlap_sm100.cu`):
- 2D-TMA `tcgen05` (`M=128 W x N=32 X`) BF16->FP32 split-K `gate` on the
  forward's stream for `65 <= M <= 256` (`phase = 4`, its `route_align_sk`
  started beside the forward as `phase = 5`, or `phase = 2` same-stream PDL
  alongside the started non-TMEM shared expert);
- Zero-TMEM single-launch `gate+route+align` (`M <= 8`), lightweight split-K
  MMA (`9 <= M <= 64`, `phase = 2`), and the 1-launch `route_align_sk` started
  beside `SharedUpSwigluQuant` (`phase = 3` or `5`).
"""

import json

from hlse_compile import cuda


def compile(request):
    unit = cuda.Unit(
        source=request.package / "router_overlap_sm100.cu",
        standard="c++20",
    )
    cuda.native(request, [unit], libraries=["cuda"])
    metadata = {
        "name": "hlse_launch",
        "signature": {
            "x": "*bf16",
            "weight": "*bf16",
            "bias": "*fp32",
            "logits": "*fp32",
            "routes": "*i32",
            "aligned": "*i32",
            "partials": "*fp32",
            "counters": "*u32",
            "tokens": "i64",
            "hidden": "i64",
            "experts": "i64",
            "top": "i64",
            "first": "i64",
            "held": "i64",
            "capacity": "i64",
            "block_count": "i64",
            "block_m": "i64",
            "phase": "i64",
            "sym_unicast": "*u8",
            "live_ptr": "*u32",
            "topk_idx_bytes": "i64",
            "topk_weights_bytes": "i64",
            "slots_ptr": "*u32",
            "load_ptr": "*i64",
            "scale": "fp32",
        },
        "error_bytes": 512,
    }
    (request.output / "metadata.json").write_text(
        json.dumps(metadata, indent=2)
    )
