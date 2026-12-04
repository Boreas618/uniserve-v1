"""Build module for DeepSeek-V4.1's overlapped shared expert on SM100.

One native module (`shared_overlap_sm100.cu`):
- PDL non-TMEM MXFP8 `SharedUpSwigluQuant` and `SharedDown -> FP32` streamed by
  TMA through few whole-SM CTAs for `tokens <= 48` (beside the routed 8-row
  chain), and the `cp.async` `m16` / `m32` forms for `49 <= tokens <= 64`;
- PDL few-SM (`<= 20` CTAs) `tcgen05` MXFP8 `SharedUpSwigluQuant` (`18` CTAs) +
  `SharedDown -> FP32 shared_out` (`20` CTAs) for `65 <= tokens <= 128` (BS=32,
  `phase = 0`) and `SharedDown`-only (`phase = 3`) for `129 <= tokens <= 256`
  (BS=64), using `128` TMEM cols and `59,392 B` SMEM -> strict `<= 3 CTAs/SM`
  and `<= 384/512` TMEM cols = zero TMEM deadlock;
- Zero-SMEM PDL `Combine` summing routed BF16 `products` into FP32 `shared_out`;
- `evoserve_launch` C entry managing an isolated per-(device, main_stream)
  auxiliary stream overlapped with `Router + ExpertUp`.
"""

import json

from evoserve_compile import cuda


def compile(request):
    if not request.target.tensor_memory:
        raise SystemExit(
            f"shared_overlap_sm100 requires a Blackwell target with tcgen05 "
            f"tensor memory, not {request.target.name}"
        )
    unit = cuda.Unit(
        source=request.package / "shared_overlap_sm100.cu",
        standard="c++20",
    )
    cuda.native(request, [unit], libraries=["cuda"])
    metadata = {
        "name": "evoserve_launch",
        "signature": {
            "x_codes": "*fp8e4nv",
            "x_scales": "*u8",
            "up_weight": "*fp8e4nv",
            "up_scale": "*u8",
            "down_weight": "*fp8e4nv",
            "down_scale": "*u8",
            "sh_codes": "*fp8e4nv",
            "sh_scales": "*u8",
            "shared_out": "*fp32",
            "products": "*bf16",
            "out": "*bf16",
            "tokens": "i64",
            "hidden": "i64",
            "inter": "i64",
            "top": "i64",
            "phase": "i64",
            "limit": "fp32",
        },
        "error_bytes": 512,
    }
    (request.output / "metadata.json").write_text(
        json.dumps(metadata, indent=2)
    )
