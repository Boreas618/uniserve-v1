"""Build module for fused BF16 attention pre- and post-processing kernels.

Source: `fused_attention.cu`. One kernel per module: `KERNEL` selects either
`evoserve_rope_kv_stage_bf16` or `evoserve_gated_scatter_bf16`.
"""

from evoserve_compile import cuda

ROPE_KV_SIGNATURE = {
    "query": "*bf16",
    "key": "*bf16",
    "value": "*bf16",
    "q_weight": "*bf16",
    "k_weight": "*bf16",
    "cos": "*fp32",
    "sin": "*fp32",
    "queries": "*u32",
    "slots": "*u32",
    "staged_q": "*bf16",
    "key_cache": "*bf16",
    "value_cache": "*bf16",
    "key_written": "*u8",
    "value_written": "*u8",
    "q_token_stride": "i64",
    "k_token_stride": "i64",
    "v_token_stride": "i64",
    "cache_page_stride": "i64",
    "cache_pos_stride": "i64",
    "cache_head_stride": "i64",
    "q_heads": "i32",
    "kv_heads": "i32",
    "head_dim": "i32",
    "pairs": "i32",
    "page": "i32",
    "span": "i32",
    "centred": "i32",
    "eps": "fp32",
}

#: The rope/KV stage's RMSNorm gains, model parameters no kernel of a step
#: writes, which the stage reads before its dependency wait.
ROPE_KV_CONSTANT = ("q_weight", "k_weight")

GATED_SCATTER_SIGNATURE = {
    "attended": "*bf16",
    "gate": "*bf16",
    "queries": "*u32",
    "out": "*bf16",
    "gate_row_stride": "i64",
    "width": "i32",
    "span": "i32",
}

ROPE_KV_128_SIGNATURE = {
    "query": "*bf16",
    "key": "*bf16",
    "value": "*bf16",
    "q_weight": "*u8",
    "k_weight": "*u8",
    "cos": "*fp32",
    "sin": "*fp32",
    "queries": "*u32",
    "slots": "*u32",
    "staged_q": "*u8",
    "key_cache": "*u8",
    "value_cache": "*u8",
    "key_written": "*u8",
    "value_written": "*u8",
    "key_scale": "*fp32",
    "value_scale": "*fp32",
    "q_token_stride": "i64",
    "k_token_stride": "i64",
    "v_token_stride": "i64",
    "cache_page_stride": "i64",
    "cache_pos_stride": "i64",
    "cache_head_stride": "i64",
    "num_pages": "i64",
    "q_heads": "i32",
    "pairs": "i32",
    "page": "i32",
    "span": "i32",
    "rope_mode": "i32",
    "centred": "i32",
    "eps": "fp32",
}

UNSTAGE_SIGNATURE = {
    "attended": "*bf16",
    "queries": "*u32",
    "out": "*bf16",
    "src_row_stride": "i64",
    "dst_row_stride": "i64",
    "width": "i32",
    "span": "i32",
}

UNSTAGE_INPLACE_SIGNATURE = {
    "out": "*bf16",
    "queries": "*u32",
    "row_stride": "i64",
    "width": "i32",
    "span": "i32",
}

#: Each kernel's warps, signature and constant pointer parameters.
KERNELS = {
    "evoserve_rope_kv_stage_bf16": (1, ROPE_KV_SIGNATURE, ROPE_KV_CONSTANT),
    "evoserve_rope_kv_stage_256_bf16": (1, ROPE_KV_SIGNATURE, ROPE_KV_CONSTANT),
    "evoserve_rope_kv_stage_256_w4_bf16": (
        4,
        ROPE_KV_SIGNATURE,
        ROPE_KV_CONSTANT,
    ),
    "evoserve_rope_kv_stage_128_f32w_fp8kv_fp8q": (
        1,
        ROPE_KV_128_SIGNATURE,
        ROPE_KV_CONSTANT,
    ),
    "evoserve_rope_kv_stage_128_f32w_fp8kv_fp8q_w4": (
        4,
        ROPE_KV_128_SIGNATURE,
        ROPE_KV_CONSTANT,
    ),
    "evoserve_rope_kv_stage_128_f32w_fp8kv": (
        1,
        ROPE_KV_128_SIGNATURE,
        ROPE_KV_CONSTANT,
    ),
    "evoserve_rope_kv_stage_128_f32w_fp8kv_w4": (
        4,
        ROPE_KV_128_SIGNATURE,
        ROPE_KV_CONSTANT,
    ),
    "evoserve_rope_kv_stage_128_f32w_bf16kv": (
        1,
        ROPE_KV_128_SIGNATURE,
        ROPE_KV_CONSTANT,
    ),
    "evoserve_rope_kv_stage_128_f32w_bf16kv_w4": (
        4,
        ROPE_KV_128_SIGNATURE,
        ROPE_KV_CONSTANT,
    ),
    "evoserve_rope_kv_stage_128_bf16w_fp8kv_fp8q": (
        1,
        ROPE_KV_128_SIGNATURE,
        ROPE_KV_CONSTANT,
    ),
    "evoserve_rope_kv_stage_128_bf16w_fp8kv_fp8q_w4": (
        4,
        ROPE_KV_128_SIGNATURE,
        ROPE_KV_CONSTANT,
    ),
    "evoserve_rope_kv_stage_128_bf16w_fp8kv": (
        1,
        ROPE_KV_128_SIGNATURE,
        ROPE_KV_CONSTANT,
    ),
    "evoserve_rope_kv_stage_128_bf16w_fp8kv_w4": (
        4,
        ROPE_KV_128_SIGNATURE,
        ROPE_KV_CONSTANT,
    ),
    "evoserve_rope_kv_stage_128_bf16w_bf16kv": (
        1,
        ROPE_KV_128_SIGNATURE,
        ROPE_KV_CONSTANT,
    ),
    "evoserve_rope_kv_stage_128_bf16w_bf16kv_w4": (
        4,
        ROPE_KV_128_SIGNATURE,
        ROPE_KV_CONSTANT,
    ),
    "evoserve_gated_scatter_bf16": (1, GATED_SCATTER_SIGNATURE, ()),
    "evoserve_gated_scatter_w4_bf16": (4, GATED_SCATTER_SIGNATURE, ()),
    "evoserve_unstage_bf16": (1, UNSTAGE_SIGNATURE, ()),
    "evoserve_unstage_w4_bf16": (4, UNSTAGE_SIGNATURE, ()),
    "evoserve_unstage_inplace_bf16": (4, UNSTAGE_INPLACE_SIGNATURE, ()),
}


def compile(request):
    name = str(request.field("KERNEL"))
    warps, signature, constant = KERNELS[name]
    unit = cuda.Unit(
        source=request.package / "fused_attention.cu",
        standard="c++20",
    )
    cuda.cubin(
        request,
        unit,
        cuda.Kernel(
            name=name,
            warps=warps,
            signature=signature,
            pdl=True,
            constant=constant,
        ),
    )
