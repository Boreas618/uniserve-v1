"""Build module for fused BF16/FP8 attention pre- and post-processing kernels.

Source: `fused_attention.cu`. One kernel per module: `KERNEL` selects the
entrypoint, and optional `ROPE_MODE` / `CENTRED` fields specialize the
128-dim kernels at compile time.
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
    "span_mul": "u32",
    "span_shift": "u32",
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
    "tokens": "i32",
    "q_heads": "i32",
    "pairs": "i32",
    "page": "i32",
    "page_mul": "u32",
    "page_shift": "u32",
    "span": "i32",
    "span_mul": "u32",
    "span_shift": "u32",
    "rope_mode": "i32",
    "centred": "i32",
    "eps": "fp32",
}

ROPE_KV_128_OWNED_SIGNATURE = {
    **ROPE_KV_128_SIGNATURE,
    "tables": "*u32",
    "writable": "*u32",
    "offsets": "*u32",
    "lengths": "*u32",
    "table_rows": "i32",
    "table_width": "i64",
}

ROPE_KV_WRITE_MULTI_128_SIGNATURE = {
    "kv": "*bf16",
    "k_weights": "*u8",
    "cos": "*fp32",
    "sin": "*fp32",
    **{
        key: dtype
        for i in range(8)
        for key, dtype in (
            (f"kc{i}", "*u8"),
            (f"vc{i}", "*u8"),
            (f"kw{i}", "*u8"),
            (f"vw{i}", "*u8"),
            (f"ks{i}", "*fp32"),
            (f"vs{i}", "*fp32"),
            (f"sl{i}", "*u32"),
        )
    },
    "kv_token_stride": "i64",
    "cache_page_stride": "i64",
    "cache_pos_stride": "i64",
    "cache_head_stride": "i64",
    "num_pages": "i64",
    "tokens": "i32",
    "kv_heads": "i32",
    "kvh_mul": "u32",
    "kvh_shift": "u32",
    "pairs": "i32",
    "page": "i32",
    "page_mul": "u32",
    "page_shift": "u32",
    "rope_mode": "i32",
    "centred": "i32",
    "eps": "fp32",
}

ROPE_KV_WRITE_MULTI_CONSTANT = ("k_weights",)

UNSTAGE_SIGNATURE = {
    "attended": "*bf16",
    "queries": "*u32",
    "out": "*bf16",
    "src_row_stride": "i64",
    "dst_row_stride": "i64",
    "width": "i32",
    "span": "i32",
    "span_mul": "u32",
    "span_shift": "u32",
}

UNSTAGE_INPLACE_SIGNATURE = {
    "out": "*bf16",
    "queries": "*u32",
    "row_stride": "i64",
    "width": "i32",
    "span": "i32",
}

_ROPE_128_BASES = (
    "f32w_fp8kv_fp8q",
    "f32w_fp8kv",
    "f32w_bf16kv",
    "bf16w_fp8kv_fp8q",
    "bf16w_fp8kv",
    "bf16w_bf16kv",
)

_ROPE_WRITE_MULTI_128_BASES = (
    "f32w_fp8kv",
    "f32w_bf16kv",
    "bf16w_fp8kv",
    "bf16w_bf16kv",
)

#: Each kernel's warps, signature and constant pointer parameters.
KERNELS = {
    "evoserve_rope_kv_stage_bf16": (1, ROPE_KV_SIGNATURE, ROPE_KV_CONSTANT),
    "evoserve_rope_kv_stage_256_bf16": (1, ROPE_KV_SIGNATURE, ROPE_KV_CONSTANT),
    "evoserve_rope_kv_stage_256_w4_bf16": (
        4,
        ROPE_KV_SIGNATURE,
        ROPE_KV_CONSTANT,
    ),
    **{
        f"evoserve_rope_kv_stage_128_{base}": (
            1,
            ROPE_KV_128_SIGNATURE,
            ROPE_KV_CONSTANT,
        )
        for base in _ROPE_128_BASES
    },
    **{
        f"evoserve_rope_kv_stage_128_{base}_w4": (
            4,
            ROPE_KV_128_SIGNATURE,
            ROPE_KV_CONSTANT,
        )
        for base in _ROPE_128_BASES
    },
    **{
        f"evoserve_rope_kv_stage_128_{base}_v16_w4": (
            4,
            ROPE_KV_128_SIGNATURE,
            ROPE_KV_CONSTANT,
        )
        for base in _ROPE_128_BASES
    },
    **{
        f"evoserve_rope_kv_stage_128_owned_{base}": (
            1,
            ROPE_KV_128_OWNED_SIGNATURE,
            ROPE_KV_CONSTANT,
        )
        for base in _ROPE_128_BASES
    },
    **{
        f"evoserve_rope_kv_stage_128_owned_{base}_w4": (
            4,
            ROPE_KV_128_OWNED_SIGNATURE,
            ROPE_KV_CONSTANT,
        )
        for base in _ROPE_128_BASES
    },
    **{
        f"evoserve_rope_kv_stage_128_owned_{base}_v16_w4": (
            4,
            ROPE_KV_128_OWNED_SIGNATURE,
            ROPE_KV_CONSTANT,
        )
        for base in _ROPE_128_BASES
    },
    **{
        f"evoserve_rope_kv_write_multi_128_{base}": (
            1,
            ROPE_KV_WRITE_MULTI_128_SIGNATURE,
            ROPE_KV_WRITE_MULTI_CONSTANT,
        )
        for base in _ROPE_WRITE_MULTI_128_BASES
    },
    **{
        f"evoserve_rope_kv_write_multi_128_{base}_w4": (
            4,
            ROPE_KV_WRITE_MULTI_128_SIGNATURE,
            ROPE_KV_WRITE_MULTI_CONSTANT,
        )
        for base in _ROPE_WRITE_MULTI_128_BASES
    },
    **{
        f"evoserve_rope_kv_write_multi_128_{base}_v16_w4": (
            4,
            ROPE_KV_WRITE_MULTI_128_SIGNATURE,
            ROPE_KV_WRITE_MULTI_CONSTANT,
        )
        for base in _ROPE_WRITE_MULTI_128_BASES
    },
    "evoserve_gated_scatter_bf16": (1, GATED_SCATTER_SIGNATURE, ()),
    "evoserve_gated_scatter_w4_bf16": (4, GATED_SCATTER_SIGNATURE, ()),
    "evoserve_unstage_bf16": (1, UNSTAGE_SIGNATURE, ()),
    "evoserve_unstage_w4_bf16": (4, UNSTAGE_SIGNATURE, ()),
    "evoserve_unstage_inplace_bf16": (4, UNSTAGE_INPLACE_SIGNATURE, ()),
}


def compile(request):
    name = str(request.field("KERNEL"))
    warps, signature, constant = KERNELS[name]
    definitions = {}
    if "ROPE_MODE" in request.fields:
        definitions["EVOSERVE_ROPE_MODE"] = int(request.fields["ROPE_MODE"])
    if "CENTRED" in request.fields:
        definitions["EVOSERVE_CENTRED"] = int(request.fields["CENTRED"])
    unit = cuda.Unit(
        source=request.package / "fused_attention.cu",
        standard="c++20",
        definitions=definitions,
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
