"""Build module for DeepSeek-V4.1 sm_100a PDL CUDA DSpark drafter kernels."""

from evoserve_compile import cuda

#: The pointer parameters holding model parameters, which no kernel of a step
#: writes, of the kernels that read them: the context KV's RMSNorm gains and
#: the RoPE inverse frequencies, and the Markov head's embedding and weight.
CONSTANT = {
    "dsv41_dspark_write_context_sm100": ("kv_norm_ptr", "freq_ptr"),
    "dsv41_dspark_write_context_all_sm100": (
        "kv_norm0_ptr",
        "kv_norm1_ptr",
        "kv_norm2_ptr",
        "freq_ptr",
    ),
    "dsv41_dspark_markov_argmax_gemv_sm100": (
        "markov_embed_ptr",
        "markov_weight_ptr",
    ),
}

KERNELS = {
    "dsv41_dspark_local_argmax": (
        8,
        {
            "local_base": "*fp32",
            "local_mk": "*fp32",
            "out_best": "*i32",
            "shard_stride": "i64",
            "valid_cols": "i64",
            "rank_base": "i64",
            "step": "i64",
            "drafts": "i64",
        },
    ),
    "dsv41_dspark_local_argmax_part": (
        8,
        {
            "local_base": "*fp32",
            "local_mk": "*fp32",
            "out_partial": "*i32",
            "shard_stride": "i64",
            "valid_cols": "i64",
            "rank_base": "i64",
            "step": "i64",
            "drafts": "i64",
            "parts": "i64",
        },
    ),
    "dsv41_local_argmax_f32": (
        8,
        {
            "local_logits": "*fp32",
            "out_best": "*i32",
            "shard_stride": "i64",
            "valid_cols": "i64",
            "rank_base": "i64",
        },
    ),
    "dsv41_local_argmax_f32_part": (
        8,
        {
            "local_logits": "*fp32",
            "out_partial": "*i32",
            "shard_stride": "i64",
            "valid_cols": "i64",
            "rank_base": "i64",
            "parts": "i64",
        },
    ),
    "dsv41_argmax_reduce_parts": (
        1,
        {
            "partial_best": "*i32",
            "out_best": "*i32",
            "parts": "i64",
        },
    ),
    "dsv41_dspark_reduce_argmax": (
        1,
        {
            "all_best": "*i32",
            "out_tok": "*u32",
            "rows": "i64",
            "ranks": "i64",
            "vocab": "i64",
        },
    ),
    "dsv41_stream_mean_cat_sm100": (
        4,
        {
            "h0_ptr": "*bf16",
            "h1_ptr": "*bf16",
            "h2_ptr": "*bf16",
            "out_ptr": "*bf16",
            "dim": "i64",
        },
    ),
    "dsv41_dspark_write_context_sm100": (
        2,
        {
            "kv_ptr": "*bf16",
            "kv_norm_ptr": "*bf16",
            "positions_ptr": "*i32",
            "freq_ptr": "*fp32",
            "slots_ptr": "*i32",
            "plane_ptr": "*bf16",
            "width": "i64",
            "page": "i64",
            "page_stride": "i64",
            "stage_off": "i64",
            "eps": "fp32",
        },
    ),
    "dsv41_dspark_build_block_sm100": (
        1,
        {
            "ids_ptr": "*u32",
            "positions_ptr": "*i32",
            "last_ptr": "*u32",
            "anchor_ids_ptr": "*u32",
            "anchor_pos_ptr": "*i32",
            "block_ids_ptr": "*u32",
            "block_pos_ptr": "*i32",
            "rows": "i64",
            "noise_id": "i64",
            "drafts": "i64",
        },
    ),
    "dsv41_dspark_pack_drafts_sm100": (
        1,
        {
            "d1_ptr": "*u32",
            "d2_ptr": "*u32",
            "last_ptr": "*u32",
            "carry_ptr": "*bf16",
            "rows": "i64",
            "hidden_bf16": "i64",
        },
    ),
    "dsv41_dspark_pop_draft_sm100": (
        1,
        {
            "carry_in_ptr": "*bf16",
            "out_token_ptr": "*u32",
            "carry_out_ptr": "*bf16",
            "rows": "i64",
            "hidden_bf16": "i64",
        },
    ),
    "dsv41_stream_mean_cat_quant_sm100": (
        4,
        {
            "h0_ptr": "*bf16",
            "h1_ptr": "*bf16",
            "h2_ptr": "*bf16",
            "codes_ptr": "*fp8e4nv",
            "scales_ptr": "*u8",
            "dim": "i64",
        },
    ),
    "dsv41_dspark_write_context_all_sm100": (
        2,
        {
            "kv0_ptr": "*bf16",
            "kv1_ptr": "*bf16",
            "kv2_ptr": "*bf16",
            "kv_norm0_ptr": "*bf16",
            "kv_norm1_ptr": "*bf16",
            "kv_norm2_ptr": "*bf16",
            "positions_ptr": "*i32",
            "freq_ptr": "*fp32",
            "slots_ptr": "*u32",
            "plane_ptr": "*bf16",
            "width": "i64",
            "page": "i64",
            "page_stride": "i64",
            "stage_stride": "i64",
            "eps": "fp32",
        },
    ),
    "dsv41_dspark_prepare_entries_sm100": (
        2,
        {
            "ids_ptr": "*u32",
            "positions_ptr": "*i32",
            "offsets_ptr": "*u32",
            "tables_ptr": "*u32",
            "chosen_ptr": "*u32",
            "commit_ptr": "*u32",
            "next_ids_ptr": "*u32",
            "last_idx_ptr": "*u32",
            "draft_slots_ptr": "*u32",
            "rows": "i64",
            "tokens": "i64",
            "vocab_cap": "i64",
            "max_pages": "i64",
            "page_size": "i64",
            "is_verify": "i64",
        },
    ),
    "dsv41_dspark_pack_proposal3_sm100": (
        1,
        {
            "d0_ptr": "*u32",
            "d1_ptr": "*u32",
            "d2_ptr": "*u32",
            "tokens_out_ptr": "*u32",
            "parents_out_ptr": "*i32",
            "rows": "i64",
            "vocab_cap": "i64",
        },
    ),
    "dsv41_dspark_markov_argmax_gemv_sm100": (
        8,
        {
            "markov_embed_ptr": "*bf16",
            "prev_ids_ptr": "*u32",
            "markov_weight_ptr": "*bf16",
            "local_base_ptr": "*fp32",
            "out_partial_ptr": "*i32",
            "rows": "i64",
            "shard_stride": "i64",
            "valid_cols": "i64",
            "rank_base": "i64",
            "step": "i64",
            "drafts": "i64",
            "vocab": "i64",
            "parts": "i64",
        },
    ),
}


def compile(request):
    name = str(request.field("KERNEL"))
    warps, base_signature = KERNELS[name]
    signature = dict(base_signature)
    if name in (
        "dsv41_dspark_write_context_sm100",
        "dsv41_dspark_write_context_all_sm100",
    ):
        slot_type = request.fields.get("SLOT_TYPE")
        if slot_type is not None:
            signature["slots_ptr"] = str(slot_type)
    definitions = {}
    if name == "dsv41_stream_mean_cat_quant_sm100":
        definitions["EVOSERVE_SWIZZLE_SCALES"] = (
            1 if bool(request.fields.get("SWIZZLE_SCALES", False)) else 0
        )
    unit = cuda.Unit(
        source=request.package / "dspark_cuda.cu",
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
            shared=0,
            pdl=True,
            constant=CONSTANT.get(name, ()),
        ),
    )
