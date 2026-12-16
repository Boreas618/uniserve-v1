"""Build module for DeepSeek-V4.1 `sm_100a` HC, RoPE, and quant cubins."""

from hlse_compile import cuda


def compile(request):
    """Compile the requested `hc_rope_quant_sm100.cu` kernel into cubin."""
    kernel = str(request.field("kernel"))
    source = request.package / "hc_rope_quant_sm100.cu"

    if kernel == "hc_mix_tcgen05_sm100":
        if not request.target.tensor_memory:
            raise SystemExit(
                f"hc_mix_tcgen05_sm100 requires a Blackwell target with "
                f"tcgen05 tensor memory, not {request.target.name}"
            )
        unit = cuda.Unit(
            source=source,
            standard="c++20",
            definitions={"HLSE_KERNEL_HC_MIX_TCGEN05": 1},
        )
        signature = {
            "x_ptr": "*bf16",
            "fn_ptr": "*fp32",
            "partial_ptr": "*fp32",
            "tokens": "i64",
            "width": "i64",
            "chunk": "i64",
        }
        shared = 2 * 2 * (128 * 128 + 64 * 128) + 64
        cuda.cubin(
            request,
            unit,
            cuda.Kernel(kernel, 8, signature, shared=shared, pdl=True),
        )
        return

    if kernel == "hc_reduce_rmsnorm_quant_sm100":
        if "scale_layout" in request.fields:
            scale_layout = int(request.field("scale_layout"))
        else:
            scale_layout = (
                1 if bool(request.fields.get("swizzle_scales", False)) else 0
            )
        skip_x_out = 1 if bool(request.fields.get("skip_x_out", False)) else 0
        split_weights = (
            1 if bool(request.fields.get("split_weights", False)) else 0
        )
        unit = cuda.Unit(
            source=source,
            standard="c++20",
            definitions={
                "HLSE_KERNEL_HC_REDUCE_NORM_QUANT": 1,
                "HLSE_SWIZZLE_SCALES": 1 if scale_layout == 1 else 0,
                "HLSE_SCALE_LAYOUT": scale_layout,
                "HLSE_SKIP_X_OUT": skip_x_out,
                "HLSE_SPLIT_WEIGHTS": split_weights,
            },
        )
        signature = {
            "h_ptr": "*bf16",
            "weights_ptr": "*fp32",
            "gamma_ptr": "*bf16",
            "x_out_ptr": "*bf16",
            "codes_ptr": "*fp8e4nv",
            "scales_ptr": "*u32" if scale_layout == 2 else "*u8",
            "first": "i64",
            "eps": "fp32",
        }
        cuda.cubin(
            request,
            unit,
            cuda.Kernel(kernel, 10, signature, shared=0, pdl=True),
        )
        return

    if kernel == "hc_post_from_f32_sm100":
        split_weights = (
            1 if bool(request.fields.get("split_weights", False)) else 0
        )
        unit = cuda.Unit(
            source=source,
            standard="c++20",
            definitions={
                "HLSE_KERNEL_HC_POST_F32": 1,
                "HLSE_SPLIT_WEIGHTS": split_weights,
            },
        )
        signature = {
            "f_ptr": "*fp32",
            "residual_ptr": "*bf16",
        }
        if split_weights:
            signature["post_ptr"] = "*fp32"
            signature["comb_ptr"] = "*fp32"
        else:
            signature["weights_ptr"] = "*fp32"
        signature.update({"out_ptr": "*bf16", "dim": "i64"})
        cuda.cubin(
            request, unit, cuda.Kernel(kernel, 8, signature, shared=0, pdl=True)
        )
        return

    if kernel == "hc_post_bf16_sm100":
        split_weights = (
            1 if bool(request.fields.get("split_weights", False)) else 0
        )
        unit = cuda.Unit(
            source=source,
            standard="c++20",
            definitions={
                "HLSE_KERNEL_HC_POST_BF16": 1,
                "HLSE_SPLIT_WEIGHTS": split_weights,
            },
        )
        signature = {
            "f_ptr": "*bf16",
            "residual_ptr": "*bf16",
        }
        if split_weights:
            signature["post_ptr"] = "*fp32"
            signature["comb_ptr"] = "*fp32"
        else:
            signature["weights_ptr"] = "*fp32"
        signature.update({"out_ptr": "*bf16", "dim": "i64"})
        cuda.cubin(
            request, unit, cuda.Kernel(kernel, 4, signature, shared=0, pdl=True)
        )
        return

    if kernel == "hc_post_reduce_norm_quant_sm100":
        swizzle_scales = (
            1 if bool(request.fields.get("swizzle_scales", False)) else 0
        )
        skip_x_out = 1 if bool(request.fields.get("skip_x_out", False)) else 0
        skip_h_out = 1 if bool(request.fields.get("skip_h_out", False)) else 0
        skip_quant = 1 if bool(request.fields.get("skip_quant", False)) else 0
        split_weights = (
            1 if bool(request.fields.get("split_weights", False)) else 0
        )
        add_f32 = 1 if bool(request.fields.get("add_f32", False)) else 0
        mega_stage = 1 if bool(request.fields.get("mega_stage", False)) else 0
        unit = cuda.Unit(
            source=source,
            standard="c++20",
            definitions={
                "HLSE_KERNEL_HC_POST_REDUCE_NORM_QUANT": 1,
                "HLSE_SWIZZLE_SCALES": swizzle_scales,
                "HLSE_SKIP_X_OUT": skip_x_out,
                "HLSE_SKIP_H_OUT": skip_h_out,
                "HLSE_SKIP_QUANT": skip_quant,
                "HLSE_SPLIT_WEIGHTS": split_weights,
                "HLSE_ADD_F32": add_f32,
                "HLSE_MEGA_STAGE": mega_stage,
            },
        )
        signature = {"f_ptr": "*bf16"}
        if add_f32:
            signature["add_f32_ptr"] = "*fp32"
        signature["residual_ptr"] = "*bf16"
        if split_weights:
            signature["pre_ptr"] = "*fp32"
            signature["post_ptr"] = "*fp32"
            signature["comb_ptr"] = "*fp32"
        else:
            signature["weights_ptr"] = "*fp32"
        signature["gamma_ptr"] = "*bf16"
        if not skip_h_out:
            signature["h_out_ptr"] = "*bf16"
        signature["x_out_ptr"] = "*bf16"
        if mega_stage:
            signature.update(
                {
                    "sym_unicast": "*u8",
                    "live_ptr": "*u32",
                    "input_token_bytes": "i64",
                    "input_sf_bytes": "i64",
                    "shared_l1_sf_bytes": "i64",
                    "shared_sf_tokens": "i64",
                    "block_m": "i64",
                    "sf_block_m": "i64",
                    "eps": "fp32",
                }
            )
        elif skip_quant:
            signature["eps"] = "fp32"
        else:
            signature.update(
                {
                    "codes_ptr": "*fp8e4nv",
                    "scales_ptr": "*u8",
                    "eps": "fp32",
                }
            )
        cuda.cubin(
            request,
            unit,
            cuda.Kernel(kernel, 10, signature, shared=0, pdl=True),
        )
        return

    if kernel == "hc_post_reduce_norm_quant_cluster_sm100":
        cluster = int(request.fields.get("cluster", 2))
        if cluster not in (2, 4):
            raise SystemExit(
                "hc_post_reduce_norm_quant_cluster_sm100 requires cluster in "
                f"(2, 4), got {cluster}"
            )
        swizzle_scales = (
            1 if bool(request.fields.get("swizzle_scales", False)) else 0
        )
        skip_x_out = 1 if bool(request.fields.get("skip_x_out", False)) else 0
        skip_h_out = 1 if bool(request.fields.get("skip_h_out", False)) else 0
        skip_quant = 1 if bool(request.fields.get("skip_quant", False)) else 0
        split_weights = (
            1 if bool(request.fields.get("split_weights", False)) else 0
        )
        add_f32 = 1 if bool(request.fields.get("add_f32", False)) else 0
        mega_stage = 1 if bool(request.fields.get("mega_stage", False)) else 0
        unit = cuda.Unit(
            source=source,
            standard="c++20",
            definitions={
                "HLSE_KERNEL_HC_POST_REDUCE_NORM_QUANT_CLUSTER": 1,
                "HLSE_CLUSTER": cluster,
                "HLSE_SWIZZLE_SCALES": swizzle_scales,
                "HLSE_SKIP_X_OUT": skip_x_out,
                "HLSE_SKIP_H_OUT": skip_h_out,
                "HLSE_SKIP_QUANT": skip_quant,
                "HLSE_SPLIT_WEIGHTS": split_weights,
                "HLSE_ADD_F32": add_f32,
                "HLSE_MEGA_STAGE": mega_stage,
            },
        )
        signature = {"f_ptr": "*bf16"}
        if add_f32:
            signature["add_f32_ptr"] = "*fp32"
        signature["residual_ptr"] = "*bf16"
        if split_weights:
            signature["pre_ptr"] = "*fp32"
            signature["post_ptr"] = "*fp32"
            signature["comb_ptr"] = "*fp32"
        else:
            signature["weights_ptr"] = "*fp32"
        signature["gamma_ptr"] = "*bf16"
        if not skip_h_out:
            signature["h_out_ptr"] = "*bf16"
        signature["x_out_ptr"] = "*bf16"
        if mega_stage:
            signature.update(
                {
                    "sym_unicast": "*u8",
                    "live_ptr": "*u32",
                    "input_token_bytes": "i64",
                    "input_sf_bytes": "i64",
                    "shared_l1_sf_bytes": "i64",
                    "shared_sf_tokens": "i64",
                    "block_m": "i64",
                    "sf_block_m": "i64",
                    "eps": "fp32",
                }
            )
        elif skip_quant:
            signature["eps"] = "fp32"
        else:
            signature.update(
                {
                    "codes_ptr": "*fp8e4nv",
                    "scales_ptr": "*u8",
                    "eps": "fp32",
                }
            )
        cuda.cubin(
            request,
            unit,
            cuda.Kernel(
                kernel,
                20 // cluster,
                signature,
                shared=0,
                pdl=True,
                num_ctas=cluster,
            ),
        )
        return

    if kernel == "hc_post_reduce_norm_quant_stream_sm100":
        swizzle_scales = (
            1 if bool(request.fields.get("swizzle_scales", False)) else 0
        )
        skip_x_out = 1 if bool(request.fields.get("skip_x_out", False)) else 0
        skip_h_out = 1 if bool(request.fields.get("skip_h_out", False)) else 0
        skip_quant = 1 if bool(request.fields.get("skip_quant", False)) else 0
        split_weights = (
            1 if bool(request.fields.get("split_weights", False)) else 0
        )
        add_f32 = 1 if bool(request.fields.get("add_f32", False)) else 0
        mega_stage = 1 if bool(request.fields.get("mega_stage", False)) else 0
        unit = cuda.Unit(
            source=source,
            standard="c++20",
            definitions={
                "HLSE_KERNEL_HC_POST_REDUCE_NORM_QUANT_STREAM": 1,
                "HLSE_SWIZZLE_SCALES": swizzle_scales,
                "HLSE_SKIP_X_OUT": skip_x_out,
                "HLSE_SKIP_H_OUT": skip_h_out,
                "HLSE_SKIP_QUANT": skip_quant,
                "HLSE_SPLIT_WEIGHTS": split_weights,
                "HLSE_ADD_F32": add_f32,
                "HLSE_MEGA_STAGE": mega_stage,
            },
        )
        signature = {"f_ptr": "*bf16"}
        if add_f32:
            signature["add_f32_ptr"] = "*fp32"
        signature["residual_ptr"] = "*bf16"
        if split_weights:
            signature["pre_ptr"] = "*fp32"
            signature["post_ptr"] = "*fp32"
            signature["comb_ptr"] = "*fp32"
        else:
            signature["weights_ptr"] = "*fp32"
        signature["gamma_ptr"] = "*bf16"
        if not skip_h_out:
            signature["h_out_ptr"] = "*bf16"
        signature["x_out_ptr"] = "*bf16"
        if mega_stage:
            signature.update(
                {
                    "sym_unicast": "*u8",
                    "live_ptr": "*u32",
                    "input_token_bytes": "i64",
                    "input_sf_bytes": "i64",
                    "shared_l1_sf_bytes": "i64",
                    "shared_sf_tokens": "i64",
                    "block_m": "i64",
                    "sf_block_m": "i64",
                    "eps": "fp32",
                }
            )
        elif skip_quant:
            signature["eps"] = "fp32"
        else:
            signature.update(
                {
                    "codes_ptr": "*fp8e4nv",
                    "scales_ptr": "*u8",
                    "eps": "fp32",
                }
            )
        cuda.cubin(
            request,
            unit,
            cuda.Kernel(kernel, 5, signature, shared=0, pdl=True),
        )
        return

    if kernel == "rope_heads_sm100":
        dim = int(request.field("dim"))
        rope = int(request.field("rope"))
        inverse = 1 if bool(request.field("inverse")) else 0
        yarn = 1 if bool(request.field("yarn")) else 0
        unit = cuda.Unit(
            source=source,
            standard="c++20",
            definitions={
                "HLSE_KERNEL_ROPE_HEADS": 1,
                "HLSE_DIM": dim,
                "HLSE_ROPE": rope,
                "HLSE_INVERSE": inverse,
                "HLSE_YARN": yarn,
            },
        )
        signature = {
            "x_ptr": "*bf16",
            "positions_ptr": "*i32",
            "freq_ptr": "*fp32",
            "heads": "i64",
            "factor": "fp32",
            "low": "fp32",
            "high": "fp32",
        }
        cuda.cubin(
            request,
            unit,
            cuda.Kernel(kernel, 8, signature, shared=0, pdl=True),
        )
        return

    if kernel == "rope_heads_inv_quant_sm100":
        yarn = 1 if bool(request.field("yarn")) else 0
        unit = cuda.Unit(
            source=source,
            standard="c++20",
            definitions={
                "HLSE_KERNEL_ROPE_HEADS_INV_QUANT": 1,
                "HLSE_YARN": yarn,
            },
        )
        signature = {
            "x_ptr": "*bf16",
            "positions_ptr": "*i32",
            "freq_ptr": "*fp32",
            "codes_ptr": "*fp8e4nv",
            "scales_ptr": "*u8",
            "heads": "i64",
            "factor": "fp32",
            "low": "fp32",
            "high": "fp32",
        }
        cuda.cubin(
            request,
            unit,
            cuda.Kernel(kernel, 2, signature, shared=0, pdl=True),
        )
        return

    if kernel == "quantize_sm100":
        swizzle_scales = (
            1 if bool(request.fields.get("swizzle_scales", False)) else 0
        )
        unit = cuda.Unit(
            source=source,
            standard="c++20",
            definitions={
                "HLSE_KERNEL_QUANTIZE": 1,
                "HLSE_SWIZZLE_SCALES": swizzle_scales,
            },
        )
        signature = {
            "x_ptr": "*bf16",
            "codes_ptr": "*fp8e4nv",
            "scales_ptr": "*u8",
            "rows": "i64",
            "width": "i64",
        }
        cuda.cubin(
            request, unit, cuda.Kernel(kernel, 8, signature, shared=0, pdl=True)
        )
        return

    if kernel == "split_q_kv_norm_commit_sm100":
        yarn = 1 if bool(request.field("yarn")) else 0
        ratio = int(request.field("ratio"))
        if "scale_layout" in request.fields:
            scale_layout = int(request.field("scale_layout"))
        else:
            scale_layout = (
                1 if bool(request.fields.get("swizzle_scales", False)) else 0
            )
        after_query = 1 if bool(request.fields.get("after_query", False)) else 0
        unit = cuda.Unit(
            source=source,
            standard="c++20",
            definitions={
                "HLSE_KERNEL_SPLIT_Q_KV_NORM_COMMIT": 1,
                "HLSE_YARN": yarn,
                "HLSE_RATIO": ratio,
                "HLSE_SCALE_LAYOUT": scale_layout,
                "HLSE_AFTER_QUERY": after_query,
            },
        )
        # The variant launched after the fused q-norm `wq_b` (block_linear
        # op 14) reads its inputs before its wait: `wq_b`'s release after its
        # wait is verified on its own module's unit.
        predecessors = (
            [
                cuda.Unit(
                    source=request.package / "block_linear_sm100.cu",
                    standard="c++20",
                )
            ]
            if after_query
            else []
        )
        signature = {
            "q_kv_ptr": "*bf16",
            "q_norm_ptr": "*bf16",
            "kv_norm_ptr": "*bf16",
            "positions_ptr": "*i32",
            "slots_ptr": "*i64",
            "freq_ptr": "*fp32",
            "proj_ptr": "*fp32",
            "qr_codes_ptr": "*fp8e4nv",
            "qr_scales_ptr": "*u32" if scale_layout == 2 else "*u8",
            "win_plane_ptr": "*bf16",
            "pool_kv_plane_ptr": "*bf16",
            "pool_sc_plane_ptr": "*bf16",
            "width": "i64",
            "page_size": "i64",
            "page_stride": "i64",
            "window_off": "i64",
            "eps": "fp32",
            "factor": "fp32",
            "low": "fp32",
            "high": "fp32",
        }
        cuda.cubin(
            request,
            unit,
            cuda.Kernel(kernel, 7, signature, shared=0, pdl=True),
            predecessors,
        )
        return

    if kernel == "rope_heads_index_sm100":
        yarn = 1 if bool(request.field("yarn")) else 0
        x_stride = int(request.fields.get("x_stride", 4096))
        x_offset = int(request.fields.get("x_offset", 0))
        pack_fp4 = 1 if bool(request.fields.get("pack_fp4", False)) else 0
        unit = cuda.Unit(
            source=source,
            standard="c++20",
            definitions={
                "HLSE_KERNEL_ROPE_HEADS_INDEX": 1,
                "HLSE_YARN": yarn,
                "HLSE_X_STRIDE": x_stride,
                "HLSE_X_OFFSET": x_offset,
                "HLSE_PACK_FP4": pack_fp4,
            },
        )
        signature = {
            "x_ptr": "*bf16",
            "positions_ptr": "*i32",
            "freq_ptr": "*fp32",
            "codes_ptr": "*u8" if pack_fp4 else "*fp8e4nv",
            "scales_ptr": "*u8",
            "tokens": "i64",
            "factor": "fp32",
            "low": "fp32",
            "high": "fp32",
        }
        cuda.cubin(
            request,
            unit,
            cuda.Kernel(kernel, 8, signature, shared=0, pdl=True),
        )
        return

    if kernel == "swiglu_quant_sm100":
        swizzle_scales = (
            1 if bool(request.fields.get("swizzle_scales", False)) else 0
        )
        unit = cuda.Unit(
            source=source,
            standard="c++20",
            definitions={
                "HLSE_KERNEL_SWIGLU_QUANT": 1,
                "HLSE_SWIZZLE_SCALES": swizzle_scales,
            },
        )
        signature = {
            "x_ptr": "*bf16",
            "codes_ptr": "*fp8e4nv",
            "scales_ptr": "*u8",
            "tokens": "i64",
            "width": "i64",
            "limit": "fp32",
        }
        cuda.cubin(
            request, unit, cuda.Kernel(kernel, 8, signature, shared=0, pdl=True)
        )
        return

    if kernel == "engram_hash_sm100":
        layers = int(request.field("layers"))
        ngram = int(request.field("ngram"))
        heads = int(request.field("heads"))
        per_token = 1 if bool(request.field("per_token_history")) else 0
        unit = cuda.Unit(
            source=source,
            standard="c++20",
            definitions={
                "HLSE_KERNEL_ENGRAM_HASH": 1,
                "HLSE_LAYERS": layers,
                "HLSE_NGRAM": ngram,
                "HLSE_HEADS": heads,
                "HLSE_PER_TOKEN_HISTORY": per_token,
            },
        )
        signature = {
            "ids_ptr": "*u32",
            "positions_ptr": "*i32",
            "offsets_ptr": "*u32",
            "history_ptr": "*u32",
            "map_ptr": "*i32",
            "multipliers_ptr": "*u32",
            "primes_ptr": "*i32",
            "starts_ptr": "*i32",
            "out_ptr": "*i32",
            "requests": "i64",
            "tokens": "i64",
            "vocabulary": "i64",
        }
        cuda.cubin(
            request,
            unit,
            cuda.Kernel(kernel, 4, signature, shared=0, pdl=True),
        )
        return

    if kernel == "engram_lookup_sm100":
        layers = int(request.field("layers"))
        cols = int(request.field("cols"))
        dim = int(request.field("dim"))
        unit = cuda.Unit(
            source=source,
            standard="c++20",
            definitions={
                "HLSE_KERNEL_ENGRAM_LOOKUP": 1,
                "HLSE_LAYERS": layers,
                "HLSE_COLS": cols,
                "HLSE_DIM": dim,
            },
        )
        signature = {
            "hashes_ptr": "*i32",
            "table_ptr": "*fp8e4nv",
            "scale_ptr": "*u8",
            "out_ptr": "*bf16",
            "layer": "i64",
            "first": "i64",
            "rows": "i64",
        }
        cuda.cubin(
            request,
            unit,
            cuda.Kernel(kernel, 1, signature, shared=0, pdl=True),
        )
        return

    if kernel == "engram_gate_sm100":
        hc = int(request.field("hc"))
        unit = cuda.Unit(
            source=source,
            standard="c++20",
            definitions={
                "HLSE_KERNEL_ENGRAM_GATE": 1,
                "HLSE_HC": hc,
            },
        )
        signature = {
            "h_ptr": "*bf16",
            "kv_ptr": "*bf16",
            "q_weight_ptr": "*bf16",
            "k_weight_ptr": "*bf16",
            "out_ptr": "*bf16",
            "eps": "fp32",
        }
        cuda.cubin(
            request,
            unit,
            cuda.Kernel(kernel, 10, signature, shared=0, pdl=True),
        )
        return

    if kernel == "split_q_kv_norm_sm100":
        yarn = 1 if bool(request.field("yarn")) else 0
        if "scale_layout" in request.fields:
            scale_layout = int(request.field("scale_layout"))
        else:
            scale_layout = (
                1 if bool(request.fields.get("swizzle_scales", False)) else 0
            )
        unit = cuda.Unit(
            source=source,
            standard="c++20",
            definitions={
                "HLSE_KERNEL_SPLIT_Q_KV_NORM": 1,
                "HLSE_YARN": yarn,
                "HLSE_SCALE_LAYOUT": scale_layout,
            },
        )
        signature = {
            "q_kv_ptr": "*bf16",
            "q_norm_ptr": "*bf16",
            "kv_norm_ptr": "*bf16",
            "positions_ptr": "*i32",
            "freq_ptr": "*fp32",
            "qr_codes_ptr": "*fp8e4nv",
            "qr_scales_ptr": "*u32" if scale_layout == 2 else "*u8",
            "key_codes_ptr": "*fp8e4nv",
            "key_scales_ptr": "*u8",
            "eps": "fp32",
            "factor": "fp32",
            "low": "fp32",
            "high": "fp32",
        }
        cuda.cubin(
            request,
            unit,
            cuda.Kernel(kernel, 7, signature, shared=0, pdl=True),
        )
        return

    if kernel == "compress_sm100":
        ratio = int(request.field("ratio"))
        proj = int(request.field("proj"))
        yarn = 1 if bool(request.field("yarn")) else 0
        unit = cuda.Unit(
            source=source,
            standard="c++20",
            definitions={
                "HLSE_KERNEL_COMPRESS": 1,
                "HLSE_RATIO": ratio,
                "HLSE_PROJ": proj,
                "HLSE_YARN": yarn,
            },
        )
        signature = {
            "proj_ptr": "*fp32",
            "norm_ptr": "*bf16",
            "wk_ptr": "*bf16",
            "k_norm_ptr": "*bf16",
            "freq_ptr": "*fp32",
            "src_plane_ptr": "*bf16",
            "pool_kv_plane_ptr": "*bf16",
            "pool_sc_plane_ptr": "*bf16",
            "tables_ptr": "*i32",
            "slots_ptr": "*i64",
            "positions_ptr": "*i32",
            "offsets_ptr": "*i32",
            "requests": "i64",
            "tokens": "i64",
            "width": "i64",
            "pitch": "i64",
            "page_size": "i64",
            "page_stride": "i64",
            "entry_off": "i64",
            "key_off": "i64",
            "eps": "fp32",
            "factor": "fp32",
            "low": "fp32",
            "high": "fp32",
        }
        cuda.cubin(
            request,
            unit,
            cuda.Kernel(kernel, 8, signature, shared=0, pdl=True),
        )
        return

    if kernel == "hc_embed_sm100":
        unit = cuda.Unit(
            source=source,
            standard="c++20",
            definitions={"HLSE_KERNEL_HC_EMBED": 1},
        )
        signature = {
            "ids_ptr": "*u32",
            "table_ptr": "*bf16",
            "out_ptr": "*bf16",
            "dim": "i64",
            "rows": "i64",
        }
        cuda.cubin(
            request, unit, cuda.Kernel(kernel, 8, signature, shared=0, pdl=True)
        )
        return

    raise SystemExit(f"unknown hc_rope_quant_sm100 kernel {kernel!r}")
