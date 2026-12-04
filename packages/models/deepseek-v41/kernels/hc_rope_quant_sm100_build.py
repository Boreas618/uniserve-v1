"""Build module for DeepSeek-V4.1 `sm_100a` HC, RoPE, and quant cubins."""

from evoserve_compile import cuda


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
            definitions={"EVOSERVE_KERNEL_HC_MIX_TCGEN05": 1},
        )
        signature = {
            "x_ptr": "*bf16",
            "fn_ptr": "*fp32",
            "partial_ptr": "*fp32",
            "tokens": "i64",
            "width": "i64",
            "chunk": "i64",
        }
        shared = 2 * 2 * (64 * 128 + 64 * 128) + 64
        # The model parameters it reads, which no kernel of a step writes: the
        # hyper-connection mixing weights.
        constant = ("fn_ptr",)
        cuda.cubin(
            request,
            unit,
            cuda.Kernel(
                kernel, 8, signature, shared=shared, pdl=True, constant=constant
            ),
        )
        return

    if kernel == "hc_reduce_rmsnorm_quant_sm100":
        swizzle_scales = (
            1 if bool(request.fields.get("swizzle_scales", False)) else 0
        )
        skip_x_out = 1 if bool(request.fields.get("skip_x_out", False)) else 0
        unit = cuda.Unit(
            source=source,
            standard="c++20",
            definitions={
                "EVOSERVE_KERNEL_HC_REDUCE_NORM_QUANT": 1,
                "EVOSERVE_SWIZZLE_SCALES": swizzle_scales,
                "EVOSERVE_SKIP_X_OUT": skip_x_out,
            },
        )
        signature = {
            "h_ptr": "*bf16",
            "weights_ptr": "*fp32",
            "gamma_ptr": "*bf16",
            "x_out_ptr": "*bf16",
            "codes_ptr": "*fp8e4nv",
            "scales_ptr": "*u8",
            "first": "i64",
            "eps": "fp32",
        }
        # The model parameters it reads, which no kernel of a step writes: the
        # RMSNorm gain.
        constant = ("gamma_ptr",)
        cuda.cubin(
            request,
            unit,
            cuda.Kernel(
                kernel, 10, signature, shared=0, pdl=True, constant=constant
            ),
        )
        return

    if kernel == "hc_post_from_f32_sm100":
        unit = cuda.Unit(
            source=source,
            standard="c++20",
            definitions={"EVOSERVE_KERNEL_HC_POST_F32": 1},
        )
        signature = {
            "f_ptr": "*fp32",
            "residual_ptr": "*bf16",
            "weights_ptr": "*fp32",
            "out_ptr": "*bf16",
            "dim": "i64",
        }
        cuda.cubin(
            request, unit, cuda.Kernel(kernel, 8, signature, shared=0, pdl=True)
        )
        return

    if kernel == "hc_post_bf16_sm100":
        unit = cuda.Unit(
            source=source,
            standard="c++20",
            definitions={"EVOSERVE_KERNEL_HC_POST_BF16": 1},
        )
        signature = {
            "f_ptr": "*bf16",
            "residual_ptr": "*bf16",
            "weights_ptr": "*fp32",
            "out_ptr": "*bf16",
            "dim": "i64",
        }
        cuda.cubin(
            request, unit, cuda.Kernel(kernel, 4, signature, shared=0, pdl=True)
        )
        return

    if kernel == "hc_post_reduce_norm_quant_sm100":
        swizzle_scales = (
            1 if bool(request.fields.get("swizzle_scales", False)) else 0
        )
        skip_x_out = 1 if bool(request.fields.get("skip_x_out", False)) else 0
        unit = cuda.Unit(
            source=source,
            standard="c++20",
            definitions={
                "EVOSERVE_KERNEL_HC_POST_REDUCE_NORM_QUANT": 1,
                "EVOSERVE_SWIZZLE_SCALES": swizzle_scales,
                "EVOSERVE_SKIP_X_OUT": skip_x_out,
            },
        )
        signature = {
            "f_ptr": "*bf16",
            "residual_ptr": "*bf16",
            "weights_ptr": "*fp32",
            "gamma_ptr": "*bf16",
            "h_out_ptr": "*bf16",
            "x_out_ptr": "*bf16",
            "codes_ptr": "*fp8e4nv",
            "scales_ptr": "*u8",
            "eps": "fp32",
        }
        # The model parameters it reads, which no kernel of a step writes: the
        # RMSNorm gain.
        constant = ("gamma_ptr",)
        cuda.cubin(
            request,
            unit,
            cuda.Kernel(
                kernel, 10, signature, shared=0, pdl=True, constant=constant
            ),
        )
        return

    if kernel == "hc_post_reduce_norm_quant_stream_sm100":
        swizzle_scales = (
            1 if bool(request.fields.get("swizzle_scales", False)) else 0
        )
        skip_x_out = 1 if bool(request.fields.get("skip_x_out", False)) else 0
        unit = cuda.Unit(
            source=source,
            standard="c++20",
            definitions={
                "EVOSERVE_KERNEL_HC_POST_REDUCE_NORM_QUANT_STREAM": 1,
                "EVOSERVE_SWIZZLE_SCALES": swizzle_scales,
                "EVOSERVE_SKIP_X_OUT": skip_x_out,
            },
        )
        signature = {
            "f_ptr": "*bf16",
            "residual_ptr": "*bf16",
            "weights_ptr": "*fp32",
            "gamma_ptr": "*bf16",
            "h_out_ptr": "*bf16",
            "x_out_ptr": "*bf16",
            "codes_ptr": "*fp8e4nv",
            "scales_ptr": "*u8",
            "eps": "fp32",
        }
        # The model parameters it reads, which no kernel of a step writes: the
        # RMSNorm gain.
        constant = ("gamma_ptr",)
        cuda.cubin(
            request,
            unit,
            cuda.Kernel(
                kernel, 5, signature, shared=0, pdl=True, constant=constant
            ),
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
                "EVOSERVE_KERNEL_ROPE_HEADS": 1,
                "EVOSERVE_DIM": dim,
                "EVOSERVE_ROPE": rope,
                "EVOSERVE_INVERSE": inverse,
                "EVOSERVE_YARN": yarn,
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
        # The model parameters it reads, which no kernel of a step writes: the
        # RoPE inverse frequencies.
        constant = ("freq_ptr",)
        cuda.cubin(
            request,
            unit,
            cuda.Kernel(
                kernel, 8, signature, shared=0, pdl=True, constant=constant
            ),
        )
        return

    if kernel == "rope_heads_inv_quant_sm100":
        yarn = 1 if bool(request.field("yarn")) else 0
        unit = cuda.Unit(
            source=source,
            standard="c++20",
            definitions={
                "EVOSERVE_KERNEL_ROPE_HEADS_INV_QUANT": 1,
                "EVOSERVE_YARN": yarn,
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
        # The model parameters it reads, which no kernel of a step writes: the
        # RoPE inverse frequencies.
        constant = ("freq_ptr",)
        cuda.cubin(
            request,
            unit,
            cuda.Kernel(
                kernel, 2, signature, shared=0, pdl=True, constant=constant
            ),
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
                "EVOSERVE_KERNEL_QUANTIZE": 1,
                "EVOSERVE_SWIZZLE_SCALES": swizzle_scales,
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
        swizzle_scales = (
            1 if bool(request.fields.get("swizzle_scales", False)) else 0
        )
        unit = cuda.Unit(
            source=source,
            standard="c++20",
            definitions={
                "EVOSERVE_KERNEL_SPLIT_Q_KV_NORM_COMMIT": 1,
                "EVOSERVE_YARN": yarn,
                "EVOSERVE_RATIO": ratio,
                "EVOSERVE_SWIZZLE_SCALES": swizzle_scales,
            },
        )
        signature = {
            "q_kv_ptr": "*bf16",
            "q_norm_ptr": "*bf16",
            "kv_norm_ptr": "*bf16",
            "positions_ptr": "*i32",
            "slots_ptr": "*i32",
            "freq_ptr": "*fp32",
            "proj_ptr": "*fp32",
            "qr_codes_ptr": "*fp8e4nv",
            "qr_scales_ptr": "*u8",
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
        # The model parameters it reads, which no kernel of a step writes: the
        # query and KV RMSNorm gains and the RoPE inverse frequencies.
        constant = ("q_norm_ptr", "kv_norm_ptr", "freq_ptr")
        cuda.cubin(
            request,
            unit,
            cuda.Kernel(
                kernel, 7, signature, shared=0, pdl=True, constant=constant
            ),
        )
        return

    if kernel == "rope_heads_index_sm100":
        yarn = 1 if bool(request.field("yarn")) else 0
        unit = cuda.Unit(
            source=source,
            standard="c++20",
            definitions={
                "EVOSERVE_KERNEL_ROPE_HEADS_INDEX": 1,
                "EVOSERVE_YARN": yarn,
            },
        )
        signature = {
            "x_ptr": "*bf16",
            "positions_ptr": "*i32",
            "freq_ptr": "*fp32",
            "codes_ptr": "*fp8e4nv",
            "scales_ptr": "*u8",
            "tokens": "i64",
            "factor": "fp32",
            "low": "fp32",
            "high": "fp32",
        }
        # The model parameters it reads, which no kernel of a step writes: the
        # RoPE inverse frequencies.
        constant = ("freq_ptr",)
        cuda.cubin(
            request,
            unit,
            cuda.Kernel(
                kernel, 8, signature, shared=0, pdl=True, constant=constant
            ),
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
                "EVOSERVE_KERNEL_SWIGLU_QUANT": 1,
                "EVOSERVE_SWIZZLE_SCALES": swizzle_scales,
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
                "EVOSERVE_KERNEL_ENGRAM_HASH": 1,
                "EVOSERVE_LAYERS": layers,
                "EVOSERVE_NGRAM": ngram,
                "EVOSERVE_HEADS": heads,
                "EVOSERVE_PER_TOKEN_HISTORY": per_token,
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
        # The model parameters it reads, which no kernel of a step writes: the
        # engram's vocabulary map and hash tables.
        constant = (
            "map_ptr",
            "multipliers_ptr",
            "primes_ptr",
            "starts_ptr",
        )
        cuda.cubin(
            request,
            unit,
            cuda.Kernel(
                kernel, 4, signature, shared=0, pdl=True, constant=constant
            ),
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
                "EVOSERVE_KERNEL_ENGRAM_LOOKUP": 1,
                "EVOSERVE_LAYERS": layers,
                "EVOSERVE_COLS": cols,
                "EVOSERVE_DIM": dim,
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
        # The model parameters it reads, which no kernel of a step writes: the
        # engram's embedding table and its scales.
        constant = ("table_ptr", "scale_ptr")
        cuda.cubin(
            request,
            unit,
            cuda.Kernel(
                kernel, 1, signature, shared=0, pdl=True, constant=constant
            ),
        )
        return

    if kernel == "engram_gate_sm100":
        hc = int(request.field("hc"))
        unit = cuda.Unit(
            source=source,
            standard="c++20",
            definitions={
                "EVOSERVE_KERNEL_ENGRAM_GATE": 1,
                "EVOSERVE_HC": hc,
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
        # The model parameters it reads, which no kernel of a step writes: the
        # gate's query and key RMSNorm gains.
        constant = ("q_weight_ptr", "k_weight_ptr")
        cuda.cubin(
            request,
            unit,
            cuda.Kernel(
                kernel, 10, signature, shared=0, pdl=True, constant=constant
            ),
        )
        return

    if kernel == "split_q_kv_norm_sm100":
        yarn = 1 if bool(request.field("yarn")) else 0
        swizzle_scales = (
            1 if bool(request.fields.get("swizzle_scales", False)) else 0
        )
        unit = cuda.Unit(
            source=source,
            standard="c++20",
            definitions={
                "EVOSERVE_KERNEL_SPLIT_Q_KV_NORM": 1,
                "EVOSERVE_YARN": yarn,
                "EVOSERVE_SWIZZLE_SCALES": swizzle_scales,
            },
        )
        signature = {
            "q_kv_ptr": "*bf16",
            "q_norm_ptr": "*bf16",
            "kv_norm_ptr": "*bf16",
            "positions_ptr": "*i32",
            "freq_ptr": "*fp32",
            "qr_codes_ptr": "*fp8e4nv",
            "qr_scales_ptr": "*u8",
            "key_codes_ptr": "*fp8e4nv",
            "key_scales_ptr": "*u8",
            "eps": "fp32",
            "factor": "fp32",
            "low": "fp32",
            "high": "fp32",
        }
        # The model parameters it reads, which no kernel of a step writes: the
        # query and KV RMSNorm gains and the RoPE inverse frequencies.
        constant = ("q_norm_ptr", "kv_norm_ptr", "freq_ptr")
        cuda.cubin(
            request,
            unit,
            cuda.Kernel(
                kernel, 7, signature, shared=0, pdl=True, constant=constant
            ),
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
                "EVOSERVE_KERNEL_COMPRESS": 1,
                "EVOSERVE_RATIO": ratio,
                "EVOSERVE_PROJ": proj,
                "EVOSERVE_YARN": yarn,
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
            "slots_ptr": "*i32",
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
        # The model parameters it reads, which no kernel of a step writes: the
        # compressor's RMSNorm gains and key projection and the RoPE inverse
        # frequencies.
        constant = ("norm_ptr", "wk_ptr", "k_norm_ptr", "freq_ptr")
        cuda.cubin(
            request,
            unit,
            cuda.Kernel(
                kernel, 8, signature, shared=0, pdl=True, constant=constant
            ),
        )
        return

    if kernel == "hc_embed_sm100":
        unit = cuda.Unit(
            source=source,
            standard="c++20",
            definitions={"EVOSERVE_KERNEL_HC_EMBED": 1},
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
