"""Build module for DeepSeek-V4.1 `sm_100a` HC, RoPE, and quant cubins."""

from evoserve_compile import cuda


def compile(request):
    """Compile the requested `hc_rope_quant_sm100.cu` kernel into cubin."""
    kernel = str(request.field("kernel"))
    source = request.package / "hc_rope_quant_sm100.cu"

    if kernel == "hc_mix_sm100":
        bt = int(request.field("bt"))
        unit = cuda.Unit(
            source=source,
            standard="c++20",
            definitions={
                "EVOSERVE_KERNEL_HC_MIX": 1,
                "EVOSERVE_BT": bt,
            },
        )
        signature = {
            "x_ptr": "*bf16",
            "fn_ptr": "*fp32",
            "partial_ptr": "*fp32",
            "tokens": "i64",
            "width": "i64",
            "chunk": "i64",
        }
        cuda.cubin(request, unit, cuda.Kernel(kernel, 8, signature, shared=0))
        return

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
        cuda.cubin(
            request, unit, cuda.Kernel(kernel, 8, signature, shared=shared)
        )
        return

    if kernel == "hc_mix_tcgen05_bf16w_sm100":
        if not request.target.tensor_memory:
            raise SystemExit(
                f"hc_mix_tcgen05_bf16w_sm100 requires a Blackwell target with "
                f"tcgen05 tensor memory, not {request.target.name}"
            )
        unit = cuda.Unit(
            source=source,
            standard="c++20",
            definitions={"EVOSERVE_KERNEL_HC_MIX_TCGEN05_BF16W": 1},
        )
        signature = {
            "x_ptr": "*bf16",
            "fn_ptr": "*bf16",
            "partial_ptr": "*fp32",
            "tokens": "i64",
            "width": "i64",
            "chunk": "i64",
        }
        shared = 2 * 2 * (64 * 128 + 32 * 128) + 64
        cuda.cubin(
            request, unit, cuda.Kernel(kernel, 8, signature, shared=shared)
        )
        return

    if kernel == "hc_mix_weights_sm100":
        unit = cuda.Unit(
            source=source,
            standard="c++20",
            definitions={"EVOSERVE_KERNEL_HC_MIX_WEIGHTS": 1},
        )
        signature = {
            "partial_ptr": "*fp32",
            "scale_ptr": "*fp32",
            "base_ptr": "*fp32",
            "out_ptr": "*fp32",
            "tokens": "i64",
            "width": "i64",
            "runs": "i64",
            "iterations": "i64",
            "norm_eps": "fp32",
            "eps": "fp32",
        }
        cuda.cubin(request, unit, cuda.Kernel(kernel, 8, signature, shared=0))
        return

    if kernel == "hc_reduce_rmsnorm_quant_sm100":
        unit = cuda.Unit(
            source=source,
            standard="c++20",
            definitions={"EVOSERVE_KERNEL_HC_REDUCE_NORM_QUANT": 1},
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
        cuda.cubin(request, unit, cuda.Kernel(kernel, 10, signature, shared=0))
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
        cuda.cubin(request, unit, cuda.Kernel(kernel, 8, signature, shared=0))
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
        cuda.cubin(request, unit, cuda.Kernel(kernel, 4, signature, shared=0))
        return

    if kernel == "hc_post_reduce_norm_quant_sm100":
        unit = cuda.Unit(
            source=source,
            standard="c++20",
            definitions={"EVOSERVE_KERNEL_HC_POST_REDUCE_NORM_QUANT": 1},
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
        cuda.cubin(request, unit, cuda.Kernel(kernel, 10, signature, shared=0))
        return

    if kernel == "hc_post_reduce_norm_quant_stream_sm100":
        unit = cuda.Unit(
            source=source,
            standard="c++20",
            definitions={"EVOSERVE_KERNEL_HC_POST_REDUCE_NORM_QUANT_STREAM": 1},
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
        cuda.cubin(request, unit, cuda.Kernel(kernel, 5, signature, shared=0))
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
        cuda.cubin(request, unit, cuda.Kernel(kernel, 8, signature, shared=0))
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
        cuda.cubin(request, unit, cuda.Kernel(kernel, 2, signature, shared=0))
        return

    if kernel == "quantize_sm100":
        unit = cuda.Unit(
            source=source,
            standard="c++20",
            definitions={"EVOSERVE_KERNEL_QUANTIZE": 1},
        )
        signature = {
            "x_ptr": "*bf16",
            "codes_ptr": "*fp8e4nv",
            "scales_ptr": "*u8",
            "rows": "i64",
            "width": "i64",
        }
        cuda.cubin(request, unit, cuda.Kernel(kernel, 8, signature, shared=0))
        return

    if kernel == "split_q_kv_norm_commit_sm100":
        yarn = 1 if bool(request.field("yarn")) else 0
        ratio = int(request.field("ratio"))
        unit = cuda.Unit(
            source=source,
            standard="c++20",
            definitions={
                "EVOSERVE_KERNEL_SPLIT_Q_KV_NORM_COMMIT": 1,
                "EVOSERVE_YARN": yarn,
                "EVOSERVE_RATIO": ratio,
            },
        )
        signature = {
            "q_kv_ptr": "*bf16",
            "q_norm_ptr": "*bf16",
            "kv_norm_ptr": "*bf16",
            "positions_ptr": "*i32",
            "offsets_ptr": "*i32",
            "slots_ptr": "*i32",
            "tables_ptr": "*i32",
            "freq_ptr": "*fp32",
            "proj_ptr": "*fp32",
            "qr_codes_ptr": "*fp8e4nv",
            "qr_scales_ptr": "*u8",
            "win_plane_ptr": "*bf16",
            "pool_kv_plane_ptr": "*bf16",
            "pool_sc_plane_ptr": "*bf16",
            "requests": "i64",
            "width": "i64",
            "pitch": "i64",
            "page_size": "i64",
            "page_stride": "i64",
            "window_off": "i64",
            "eps": "fp32",
            "factor": "fp32",
            "low": "fp32",
            "high": "fp32",
        }
        cuda.cubin(request, unit, cuda.Kernel(kernel, 7, signature, shared=0))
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
        cuda.cubin(request, unit, cuda.Kernel(kernel, 8, signature, shared=0))
        return

    if kernel == "swiglu_quant_sm100":
        unit = cuda.Unit(
            source=source,
            standard="c++20",
            definitions={"EVOSERVE_KERNEL_SWIGLU_QUANT": 1},
        )
        signature = {
            "x_ptr": "*bf16",
            "codes_ptr": "*fp8e4nv",
            "scales_ptr": "*u8",
            "tokens": "i64",
            "width": "i64",
            "limit": "fp32",
        }
        cuda.cubin(request, unit, cuda.Kernel(kernel, 8, signature, shared=0))
        return

    raise SystemExit(f"unknown hc_rope_quant_sm100 kernel {kernel!r}")
