"""Build module for Blackwell sm_100a tcgen05 NVFP4/MXFP8 Attention cubins."""

from evoserve_compile import cuda


def _attend_signature(fuse_quant: bool) -> dict[str, str]:
    sig = {
        "q_ptr": "*bf16",
        "list_ptr": "*i32",
        "win_plane_ptr": "*bf16",
        "src_plane_ptr": "*bf16",
        "tables_ptr": "*i32",
        "slots_ptr": "*i32",
        "sink_ptr": "*fp32",
        "positions_ptr": "*i32",
        "offsets_ptr": "*i32",
    }
    if fuse_quant:
        sig["freq_ptr"] = "*fp32"
        sig["out_codes_ptr"] = "*fp8e4nv"
        sig["out_scales_ptr"] = "*u8"
    else:
        sig["out_ptr"] = "*bf16"
    sig.update(
        {
            "partial_ptr": "*fp32",
            "requests": "i64",
            "tokens": "i64",
            "width": "i64",
            "pitch": "i64",
            "page_stride": "i64",
            "window_off": "i64",
            "entry_off": "i64",
            "scale": "fp32",
        }
    )
    if fuse_quant:
        sig["factor"] = "fp32"
        sig["low"] = "fp32"
        sig["high"] = "fp32"
    return sig


def compile(request):
    """Compile the requested `attend_sm100.cu` kernel into `module.cubin`."""
    kernel = str(request.field("kernel"))
    source = request.package / "attend_sm100.cu"
    yarn = 1 if bool(request.fields.get("YARN", False)) else 0
    fuse_quant = bool(request.fields.get("FUSE_QUANT", False))
    base_defs = {
        "DSV41_HEADS": int(request.fields.get("HEADS", 32)),
        "DSV41_DIM": int(request.fields.get("DIM", 512)),
        "DSV41_WINDOW": int(request.fields.get("WINDOW", 128)),
        "DSV41_TOPK": int(request.fields.get("TOPK", 512)),
        "DSV41_RATIO": int(request.fields.get("RATIO", 1)),
        "DSV41_PARTS": int(request.fields.get("PARTS", 1)),
        "DSV41_PAGE": int(request.fields.get("PAGE", 64)),
        "DSV41_YARN": yarn,
        "DSV41_FUSE_QUANT": 1 if fuse_quant else 0,
    }

    if kernel == "attend_cuda":
        if not request.target.tensor_memory:
            raise SystemExit(
                f"attend_sm100 requires a Blackwell target with tcgen05 tensor "
                f"memory, not {request.target.name}"
            )
        unit = cuda.Unit(
            source=source,
            standard="c++20",
            definitions={**base_defs, "EVOSERVE_KERNEL_ATTEND": 1},
        )
        cuda.cubin(
            request,
            unit,
            cuda.Kernel(
                "dsv41_attend_cuda",
                4,
                _attend_signature(fuse_quant),
                shared=88576,
            ),
        )
        return

    if kernel == "attend_h32_cuda":
        if not request.target.tensor_memory:
            raise SystemExit(
                f"attend_sm100 requires a Blackwell target with tcgen05 tensor "
                f"memory, not {request.target.name}"
            )
        unit = cuda.Unit(
            source=source,
            standard="c++20",
            definitions={**base_defs, "EVOSERVE_KERNEL_ATTEND_H32": 1},
        )
        cuda.cubin(
            request,
            unit,
            cuda.Kernel(
                "dsv41_attend_h32_cuda",
                8,
                _attend_signature(fuse_quant),
                shared=110656,
            ),
        )
        return

    if kernel == "attend_g4_cuda":
        if not request.target.tensor_memory:
            raise SystemExit(
                f"attend_sm100 requires a Blackwell target with tcgen05 tensor "
                f"memory, not {request.target.name}"
            )
        unit = cuda.Unit(
            source=source,
            standard="c++20",
            definitions={**base_defs, "EVOSERVE_KERNEL_ATTEND_G4": 1},
        )
        cuda.cubin(
            request,
            unit,
            cuda.Kernel(
                "dsv41_attend_g4_cuda",
                9,
                _attend_signature(fuse_quant),
                shared=221824,
            ),
        )
        return

    if kernel == "attend_reduce_cuda":
        unit = cuda.Unit(
            source=source,
            standard="c++20",
            definitions={**base_defs, "EVOSERVE_KERNEL_ATTEND_REDUCE": 1},
        )
        signature = {
            "partial_ptr": "*fp32",
            "sink_ptr": "*fp32",
            "out_ptr": "*bf16",
        }
        cuda.cubin(
            request,
            unit,
            cuda.Kernel("dsv41_attend_reduce_cuda", 8, signature, shared=0),
        )
        return

    if kernel == "attend_reduce_inv_quant_cuda":
        unit = cuda.Unit(
            source=source,
            standard="c++20",
            definitions={
                **base_defs,
                "EVOSERVE_KERNEL_ATTEND_REDUCE_INV_QUANT": 1,
            },
        )
        signature = {
            "partial_ptr": "*fp32",
            "sink_ptr": "*fp32",
            "positions_ptr": "*i32",
            "freq_ptr": "*fp32",
            "codes_ptr": "*fp8e4nv",
            "scales_ptr": "*u8",
            "factor": "fp32",
            "low": "fp32",
            "high": "fp32",
        }
        cuda.cubin(
            request,
            unit,
            cuda.Kernel(
                "dsv41_attend_reduce_inv_quant_cuda", 2, signature, shared=0
            ),
        )
        return

    if kernel == "dspark_attend_inv_quant_cuda":
        if not request.target.tensor_memory:
            raise SystemExit(
                f"dspark_attend_inv_quant_cuda requires a Blackwell target "
                f"with tcgen05 tensor memory, not {request.target.name}"
            )
        unit = cuda.Unit(
            source=source,
            standard="c++20",
            definitions={
                **base_defs,
                "EVOSERVE_KERNEL_DSPARK_ATTEND_INV_QUANT": 1,
            },
        )
        signature = {
            "q_ptr": "*bf16",
            "bk_codes_ptr": "*fp8e4nv",
            "bk_scales_ptr": "*u8",
            "draft_plane_ptr": "*bf16",
            "tables_ptr": "*i32",
            "anchor_pos_ptr": "*i32",
            "block_pos_ptr": "*i32",
            "sink_ptr": "*fp32",
            "freq_ptr": "*fp32",
            "out_codes_ptr": "*fp8e4nv",
            "out_scales_ptr": "*u8",
            "requests": "i64",
            "heads": "i64",
            "width": "i64",
            "pitch": "i64",
            "page_stride": "i64",
            "stage_off": "i64",
            "page_size": "i64",
            "window": "i64",
            "drafts": "i64",
            "scale": "fp32",
        }
        cuda.cubin(
            request,
            unit,
            cuda.Kernel(
                "dspark_attend_inv_quant_sm100", 4, signature, shared=88576
            ),
        )
        return

    raise SystemExit(f"unknown attend_sm100 kernel {kernel!r}")
