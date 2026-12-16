"""Build module for Blackwell sm_100a tcgen05 NVFP4/MXFP8 Attention cubins."""

from hlse_compile import cuda


def _attend_signature(
    fuse_quant: bool, rope_q: bool = False, prededup: bool = False
) -> dict[str, str]:
    sig = {
        "q_ptr": "*bf16",
        "list_ptr": "*i32",
    }
    if prededup:
        sig["dedup_meta_ptr"] = "*i32"
        sig["dedup_upack_ptr"] = "*u32"
    sig.update(
        {
            "win_plane_ptr": "*bf16",
            "src_plane_ptr": "*bf16",
            "tables_ptr": "*i32",
            "slots_ptr": "*i64",
            "sink_ptr": "*fp32",
            "positions_ptr": "*i32",
            "offsets_ptr": "*i32",
        }
    )
    if fuse_quant or rope_q:
        sig["freq_ptr"] = "*fp32"
    if fuse_quant:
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
    if fuse_quant or rope_q:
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
    rope_q = bool(request.fields.get("ROPE_Q", False))
    heads = int(request.fields.get("HEADS", 32))
    dim = int(request.fields.get("DIM", 512))
    q_row_stride = int(request.fields.get("Q_ROW_STRIDE", heads * dim))
    base_defs = {
        "DSV41_HEADS": heads,
        "DSV41_DIM": dim,
        "DSV41_Q_ROW_STRIDE": q_row_stride,
        "DSV41_WINDOW": int(request.fields.get("WINDOW", 128)),
        "DSV41_TOPK": int(request.fields.get("TOPK", 512)),
        "DSV41_RATIO": int(request.fields.get("RATIO", 1)),
        "DSV41_PARTS": int(request.fields.get("PARTS", 1)),
        "DSV41_PAGE": int(request.fields.get("PAGE", 64)),
        "DSV41_YARN": yarn,
        "DSV41_FUSE_QUANT": 1 if fuse_quant else 0,
        "DSV41_ROPE_Q": 1 if rope_q else 0,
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
            definitions={**base_defs, "HLSE_KERNEL_ATTEND": 1},
        )
        signature = _attend_signature(fuse_quant, rope_q)
        cuda.cubin(
            request,
            unit,
            cuda.Kernel(
                "dsv41_attend_cuda",
                4,
                signature,
                shared=88576,
                pdl=True,
            ),
        )
        return

    if kernel == "attend_h16_8w_cuda":
        if not request.target.tensor_memory:
            raise SystemExit(
                f"attend_sm100 requires a Blackwell target with tcgen05 tensor "
                f"memory, not {request.target.name}"
            )
        cluster_reduce = bool(request.fields.get("CLUSTER_REDUCE", False))
        parts = base_defs["DSV41_PARTS"]
        if cluster_reduce and (not fuse_quant or parts not in (2, 4, 8)):
            raise SystemExit(
                "attend_h16_8w_cuda CLUSTER_REDUCE requires FUSE_QUANT=True "
                f"and PARTS in (2, 4, 8), got FUSE_QUANT={fuse_quant}, "
                f"PARTS={parts}"
            )
        unit = cuda.Unit(
            source=source,
            standard="c++20",
            definitions={
                **base_defs,
                "DSV41_CLUSTER_REDUCE": 1 if cluster_reduce else 0,
                "HLSE_KERNEL_ATTEND_H16_8W": 1,
            },
        )
        signature = _attend_signature(fuse_quant, rope_q)
        cuda.cubin(
            request,
            unit,
            cuda.Kernel(
                "dsv41_attend_h16_8w_cuda",
                8,
                signature,
                shared=88576,
                pdl=True,
                num_ctas=parts if cluster_reduce else 1,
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
            definitions={**base_defs, "HLSE_KERNEL_ATTEND_H32": 1},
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

    if kernel == "attend_g4_k64_cuda":
        if not request.target.tensor_memory:
            raise SystemExit(
                f"attend_g4_k64_cuda requires a Blackwell target with tcgen05 "
                f"tensor memory, not {request.target.name}"
            )
        prededup = bool(request.fields.get("PREDEDUP", False))
        cluster_reduce = bool(request.fields.get("CLUSTER_REDUCE", False))
        parts = base_defs["DSV41_PARTS"]
        if cluster_reduce and (not fuse_quant or parts not in (2, 4, 8)):
            raise SystemExit(
                "attend_g4_k64_cuda CLUSTER_REDUCE requires FUSE_QUANT=True "
                "and PARTS in (2, 4, 8), "
                f"got FUSE_QUANT={fuse_quant}, PARTS={parts}"
            )
        unit = cuda.Unit(
            source=source,
            standard="c++20",
            definitions={
                **base_defs,
                "DSV41_PREDEDUP": 1 if prededup else 0,
                "DSV41_CLUSTER_REDUCE": 1 if cluster_reduce else 0,
                "HLSE_KERNEL_ATTEND_G4_K64": 1,
            },
        )
        signature = _attend_signature(fuse_quant, rope_q, prededup)
        cuda.cubin(
            request,
            unit,
            cuda.Kernel(
                "dsv41_attend_g4_k64_cuda",
                13,
                signature,
                shared=231936,
                pdl=True,
                num_ctas=parts if cluster_reduce else 1,
            ),
        )
        return

    if kernel == "attend_h64_k64_cuda":
        if not request.target.tensor_memory:
            raise SystemExit(
                f"attend_h64_k64_cuda requires a Blackwell target with tcgen05 "
                f"tensor memory, not {request.target.name}"
            )
        cluster_reduce = bool(request.fields.get("CLUSTER_REDUCE", False))
        splitkv = bool(request.fields.get("SPLITKV", False))
        h64_interleaved = bool(request.fields.get("H64_INTERLEAVED", False))
        parts = base_defs["DSV41_PARTS"]
        if not fuse_quant or base_defs["DSV41_HEADS"] != 64:
            raise SystemExit(
                "attend_h64_k64_cuda requires FUSE_QUANT=True and HEADS=64, "
                f"got FUSE_QUANT={fuse_quant}, HEADS={base_defs['DSV41_HEADS']}"
            )
        if cluster_reduce and parts not in (2, 4):
            raise SystemExit(
                "attend_h64_k64_cuda CLUSTER_REDUCE requires PARTS in (2, 4), "
                f"got PARTS={parts}"
            )
        if splitkv and (
            cluster_reduce or parts != 1 or base_defs["DSV41_TOPK"] != 512
        ):
            raise SystemExit(
                "attend_h64_k64_cuda SPLITKV requires CLUSTER_REDUCE=False, "
                f"PARTS=1, TOPK=512, got CLUSTER_REDUCE={cluster_reduce}, "
                f"PARTS={parts}, TOPK={base_defs['DSV41_TOPK']}"
            )
        unit = cuda.Unit(
            source=source,
            standard="c++20",
            definitions={
                **base_defs,
                "DSV41_CLUSTER_REDUCE": 1 if cluster_reduce else 0,
                "DSV41_SPLITKV": 1 if splitkv else 0,
                "DSV41_H64_INTERLEAVED": 1 if h64_interleaved else 0,
                "HLSE_KERNEL_ATTEND_H64_K64": 1,
            },
        )
        signature = _attend_signature(fuse_quant, rope_q, False)
        signature["tok_offset"] = "i64"
        cuda.cubin(
            request,
            unit,
            cuda.Kernel(
                "dsv41_attend_h64_k64_cuda",
                13,
                signature,
                shared=225280,
                pdl=True,
                num_ctas=parts if cluster_reduce else 1,
            ),
        )
        return

    if kernel == "attend_h16_lean_cuda":
        unit = cuda.Unit(
            source=source,
            standard="c++20",
            definitions={
                **base_defs,
                "HLSE_KERNEL_ATTEND_H16_LEAN": 1,
            },
        )
        signature = _attend_signature(fuse_quant, rope_q, False)
        cuda.cubin(
            request,
            unit,
            cuda.Kernel(
                "dsv41_attend_h16_lean_cuda",
                16,
                signature,
                shared=95232,
                pdl=True,
            ),
        )
        return

    if kernel == "dedup_selection_g4_cuda":
        unit = cuda.Unit(
            source=source,
            standard="c++20",
            definitions={**base_defs, "HLSE_KERNEL_DEDUP_G4": 1},
        )
        signature = {
            "list_ptr": "*i32",
            "tables_ptr": "*i32",
            "slots_ptr": "*i64",
            "positions_ptr": "*i32",
            "offsets_ptr": "*i32",
            "dedup_meta_ptr": "*i32",
            "dedup_upack_ptr": "*u32",
            "requests": "i64",
            "tokens": "i64",
            "pitch": "i64",
        }
        cuda.cubin(
            request,
            unit,
            cuda.Kernel(
                "dsv41_dedup_selection_g4_cuda",
                16,
                signature,
                shared=32768,
                pdl=True,
            ),
        )
        return

    if kernel == "attend_reduce_cuda":
        unit = cuda.Unit(
            source=source,
            standard="c++20",
            definitions={**base_defs, "HLSE_KERNEL_ATTEND_REDUCE": 1},
        )
        signature = {
            "partial_ptr": "*fp32",
            "sink_ptr": "*fp32",
            "out_ptr": "*bf16",
        }
        cuda.cubin(
            request,
            unit,
            cuda.Kernel(
                "dsv41_attend_reduce_cuda",
                8,
                signature,
                shared=0,
                pdl=True,
            ),
        )
        return

    if kernel in (
        "attend_reduce_inv_quant_cuda",
        "attend_reduce_inv_quant_tok_cuda",
    ):
        is_tok = kernel == "attend_reduce_inv_quant_tok_cuda"
        unit = cuda.Unit(
            source=source,
            standard="c++20",
            definitions={
                **base_defs,
                (
                    "HLSE_KERNEL_ATTEND_REDUCE_INV_QUANT_TOK"
                    if is_tok
                    else "HLSE_KERNEL_ATTEND_REDUCE_INV_QUANT"
                ): 1,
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
                (
                    "dsv41_attend_reduce_inv_quant_tok_cuda"
                    if is_tok
                    else "dsv41_attend_reduce_inv_quant_cuda"
                ),
                16 if is_tok else 4,
                signature,
                shared=0,
                pdl=True,
            ),
        )
        return

    if kernel == "attend_h64_splitkv_reduce_cuda":
        h64_interleaved = bool(request.fields.get("H64_INTERLEAVED", False))
        unit = cuda.Unit(
            source=source,
            standard="c++20",
            definitions={
                **base_defs,
                "DSV41_H64_INTERLEAVED": 1 if h64_interleaved else 0,
                "HLSE_KERNEL_ATTEND_H64_SPLITKV_REDUCE": 1,
            },
        )
        signature = {
            "partial_ptr": "*fp32",
            "sink_ptr": "*fp32",
            "positions_ptr": "*i32",
            "freq_ptr": "*fp32",
            "codes_ptr": "*fp8e4nv",
            "scales_ptr": "*u8",
            "tokens": "i64",
            "split_ctas": "i64",
            "factor": "fp32",
            "low": "fp32",
            "high": "fp32",
        }
        cuda.cubin(
            request,
            unit,
            cuda.Kernel(
                "dsv41_attend_h64_splitkv_reduce_cuda",
                16,
                signature,
                shared=0,
                pdl=True,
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
                "HLSE_KERNEL_DSPARK_ATTEND_INV_QUANT": 1,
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
                "dspark_attend_inv_quant_sm100",
                8,
                signature,
                shared=88576,
                pdl=True,
            ),
        )
        return

    if kernel == "dspark_attend_h64_k64_cuda":
        if not request.target.tensor_memory:
            raise SystemExit(
                f"dspark_attend_h64_k64_cuda requires a Blackwell target with "
                f"tcgen05 tensor memory, not {request.target.name}"
            )
        o_scale_mn_u32 = (
            1 if bool(request.fields.get("O_SCALE_MN_U32", False)) else 0
        )
        unit = cuda.Unit(
            source=source,
            standard="c++20",
            definitions={
                **base_defs,
                "DSV41_HEADS": 64,
                "DSV41_DIM": 512,
                "DSV41_TOPK": 0,
                "DSV41_YARN": 0,
                "DSV41_FUSE_QUANT": 1,
                "DSV41_ROPE_Q": 1,
                "DSV41_PARTS": 1,
                "DSV41_O_SCALE_MN_U32": o_scale_mn_u32,
                "HLSE_KERNEL_DSPARK_ATTEND_H64_K64": 1,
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
            "out_scales_ptr": "*u32" if o_scale_mn_u32 else "*u8",
            "requests": "i64",
            "tokens": "i64",
            "width": "i64",
            "pitch": "i64",
            "page_stride": "i64",
            "stage_off": "i64",
            "drafts": "i64",
            "scale": "fp32",
        }
        cuda.cubin(
            request,
            unit,
            cuda.Kernel(
                "dspark_attend_h64_k64_cuda",
                13,
                signature,
                shared=225280,
                pdl=True,
            ),
        )
        return

    raise SystemExit(f"unknown attend_sm100 kernel {kernel!r}")
