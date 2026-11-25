"""Build module for Blackwell sm_100a tcgen05 128K Indexer cubins."""

from evoserve_compile import cuda


def compile(request):
    """Compile the requested `index_score_sm100.cu` kernel into a cubin."""
    if not request.target.tensor_memory:
        raise SystemExit(
            "index_score_sm100 requires a Blackwell target with tcgen05 "
            f"tensor memory, not {request.target.name}"
        )

    kernel = str(request.field("kernel"))
    source = request.package / "index_score_sm100.cu"
    base_defs = {
        "DSV41_RATIO": int(request.fields.get("RATIO", 1)),
        "DSV41_HEADS": int(request.fields.get("HEADS", 32)),
        "DSV41_INDEX": int(request.fields.get("INDEX", 128)),
        "DSV41_TOPK": int(request.fields.get("TOPK", 512)),
        "DSV41_PAGE": int(request.fields.get("PAGE", 64)),
        "DSV41_CBLOCK": int(request.fields.get("CBLOCK", 8)),
        "DSV41_TOPK_BLOCKS": int(request.fields.get("TOPK_BLOCKS", 2048)),
    }

    if kernel == "index_score_full_sm100":
        unit = cuda.Unit(
            source=source,
            standard="c++17",
            definitions={**base_defs, "EVOSERVE_KERNEL_INDEX_SCORE_FULL": 1},
        )
        signature = {
            "q_codes_ptr": "*fp8e4nv",
            "q_scales_ptr": "*u8",
            "w_ptr": "*bf16",
            "src_plane_ptr": "*bf16",
            "tables_ptr": "*i32",
            "slots_ptr": "*i32",
            "positions_ptr": "*i32",
            "offsets_ptr": "*i32",
            "scores_ptr": "*u32",
            "tmap_ws_ptr": "*u8",
            "total_pages": "i64",
            "q_offset": "i64",
            "q_count": "i64",
            "requests": "i64",
            "tokens": "i64",
            "width": "i64",
            "pitch": "i64",
            "page_stride": "i64",
            "key_off": "i64",
            "capacity": "i64",
            "scale": "fp32",
            "splits": "i64",
        }
        # STAGES=4: 4*16384 (s_k) + 16384 (s_q) + 4*512 (s_sfa) + 512 (s_sfb)
        # + 512 (s_w) + 128 (mbars) = 85,120 B (< 86,016 B -> 2 CTAs/SM).
        cuda.cubin(
            request,
            unit,
            cuda.Kernel(
                "dsv41_index_score_full_sm100", 7, signature, shared=86016
            ),
        )
        return

    if kernel == "index_score_full_blkmax_sm100":
        unit = cuda.Unit(
            source=source,
            standard="c++17",
            definitions={
                **base_defs,
                "EVOSERVE_KERNEL_INDEX_SCORE_FULL": 1,
                "EVOSERVE_EMIT_BLKMAX": 1,
            },
        )
        signature = {
            "q_codes_ptr": "*fp8e4nv",
            "q_scales_ptr": "*u8",
            "w_ptr": "*bf16",
            "src_plane_ptr": "*bf16",
            "tables_ptr": "*i32",
            "slots_ptr": "*i32",
            "positions_ptr": "*i32",
            "offsets_ptr": "*i32",
            "scores_ptr": "*u32",
            "blk_max_ptr": "*u32",
            "tmap_ws_ptr": "*u8",
            "total_pages": "i64",
            "q_offset": "i64",
            "q_count": "i64",
            "requests": "i64",
            "tokens": "i64",
            "width": "i64",
            "pitch": "i64",
            "page_stride": "i64",
            "key_off": "i64",
            "capacity": "i64",
            "max_blocks": "i64",
            "scale": "fp32",
            "splits": "i64",
        }
        cuda.cubin(
            request,
            unit,
            cuda.Kernel(
                "dsv41_index_score_full_blkmax_sm100",
                7,
                signature,
                shared=86016,
            ),
        )
        return

    if kernel == "index_score_cand_sm100":
        unit = cuda.Unit(
            source=source,
            standard="c++17",
            definitions={
                **base_defs,
                "EVOSERVE_KERNEL_INDEX_SCORE_CAND": 1,
            },
        )
        signature = {
            "q_codes_ptr": "*fp8e4nv",
            "q_scales_ptr": "*u8",
            "w_ptr": "*bf16",
            "candidates_ptr": "*i32",
            "src_plane_ptr": "*bf16",
            "tables_ptr": "*i32",
            "slots_ptr": "*i32",
            "positions_ptr": "*i32",
            "offsets_ptr": "*i32",
            "scores_ptr": "*u32",
            "requests": "i64",
            "tokens": "i64",
            "width": "i64",
            "pitch": "i64",
            "page_stride": "i64",
            "key_off": "i64",
            "capacity": "i64",
            "scale": "fp32",
            "splits": "i64",
        }
        cuda.cubin(
            request,
            unit,
            cuda.Kernel(
                "dsv41_index_score_cand_sm100",
                9,
                signature,
                shared=0,
            ),
        )
        return

    if kernel == "index_score_cand_g4_sm100":
        unit = cuda.Unit(
            source=source,
            standard="c++17",
            definitions={
                **base_defs,
                "EVOSERVE_KERNEL_INDEX_SCORE_CAND_G4": 1,
            },
        )
        signature = {
            "q_codes_ptr": "*fp8e4nv",
            "q_scales_ptr": "*u8",
            "w_ptr": "*bf16",
            "candidates_ptr": "*i32",
            "src_plane_ptr": "*bf16",
            "tables_ptr": "*i32",
            "slots_ptr": "*i32",
            "positions_ptr": "*i32",
            "offsets_ptr": "*i32",
            "scores_ptr": "*u32",
            "requests": "i64",
            "tokens": "i64",
            "width": "i64",
            "pitch": "i64",
            "page_stride": "i64",
            "key_off": "i64",
            "capacity": "i64",
            "scale": "fp32",
            "splits": "i64",
        }
        # 32,768 (s_k) + 16,384 (s_q) + 32,768 (s_slot) + 8,192 (s_ublk)
        # + 1,024 (s_sfa) + 512 (s_sfb) + 512 (s_w) + 512 (s_present)
        # + 640 (s_wcnt) + 64 (mbars) = 93,376 B (< 94,208 B -> 2 CTAs/SM).
        cuda.cubin(
            request,
            unit,
            cuda.Kernel(
                "dsv41_index_score_cand_g4_sm100",
                9,
                signature,
                shared=94208,
            ),
        )
        return

    raise SystemExit(f"unknown index_score_sm100 kernel {kernel!r}")
