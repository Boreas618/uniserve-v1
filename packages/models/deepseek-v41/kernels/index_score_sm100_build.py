"""Build module for Blackwell sm_100a tcgen05 128K Indexer cubins."""

from hlse_compile import cuda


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
            definitions={**base_defs, "HLSE_KERNEL_INDEX_SCORE_FULL": 1},
        )
        signature = {
            "q_codes_ptr": "*fp8e4nv",
            "q_scales_ptr": "*u8",
            "w_ptr": "*bf16",
            "src_plane_ptr": "*bf16",
            "tables_ptr": "*i32",
            "slots_ptr": "*i64",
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
                "dsv41_index_score_full_sm100",
                7,
                signature,
                shared=86016,
                pdl=True,
            ),
        )
        return

    if kernel == "index_score_full_blkmax_sm100":
        unit = cuda.Unit(
            source=source,
            standard="c++17",
            definitions={
                **base_defs,
                "HLSE_KERNEL_INDEX_SCORE_FULL": 1,
                "HLSE_EMIT_BLKMAX": 1,
            },
        )
        signature = {
            "q_codes_ptr": "*fp8e4nv",
            "q_scales_ptr": "*u8",
            "w_ptr": "*bf16",
            "src_plane_ptr": "*bf16",
            "tables_ptr": "*i32",
            "slots_ptr": "*i64",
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
                pdl=True,
            ),
        )
        return

    if kernel == "index_score_full_blkmax_mc_sm100":
        cons_warps = int(request.field("CONS_WARPS"))
        if cons_warps not in (8, 16):
            raise SystemExit(
                f"index_score_full_blkmax_mc_sm100 supports CONS_WARPS in "
                f"(8, 16), not {cons_warps}"
            )
        unit = cuda.Unit(
            source=source,
            standard="c++17",
            definitions={
                **base_defs,
                "HLSE_KERNEL_INDEX_SCORE_FULL_MC": 1,
                "HLSE_CONS_WARPS": cons_warps,
            },
        )
        signature = {
            "q_codes_ptr": "*fp8e4nv",
            "q_scales_ptr": "*u8",
            "w_ptr": "*bf16",
            "src_plane_ptr": "*bf16",
            "tables_ptr": "*i32",
            "slots_ptr": "*i64",
            "positions_ptr": "*i32",
            "offsets_ptr": "*i32",
            "scores_ptr": "*u32",
            "blk_max_ptr": "*u32",
            "tmap_ws_ptr": "*u8",
            "total_pages": "i64",
            "q_offset": "i64",
            "q_count": "i64",
            "q_in_base": "i64",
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
            "chunked": "i64",
        }
        # CONS_WARPS=16 (22w, 1 CTA/SM, STAGES=8, ACC_BUFS=2): 152,736 B.
        # CONS_WARPS=8 (14w, 1 CTA/SM, STAGES=5, G_MAX=8, ACC_BUFS=2, 512 TMEM):
        # 81,920 (s_k) + 32,768 (s_q[2]) + 2,560 (s_sfa) + 1,024 (s_sfb)
        # + 1,024 (s_w) + 128 (mbars) = 119,424 B <= 122,880 B.
        shared_bytes = 153600 if cons_warps == 16 else 122880
        cuda.cubin(
            request,
            unit,
            cuda.Kernel(
                "dsv41_index_score_full_blkmax_mc_sm100",
                cons_warps + 6,
                signature,
                shared=shared_bytes,
                pdl=True,
            ),
        )
        return

    if kernel == "index_score_cand_sm100":
        unit = cuda.Unit(
            source=source,
            standard="c++17",
            definitions={
                **base_defs,
                "HLSE_KERNEL_INDEX_SCORE_CAND": 1,
            },
        )
        signature = {
            "q_codes_ptr": "*fp8e4nv",
            "q_scales_ptr": "*u8",
            "w_ptr": "*bf16",
            "candidates_ptr": "*i32",
            "src_plane_ptr": "*bf16",
            "tables_ptr": "*i32",
            "slots_ptr": "*i64",
            "positions_ptr": "*i32",
            "offsets_ptr": "*i32",
            "scores_ptr": "*u32",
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
        cuda.cubin(
            request,
            unit,
            cuda.Kernel(
                "dsv41_index_score_cand_sm100",
                9,
                signature,
                shared=0,
                pdl=True,
            ),
        )
        return

    if kernel == "index_score_cand_g4_sm100":
        unit = cuda.Unit(
            source=source,
            standard="c++17",
            definitions={
                **base_defs,
                "HLSE_KERNEL_INDEX_SCORE_CAND_G4": 1,
            },
        )
        signature = {
            "q_codes_ptr": "*fp8e4nv",
            "q_scales_ptr": "*u8",
            "w_ptr": "*bf16",
            "candidates_ptr": "*i32",
            "src_plane_ptr": "*bf16",
            "tables_ptr": "*i32",
            "slots_ptr": "*i64",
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
        # STAGES=5, G_MAX=8 (<=16K fast path) / CHUNK_BLKS=1024 (aliased on
        # s_q[1] for >16K), ACC_BUFS=2 (14w, 1 CTA/SM, 512 TMEM):
        # 81,920 (s_k) + 32,768 (s_q[2] / cand_scratch) + 2,560 (s_sfa)
        # + 1,024 (s_sfb) + 1,024 (s_w) + 128 (mbars) = 119,424 B <= 122,880 B.
        cuda.cubin(
            request,
            unit,
            cuda.Kernel(
                "dsv41_index_score_cand_g4_sm100",
                14,
                signature,
                shared=122880,
                pdl=True,
            ),
        )
        return

    if kernel == "slice_swizzled_scales":
        unit = cuda.Unit(
            source=source,
            standard="c++17",
            definitions={"HLSE_KERNEL_SLICE_SWIZZLED_SCALES": 1},
        )
        signature = {
            "src": "*u8",
            "dst": "*u8",
            "shard_off": "i64",
            "shard_len": "i64",
            "k_sf": "i64",
            "out_swizzled": "i64",
        }
        cuda.cubin(
            request,
            unit,
            cuda.Kernel(
                "dsv41_slice_swizzled_scales",
                8,
                signature,
                shared=0,
                pdl=True,
            ),
        )
        return

    raise SystemExit(f"unknown index_score_sm100 kernel {kernel!r}")
