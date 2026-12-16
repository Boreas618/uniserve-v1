"""Build module for request-grouped `sm_100a` DSpark block attention."""

from hlse_compile import cuda


def _smem_bytes(drafts: int) -> int:
    n_q = drafts * 8
    q_tile_bytes = n_q * 128
    # s_k (65536) + s_q (8 * Q_TILE) + s_p (Q_TILE) + s_sc[8][68] (2176)
    # + s_mbars (32) + s_m/s_l/s_alpha (3 * n_q * 4) + s_held (512)
    # + s_valid (128) + s_tmem + s_rescale_mask (16), rounded up to 256 B.
    raw = 65536 + 9 * q_tile_bytes + 2176 + 32 + 12 * n_q + 512 + 128 + 16
    return (raw + 255) & ~255


def compile(request):
    """Compile `dspark_attend_sm100.cu` specialized for `DRAFTS`."""
    if not request.target.tensor_memory:
        raise SystemExit(
            f"dspark_attend_sm100 requires a Blackwell target with tcgen05 "
            f"tensor memory, not {request.target.name}"
        )
    drafts = int(request.field("DRAFTS"))
    if drafts < 2 or drafts > 5:
        raise SystemExit(
            f"dspark_attend_sm100 requires DRAFTS in 2..=5, got {drafts}"
        )

    unit = cuda.Unit(
        source=request.package / "dspark_attend_sm100.cu",
        standard="c++20",
        definitions={"DSPARK_DRAFTS": drafts},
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
        "scale": "fp32",
    }
    cuda.cubin(
        request,
        unit,
        cuda.Kernel(
            "dspark_attend_grouped_sm100",
            8,
            signature,
            shared=_smem_bytes(drafts),
            pdl=True,
        ),
    )
