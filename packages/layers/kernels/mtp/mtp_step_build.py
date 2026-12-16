"""Build module of the MTP drafting chain's PDL CUDA prepare/pack kernels."""

from hlse_compile import cuda


def compile(request):
    kernel_name = str(request.field("KERNEL"))
    unit = cuda.Unit(
        source=request.package / "mtp_step.cu",
        standard="c++20",
    )
    if kernel_name == "hlse_mtp_prepare":
        signature = {
            "positions": "*i32",
            "offsets": "*u32",
            "lengths": "*u32",
            "queries": "*u32",
            "tables": "*u32",
            "writable": "*u32",
            "chosen": "*u32",
            "logits": "*u32",
            "commit": "*u32",
            "following": "*u32",
            "parameters": "*f32",
            "draws": "*f32",
            "next_ids": "*u32",
            "entry_slots": "*i64",
            "last_idx": "*u32",
            "chain_offsets": "*u32",
            "chain_queries": "*u32",
            "chain_pos": "*i32",
            "chain_lens": "*u32",
            "chain_slots": "*i64",
            "temperatures": "*f32",
            "uniforms": "*f32",
            "rows": "i32",
            "tokens": "i32",
            "max_pages": "i32",
            "vocab_cap": "i32",
            "page": "i32",
            "pos_axes": "i32",
            "drafts": "i32",
            "is_verify": "i32",
            "logits_count": "i32",
            "param_cols": "i32",
            "sampled": "i32",
        }
        warps = 4
    elif kernel_name == "hlse_mtp_pack_proposal":
        signature = {
            "d0": "*u32",
            "d1": "*u32",
            "d2": "*u32",
            "d3": "*u32",
            "chain_queries": "*u32",
            "tokens_out": "*u32",
            "parents_out": "*i32",
            "rows": "i32",
            "drafts": "i32",
            "step_base": "i32",
            "batch_count": "i32",
            "vocab_cap": "i32",
        }
        warps = 2
    else:
        raise SystemExit(f"unsupported mtp_step kernel {kernel_name!r}")

    cuda.cubin(
        request,
        unit,
        cuda.Kernel(
            name=kernel_name,
            warps=warps,
            signature=signature,
            pdl=True,
        ),
    )
