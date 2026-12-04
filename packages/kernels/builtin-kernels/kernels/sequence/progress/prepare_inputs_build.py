"""Build module for native Blackwell-PDL CUDA `prepare_inputs`."""

from hlse_compile import cuda

SIGNATURE = {
    "lengths": "*i32",
    "future": "*u32",
    "future_parents": "*i32",
    "logical": "*i32",
    "sampling": "*i32",
    "rows": "*u32",
    "staged": "*u32",
    "staged_positions": "*i32",
    "tables": "*u32",
    "writable": "*u32",
    "seeds": "*u32",
    "state_tables": "*u32",
    "state_aligns": "*u32",
    "staged_following": "*u32",
    "ids": "*u32",
    "parents": "*i32",
    "positions": "*i32",
    "slots": "*u32",
    "draws": "*fp32",
    "seq_lens": "*u32",
    "checkpoints": "*u32",
    "state_pages": "*i64",
    "checkpoint_pages": "*i64",
    "refused": "*u32",
    "following": "*u32",
    "drawn": "*i32",
    "draft_rows": "*i32",
    "bound": "*i64",
    "state_bytes": "*i64",
    "spares": "*i64",
    "rotation": "*u32",
    "step_pages": "*i64",
    "token_columns": "i64",
    "spare_slots": "i64",
    "ring": "i64",
    "align": "i64",
    "page_bytes": "i64",
    "tokens": "i64",
    "layers": "i64",
    "pages": "i64",
    "fields": "i64",
    "columns": "i64",
    "width": "i64",
    "page_tokens": "i64",
    "draft_draws": "i64",
}


def compile(request):
    unit = cuda.Unit(
        source=request.package / "prepare_inputs.cu",
        standard="c++20",
    )
    cuda.cubin(
        request,
        unit,
        cuda.Kernel(
            name="prepare_inputs",
            warps=4,
            signature=SIGNATURE,
            shared=0,
            pdl=True,
        ),
    )
