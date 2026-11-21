"""Build module for fused verification commit CUDA kernel (`verify_commit`)."""

from uniserve_compile import cuda

SIGNATURE = {
    "columns": "*i32",
    "commit_mask": "*u32",
    "firsts": "*u32",
    "committed": "*u32",
    "ids": "*u32",
    "valid": "*i32",
    "active_col": "*i32",
    "continuation": "*u8",
    "points_col": "*i32",
    "call_slots": "*u32",
    "prop_tokens": "*u32",
    "prop_parents": "*i32",
    "token_frames": "*u32",
    "state_frames": "*u32",
    "future": "*u32",
    "future_parents": "*i32",
    "predicates": "*u8",
    "logical": "*i32",
    "sampling": "*i32",
    "verified": "*i32",
    "penalties": "*i32",
    "agreed_out": "*u32",
    "last_out": "*u32",
    "logical_out": "*i32",
    "sampling_out": "*i32",
    "from_frames": "*i32",
    "from_first": "*i32",
    "into_first": "*i32",
    "rows": "i32",
    "drafts": "i32",
    "frames": "i32",
    "num_slots": "i32",
    "table_stride": "i64",
    "future_stride": "i64",
    "parents_stride": "i64",
    "vocab": "i64",
    "write_proposal": "i32",
}


def compile(request):
    unit = cuda.Unit(
        source=request.package / "verify_commit.cu",
        standard="c++20",
    )
    cuda.cubin(
        request,
        unit,
        cuda.Kernel(
            name="uniserve_verify_commit",
            warps=8,
            signature=SIGNATURE,
            shared=0,
            pdl=True,
        ),
    )
