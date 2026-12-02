"""Build module for Qwen3.6's fused `out_proj` + `route_lin` kernels."""

from evoserve_compile import cuda

_PUBLISH_SIG = {
    "z_r": "*bf16",
    "h0_r": "*bf16",
    "w_out": "*bf16",
    "w_rlin": "*bf16",
    "mc_buf": "*u8",
    "peers_buf": "*u8",
    "lstate": "*u8",
    "region_bytes": "i64",
    "tokens": "i32",
    "my_rank": "i32",
}

# The 64-token publish also names the ring position of its first token.
_PUBLISH_64_SIG = {**_PUBLISH_SIG, "first_token": "i32"}

KERNELS = {
    "evoserve_fold_route_lin_bf16": (
        8,
        False,
        {
            "w_lin": "*bf16",
            "w_norm": "*bf16",
            "w_out": "*bf16",
            "w_rlin": "*bf16",
            "h0_slice_offset": "i32",
        },
        (),
    ),
    "evoserve_oproj_rlin_publish_bf16": (
        8,
        True,
        _PUBLISH_SIG,
        ("w_out", "w_rlin"),
    ),
    "evoserve_oproj_rlin_publish_32_bf16": (
        8,
        True,
        _PUBLISH_SIG,
        ("w_out", "w_rlin"),
    ),
    "evoserve_oproj_rlin_publish_64_bf16": (
        8,
        True,
        _PUBLISH_64_SIG,
        ("w_out", "w_rlin"),
    ),
    "evoserve_lamport_ar_norm_rlin_bf16": (
        12,
        True,
        {
            "residual_ptr": "*bf16",
            "weight_ptr": "*bf16",
            "out_norm_ptr": "*bf16",
            "combined_ptr": "*bf16",
            "uc_buf": "*u8",
            "lstate": "*u8",
            "tokens": "i32",
            "eps": "fp32",
        },
        ("weight_ptr",),
    ),
}


def compile(request):
    name = str(request.field("KERNEL"))
    if name not in KERNELS:
        raise SystemExit(f"unsupported route_lin kernel {name!r}")
    warps, pdl, signature, constant = KERNELS[name]
    unit = cuda.Unit(
        source=request.package / "route_lin.cu",
        standard="c++20",
    )
    cuda.cubin(
        request,
        unit,
        cuda.Kernel(
            name=name,
            warps=warps,
            signature=signature,
            pdl=pdl,
            constant=constant,
        ),
    )
