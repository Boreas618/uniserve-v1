"""Build module for native 256-bit Blackwell PDL `vocab_unpad` CUDA kernels."""

from evoserve_compile import cuda


def _signature(src_ptr: str, dst_ptr: str) -> dict[str, str]:
    return {
        "gathered": src_ptr,
        "out": dst_ptr,
        "rows": "i64",
        "padded": "i32",
        "vocabulary": "i32",
        "ranks": "i32",
        "tiles_per_shard": "i32",
    }


KERNELS = {
    "evoserve_vocab_unpad_bf16_to_f32": _signature("*bf16", "*fp32"),
    "evoserve_vocab_unpad_f16_to_f32": _signature("*fp16", "*fp32"),
    "evoserve_vocab_unpad_f32_to_f32": _signature("*fp32", "*fp32"),
    "evoserve_vocab_unpad_bf16_to_bf16": _signature("*bf16", "*bf16"),
    "evoserve_vocab_unpad_f16_to_f16": _signature("*fp16", "*fp16"),
    "evoserve_vocab_unpad_f32_to_bf16": _signature("*fp32", "*bf16"),
    "evoserve_vocab_unpad_f32_to_f16": _signature("*fp32", "*fp16"),
    "evoserve_vocab_unpad_bf16_to_f16": _signature("*bf16", "*fp16"),
    "evoserve_vocab_unpad_f16_to_bf16": _signature("*fp16", "*bf16"),
}


def compile(request):
    name = str(request.field("KERNEL"))
    if name not in KERNELS:
        raise ValueError(f"unknown vocab_unpad kernel: {name}")
    unit = cuda.Unit(
        source=request.package / "vocab_unpad_cuda.cu",
        standard="c++17",
    )
    cuda.cubin(
        request,
        unit,
        cuda.Kernel(
            name=name,
            warps=8,
            signature=KERNELS[name],
            shared=0,
            pdl=True,
        ),
    )
