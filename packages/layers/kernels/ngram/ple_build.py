"""Build module of the n-gram and PLE PDL CUDA kernels."""

from evoserve_compile import cuda


def compile(request):
    kernel_name = str(request.field("KERNEL"))
    unit = cuda.Unit(
        source=request.package / "ple.cu",
        standard="c++20",
    )
    constant: tuple[str, ...] = ()
    if kernel_name == "evoserve_ngram_context":
        signature = {
            "ids": "*u32",
            "before": "*u32",
            "entry": "*u32",
            "index": "*i32",
            "out": "*u32",
            "tokens": "i32",
            "width": "i32",
        }
        warps = 4
    elif kernel_name in (
        "evoserve_ngram_embed_bf16",
        "evoserve_ngram_embed_f32",
    ):
        ptr = "*bf16" if kernel_name.endswith("_bf16") else "*fp32"
        signature = {
            "context": "*u32",
            "multipliers": "*i64",
            "vocab_sizes": "*i64",
            "offsets": "*i64",
            "table": "*u8",
            "lut": ptr,
            "weight_scale": ptr,
            "out": ptr,
            "tokens": "i32",
            "order": "i32",
            "heads_per_ngram": "i32",
            "heads": "i32",
            "head_dim": "i32",
            "first": "i64",
            "rows": "i64",
            "eos": "i64",
            "sharded": "i32",
        }
        constant = (
            "multipliers",
            "vocab_sizes",
            "offsets",
            "table",
            "lut",
            "weight_scale",
        )
        warps = 4
    elif kernel_name in (
        "evoserve_ple_gate_pre_conv_bf16",
        "evoserve_ple_gate_pre_conv_f32",
    ):
        ptr = "*bf16" if kernel_name.endswith("_bf16") else "*fp32"
        signature = {
            "projected": ptr,
            "streams": ptr,
            "norm_key": ptr,
            "norm_query": ptr,
            "norm_conv": ptr,
            "gated_out": ptr,
            "normed_out": ptr,
            "tokens": "i32",
            "count": "i32",
            "hidden": "i32",
            "eps": "fp32",
        }
        constant = ("norm_key", "norm_query", "norm_conv")
        warps = 8
    elif kernel_name in (
        "evoserve_ple_post_conv_add_bf16",
        "evoserve_ple_post_conv_add_f32",
    ):
        ptr = "*bf16" if kernel_name.endswith("_bf16") else "*fp32"
        signature = {
            "gated": ptr,
            "convolved": ptr,
            "streams": ptr,
            "out": ptr,
            "elements": "i64",
            "add_streams": "i32",
        }
        warps = 8
    else:
        raise SystemExit(f"unsupported ple kernel {kernel_name!r}")

    cuda.cubin(
        request,
        unit,
        cuda.Kernel(
            name=kernel_name,
            warps=warps,
            signature=signature,
            pdl=True,
            constant=constant,
        ),
    )
