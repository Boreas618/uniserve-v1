"""The build module of `paged_attention`'s trtllm-gen kernel.

One set of constants -> one module: trtllm-gen's FMHA launch code -- the
library's kernel table plus `TllmGenFmhaRunner` -- compiled against the
generated header with this source's entry unit (`entry.cu`), and the cubins
the module's calls can select published beside it in `cubins/`. The compile
cache compiles it by calling :func:`compile` with the compile request.

Steps:
1. stage the pinned `trtllm-gen-fmha` library's generated
   `flashInferMetaInfo.h` (`hlse_compile.trtllm.stage`, which verifies
   every file against the pin);
2. read the library's kernel table and select the kernels the module's calls
   can run (:func:`options`, `hlse_compile.trtllm.select`);
3. publish those cubins beside the module, under `cubins/`;
4. compile the entry unit and the FMHA launch code against the staged header,
   and link `module.so` (`hlse_compile.trtllm.build`);
5. write `metadata.json`, the positional signature by which the compile base
   packs a launch's arguments into the entry's call structure
   (`paged_attention.h`, whose assertions hold the two to one layout).

The constants are the kernel's (`attention.rs` of the built-in kernels): the
phase (`prefill` or `decode`), the element type of the queries, the cache and
the output (`bf16` or `f16`), the head width, the page's tokens, whether
the mask is causal, and whether a sliding window bounds it (``windowed``; the
window itself is a launch argument, ``window_left``).
"""

import hashlib
import json
from typing import Any

from hlse_compile import cuda, trtllm
from hlse_compile.request import Request

#: The library's generated kernel table.
TABLE = "include/flashInferMetaInfo.h"

#: The headers of FlashInfer's data tree that declare the enumerations the
#: table's members take: the element types, and the FMHA runner's options.
ENUMERATIONS = (
    "include/flashinfer/trtllm/common.h",
    "include/flashinfer/trtllm/fmha/fmhaRunnerParams.h",
)

#: The operator's element types, as FlashInfer's `Data_type` names them.
DATA_TYPES = {
    "bf16": "Data_type::DATA_TYPE_BF16",
    "f16": "Data_type::DATA_TYPE_FP16",
    "f8e4m3": "Data_type::DATA_TYPE_E4M3",
}


#: The source's entry unit, which defines the module's C entry and includes
#: the call structure's declaration (`paged_attention.h`) beside it.
ENTRY = "entry.cu"


def options(fields: dict[str, Any]) -> dict[str, Any]:
    """The table's options of every kernel a call of these constants can run.

    They are the options the entry fixes in the runner's parameters
    (`entry.cu`): the element types, the head width, a paged cache of the
    constants' page, and none of the variants it never asks for (skipped
    softmax, sparse attention, an FP16 softmax, compressed pages). The runner
    chooses among the rest -- tiles, schedulers, the multi-CTA split -- for
    each call's shape, so every kernel that differs only in those is published.

    The decode is the generation kernels, which take a causal mask whatever
    the call's: with one query token per request, a dense and a causal mask
    cover the same keys, and the entry hands them a causal one. A causal or
    windowed prefill publishes both the context kernels (for large bulk
    prefills) and the VarSeq generation kernels so small-Q long-KV prefills
    can split KV across multiple CTAs (`entry.cu`); a dense prefill publishes
    the context kernels alone. For a BF16 query and output over a unit-scale
    E4M3 cache on decode, the entry selects
    ``Bf16QFp8KvTransformMode::SeparateKv`` so multi-token verification groups
    tokens and heads per CTA.

    A windowed module's kernels are the sliding-window ones
    (``SlidingOrChunkedCausal``) in both phases: a causal mask bounded on the
    left by the call's reach, which the entry hands them at run time.
    """
    decode = fields["phase"] == "decode"
    causal = decode or fields["causal"]
    q_dtype_name = fields["dtype"]
    kv_dtype_name = fields.get("kv_dtype", q_dtype_name)
    out_dtype_name = fields.get("out_dtype", q_dtype_name)
    q_dtype = DATA_TYPES[q_dtype_name]
    kv_dtype = DATA_TYPES[kv_dtype_name]
    out_dtype = DATA_TYPES[out_dtype_name]
    separate_transformed_kv = (
        decode and q_dtype_name == "bf16" and kv_dtype_name == "f8e4m3"
    )
    if fields["windowed"]:
        mask = "TrtllmGenAttentionMaskType::SlidingOrChunkedCausal"
    elif causal:
        mask = "TrtllmGenAttentionMaskType::Causal"
    else:
        mask = "TrtllmGenAttentionMaskType::Dense"
    return {
        "mDataTypeQ": q_dtype,
        "mDataTypeKv": kv_dtype,
        "mDataTypeO": out_dtype,
        "mHeadDimQk": fields["head_dim"],
        "mHeadDimV": fields["head_dim"],
        "mQkvLayout": "QkvLayout::PagedKv",
        "mNumTokensPerPage": min(fields["page"], 128),
        "mMaskType": mask,
        "mKernelType": (
            [
                "FmhaKernelType::SwapsMmaAbForGeneration",
                "FmhaKernelType::KeepsMmaAbForGeneration",
            ]
            if decode
            else (
                [
                    "FmhaKernelType::Context",
                    "FmhaKernelType::SwapsMmaAbForGeneration",
                    "FmhaKernelType::KeepsMmaAbForGeneration",
                ]
                if causal or fields["windowed"]
                else "FmhaKernelType::Context"
            )
        ),
        "mSkipsSoftmaxWhenPossible": False,
        "mSparseAttn": "TrtllmGenSparseMlaType::None",
        "mFp16Softmax": False,
        "mUsesSpcompress": False,
        "mFusesDsv4InvRopeFp8Quant": False,
        "mUsesDsv4Ue8m0ScaleO": False,
        "mEnablesBf16QFp8KvKOnlyTransform": False,
        "mSeparateTransformedKv": separate_transformed_kv,
    }


def compile(request: Request) -> None:
    """Compile the request's constants into ``module.so`` with its cubins.

    The library is the build's input, not the module: it is staged into the
    build's scratch (`hlse_compile.cuda.scratch`), compiled against, and
    never enters the directory a runner is passed.
    """
    library = trtllm.FMHA.library
    data = trtllm.data_tree()
    with cuda.scratch(request) as scratch:
        trtllm.stage(request, library, scratch, [TABLE])
        enums = trtllm.enumerations(
            (data / one).read_text() for one in ENUMERATIONS
        )
        kernels = trtllm.select(
            trtllm.fmha_table((scratch / TABLE).read_text(), enums),
            {
                name: trtllm.resolve(value, enums)
                for name, value in options(request.fields).items()
            },
            request.target,
        )
        trtllm.publish(request, library, kernels, scratch)

        # The launch code's header refuses to compile without the table's
        # hash, which FlashInfer's own build defines.
        table_hash = hashlib.sha256((scratch / TABLE).read_bytes()).hexdigest()
        trtllm.build(
            request,
            trtllm.FMHA,
            ENTRY,
            includes=[scratch / "include"],
            definitions={"TLLM_GEN_FMHA_METAINFO_HASH": f'"{table_hash}"'},
        )

    # The fields of `hlse_paged_attention_call` in declaration order: a
    # launch passes one argument a field, and the error buffer trails the
    # fields.
    metadata = {
        "name": "hlse_launch",
        "signature": {
            "out": "*u8",
            "query": "*u8",
            "key": "*u8",
            "value": "*u8",
            "key_scale": "*u8",
            "value_scale": "*u8",
            "workspace": "*u8",
            "state": "*u8",
            "page_table": "*i32",
            "seq_lens": "*i32",
            "cum_seq_lens_q": "*i32",
            "batch": "i64",
            "tokens": "i64",
            "max_q_len": "i64",
            "max_kv_len": "i64",
            "num_pages": "i64",
            "page_size": "i64",
            "q_heads": "i64",
            "kv_heads": "i64",
            "head_dim": "i64",
            "q_stride_tokens": "i64",
            "q_stride_heads": "i64",
            "kv_stride_page": "i64",
            "kv_stride_tokens": "i64",
            "kv_stride_heads": "i64",
            "o_stride_tokens": "i64",
            "o_stride_heads": "i64",
            "scale": "fp64",
            "window_left": "i64",
            "causal": "i64",
            "workspace_bytes": "i64",
            "state_bytes": "i64",
            "dtype_query": "i64",
            "dtype_key_value": "i64",
            "dtype_output": "i64",
            "phase": "i64",
        },
        "error_bytes": 512,
    }
    (request.output / "metadata.json").write_text(
        json.dumps(metadata, indent=2)
    )
