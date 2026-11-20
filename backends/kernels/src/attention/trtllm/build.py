"""The build module of `paged_attention`'s trtllm-gen kernel.

One set of constants -> one module: trtllm-gen's FMHA launch code -- the
library's kernel table plus `TllmGenFmhaRunner` -- compiled against the
generated header with this source's entry unit (`entry.cu`), and the cubins
the module's calls can select published beside it in `cubins/`. The compile
cache compiles it by calling :func:`compile` with the compile request.

Steps:
1. stage the pinned `trtllm-gen-fmha` library's generated
   `flashInferMetaInfo.h` (`uniserve_compile.trtllm.stage`, which verifies
   every file against the pin);
2. read the library's kernel table and select the kernels the module's calls
   can run (:func:`options`, `uniserve_compile.trtllm.select`);
3. publish those cubins beside the module, under `cubins/`;
4. compile the entry unit and the FMHA launch code against the staged header,
   and link `module.so` (`uniserve_compile.trtllm.build`).

The constants are the kernel's (`crates/kernels/src/attention/paged.rs`): the
phase (`prefill` or `decode`), the element type of the queries, the cache and
the output (`bf16` or `f16`), the head width, the page's tokens, and whether
the mask is causal.
"""

import hashlib
from typing import Any

from uniserve_compile import cuda, trtllm
from uniserve_compile.request import Request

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
}


#: The source's entry unit, which defines the module's C entry.
ENTRY = "entry.cu"


def options(fields: dict[str, Any]) -> dict[str, Any]:
    """The table's options of every kernel a call of these constants can run.

    They are the options the entry fixes in the runner's parameters
    (`entry.cu`): the element types, the head width, a paged cache of the
    constants' page, and none of the variants it never asks for (skipped
    softmax, sparse attention, an FP16 softmax, compressed pages, the
    BF16-query FP8-cache transforms). The runner chooses among the rest --
    tiles, schedulers, the multi-CTA split -- for each call's shape, so every
    kernel that differs only in those is published.

    The decode is the generation kernels, which take a causal mask whatever
    the call's: with one query token per request, a dense and a causal mask
    cover the same keys, and the entry hands them a causal one. The
    prefill's mask is the call's. The queries, the cache and the output are
    one element type, the only pairs the library holds dense kernels for.
    """
    decode = fields["phase"] == "decode"
    causal = decode or fields["causal"]
    dtype = DATA_TYPES[fields["dtype"]]
    return {
        "mDataTypeQ": dtype,
        "mDataTypeKv": dtype,
        "mDataTypeO": dtype,
        "mHeadDimQk": fields["head_dim"],
        "mHeadDimV": fields["head_dim"],
        "mQkvLayout": "QkvLayout::PagedKv",
        "mNumTokensPerPage": fields["page"],
        # Decode modules also publish Context + Dense cubins so `entry.cu` can run native
        # Blackwell tcgen05 Split-KV Cascade Attention for batches sharing a KV prefix.
        "mMaskType": (
            [
                "TrtllmGenAttentionMaskType::Causal",
                "TrtllmGenAttentionMaskType::Dense",
            ]
            if decode
            else (
                "TrtllmGenAttentionMaskType::Causal"
                if causal
                else "TrtllmGenAttentionMaskType::Dense"
            )
        ),
        "mKernelType": (
            [
                "FmhaKernelType::SwapsMmaAbForGeneration",
                "FmhaKernelType::KeepsMmaAbForGeneration",
                "FmhaKernelType::Context",
            ]
            if decode
            else "FmhaKernelType::Context"
        ),
        "mSkipsSoftmaxWhenPossible": False,
        "mSparseAttn": "TrtllmGenSparseMlaType::None",
        "mFp16Softmax": False,
        "mUsesSpcompress": False,
        "mEnablesBf16QFp8KvKOnlyTransform": False,
        "mSeparateTransformedKv": False,
    }


def compile(request: Request) -> None:
    """Compile the request's constants into ``module.so`` with its cubins.

    The library is the build's input, not the module: it is staged into the
    build's scratch (`uniserve_compile.cuda.scratch`), compiled against, and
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
