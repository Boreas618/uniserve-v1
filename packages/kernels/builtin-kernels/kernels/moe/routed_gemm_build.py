"""Shared build helper for trtllm-gen routed MoE batched-GEMM modules.

All six routed MoE products (BF16 `gate_up`/`down`, NVFP4 `nvfp4_gate_up`/
`nvfp4_down`, MXFP4 `mxfp4_up`/`mxfp4_down`) share the same compile pipeline:
stage the pinned ``trtllm-gen-bmm`` headers, filter its kernel table to the
product's options and MMA tile/cluster, publish the selected cubins, and link
the entry unit with :data:`hlse_compile.trtllm.ROUTED_GEMM`.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from hlse_compile import cuda, trtllm
from hlse_compile.request import Request


def shape_definitions(fields: dict[str, Any]) -> dict[str, cuda.Definition]:
    """The MoE module's shape and tactic constants as preprocessor macros."""
    rows, columns = fields["tile"]
    cluster_m, cluster_n = fields["cluster"]
    return {
        "HLSE_HIDDEN": fields["hidden"],
        "HLSE_INTERMEDIATE": fields["intermediate"],
        "HLSE_EXPERTS": fields["experts"],
        "HLSE_TOP": fields["top"],
        "HLSE_TILE_TOKENS": rows,
        "HLSE_TILE_COLUMNS": columns,
        "HLSE_CLUSTER_ROWS": cluster_m,
        "HLSE_CLUSTER_COLUMNS": cluster_n,
    }


def build_routed_gemm(
    request: Request,
    unit: str,
    selected: Mapping[str, Any],
    entry_definitions: Mapping[str, cuda.Definition] | None = None,
) -> None:
    """Compile one routed MoE batched-GEMM module with its selected cubins.

    Writes ``module.so`` and its published ``cubins/`` into ``request.output``.
    """
    library = trtllm.ROUTED_GEMM.library
    assert library is not None
    with cuda.scratch(request) as scratch:
        published = trtllm.headers(request, library)
        trtllm.stage(request, library, scratch, published)
        header = (scratch / trtllm.BMM_TABLE).read_text()
        declarations = "\n".join(
            (scratch / name).read_text()
            for name in published
            if name != trtllm.BMM_TABLE
        )
        enums = trtllm.enumerations([declarations])
        options = {
            name: trtllm.resolve(value, enums)
            for name, value in selected.items()
        }
        # The MMA tile and the cluster are the module's constants. Under
        # `mTransposeMmaOutput = 1` (used by every `PermuteGemm1` and `Gemm2`
        # runner), `mTileM` is the weight output-row tile (`columns`) and
        # `mTileN` is the token tile (`rows`).
        rows, columns = request.field("tile")
        cluster_m, cluster_n = request.field("cluster")
        options.update(
            mTileM=columns,
            mTileN=rows,
            mClusterDimX=cluster_m,
            mClusterDimY=cluster_n,
        )
        kernels = trtllm.select(
            trtllm.bmm_table(header, declarations, enums),
            options,
            request.target,
        )
        trtllm.publish(request, library, kernels, scratch)

        # Write the filtered kernel table to a separate include directory
        # searched first so staged pin files remain untouched.
        filtered = scratch / "filtered/include"
        filtered.mkdir(parents=True, exist_ok=True)
        (filtered / "flashinferMetaInfo.h").write_text(
            trtllm.filtered_header(header, kernels)
        )

        trtllm.build(
            request,
            trtllm.ROUTED_GEMM,
            unit,
            includes=trtllm.artifact_includes(scratch),
            entry_definitions={
                **shape_definitions(request.fields),
                **(entry_definitions or {}),
            },
        )
