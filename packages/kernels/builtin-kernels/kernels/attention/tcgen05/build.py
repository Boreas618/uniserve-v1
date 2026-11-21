"""The build module of `sparse_attention`'s tcgen05 module.

One set of constants -> one module: FastVideo's block-sparse attention forward
pass for data-center Blackwell, the `fastvideo` pin of
:mod:`evoserve_compile.fetch`, launched by this source's unit `attention.cu`
and linked into a shared object exporting ``evoserve_launch``.

The pinned kernel visits a pair of adjacent query tiles per work item and reads
the partner tile's selection count and writes its normalizer unconditionally,
so FastVideo's own launch refuses an odd number of query tiles. The operator's
calls have any number, so the build compiles a staged copy of the pin with
`unpaired-tile.patch` applied: the absent partner of a head's trailing tile
selects no key block, reads no metadata of the next head and writes no
normalizer row past the query rows. The change is owed upstream; until
FastVideo carries it, the patch is this source's.

The kernel reads the shape, the strides and the selection from the call, so
the constants decide only what a compilation cannot vary: the sparse block
(``block``, 64 or 128), a compile-time constant of the kernel (`VSA_BLK128`).

The compile cache compiles it by calling :func:`compile` with the compile
request.
"""

import json

from evoserve_compile import cuda, fetch
from evoserve_compile.request import Request

#: The source's unit: the operator's entry and the kernel's launch.
SOURCE = "attention.cu"

#: The source's patch of the pinned kernel.
PATCH = "unpaired-tile.patch"


def compile(request: Request) -> None:
    """Compile the kernel for the request's block into ``module.so``.

    The pin is fetched into the cache of pins when the cache does not hold it
    yet and staged as copies the patch changes; a fetch, patch or compiler
    failure refuses the build, with its output in the build log.
    """
    pinned = fetch.pin("fastvideo")
    with cuda.scratch(request) as staged:
        try:
            names = list(fetch.manifest(pinned, request.cache))
            fetch.fetch(pinned, request.cache, names, request.jobs)
            fetch.stage(pinned, request.cache, staged, names, copy=True)
            fetch.apply_patch(staged, request.package / PATCH)
            headers = fetch.includes(pinned, staged)
        except fetch.FetchError as error:
            raise SystemExit(
                f"copying the fastvideo pin failed: {error}"
            ) from error

        unit = cuda.Unit(
            source=request.package / SOURCE,
            standard="c++17",
            definitions={"VSA_BLK128": request.field("block") == 128},
            includes=headers,
        )
        # The kernel's tensor maps are encoded through the driver API.
        cuda.native(request, [unit], libraries=["cuda"])
        metadata = {
            "name": "evoserve_launch",
            "signature": {
                "query": "*u8",
                "key": "*u8",
                "value": "*u8",
                "out": "*u8",
                "lse": "*fp32",
                "indices": "*u32",
                "counts": "*u32",
                "valid": "*u32",
                "heads": "i64",
                "query_rows": "i64",
                "key_rows": "i64",
                "q_row_stride": "i64",
                "q_head_stride": "i64",
                "o_row_stride": "i64",
                "o_head_stride": "i64",
                "k_row_stride": "i64",
                "k_head_stride": "i64",
                "v_row_stride": "i64",
                "v_head_stride": "i64",
                "selected": "i64",
                "head_dim": "i64",
                "dtype": "i64",
                "output_dtype": "i64",
                "scale": "fp32",
            },
            "error_bytes": 512,
        }
        (request.output / "metadata.json").write_text(
            json.dumps(metadata, indent=2)
        )
