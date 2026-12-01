"""The build module of `markov_chain`, the fused greedy DSpark Markov chain.

One unit, the persistent chain kernel and its C entry (`markov_chain.cu`),
compiled into a native module. It includes the NVSwitch Lamport round of
`collective/lamport.cuh`, staged beside it. The module takes no constant: one
object serves every call.
"""

import json

from evoserve_compile import cuda


def compile(request):
    unit = cuda.Unit(
        source=request.package / "markov_chain.cu",
        standard="c++17",
    )
    cuda.native(request, [unit])
    metadata = {
        "name": "evoserve_launch",
        "signature": {
            "embed": "*bf16",
            "anchors": "*u32",
            "head": "*bf16",
            "base": "*fp32",
            "drafts": "*u32",
            "unicast": "*u8",
            "multicast": "*u8",
            "local": "*u8",
            "region_bytes": "i64",
            "local_bytes": "i64",
            "rank": "i64",
            "ranks": "i64",
            "rows": "i64",
            "stride": "i64",
            "columns": "i64",
            "first": "i64",
            "depths": "i64",
            "vocab": "i64",
            "rounded": "i64",
        },
        "error_bytes": 512,
    }
    (request.output / "metadata.json").write_text(
        json.dumps(metadata, indent=2)
    )
