"""The NVFP4 encoder launched as a programmatic dependent.

The operator launched as a programmatic dependent reads only what the grid
before it wrote (:mod:`uniserve_testing.kernels.chain`). The check launches the
Triton source of the built-in kernel package
(``crates/kernels/src/fp4/nvfp4_quantize.py``) directly, so it needs a device.
The encoder's bytes, the zero row and the product over them are checked by the
package's device checks (``crates/kernels/tests/fp4.rs``).
"""

import pytest
import torch
from uniserve_testing.kernels import chain

pytestmark = pytest.mark.unit

#: The elements one block scale covers.
BLOCK_ELEMENTS = 16


def launch(kernels, inputs, outputs, columns, block, pdl):
    """The operator's launch over `inputs["input"]` in the linear layout, one
    program per row, compiled for a dependent launch when `pdl` is.
    """  # noqa: D205
    rows = inputs["input"].shape[0]
    scale_columns = columns // BLOCK_ELEMENTS
    kernels._nvfp4_quantize_kernel[(rows, 1, 1)](
        inputs["input"],
        outputs["values"],
        outputs["scales"],
        rows,
        inputs["global_scale"],
        outputs["token_scale"],
        COLUMNS=columns,
        BLOCK=block,
        SCALE_COLUMNS=scale_columns,
        SWIZZLED=False,
        PADDED_COLUMNS=scale_columns,
        PADDED_TILE=scale_columns,
        PDL=pdl,
        launch_pdl=pdl,
        num_warps=2,
    )


@pytest.mark.gpu
def test_a_dependent_launch_reads_what_its_producer_wrote(kernel_source):
    torch.manual_seed(0)
    kernels = kernel_source("nvfp4_quantize")
    rows, columns, block = 16, 2048, 64
    scale_columns = columns // BLOCK_ELEMENTS

    def launched(inputs, outputs, pdl):
        launch(kernels, inputs, outputs, columns, block, pdl)
        return [outputs["values"], outputs["scales"], outputs["token_scale"]]

    case = chain.Case(
        "nvfp4_quantize",
        {
            "input": (torch.randn(rows, columns) * 0.05).to(torch.bfloat16),
            "global_scale": torch.tensor([1.0]),
        },
        {
            "values": torch.zeros(rows, columns // 2, dtype=torch.uint8),
            "scales": torch.zeros(rows, scale_columns, dtype=torch.uint8),
            "token_scale": torch.zeros(rows),
        },
        launched,
    )
    failures = chain.check(case)
    assert failures == 0, (
        f"nvfp4_quantize launched as a dependent: {failures} of "
        f"{chain.ROUNDS} rounds differ from its launch after a synchronization"
    )
