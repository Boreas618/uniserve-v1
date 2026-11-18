"""What the video sparse attention checks share.

The row types, and the zero-padding rule (:func:`zero_padding`), under which
the rows of a tile past its valid size read as zeros.
"""

from __future__ import annotations

import torch

DTYPES = {"bf16": torch.bfloat16, "f16": torch.float16, "f32": torch.float32}


def zero_padding(rows: torch.Tensor, sizes: torch.Tensor, tile: int) -> None:
    """Zero every row of `rows` at or past its tile's valid size, in place.

    `rows` is ``[tiles · tile, heads, width]`` with whole tiles of rows,
    `sizes` the valid rows of each tile, on the same device.
    """
    live = torch.arange(tile, device=rows.device) < sizes[:, None]
    rows.view(sizes.numel(), tile, *rows.shape[1:]).masked_fill_(
        ~live[:, :, None, None], 0
    )
