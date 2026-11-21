# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "numpy==2.5.1",
#     "pillow==12.3.0",
#     "torch==2.13.0",
#     "torchvision==0.28.0",
#     "transformers==5.14.1",
# ]
# ///
"""Generates the image-processor fixtures the Qwen3-VL encode is compared with.

This is a code generator, not a test: it runs transformers' Qwen2-VL image
processor (``Qwen2VLImageProcessor``, the torchvision backend that Qwen3-VL's
and Qwen3.6's processors load) at the versions the script's metadata pins, on
small fixed RGB images, and writes what it computes beside the inputs. The
outputs are checked in beside this script; regenerate them with
``uv run generate.py .`` from this directory.

Every case is the released Qwen3.6 processor's patching (16-pixel patches, two
frames a temporal patch, 2 x 2 merge) under a pixel budget of its own, so that
small images cover an identity resize, enlargements, reductions and mixed axes,
and the normalization either Qwen3.6's (0.5 / 0.5) or the class default
(OpenAI CLIP's). ``cases.txt`` holds one case a line, its fields on one
line separated by spaces::

    name width height min_pixels max_pixels grid_t grid_h grid_w
    mean std pixel_mean pixel_std

``mean`` and ``std`` are the configured per-channel values as a configuration
states them (comma-separated decimals); ``pixel_mean`` and ``pixel_std`` are
the FP32 constants the processor normalizes an 8-bit pixel by after fusing the
rescale into them (``_fuse_mean_std_and_rescale_factor``), as the hexadecimal
bits of each FP32 (comma-separated). Per case:

- ``<name>.in``:  the image, ``[height, width, 3]`` 8-bit RGB rows;
- ``<name>.out``: the processor's ``pixel_values``, ``[patches, 3, 16, 16]``
  little-endian FP32: one of the two temporal frames, which the script checks
  are equal, as a still image repeats one frame.
"""

from __future__ import annotations

import os
import struct
import sys

import numpy as np
import torch
from PIL import Image
from transformers.models.qwen2_vl.image_processing_qwen2_vl import (
    Qwen2VLImageProcessor,
)

ROOT = sys.argv[1]

#: The released Qwen3.6 processor's patching.
PATCH, TEMPORAL, MERGE = 16, 2, 2

QWEN = ([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
CLIP = (
    [0.48145466, 0.4578275, 0.40821073],
    [0.26862954, 0.26130258, 0.27577711],
)

#: name, width, height, min_pixels, max_pixels, normalization.
CASES = [
    # 64 x 32 is whole merged tokens within its budget: the resize keeps it.
    ("identity", 64, 32, 1024, 16384, QWEN),
    # 21 x 13 falls under the budget and grows to 96 x 64 on both axes.
    ("enlarge", 21, 13, 4096, 16384, QWEN),
    # 300 x 90 exceeds the budget and shrinks to 160 x 32.
    ("reduce", 300, 90, 1024, 8192, QWEN),
    # 37 x 150 narrows to 32 columns and lengthens to 160 rows.
    ("tall", 37, 150, 4096, 16384, QWEN),
    # 130 x 70 shrinks to 128 x 64 under the class's default normalization.
    ("clip", 130, 70, 4096, 16384, CLIP),
    # 97 x 61 rounds to 96 x 64, each axis by under a pixel's width.
    ("rounding", 97, 61, 4096, 16384, QWEN),
]


def pattern(height: int, width: int) -> np.ndarray:
    """A deterministic, varied image whose every pixel and channel differs."""
    y, x = np.mgrid[0:height, 0:width]
    channels = [
        (x * 7 + y * 13 + c * 29 + (x * y) % 5 * 11) % 256 for c in range(3)
    ]
    return np.stack(channels, axis=-1).astype(np.uint8)


def bits(values: torch.Tensor) -> str:
    """The FP32 `values` as the hexadecimal bits of each, comma-separated."""
    return ",".join(
        f"{struct.unpack('<I', struct.pack('<f', float(value)))[0]:08x}"
        for value in values.to(torch.float32).tolist()
    )


def main() -> None:
    os.makedirs(ROOT, exist_ok=True)
    lines = []
    total = 0
    for name, width, height, low, high, (mean, std) in CASES:
        processor = Qwen2VLImageProcessor(
            patch_size=PATCH,
            temporal_patch_size=TEMPORAL,
            merge_size=MERGE,
            size={"shortest_edge": low, "longest_edge": high},
            image_mean=mean,
            image_std=std,
        )
        pixels = pattern(height, width)
        out = processor(
            images=[Image.fromarray(pixels, "RGB")], return_tensors="pt"
        )
        values = out["pixel_values"]
        [[grid_t, grid_h, grid_w]] = out["image_grid_thw"].tolist()

        # Each row is [channel, frame, y, x]; a still image's two frames are
        # one.
        rows = values.reshape(-1, 3, TEMPORAL, PATCH, PATCH)
        assert torch.equal(rows[:, :, 0], rows[:, :, 1]), name
        frame = rows[:, :, 0].contiguous().numpy().astype("<f4")

        fused_mean, fused_std, _ = processor._fuse_mean_std_and_rescale_factor(
            do_normalize=True,
            image_mean=tuple(mean),
            image_std=tuple(std),
            do_rescale=True,
            rescale_factor=processor.rescale_factor,
        )

        with open(os.path.join(ROOT, f"{name}.in"), "wb") as file:
            file.write(pixels.tobytes())
        with open(os.path.join(ROOT, f"{name}.out"), "wb") as file:
            file.write(frame.tobytes())
        total += pixels.nbytes + frame.nbytes
        lines.append(
            " ".join(
                [
                    name,
                    str(width),
                    str(height),
                    str(low),
                    str(high),
                    str(grid_t),
                    str(grid_h),
                    str(grid_w),
                    ",".join(repr(value) for value in mean),
                    ",".join(repr(value) for value in std),
                    bits(fused_mean),
                    bits(fused_std),
                ]
            )
        )

    with open(os.path.join(ROOT, "cases.txt"), "w", encoding="ascii") as file:
        file.write("\n".join(lines) + "\n")
    print(f"wrote {len(CASES)} processor fixtures under {ROOT} ({total} bytes)")


if __name__ == "__main__":
    main()
