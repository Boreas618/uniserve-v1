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
small fixed images, and writes what it computes beside the inputs. The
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

Most cases hand the processor an RGB image of their rows. The container cases
are PNG files as a client sends them. Three hold 8-bit samples with
transparency (``rgba``, ``gray_alpha``, ``palette``): an RGBA image, a
luminance image with alpha, and a palette image whose ``tRNS`` chunk makes
entries transparent. Five hold 16-bit samples (``gray16``, ``gray16_key``,
``rgb16``, ``gray_alpha16``, ``rgba16``): a luminance image, one whose
``tRNS`` chunk keys a gray level transparent, an RGB image, a luminance image
with alpha and an RGBA image; Pillow writes no 16-bit color PNG, so the script
assembles these itself (:func:`wide_png`). The processor is handed the image
Pillow opens from the file, in its own mode, and converts it as its
``do_convert_rgb`` does (``image_transforms.convert_to_rgb``, which at the
pinned versions is Pillow's ``convert("RGB")``: alpha and a palette's
transparency are discarded, not composited). Pillow reduces 16-bit samples to
8 bits on the way: a 16-bit luminance PNG opens as ``I;16``, whose conversion
saturates each sample at 255, and the other 16-bit layouts are unpacked into
8-bit ``RGB`` or ``RGBA`` by each sample's most significant byte. Such a case
also writes:

- ``<name>.png``: the container;
- ``<name>.in``:  the RGB rows of the converted image, the frame the processor
  resized and patched, which the script checks by processing them again into
  the same ``pixel_values``.
"""

from __future__ import annotations

import io
import os
import struct
import sys
import zlib
from typing import NamedTuple

import numpy as np
import torch
from PIL import Image
from transformers.image_transforms import convert_to_rgb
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


class Wide(NamedTuple):
    """A 16-bit PNG container, which :func:`wide_png` writes."""

    #: The PNG color type: 0 luminance, 2 RGB, 4 luminance with alpha, 6 RGBA.
    color_type: int
    #: The mode Pillow opens the file in (``PngImagePlugin._MODES``).
    mode: str
    #: Whether a ``tRNS`` chunk keys the first pixel's gray level transparent.
    key: bool = False


#: name, width, height, min_pixels, max_pixels, normalization, and the PNG
#: container the image is opened from: the mode Pillow writes an 8-bit one
#: from and opens it in, or a 16-bit :class:`Wide` one (`None`: RGB rows
#: handed over as they are).
CASES = [
    # 64 x 32 is whole merged tokens within its budget: the resize keeps it.
    ("identity", 64, 32, 1024, 16384, QWEN, None),
    # 21 x 13 falls under the budget and grows to 96 x 64 on both axes.
    ("enlarge", 21, 13, 4096, 16384, QWEN, None),
    # 300 x 90 exceeds the budget and shrinks to 160 x 32.
    ("reduce", 300, 90, 1024, 8192, QWEN, None),
    # 37 x 150 narrows to 32 columns and lengthens to 160 rows.
    ("tall", 37, 150, 4096, 16384, QWEN, None),
    # 130 x 70 shrinks to 128 x 64 under the class's default normalization.
    ("clip", 130, 70, 4096, 16384, CLIP, None),
    # 97 x 61 rounds to 96 x 64, each axis by under a pixel's width.
    ("rounding", 97, 61, 4096, 16384, QWEN, None),
    # An RGBA PNG whose alpha takes every value, 0 and 255 among them.
    ("rgba", 48, 40, 1024, 16384, QWEN, "RGBA"),
    # A luminance PNG with alpha.
    ("gray_alpha", 40, 24, 1024, 16384, QWEN, "LA"),
    # A palette PNG whose `tRNS` chunk makes some entries transparent.
    ("palette", 33, 35, 1024, 16384, QWEN, "P"),
    # 16-bit PNGs. A luminance one opens as `I;16`, whose conversion saturates
    # at 255, and half of its samples are under 256; with a `tRNS` chunk it
    # still opens as `I;16`. The others are unpacked by each sample's high
    # byte, alpha's included.
    ("gray16", 40, 24, 1024, 16384, QWEN, Wide(0, "I;16")),
    ("gray16_key", 40, 24, 1024, 16384, QWEN, Wide(0, "I;16", key=True)),
    ("rgb16", 48, 40, 1024, 16384, QWEN, Wide(2, "RGB")),
    ("gray_alpha16", 40, 24, 1024, 16384, QWEN, Wide(4, "RGBA")),
    ("rgba16", 48, 40, 1024, 16384, QWEN, Wide(6, "RGBA")),
]

#: The samples per pixel of each PNG color type.
CHANNELS = {0: 1, 2: 3, 4: 2, 6: 4}

#: The eight bytes every PNG file begins with.
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"

#: The entries of the palette case's palette.
PALETTE_ENTRIES = 16


def pattern(height: int, width: int) -> np.ndarray:
    """A deterministic, varied image whose every pixel and channel differs."""
    y, x = np.mgrid[0:height, 0:width]
    channels = [
        (x * 7 + y * 13 + c * 29 + (x * y) % 5 * 11) % 256 for c in range(3)
    ]
    return np.stack(channels, axis=-1).astype(np.uint8)


def alpha(height: int, width: int) -> np.ndarray:
    """A deterministic alpha plane, unrelated to :func:`pattern`'s colors.

    Over an image of at least 256 pixels it takes every value from 0 to 255.
    """
    y, x = np.mgrid[0:height, 0:width]
    return ((y * width + x) * 97 % 256).astype(np.uint8)


def wide(height: int, width: int, channels: int) -> np.ndarray:
    """Deterministic 16-bit samples, ``[height, width, channels]``.

    A sample's high byte is :func:`pattern`'s formula for its channel, or 0
    on every other pixel (a checkerboard), so half the samples are under 256;
    its low byte varies independently of the high byte.
    """
    y, x = np.mgrid[0:height, 0:width]
    planes = []
    for c in range(channels):
        high = (x * 7 + y * 13 + c * 29 + (x * y) % 5 * 11) % 256
        low = (x * 89 + y * 53 + c * 71) % 256
        planes.append(np.where((x + y) % 2 == 0, 0, high) * 256 + low)
    return np.stack(planes, axis=-1).astype(np.uint16)


def stored(data: bytes) -> bytes:
    """`data` as a zlib stream of stored deflate blocks.

    The blocks copy `data` uncompressed (RFC 1951 §3.2.4), so the stream is
    the same whichever zlib build the script runs with.
    """
    # A stored block holds at most 65535 bytes.
    size = 0xFFFF
    blocks = [data[start : start + size] for start in range(0, len(data), size)]
    # CMF 0x78: deflate with a 32 KiB window; FLG 0x01 makes the pair a
    # multiple of 31, with no preset dictionary.
    stream = bytearray(b"\x78\x01")
    for index, block in enumerate(blocks):
        final = index == len(blocks) - 1
        # BFINAL and BTYPE 00 padded to a byte, then LEN and its complement.
        stream += struct.pack("<BHH", final, len(block), len(block) ^ 0xFFFF)
        stream += block
    stream += struct.pack(">I", zlib.adler32(data))
    return bytes(stream)


def wide_png(kind: Wide, height: int, width: int) -> bytes:
    """The 16-bit PNG file of a `height` x `width` image of `kind`.

    Its samples are :func:`wide`'s. The file is the signature, ``IHDR``,
    ``tRNS`` when `kind` keys a gray level, one ``IDAT`` of unfiltered rows
    and ``IEND``.
    """
    samples = wide(height, width, CHANNELS[kind.color_type])

    def chunk(name: bytes, data: bytes) -> bytes:
        crc = struct.pack(">I", zlib.crc32(name + data))
        return struct.pack(">I", len(data)) + name + data + crc

    # Width, height, bit depth, color type, and deflate compression, adaptive
    # filtering and no interlace.
    header = struct.pack(
        ">IIBBBBB", width, height, 16, kind.color_type, 0, 0, 0
    )
    chunks = [chunk(b"IHDR", header)]
    if kind.key:
        chunks.append(chunk(b"tRNS", struct.pack(">H", int(samples[0, 0, 0]))))

    # Each row is its filter type (0: none) and its big-endian samples.
    rows = b"".join(
        b"\x00" + row.astype(">u2").tobytes()
        for row in samples.reshape(height, -1)
    )
    chunks.append(chunk(b"IDAT", stored(rows)))
    chunks.append(chunk(b"IEND", b""))
    return PNG_SIGNATURE + b"".join(chunks)


def container(kind: str | Wide, height: int, width: int) -> bytes:
    """The PNG file of a `height` x `width` image of `kind`."""
    if isinstance(kind, Wide):
        return wide_png(kind, height, width)

    mode = kind
    colors = pattern(height, width)
    if mode == "RGBA":
        image = Image.fromarray(
            np.dstack([colors, alpha(height, width)]), "RGBA"
        )
        options = {}
    elif mode == "LA":
        image = Image.fromarray(
            np.dstack([colors[..., 0], alpha(height, width)]), "LA"
        )
        options = {}
    elif mode == "P":
        # Indices over a palette of distinct colors; every third entry is
        # transparent, the others opaque or half covered.
        y, x = np.mgrid[0:height, 0:width]
        indices = ((x * 3 + y * 5) % PALETTE_ENTRIES).astype(np.uint8)
        image = Image.fromarray(indices, "P")
        image.putpalette(
            [
                (entry * 53 + channel * 91) % 256
                for entry in range(PALETTE_ENTRIES)
                for channel in range(3)
            ]
        )
        options = {
            "transparency": bytes(
                0 if entry % 3 == 0 else 128 if entry % 3 == 1 else 255
                for entry in range(PALETTE_ENTRIES)
            )
        }
    else:
        raise ValueError(f"no container of mode {mode}")

    encoded = io.BytesIO()
    image.save(encoded, "PNG", **options)
    return encoded.getvalue()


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
    for name, width, height, low, high, (mean, std), kind in CASES:
        processor = Qwen2VLImageProcessor(
            patch_size=PATCH,
            temporal_patch_size=TEMPORAL,
            merge_size=MERGE,
            size={"shortest_edge": low, "longest_edge": high},
            image_mean=mean,
            image_std=std,
        )

        if kind is None:
            pixels = pattern(height, width)
            image = Image.fromarray(pixels, "RGB")
        else:
            encoded = container(kind, height, width)
            image = Image.open(io.BytesIO(encoded))
            mode = kind.mode if isinstance(kind, Wide) else kind
            assert image.mode == mode, (name, image.mode)
            # The frame the processor reads: its own conversion of the image.
            pixels = np.asarray(convert_to_rgb(image))
            with open(os.path.join(ROOT, f"{name}.png"), "wb") as file:
                file.write(encoded)
            total += len(encoded)

        out = processor(images=[image], return_tensors="pt")
        values = out["pixel_values"]
        [[grid_t, grid_h, grid_w]] = out["image_grid_thw"].tolist()

        if kind is not None:
            # The frame is what the processor converted the container to: the
            # same rows handed over as RGB process into the same patches.
            again = processor(
                images=[Image.fromarray(pixels, "RGB")], return_tensors="pt"
            )
            assert torch.equal(again["pixel_values"], values), name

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
