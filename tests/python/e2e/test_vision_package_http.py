"""The Qwen3.6 model package responds chat requests with images.

``specs/design.md`` §6.2 and §14.2, stage 3.

Qwen3.6-35B-A3B serves as the model package ``packages/qwen36`` in place of
the built-in package, its vision tower the shared package ``packages/qwen3-vl``.
A request keeps the package's three contexts, ``Qwen36State { kv: append,
gdn: overwrite, image: append.content() }``: the base lays the context keyed
by content out as the rank's encoder outputs, keyed by the image's digest, and
asks the package's ``encode`` for each image's rows, which a prefill lends
back as the rows its image tokens take, each token turned by its M-RoPE
coordinates.

The chat requests hold images of several grids: one image, two images in one
message, an image between two text parts, and an image a request before
already sent, whose encoding the rank finds by its digest. Each greedy response
of the package, with the tokens it ranks beside each token, is held to the
built-in package's on the same GPU and buckets by vLLM's near-tie rule. Both
deployments' responses are written to the case's directory (``responses.json``).
"""

from __future__ import annotations

import base64
import io
import json
from pathlib import Path
from typing import Any

import pytest
from PIL import Image, ImageDraw
from uniserve_testing import chat
from uniserve_testing.assets import CHECKPOINTS
from uniserve_testing.deployments import Deployments

pytestmark = [
    pytest.mark.e2e,
    pytest.mark.gpu,
    pytest.mark.model("qwen3.6"),
]

SERVED_MODEL = "qwen3.6-vision"
MAX_TOKENS = 48
TOP = 5

# The options of both deployments: each captures the same graphs, so the
# package and the built-in package compute every request in the same buckets,
# and an image's block fits one prefill bucket whole.
OPTIONS: dict[str, Any] = {
    "model": CHECKPOINTS["qwen3.6"].model,
    "served_model_name": SERVED_MODEL,
    "max_model_len": 4096,
    "cuda_graph_config": {
        "prefill_token_sizes": [1024],
        "decode_batch_sizes": [1, 2, 4, 8],
    },
}

# The `main` of a deployment that serves the package.
MAIN = "fn main() {\n    qwen36::register();\n}\n"

# The line the engine writes when a rank serves the deployment's model
# package, and how it states the context keyed by content it laid out as the
# encoder outputs (`crates/engine/src/package/mod.rs`).
SERVED = "the deployment's model package serves the checkpoint's architecture"
ENCODER_OUTPUTS = '("image", Content)'

Ranked = list[tuple[str, set[str]]]


def _shapes(size: tuple[int, int]) -> bytes:
    """A PNG of `size` (width, height): a red circle left of a blue square
    on white.
    """  # noqa: D205
    width, height = size
    image = Image.new("RGB", size, "white")
    draw = ImageDraw.Draw(image)
    side = min(width // 3, height) * 3 // 4
    top = (height - side) // 2
    draw.ellipse((width // 12, top, width // 12 + side, top + side), "red")
    left = width - width // 12 - side
    draw.rectangle((left, top, left + side, top + side), "blue")
    return _png(image)


def _quadrants(size: tuple[int, int]) -> bytes:
    """A PNG of `size` in four quadrants: yellow, green, black and purple,
    clockwise from the top left.
    """  # noqa: D205
    width, height = size
    image = Image.new("RGB", size)
    draw = ImageDraw.Draw(image)
    half = (width // 2, height // 2)
    draw.rectangle((0, 0, half[0], half[1]), "yellow")
    draw.rectangle((half[0], 0, width, half[1]), "green")
    draw.rectangle((half[0], half[1], width, height), "black")
    draw.rectangle((0, half[1], half[0], height), "purple")
    return _png(image)


def _stripes(size: tuple[int, int]) -> bytes:
    """A PNG of `size` striped horizontally: orange and white, eight stripes."""
    width, height = size
    image = Image.new("RGB", size, "white")
    draw = ImageDraw.Draw(image)
    stripe = height // 8
    for index in range(0, 8, 2):
        bounds = (0, index * stripe, width, (index + 1) * stripe)
        draw.rectangle(bounds, "orange")
    return _png(image)


def _png(image: Image.Image) -> bytes:
    """`image` encoded as PNG."""
    out = io.BytesIO()
    image.save(out, format="PNG")
    return out.getvalue()


def _image(png: bytes) -> dict[str, Any]:
    """An ``image_url`` part of `png` as a data URL."""
    url = "data:image/png;base64," + base64.b64encode(png).decode()
    return {"type": "image_url", "image_url": {"url": url}}


def _text(text: str) -> dict[str, Any]:
    """A text part."""
    return {"type": "text", "text": text}


# The images, each of another patch grid: 672 x 448 pixels are 42 x 28
# patches (294 rows), 512 x 512 are 32 x 32 (256 rows), 320 x 640 are 20 x
# 40 (200 rows).
SHAPES = _shapes((672, 448))
QUADRANTS = _quadrants((512, 512))
STRIPES = _stripes((320, 640))

# Each request's content parts. The last sends the first request's image
# again, which the rank finds encoded by its digest.
REQUESTS: tuple[list[dict[str, Any]], ...] = (
    [_image(SHAPES), _text("What shapes are in this image, and what colors?")],
    [
        _text("Here is an image:"),
        _image(QUADRANTS),
        _text("Name the color of each quadrant, clockwise from the top left."),
    ],
    [
        _image(STRIPES),
        _image(SHAPES),
        _text("Describe the first image, then the second, in one line each."),
    ],
    [_image(SHAPES), _text("How many shapes does the picture show?")],
)


def _responses(base_url: str) -> list[Ranked]:
    """Each request's greedy tokens with the tokens ranked beside them."""
    responses = []
    for content in REQUESTS:
        request = {
            "model": SERVED_MODEL,
            "messages": [{"role": "user", "content": content}],
            "max_completion_tokens": MAX_TOKENS,
            "logprobs": True,
            "top_logprobs": TOP,
            **chat.GREEDY,
            **chat.NO_THINKING,
        }
        responses.append(chat.ranked_tokens(chat.complete(base_url, request)))
    return responses


def _dependencies(repository: Path) -> dict[str, Any]:
    """The ``[dependencies]`` of a deployment of the interface crate and the
    Qwen3.6 package.
    """  # noqa: D205
    return {
        "uniserve": {"path": str(repository / "sdk" / "uniserve")},
        "qwen36": {"path": str(repository / "packages" / "models" / "qwen36")},
    }


def test_the_qwen36_package_responds_images_as_the_built_in_package(
    deployments: Deployments, repository: Path
):
    with deployments.serve(OPTIONS, name="built-in") as server:
        builtin = _responses(server.base_url)

    with deployments.serve(
        OPTIONS,
        name="package",
        dependencies=_dependencies(repository),
        main=MAIN,
    ) as server:
        responses = _responses(server.base_url)
        log = Path(server.log_path).read_text(errors="replace")

    (deployments.directory / "responses.json").write_text(
        json.dumps(
            {"built-in": builtin, "package": responses},
            default=sorted,
            indent=1,
        )
    )
    # The rank served the package's model, built from the crate, and laid its
    # images' context out as the encoder outputs.
    assert SERVED in log
    assert ENCODER_OUTPUTS in log
    for index, (expected, actual) in enumerate(
        zip(builtin, responses, strict=True)
    ):
        assert expected, (
            f"request {index}: the built-in package responded nothing"
        )
        chat.assert_logprobs_close(expected, actual, f"request {index}")
