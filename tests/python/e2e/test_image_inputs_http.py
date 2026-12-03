"""A chat deployment reads image inputs without the media component.

Qwen3.6-35B-A3B, whose vision tower is the Qwen3-VL tower
(``packages/models/qwen3-vl``), serves chat requests with images on a host where
the media component (``evoserve-media``, GPL-3.0-or-later) cannot be found: the
deployment names it by ``EVOSERVE_MEDIA_BIN`` at a path that holds nothing,
which no other installation stands in for (docs/configuration.md, Media
component), so any call that needed the component would fail the request. The
engine probes and decodes each image in its own process (docs/configuration.md,
Image inputs).

One picture is sent as each format an image input may have: PNG, WebP
(lossless) and GIF hold the same pixels, so each greedy response is held to
the PNG's by vLLM's near-tie rule; a JPEG of it is answered too. An image of
another format (BMP) and bytes that are no image are refused with 400, naming
why. The responses are written to the case's directory (``responses.json``).
"""

from __future__ import annotations

import base64
import io
import json
from typing import Any

import httpx
import numpy as np
import pytest
from evoserve_testing import chat
from evoserve_testing.assets import CHECKPOINTS
from evoserve_testing.deployments import Deployments
from PIL import Image, ImageDraw

pytestmark = [
    pytest.mark.e2e,
    pytest.mark.gpu,
    pytest.mark.model("qwen3.6"),
]

SERVED_MODEL = "qwen3.6-images"
MAX_TOKENS = 32
TOP = 5

# An image's block fits one prefill bucket whole.
OPTIONS: dict[str, Any] = {
    "model": CHECKPOINTS["qwen3.6"].model,
    "served_model_name": SERVED_MODEL,
    "max_model_len": 4096,
    "cuda_graph_config": {
        "prefill_token_sizes": [1024],
        "decode_batch_sizes": [1, 2, 4],
    },
}

QUESTION = "What shapes are in this image, and what colors?"


def _shapes() -> Image.Image:
    """A 448 x 320 picture of three flat colors: a red circle left of a blue
    square on white, drawn without antialiasing, so a GIF's palette holds it
    exactly.
    """  # noqa: D205
    image = Image.new("RGB", (448, 320), "white")
    draw = ImageDraw.Draw(image)
    draw.ellipse((40, 80, 200, 240), "red")
    draw.rectangle((248, 80, 408, 240), "blue")
    return image


def _encoded(image: Image.Image, format: str, **options: Any) -> bytes:
    """`image` encoded by Pillow as `format`."""
    out = io.BytesIO()
    image.save(out, format=format, **options)
    return out.getvalue()


def _request(media_type: str, encoded: bytes) -> dict[str, Any]:
    """A greedy chat request asking :data:`QUESTION` of the image `encoded`,
    sent as a ``data:`` URL of `media_type`.
    """  # noqa: D205
    url = f"data:{media_type};base64," + base64.b64encode(encoded).decode()
    return {
        "model": SERVED_MODEL,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": url}},
                    {"type": "text", "text": QUESTION},
                ],
            }
        ],
        "max_completion_tokens": MAX_TOKENS,
        "logprobs": True,
        "top_logprobs": TOP,
        **chat.GREEDY,
        **chat.NO_THINKING,
    }


def test_a_chat_deployment_reads_images_without_the_media_component(
    deployments: Deployments,
):
    picture = _shapes()
    lossless = {
        "png": ("image/png", _encoded(picture, "PNG")),
        "webp": ("image/webp", _encoded(picture, "WEBP", lossless=True)),
        "gif": ("image/gif", _encoded(picture, "GIF")),
    }
    # The lossless encodings hold the picture's pixels exactly, which is what
    # holds their responses to the PNG's.
    for name, (_, encoded) in lossless.items():
        decoded = np.asarray(Image.open(io.BytesIO(encoded)).convert("RGB"))
        assert np.array_equal(decoded, np.asarray(picture)), name
    jpeg = _encoded(picture, "JPEG", quality=95)
    bmp = _encoded(picture, "BMP")

    # The component's path names nothing, so no installation of it is found.
    absent = deployments.directory / "absent" / "evoserve-media"
    with deployments.serve(
        OPTIONS, name="images", variables={"EVOSERVE_MEDIA_BIN": str(absent)}
    ) as server:
        responses = {
            name: chat.complete(server.base_url, _request(media_type, encoded))
            for name, (media_type, encoded) in lossless.items()
        }
        responses["jpeg"] = chat.complete(
            server.base_url, _request("image/jpeg", jpeg)
        )
        refused = {
            name: httpx.post(
                f"{server.base_url}/v1/chat/completions",
                json=_request(media_type, encoded),
                timeout=chat.COMPLETION_S,
            )
            for name, media_type, encoded in (
                ("bmp", "image/bmp", bmp),
                ("text", "image/png", b"plain text, not an image"),
            )
        }

    (deployments.directory / "responses.json").write_text(
        json.dumps(
            {
                "responses": {
                    name: chat.content(response)
                    for name, response in responses.items()
                },
                "refused": {
                    name: response.text for name, response in refused.items()
                },
            },
            indent=1,
        )
    )

    ranked = {
        name: chat.ranked_tokens(response)
        for name, response in responses.items()
    }
    for name, tokens in ranked.items():
        assert tokens, f"the {name} image was answered with nothing"
    for name in ("webp", "gif"):
        chat.assert_logprobs_close(ranked["png"], ranked[name], name)

    for name, stated in (("bmp", "PNG, JPEG, WebP or GIF"), ("text", "image")):
        response = refused[name]
        assert response.status_code == 400, response.text
        message = response.json()["error"]["message"]
        assert stated in message, message
        assert "evoserve-media" not in message, message
