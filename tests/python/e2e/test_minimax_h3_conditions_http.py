"""MiniMax-H3 checkpoints serve keyframe and reference requests.

Serves the published Ulysses-4 deployments and sends the seed-42 requests
of the conditioned MiniMax-H3 workloads
(``tests/python/e2e/data/minimax_h3``):
the official first-frame request (``fl2va-8s``) on the base release's
``transformer`` deployment and on a FastH3 DMD student of it, and the
image-plus-audio (``ref2va-image-voice-5s``) and official video-plus-audio
(``ref2va-video-voice-5s``) reference requests on the
``transformer_ref`` deployment, with the base release's reference DiT and
with a FastH3 OmniRef export.
An OmniRef deployment that states a smaller condition capacity than the
image-plus-audio request takes refuses it, naming its rows, and then serves
the image-only request that fits. Every deployment serves under CUDA
graphs: a request with conditions denoises in a captured layout widened to
the deployment's condition capacity, and the encoding of reference media
whose shape no graph holds runs eagerly. Reference media are read from
``file://`` URLs under the deployment's ``media_config.directory``. Every
served response is a complete MP4 at the size and frame count the request
resolves to.
"""

from __future__ import annotations

import json
import shutil
from contextlib import AbstractContextManager
from pathlib import Path
from typing import Any

import pytest
from hlse_testing import assets, media, packages
from hlse_testing.deployments import Deployments
from hlse_testing.packages import Config, merged
from hlse_testing.servers import Server

pytestmark = [
    pytest.mark.e2e,
    pytest.mark.gpu,
    pytest.mark.model("minimax_h3"),
]

#: The MiniMax-H3 workload manifests, by their path in the repository.
WORKLOADS = Path("tests", "python", "e2e", "data", "minimax_h3")

#: The reference media the workloads name, by their paths in it.
INPUTS = assets.CHECKPOINTS["minimax-h3-inputs"]

#: The size every request below resolves to: the 16:9 keyframe's resolution, and
#: the first size the reference deployments serve.
SIZE = "1344x768"


@pytest.fixture
def inputs(tmp_path: Path) -> Path:
    """The case's media directory (``media_config.directory``), by its
    canonical path, into which :func:`_request` copies the reference media
    its requests read.
    """  # noqa: D205
    directory = (tmp_path / "inputs").resolve()
    directory.mkdir()
    return directory


def _request(repository: Path, workload: str, inputs: Path) -> dict[str, Any]:
    """The seed-42 request of the referenced workload `workload` of
    `repository`'s manifests (:data:`WORKLOADS`), its reference media
    copied into the media directory `inputs`.

    A workload's warmup manifest holds its seed-42 request: the prompt, the
    frame count and the reference media in request order, named by their
    paths in :data:`INPUTS`. The server reads a ``file://`` reference only at
    a canonical path inside its media directory, and the Hugging Face cache
    holds a file as a link into its blob store, so each medium is copied
    from the cache into `inputs`. The request states no size, so the
    server's own default holds: the first keyframe's resolution for fl2va, the
    deployment's first served size for ref2va.
    """  # noqa: D205
    manifest = repository / WORKLOADS / f"{workload}-warmup.jsonl"
    row = json.loads(manifest.read_text().splitlines()[0])
    references = []
    for reference in row["input_references"]:
        path = inputs / reference["media"]
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(INPUTS.file(reference["media"]), path)
        references.append(
            {
                **{
                    key: value
                    for key, value in reference.items()
                    if key != "media"
                },
                "url": f"file://{path}",
            }
        )
    return {
        "model": "MiniMax-H3",
        "prompt": row["prompt"],
        "num_frames": row["num_frames"],
        "input_references": references,
        "seed": row["seed"],
    }


def _minimax_layout(denoiser_block: str) -> Config:
    """Four-GPU Ulysses4 denoiser + TP4 text encoder deployment layout."""
    return {
        "worker_groups": [
            {
                "id": "model",
                "ranks": ["cuda:0-3"],
                "queue_depth": 6,
                "blocks": {
                    denoiser_block: {
                        "sequence_parallel": {
                            "kind": "ulysses",
                            "ulysses_degree": 4,
                        }
                    },
                    "text_encoder": {"tensor_parallel_size": 4},
                    "video_decoder": {"distribution": "temporal_units"},
                    "audio_decoder": {"distribution": "temporal_units"},
                },
            }
        ]
    }


DEPLOYMENTS: dict[str, Config] = {
    "ulysses4": _minimax_layout("transformer"),
    "ulysses4-reference": _minimax_layout("transformer_ref"),
}


def _serve(
    deployments: Deployments,
    repository: Path,
    checkpoint: str,
    deployment: str,
    inputs: Path,
    options: Config,
) -> AbstractContextManager[Server]:
    """Serve `checkpoint` (:data:`assets.CHECKPOINTS`) under the inline
    4-GPU layout `deployment` with `options`, reading reference media from
    `inputs`.
    """  # noqa: D205
    return deployments.serve(
        merged(
            DEPLOYMENTS[deployment],
            {
                "model": assets.CHECKPOINTS[checkpoint].model,
                "served_model_name": "MiniMax-H3",
                "media_config": {"directory": str(inputs)},
            },
            options,
        ),
        **packages.minimax_h3(repository),
    )


# The official first-frame presentation holds 1935 text rows and its
# keyframe 1008 condition rows; without a stated condition capacity the
# deployment provisions the two keyframes a request may bring.
FIRST_FRAME_OPTIONS: dict[str, Any] = {
    "max_model_len": 2048,
    "video_config": {"max_seconds": 8, "text_capacities": [2048]},
}


@pytest.mark.gpus(4)
def test_base_first_frame_request(
    deployments: Deployments, repository: Path, inputs: Path, tmp_path: Path
) -> None:
    request = _request(repository, "fl2va-8s", inputs)
    with (
        _serve(
            deployments,
            repository,
            "minimax-h3",
            "ulysses4",
            inputs,
            FIRST_FRAME_OPTIONS,
        ) as server,
        media.api(server) as api,
    ):
        video = api.get("/v1/capabilities").json()["video"]["model"]
        assert set(video["tasks"]) == {"t2va", "fl2va"}

        response = api.post("/v1/videos/sync", json=request)
        (tmp_path / "fl2va.mp4").write_bytes(response.content)
        # The 16:9 keyframe resolves the 1344x768 resolution of the 192 frames
        # the row states.
        media.assert_generated(
            response, size=SIZE, frames=192, media_format=media.MINIMAX_H3
        )


@pytest.mark.gpus(4)
def test_fasth3_first_frame_request(
    deployments: Deployments, repository: Path, inputs: Path, tmp_path: Path
) -> None:
    """A FastH3 DMD student serves its partition's keyframe requests."""
    request = _request(repository, "fl2va-8s", inputs)
    # The student generates 16:9 at 768p; eight seconds and a 2048-token
    # prompt capacity admit `fl2va-8s`, and the deployment provisions the two
    # keyframes a request may bring in tiles of their own.
    with (
        _serve(
            deployments,
            repository,
            "fasth3",
            "ulysses4",
            inputs,
            merged(FIRST_FRAME_OPTIONS, {"video_config": {"sizes": [SIZE]}}),
        ) as server,
        media.api(server) as api,
    ):
        video = api.get("/v1/capabilities").json()["video"]["model"]
        assert video["tasks"] == ["t2va", "fl2va"]

        response = api.post("/v1/videos/sync", json=request)
        (tmp_path / "fl2va.mp4").write_bytes(response.content)
        media.assert_generated(
            response, size=SIZE, frames=192, media_format=media.MINIMAX_H3
        )


def _reference_requests(
    server: Server, requests: dict[str, dict[str, Any]], directory: Path
) -> None:
    """Send ``ref2va-image-voice-5s`` and ``ref2va-video-voice-5s`` (`requests`,
    by workload) to the reference deployment `server`; each serves complete
    media whose denoising steps replay captured graphs.
    """  # noqa: D205
    with media.api(server) as api:
        video = api.get("/v1/capabilities").json()["video"]["model"]
        assert video["tasks"] == ["ref2va"]
        steps = video["num_inference_steps"]

        for name, request in requests.items():
            before = media.graph_dispatches(server, "graph_replay")[
                "graph_replay"
            ]
            response = api.post("/v1/videos/sync", json=request)
            (directory / f"{name}.mp4").write_bytes(response.content)
            # References take the deployment's first served size, 1344x768,
            # at the 124 frames the row states.
            media.assert_generated(
                response, size=SIZE, frames=124, media_format=media.MINIMAX_H3
            )
            after = media.graph_dispatches(server, "graph_replay")[
                "graph_replay"
            ]
            assert after - before >= steps, name


# The official video-plus-audio presentation holds 6913 text rows and its
# references about 38k condition rows.
REFERENCE_OPTIONS: dict[str, Any] = {
    "max_model_len": 8192,
    "video_config": {
        "max_seconds": 5,
        "text_capacities": [8192],
        "max_condition_rows": 40960,
    },
}


@pytest.mark.gpus(4)
def test_base_reference_requests(
    deployments: Deployments, repository: Path, inputs: Path, tmp_path: Path
) -> None:
    requests = {
        name: _request(repository, name, inputs)
        for name in ("ref2va-image-voice-5s", "ref2va-video-voice-5s")
    }
    with _serve(
        deployments,
        repository,
        "minimax-h3",
        "ulysses4-reference",
        inputs,
        REFERENCE_OPTIONS,
    ) as server:
        _reference_requests(server, requests, tmp_path)


# The OmniRef reference DiT packs each condition into whole 128-row tiles,
# a video's token grid in tiles of 4 latent frames by 4 by 8 tokens, so the
# same video-plus-audio request takes 47,104 rows there: its 37 x 24 x 42
# reference video fills 10 x 6 x 6 tiles and its soundtrack and audio
# reference 4 tiles each, against 38,124 rows packed densely.
OMNIREF_OPTIONS: dict[str, Any] = {
    "max_model_len": 8192,
    "video_config": {
        "max_seconds": 5,
        "text_capacities": [8192],
        "max_condition_rows": 49152,
    },
}


@pytest.mark.gpus(4)
def test_omniref_reference_requests(
    deployments: Deployments, repository: Path, inputs: Path, tmp_path: Path
) -> None:
    # The OmniRef export reads the parts it omits from the Hugging Face
    # cache at the base revision it pins.
    requests = {
        name: _request(repository, name, inputs)
        for name in ("ref2va-image-voice-5s", "ref2va-video-voice-5s")
    }
    with _serve(
        deployments,
        repository,
        "fasth3-omniref",
        "ulysses4-reference",
        inputs,
        OMNIREF_OPTIONS,
    ) as server:
        _reference_requests(server, requests, tmp_path)


# The image-plus-audio request (`ref2va-image-voice-5s`) packs 7,808 condition
# rows on OmniRef when references are enlarged to the released pipeline's
# encoding size: its 2560x1440 reference image, enlarged to a 2048-pixel short
# edge, fills 57 whole 128-row tiles (7,296 rows of video latents) and the
# five-second voice four (two tracks of 207 rows, 414 rows of audio latents).
# This deployment states a 7,680-row condition capacity: each of
# `ref2va-image-voice-5s`'s condition products fits it and their packed rows do
# not. `ref2va-image-voice-5s`'s image without its voice fits.
SMALL_CAPACITY_OPTIONS: dict[str, Any] = {
    "mm_processor_kwargs": {"enlarge_references": True},
    "max_model_len": 8192,
    "video_config": {
        "max_seconds": 5,
        "text_capacities": [8192],
        "max_condition_rows": 7680,
    },
}


@pytest.mark.gpus(4)
def test_omniref_refuses_conditions_above_capacity(
    deployments: Deployments, repository: Path, inputs: Path, tmp_path: Path
) -> None:
    # Each of `ref2va-image-voice-5s`'s condition products fits its bound, and
    # the server counts its conditions in the denoiser's tiles and refuses it;
    # the deployment then serves its image-only form.
    packed = _request(repository, "ref2va-image-voice-5s", inputs)
    image_only = {
        **packed,
        "input_references": packed["input_references"][:1],
    }
    with (
        _serve(
            deployments,
            repository,
            "fasth3-omniref",
            "ulysses4-reference",
            inputs,
            SMALL_CAPACITY_OPTIONS,
        ) as server,
        media.api(server) as api,
    ):
        refused = api.post("/v1/videos/sync", json=packed)
        assert refused.status_code == 400, refused.text
        error = refused.json()["error"]
        assert error["type"] == "invalid_request_error", error
        message = error["message"]
        assert "7808" in message and "7680" in message, message
        assert "video_config.max_condition_rows" in message, message

        served = api.post("/v1/videos/sync", json=image_only)
        (tmp_path / "image_only.mp4").write_bytes(served.content)
        media.assert_generated(
            served, size=SIZE, frames=124, media_format=media.MINIMAX_H3
        )
