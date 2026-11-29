"""FastH3 Omni serves reference requests on four GPUs of one host.

The FastH3 Omni export (``fasth3-omniref``) is a ``ref2va`` student: its
``transformer_ref`` denoiser generates video and audio from a prompt and
image, video and audio references. The deployment places that denoiser
under Ulysses over four ranks, the text encoder under tensor parallelism
over the same four, and the video decoder split by tiles over them.

The protocol's reference media (``minimax-h3-inputs``) are unpublished, so
the references here are synthetic until they are: a picture, a voice track
and a video with a soundtrack, written with PyAV into the deployment's
``media_config.directory``. Each response is a complete MP4 at the served
size and the stated frame count; the test records each request's seconds
from submission to the last byte in ``seconds.json`` beside its videos.
"""

from __future__ import annotations

import json
import time
from fractions import Fraction
from pathlib import Path
from typing import Any

import av
import httpx
import numpy as np
import pytest
from evoserve_testing import assets, client, media, packages
from evoserve_testing.deployments import Deployments
from evoserve_testing.packages import merged
from PIL import Image

pytestmark = [
    pytest.mark.e2e,
    pytest.mark.gpu,
    pytest.mark.model("minimax_h3"),
]

NAME = "MiniMax-H3-OmniRef"
SIZE = "1344x768"

#: The MiniMax-H3 workloads of the evaluation guide.
WORKLOADS = Path("docs", "minimax_h3", "evaluation", "workloads")

#: The latency workload's shapes the long requests take, as (prompt tokens,
#: frames): 10 s and 5 s clips of 1000-token prompts.
SHAPES = [(1000, 243), (1000, 124)]

#: The latency workload's rows of each shape served after its warmup rows.
MEASURED_PER_SHAPE = 2

#: The subject definition that names the picture reference in a prompt.
SUBJECT = "subject_definitions:\n<Subject 1> is the figure in <Picture 1>.\n\n"

#: Audio sample rate of the synthetic tracks, in hertz.
RATE = 48000


def _rows(repository: Path, name: str) -> list[dict[str, Any]]:
    path = repository / WORKLOADS / name
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def _picture(path: Path) -> None:
    """A 1024x576 PNG: a red disc on a blue-to-green gradient."""
    y, x = np.mgrid[0:576, 0:1024]
    pixels = np.zeros((576, 1024, 3), np.uint8)
    pixels[..., 1] = (x * 255 // 1023).astype(np.uint8)
    pixels[..., 2] = (255 - y * 255 // 575).astype(np.uint8)
    pixels[(x - 512) ** 2 + (y - 288) ** 2 < 160**2] = (220, 30, 30)
    Image.fromarray(pixels).save(path)


def _encode_tone(
    container: av.container.OutputContainer,
    stream: av.audio.stream.AudioStream,
    seconds: float,
) -> None:
    """Mux `seconds` of a 220 Hz tone, amplitude-modulated at 3 Hz, into the
    mono AAC `stream` of `container`.
    """  # noqa: D205
    t = np.arange(int(seconds * RATE)) / RATE
    envelope = (1 + np.sin(2 * np.pi * 3 * t)) / 2
    samples = (0.3 * np.sin(2 * np.pi * 220 * t) * envelope).astype(np.float32)

    # AAC frames hold 1024 samples; each frame's timestamp counts samples.
    for start in range(0, len(samples), 1024):
        frame = av.AudioFrame.from_ndarray(
            samples[None, start : start + 1024], format="fltp", layout="mono"
        )
        frame.sample_rate = RATE
        frame.pts = start
        frame.time_base = Fraction(1, RATE)
        container.mux(stream.encode(frame))
    container.mux(stream.encode(None))


def _voice(path: Path) -> None:
    """A four-second mono tone, AAC in an M4A."""
    with av.open(str(path), "w", format="mp4") as container:
        stream = container.add_stream("aac", rate=RATE, layout="mono")
        _encode_tone(container, stream, 4.0)


def _clip(path: Path) -> None:
    """A two-second 640x360 24 fps H.264 clip of a disc moving right, with a
    tone soundtrack.
    """  # noqa: D205
    with av.open(str(path), "w", format="mp4") as container:
        # A container takes every stream before its first packet.
        stream = container.add_stream("libx264", rate=24)
        stream.width, stream.height, stream.pix_fmt = 640, 360, "yuv420p"
        soundtrack = container.add_stream("aac", rate=RATE, layout="mono")
        y, x = np.mgrid[0:360, 0:640]
        for index in range(48):
            pixels = np.full((360, 640, 3), 40, np.uint8)
            disc = (x - 120 - index * 8) ** 2 + (y - 180) ** 2 < 60**2
            pixels[disc] = (240, 200, 20)
            frame = av.VideoFrame.from_ndarray(pixels, format="rgb24")
            container.mux(stream.encode(frame))
        container.mux(stream.encode(None))
        _encode_tone(container, soundtrack, 2.0)


def _generate(
    api: httpx.Client, request: dict[str, Any], frames: int, video: Path
) -> float:
    """Serve `request`, assert a complete MP4 of `frames` frames at
    :data:`SIZE`, write it to `video` and return the request's seconds.
    """  # noqa: D205
    started = time.monotonic()
    response = api.post("/v1/videos/sync", json=request)
    seconds = time.monotonic() - started
    media.assert_generated(
        response, size=SIZE, frames=frames, media_format=media.MINIMAX_H3
    )
    video.write_bytes(response.content)
    return seconds


@pytest.mark.gpus(4)
def test_omni_serves_each_reference_kind_and_long_prompts(
    deployments: Deployments, repository: Path, tmp_path: Path
) -> None:
    """Image, image-plus-voice and video-plus-voice references each serve a
    5 s clip; image-referenced 1000-token prompts serve 10 s and 5 s clips.
    """  # noqa: D205
    inputs = (tmp_path / "inputs").resolve()
    inputs.mkdir()
    _picture(inputs / "picture.png")
    _voice(inputs / "voice.m4a")
    _clip(inputs / "clip.mp4")
    picture = {"type": "image", "url": f"file://{inputs / 'picture.png'}"}
    voice = {"type": "audio", "url": f"file://{inputs / 'voice.m4a'}"}
    clip = {"type": "video", "url": f"file://{inputs / 'clip.mp4'}"}

    layout = client.layout(
        [
            {
                "id": "model",
                "ranks": ["cuda:0-3"],
                "queue_depth": 6,
                "blocks": {
                    "transformer_ref": {
                        "sequence_parallel": {
                            "kind": "ulysses",
                            "ulysses_degree": 4,
                        }
                    },
                    "text_encoder": {"tensor_parallel_size": 4},
                    "video_decoder": {
                        "sequence_parallel": {
                            "kind": "allgather",
                            "allgather_degree": 4,
                        }
                    },
                    "audio_decoder": {"distribution": "temporal_units"},
                },
            }
        ]
    )
    # 10 s clips of 1000-token prompts; 16,384 condition rows hold the
    # picture's or the clip's tiles beside the voice's.
    options = merged(
        {
            "model": assets.CHECKPOINTS["fasth3-omniref"].model,
            "served_model_name": NAME,
            "max_running_requests": 2,
            "max_model_len": 4096,
            "dtype": "bfloat16",
            "mem_fraction_static": 0.70,
            "media_config": {"directory": str(inputs)},
            "video_config": {
                "max_seconds": 10.0,
                "sizes": [SIZE],
                "text_capacities": [4096],
                "max_condition_rows": 16384,
            },
        },
        layout,
    )

    warmup = [
        row
        for row in _rows(repository, "fasth3-warmup.jsonl")
        if (row["prompt_len"], row["num_frames"]) in SHAPES
    ]
    latency = _rows(repository, "fasth3-latency.jsonl")
    measured = [
        row
        for shape in SHAPES
        for row in [
            row
            for row in latency
            if (row["prompt_len"], row["num_frames"]) == shape
        ][:MEASURED_PER_SHAPE]
    ]

    seconds: dict[str, float] = {}
    with (
        deployments.serve(options, **packages.minimax_h3(repository)) as server,
        media.api(server) as api,
    ):
        video = api.get("/v1/capabilities").json()["video"]["model"]
        assert video["tasks"] == ["ref2va"]

        prompt = SUBJECT + (
            "<Subject 1> drifts slowly across a calm scene while a voice hums."
        )
        kinds = {
            "image": [picture],
            "image-voice": [picture, voice],
            "video-voice": [clip, voice],
        }
        for name, references in kinds.items():
            request = {
                "model": NAME,
                "prompt": prompt,
                "num_frames": 124,
                "seed": 42,
                "input_references": references,
            }
            seconds[name] = _generate(
                api, request, 124, tmp_path / f"{name}.mp4"
            )

        for row in warmup + measured:
            request = {
                "model": NAME,
                "prompt": SUBJECT + row["prompt"],
                "size": SIZE,
                "num_frames": row["num_frames"],
                "seed": row["seed"],
                "input_references": [picture],
            }
            label = ("warmup-" if row in warmup else "") + row["id"]
            seconds[label] = _generate(
                api, request, row["num_frames"], tmp_path / f"{label}.mp4"
            )

    (tmp_path / "seconds.json").write_text(json.dumps(seconds, indent=1))
    print("SECONDS", json.dumps(seconds))
