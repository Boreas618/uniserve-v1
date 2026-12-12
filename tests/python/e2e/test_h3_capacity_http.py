"""Startup-captured capacity layouts serve every admitted H3 request shape."""

from __future__ import annotations

from pathlib import Path

import pytest
from hlse_testing import assets, client, media, packages
from hlse_testing.deployments import Deployments
from hlse_testing.packages import merged

pytestmark = [
    pytest.mark.e2e,
    pytest.mark.gpu,
    pytest.mark.model("minimax_h3"),
]

#: The resolution every request asks for, one of the default deployment's.
SIZE = "1344x768"
# Every output length the [4, 15] second API range produces at 24 fps.
FRAME_COUNTS = tuple(107 + 17 * index for index in range(16))
# Prompt lengths around and between the text capacities: the listed 1024 and
# the prompt capacity `max_model_len`, 16384.
PROMPT_TOKENS = (1, 777, 1024, 1025, 3000, 16384, 9000, 64)
TEXT_CAPACITIES = [1024]


def _request(prompt: str, seconds: float, seed: int) -> dict[str, object]:
    """A t2va request at :data:`SIZE` for a duration the server aligns to
    frames.
    """  # noqa: D205
    return {
        "model": "FastH3",
        "prompt": prompt,
        "size": SIZE,
        "seconds": seconds,
        "seed": seed,
    }


@pytest.mark.gpus(4)
def test_every_admitted_duration_and_prompt_length_replays(
    deployments: Deployments, repository: Path
) -> None:
    """Serve the complete admitted range from startup-captured graphs.

    Startup captures every admitted duration at two text capacities. Each
    of the 16 output lengths is then requested once, at a fractional
    duration, with prompt lengths at, around and between the capacities.
    Every request returns complete media of its aligned length, and serving
    captures nothing. A rank captures the calls a request's plan repeats,
    which are its denoising steps, and computes every other call eagerly, so
    a request replays one graph per step of the deployment's schedule. Two
    requests of different layouts then run concurrently on the two request
    slots, and each matches its own isolated execution.
    """
    tokenizer = media.tokenizer(assets.CHECKPOINTS["fasth3"])

    with (
        deployments.serve(
            merged(
                packages.minimax_h3_ulysses4(),
                {
                    "model": assets.CHECKPOINTS["fasth3"].model,
                    "served_model_name": "FastH3",
                    "max_running_requests": 2,
                    "max_model_len": 16384,
                    "video_config": {
                        "max_seconds": 15,
                        "text_capacities": TEXT_CAPACITIES,
                    },
                },
            ),
            **packages.minimax_h3(repository),
        ) as server,
        media.api(server) as api,
    ):
        capabilities = api.get("/v1/capabilities").json()["video"]["model"]
        assert (
            capabilities["min_seconds"],
            capabilities["max_seconds"],
            capabilities["model_max_seconds"],
        ) == (4.0, 15.0, 15.0)
        # Every request runs the deployment's schedule, one call of the
        # denoiser per step.
        steps = capabilities["num_inference_steps"]

        for index, frames in enumerate(FRAME_COUNTS):
            # Eight frames short of the output length, which extends to it.
            seconds = (frames - 8) / 24
            tokens = PROMPT_TOKENS[index % len(PROMPT_TOKENS)]
            before = media.graph_dispatches(
                server, "graph_capture", "graph_replay"
            )
            response = api.post(
                "/v1/videos/sync",
                json=_request(
                    media.exact_prompt(tokenizer, tokens), seconds, 2000 + index
                ),
            )
            media.assert_generated(
                response,
                size=SIZE,
                frames=frames,
                media_format=media.MINIMAX_H3,
            )
            after = media.graph_dispatches(
                server, "graph_capture", "graph_replay"
            )
            assert after["graph_capture"] == before["graph_capture"], (
                seconds,
                tokens,
            )
            # The denoising steps are the only calls the request's plan
            # repeats, so each of them replays its captured graph and no
            # other call does. A batch counts once, whichever number of
            # ranks replayed it.
            assert after["graph_replay"] - before["graph_replay"] == steps, (
                seconds,
                tokens,
            )

        # Two layouts in flight together keep their own slots and state.
        payloads = [
            _request(media.exact_prompt(tokenizer, 500), 7.3, 3001),
            _request(media.exact_prompt(tokenizer, 9000), 12.2, 3002),
        ]
        ids = [
            api.post("/v1/videos", json=payload).json()["id"]
            for payload in payloads
        ]
        for payload, job_id in zip(payloads, ids, strict=True):
            content = media.job_video(server, job_id)
            isolated = api.post("/v1/videos/sync", json=payload)
            isolated.raise_for_status()
            media.assert_same_media(
                content.content,
                isolated.content,
                tolerance=media.BF16_COMPOSITION,
            )


@pytest.mark.gpus(1)
def test_a_clip_shorter_than_the_longest_admitted_is_served(
    deployments: Deployments, repository: Path
) -> None:
    """A 10-second deployment serves its shortest clip and its longest.

    The longest clip comes with a prompt that fills its text capacity.
    A clip's length sets the denoiser's sequence extents, for which kernels
    are compiled (the sparse attention's tile selection compiles one module
    per power-of-two of its key tiles), and serving compiles nothing: the
    start's profile computes every admitted length, so a 4-second clip, far
    below the longest, is served with the modules it needs. A call's tensors
    over the prompt's own tokens grow with them, so the profile measures a
    prompt as long as its capacity, and the region it sizes holds the
    longest clip's calls over a 1024-token prompt.
    """
    layout = client.layout(
        [
            {
                "id": "model",
                "ranks": ["cuda:0"],
                "queue_depth": 2,
                "blocks": {
                    "transformer": {},
                    "text_encoder": {},
                    "video_decoder": {"distribution": "temporal_units"},
                    "audio_decoder": {"distribution": "temporal_units"},
                },
            }
        ]
    )
    shortest = FRAME_COUNTS[0]
    with (
        deployments.serve(
            merged(
                {
                    "model": assets.CHECKPOINTS["fasth3"].model,
                    "served_model_name": "FastH3",
                    "max_running_requests": 1,
                    "max_model_len": 1024,
                    # One GPU holds the weights and a 10-second clip's calls
                    # only beside a larger share of its memory than the
                    # default.
                    "mem_fraction_static": 0.9,
                    "video_config": {
                        "max_seconds": 10,
                        "sizes": [SIZE],
                        "text_capacities": TEXT_CAPACITIES,
                    },
                },
                layout,
            ),
            **packages.minimax_h3(repository),
        ) as server,
        media.api(server) as api,
    ):
        request = media.t2va_request(
            "FastH3", "A heron lands on a misty pond.", shortest, 41, size=SIZE
        )
        response = api.post("/v1/videos/sync", json=request)
        media.assert_generated(
            response, size=SIZE, frames=shortest, media_format=media.MINIMAX_H3
        )

        longest = 243
        tokenizer = media.tokenizer(assets.CHECKPOINTS["fasth3"])
        request = media.t2va_request(
            "FastH3",
            media.exact_prompt(tokenizer, TEXT_CAPACITIES[0]),
            longest,
            43,
            size=SIZE,
        )
        response = api.post("/v1/videos/sync", json=request)
        media.assert_generated(
            response, size=SIZE, frames=longest, media_format=media.MINIMAX_H3
        )
