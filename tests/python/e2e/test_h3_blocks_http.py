"""H3 blocks placed on different ranks of one worker group."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from evoserve_testing import assets, client, media, packages
from evoserve_testing.deployments import Deployments
from evoserve_testing.packages import merged

pytestmark = [
    pytest.mark.e2e,
    pytest.mark.gpu,
    pytest.mark.model("minimax_h3"),
]

#: The resolution and length every request asks for.
SIZE = "1344x768"
FRAMES = 107


def _options(
    blocks: dict[str, Any], ranks: str, seconds: int = 4
) -> dict[str, Any]:
    """FastH3 on a worker group of `ranks` placing `blocks`, `seconds` long."""
    return merged(
        {
            "model": assets.CHECKPOINTS["fasth3"].model,
            "served_model_name": "FastH3",
            "max_running_requests": 1,
            "max_model_len": 1024,
            "video_config": {"max_seconds": seconds, "sizes": [SIZE]},
        },
        client.layout(
            [
                {
                    "id": "model",
                    "ranks": [ranks],
                    "queue_depth": 2,
                    "blocks": blocks,
                }
            ]
        ),
    )


@pytest.mark.gpus(2)
def test_a_prompt_encoded_on_another_rank_generates_the_same_video(
    deployments: Deployments, repository: Path
) -> None:
    """The text encoder on one rank, the denoiser and decoders on another.

    The prompt's features a call of the text encoder writes are read by
    the denoiser's calls on the other rank of the group, which receives
    them before its first call reads them. The video is the one a single
    rank holding every block generates, bit for bit: the same kernels
    compute every call.
    """
    request = media.t2va_request(
        "FastH3", "A paper boat drifts down a gutter.", FRAMES, 7, size=SIZE
    )
    split = {
        "text_encoder": {"ranks": [0]},
        "transformer": {"ranks": [1]},
        "video_decoder": {"ranks": [1], "distribution": "temporal_units"},
        "audio_decoder": {"ranks": [1], "distribution": "temporal_units"},
    }
    with (
        deployments.serve(
            _options(split, "cuda:0-1"), **packages.minimax_h3(repository)
        ) as server,
        media.api(server) as api,
    ):
        response = api.post("/v1/videos/sync", json=request)
        media.assert_generated(
            response, size=SIZE, frames=FRAMES, media_format=media.MINIMAX_H3
        )
        moved = response.content

    whole = {
        "text_encoder": {},
        "transformer": {},
        "video_decoder": {"distribution": "temporal_units"},
        "audio_decoder": {"distribution": "temporal_units"},
    }
    with (
        deployments.serve(
            _options(whole, "cuda:0"),
            name="whole",
            **packages.minimax_h3(repository),
        ) as server,
        media.api(server) as api,
    ):
        response = api.post("/v1/videos/sync", json=request)
        response.raise_for_status()
        media.assert_same_media(moved, response.content, tolerance=0)


@pytest.mark.gpus(2)
def test_a_clip_decoded_tile_by_tile_over_two_ranks_matches_one_rank(
    deployments: Deployments, repository: Path
) -> None:
    """The video decoder split over two ranks by tiles, against one rank.

    A clip's tiles decode independently: each rank of the split decodes its
    share and the rasters are gathered to both, which stitch the same clip.
    The video matches the one the first rank decodes alone, up to the
    rounding of the decoder's products over fewer tiles a call.
    """
    request = media.t2va_request(
        "FastH3", "A kite rises over a windy beach.", FRAMES, 11, size=SIZE
    )
    blocks = {
        "text_encoder": {"tensor_parallel_size": 2},
        "transformer": {
            "sequence_parallel": {"kind": "ulysses", "ulysses_degree": 2}
        },
        "audio_decoder": {"distribution": "temporal_units"},
    }
    videos = []
    for name, decoder in (
        (
            "tiles",
            {"sequence_parallel": {"kind": "allgather", "allgather_degree": 2}},
        ),
        ("units", {"distribution": "temporal_units"}),
    ):
        with (
            deployments.serve(
                _options({**blocks, "video_decoder": decoder}, "cuda:0-1"),
                name=name,
                **packages.minimax_h3(repository),
            ) as server,
            media.api(server) as api,
        ):
            response = api.post("/v1/videos/sync", json=request)
            media.assert_generated(
                response,
                size=SIZE,
                frames=FRAMES,
                media_format=media.MINIMAX_H3,
            )
            videos.append(response.content)
    media.assert_same_media(
        videos[0], videos[1], tolerance=media.BF16_COMPOSITION
    )


@pytest.mark.gpus(2)
def test_clips_dealt_over_two_ranks_match_one_rank_decoding_them_all(
    deployments: Deployments, repository: Path
) -> None:
    """The video decoder's temporal units dealt over two ranks, against one.

    The clips of a round decode at once, one on each rank, and each splice
    joins its clip to the timeline on the decoder's first rank, which the
    clip's raster is sent to. Every clip decodes with the same kernels on
    either rank, so the video is the one the first rank decoding every clip
    alone generates, bit for bit. Seven clips (124 frames, 5 seconds) end
    in a round of one.
    """
    seconds, frames = 5, 124
    request = media.t2va_request(
        "FastH3", "A heron wades through a misty marsh.", frames, 13, size=SIZE
    )
    blocks = {
        "text_encoder": {"tensor_parallel_size": 2},
        "transformer": {
            "sequence_parallel": {"kind": "ulysses", "ulysses_degree": 2}
        },
        "audio_decoder": {"distribution": "temporal_units"},
    }
    videos = []
    for name, decoder in (
        ("dealt", {"distribution": "temporal_units"}),
        ("alone", {"ranks": [0], "distribution": "temporal_units"}),
    ):
        with (
            deployments.serve(
                _options(
                    {**blocks, "video_decoder": decoder}, "cuda:0-1", seconds
                ),
                name=name,
                **packages.minimax_h3(repository),
            ) as server,
            media.api(server) as api,
        ):
            response = api.post("/v1/videos/sync", json=request)
            media.assert_generated(
                response,
                size=SIZE,
                frames=frames,
                media_format=media.MINIMAX_H3,
            )
            videos.append(response.content)
    media.assert_same_media(videos[0], videos[1], tolerance=0)
