"""End-to-end: handoffs between tensor-parallel degrees, on one host.

A prefill replica hands its requests to a decode replica of another
tensor-parallel degree.
The handoff's import reshards every page of the attention layers' keys and
values and every gated delta layer's recurrent state by the heads and
channels each rank holds, as the model declares them (``Context::shard``):
the decode replica computes none of the prompt and continues as an undivided
deployment does. Qwen3.6-35B-A3B is served with its two key/value heads, so a
replica of two ranks holds one head on each rank and one of one rank both;
its gated delta layers split their value heads and their query, key and value
channels. Each direction runs: TP1 to TP2, which splits every page between
two ranks, and TP2 to TP1, which joins two ranks' halves into one page. The
responses are held to an undivided deployment's by vLLM's near-tie rule,
since the prefill replica computes a prompt's tail past its last block
boundary in a chunk of its own.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from hlse_testing import client, handoffs
from hlse_testing.deployments import Deployments
from hlse_testing.packages import merged

# The module's cases share three GPUs: the undivided reference serves on the
# first, and the replicas of one and two tensor-parallel ranks on all three.
pytestmark = [
    pytest.mark.e2e,
    pytest.mark.gpu,
    pytest.mark.model("qwen3.6"),
    pytest.mark.gpus(3),
]


def _degrees(prefill: int, decode: int) -> dict[str, Any]:
    """Two replicas on this host's GPUs, the prefill replica of `prefill`
    tensor-parallel ranks on the first ones and the decode replica of
    `decode` on the next ones: replicas of other layouts, whose arena pages
    and recurrent states a handoff reshards between their ranks.
    """  # noqa: D205
    groups = []
    first = 0
    for index, degree in enumerate((prefill, decode)):
        groups.append(
            {
                "id": f"model-{index}",
                "ranks": [f"cuda:{first + rank}" for rank in range(degree)],
                "queue_depth": 2,
                "blocks": {"model": {"tensor_parallel_size": degree}},
            }
        )
        first += degree
    return merged(client.layout(groups), {"data_parallel_size": 2})


@pytest.fixture(scope="module")
def reference(module_deployments: Deployments) -> handoffs.Ranked:
    """Each hybrid prompt's greedy tokens on an undivided deployment of one
    GPU, with the tokens ranked beside them.
    """  # noqa: D205
    with module_deployments.serve(
        handoffs.HYBRID_OPTIONS, name="hybrid-undivided"
    ) as server:
        return handoffs.hybrid_ranked(server.base_url)


@pytest.mark.parametrize(("prefill", "decode"), [(1, 2), (2, 1)])
def test_a_hybrid_model_is_transferred_between_tensor_parallel_degrees(
    repository: Path,
    deployments: Deployments,
    reference: handoffs.Ranked,
    prefill: int,
    decode: int,
):
    with deployments.serve(
        merged(handoffs.HYBRID_OPTIONS, _degrees(prefill, decode)),
        name=f"hybrid-tp{prefill}-tp{decode}",
        calibration=deployments.calibration(),
        **handoffs.schedule(repository),
    ) as server:
        handoffs.assert_transferred_without_prompt(server, reference)


@pytest.mark.parametrize(("prefill", "decode"), [(1, 2), (2, 1)])
def test_streaming_kv_follow_reshards_multi_chunk_hybrid_prompt(
    repository: Path,
    deployments: Deployments,
    reference: handoffs.Ranked,
    prefill: int,
    decode: int,
):
    """Multi-chunk hybrid prefill streams committed attention KV blocks across
    TP degrees while keeping recurrent/overwritten state for the final handoff,
    matching the undivided reference without recomputing prompt tokens on
    decode.
    """  # noqa: D205
    with deployments.serve(
        merged(
            handoffs.HYBRID_OPTIONS,
            {"scheduler_config": {"chunked_prefill_size": 256}},
            _degrees(prefill, decode),
        ),
        name=f"hybrid-follow-tp{prefill}-tp{decode}",
        calibration=deployments.calibration(),
        **handoffs.schedule(repository),
    ) as server:
        handoffs.assert_transferred_without_prompt(server, reference)
