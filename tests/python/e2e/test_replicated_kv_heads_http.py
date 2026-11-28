"""Generation by a tensor group larger than the model's key/value heads.

Qwen3.6-35B-A3B has 2 key/value heads: a tensor group of four ranks of this
host holds each on two consecutive ranks, and its outputs agree with one
device's by the rule below.

Qwen3-30B-A3B has 32 query and 4 key/value heads. A tensor group of eight
ranks, four on this host and four on a second host, divides the query heads
and replicates each key/value head on two consecutive ranks, as vLLM does
when the tensor-parallel size is a multiple of the key/value heads: each rank
projects and caches the one key/value head its four query heads read under
grouped-query attention. Its greedy chat outputs agree with the outputs of a
tensor group of four ranks on this host, which divides both, by the rule of
vLLM's ``check_logprobs_close``
(:func:`evoserve_testing.chat.assert_logprobs_close`): the tokens are equal,
or at their first difference each side's token is among the other side's
five most likely tokens, as a change in reduction order may break a near
tie. Two outputs that agree on every position both reached have the same
length.

The Qwen3-30B-A3B case's second host is the run's peer host (``--peer-host``,
:mod:`evoserve_testing.remote`); without one the test is skipped. The case
leases four GPUs of this host and its daemon on the second host runs on the
run's ``--peer-devices`` there, four of them.
"""

from __future__ import annotations

import pytest
from evoserve_testing import chat
from evoserve_testing.assets import CHECKPOINTS
from evoserve_testing.deployments import Deployments, two_hosts
from evoserve_testing.packages import merged
from evoserve_testing.remote import RemoteHost

# Each case serves on four GPUs of this host.
pytestmark = [pytest.mark.e2e, pytest.mark.gpu, pytest.mark.gpus(4)]

SERVED_MODEL = "model"
PROMPT = "Name a primary color."
MAX_TOKENS = 32
# Candidates each generated position reports for the comparison.
TOP_LOGPROBS = 5

# A position's sampled token with its most likely candidates.
Ranked = list[tuple[str, set[str]]]


def _ranked(base_url: str) -> Ranked:
    """The prompt's greedy tokens with their most likely candidates.

    The candidates rank the model's whole distribution: a top-k or nucleus
    cutoff from the checkpoint's generation defaults would leave fewer than
    ``TOP_LOGPROBS`` tokens with a finite score.
    """
    response = chat.complete(
        base_url,
        chat.body(
            SERVED_MODEL,
            PROMPT,
            MAX_TOKENS,
            **chat.GREEDY,
            **chat.NO_THINKING,
            logprobs=True,
            top_logprobs=TOP_LOGPROBS,
        ),
    )
    return chat.ranked_tokens(response)


def _compare(expected: Ranked, actual: Ranked, context: str) -> None:
    """Holds `actual` to `expected` by vLLM's near-tie rule; two outputs that
    agree on every position both reached have the same length.
    """  # noqa: D205
    chat.assert_logprobs_close(expected, actual, context)
    tokens = [token for token, _ in actual]
    wanted = [token for token, _ in expected]
    if tokens[: len(wanted)] == wanted[: len(tokens)]:
        # No position differs, so neither output may stop before the other.
        assert len(tokens) == len(wanted), (
            f"{context}: {len(tokens)} tokens, expected {len(wanted)}"
        )


@pytest.mark.model("qwen3.6")
def test_a_tensor_group_of_four_replicates_two_kv_heads(
    deployments: Deployments,
):
    model = {
        "model": CHECKPOINTS["qwen3.6"].model,
        "served_model_name": SERVED_MODEL,
    }
    with deployments.serve(model, name="one-device") as server:
        whole = _ranked(server.base_url)
    with deployments.serve(
        {**model, "tensor_parallel_size": 4}, name="replicated"
    ) as server:
        replicated = _ranked(server.base_url)

    _compare(whole, replicated, "a tensor group of 4 against one device")


@pytest.mark.model("qwen3")
@pytest.mark.parametrize("experts", ["split", "whole"])
def test_a_tensor_group_larger_than_the_kv_heads_generates_the_divided_outputs(
    deployments: Deployments, peer_host: RemoteHost, experts: str
):
    # Both groups hold the experts alike: each rank its block of every
    # expert's 768 intermediate features (192 of them in the group of 4, 96
    # in the group of 8, which the routed product's layouts pad to 128), or
    # whole experts, 32 and 16 a rank, so that the groups differ by their
    # attention's split alone.
    model = {
        "model": CHECKPOINTS["qwen3"].model,
        "served_model_name": SERVED_MODEL,
        "moe_config": {"expert_parallel": experts == "whole"},
    }

    # The reference: four ranks of this host, one key/value head each.
    with deployments.serve(
        {**model, "tensor_parallel_size": 4}, name="divided"
    ) as server:
        divided = _ranked(server.base_url)

    # Eight ranks over both hosts: the shorthand spreads the group's ranks
    # over this host and the hosts after it in equal blocks, four a host, and
    # rank `r` holds key/value head `r / 2`.
    config = merged(
        two_hosts(peer_host),
        {
            **model,
            "tensor_parallel_size": 8,
            "device_config": {"worker_hosts": [peer_host.name]},
        },
    )
    with (
        deployments.serve(config, serving=False, name="replicated") as server,
        deployments.follower(peer_host, server),
    ):
        replicated = _ranked(server.base_url)

    _compare(divided, replicated, "a tensor group of 8 against one of 4")
