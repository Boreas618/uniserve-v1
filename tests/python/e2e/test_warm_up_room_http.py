"""A deployment whose warm-up graphs outgrow the room beside its quota starts.

Qwen3 is served with ``mem_fraction_static`` 0.98, so the GPU's quota holds
all but a few GiB of the device. The start creates its KV cache to fill the
quota before the warm-up, and the warm-up instantiates every captured graph
twice (its executable and the copy kept for the standing update room) in the
memory outside it, which holds less than those instantiations take. The
warm-up's probe measures what a kernel node's instantiation takes on the
device, the start gives back the cache segments the projected instantiation
leaves no room for, and only then instantiates the rest; the deployment then
serves a greedy count.
"""

from __future__ import annotations

import pytest
from evoserve_testing import chat
from evoserve_testing.assets import CHECKPOINTS
from evoserve_testing.deployments import Deployments

pytestmark = [pytest.mark.e2e, pytest.mark.gpu, pytest.mark.model("qwen3")]

NAME = "qwen3-warm-up-room"

#: A short greedy count, whose numbers a served deployment writes.
COUNT = chat.body(
    NAME,
    "Count from 1 to 20, separated by commas and spaces. "
    "Write only the numbers.",
    256,
    **chat.GREEDY,
    **chat.NO_THINKING,
)


def test_a_quota_that_leaves_the_graphs_too_little_room_gives_cache_back(
    deployments: Deployments,
):
    config = {
        "model": CHECKPOINTS["qwen3"].model,
        "served_model_name": NAME,
        "mem_fraction_static": 0.98,
        "chat_config": {"reasoning_parser": "none"},
    }
    with deployments.serve(config) as server:
        response = chat.complete(
            server.base_url, COUNT, server.scaled(chat.COMPLETION_S)
        )

    numbers = [part.strip() for part in chat.content(response).split(",")]
    assert numbers[:20] == [str(number) for number in range(1, 21)], response
