"""A revision is served from the checkpoint it resolved to, across a restart.

Qwen3-30B-A3B serves on one GPU, its package naming the repository at a
pinned commit (``<owner>/<name>@<commit>``). The leader resolves the
checkpoint before the deployment's first revision begins, and the revision
records the source it resolved to, locked at that commit
(``checkpoints.model`` of its ``revision.toml``,
``hf://<owner>/<name>@<commit>``; ``docs/configuration.md``, Revisions).
The node is stopped and started again on the same package: it starts the
same revision, resolves the lock its record states, and serves again, with
no new revision written and the record unchanged.
"""

from __future__ import annotations

import tomllib
from typing import Any

import pytest
from evoserve_testing import admin, chat
from evoserve_testing.assets import CHECKPOINTS
from evoserve_testing.deployments import Deployments
from evoserve_testing.servers import Server

pytestmark = [pytest.mark.e2e, pytest.mark.gpu, pytest.mark.model("qwen3")]

NAME = "qwen3-locked"

#: Qwen3 under :data:`NAME` at its pinned commit, with few captured graphs
#: and a small device arena: the case starts it twice. 3 GiB holds 32768
#: tokens of Qwen3-30B-A3B's BF16 keys and values (48 layers, 4 KV heads of
#: 128 dimensions: 96 KiB a token).
OPTIONS: dict[str, Any] = {
    "model": CHECKPOINTS["qwen3"].model,
    "served_model_name": NAME,
    "kv_cache_config": {"arena_bytes": 3 << 30},
    "chat_config": {"reasoning_parser": "none"},
    "cuda_graph_config": {
        "prefill_token_sizes": [512],
        "decode_batch_sizes": [1, 2],
    },
}

#: A short greedy question each start answers.
QUESTION = chat.body(
    NAME,
    "What is 17 times 23? Answer with the number only.",
    16,
    **chat.GREEDY,
    **chat.NO_THINKING,
)


def _record(server: Server) -> tuple[int, dict[str, Any]]:
    """The current revision of `server`'s deployment and its record."""
    number = admin.current(server).revision
    stored = admin.state_directory(server) / "revisions" / str(number)
    return number, tomllib.loads((stored / "revision.toml").read_text())


def test_a_restarted_revision_is_served_from_its_locked_checkpoint(
    deployments: Deployments,
) -> None:
    """The first start's revision records the commit the pinned model
    resolved to; the node started again on the same package serves that
    revision again, resolving its lock, without writing another.
    """  # noqa: D205
    pinned = CHECKPOINTS["qwen3"]
    locked = f"hf://{pinned.repository}@{pinned.revision}"

    with deployments.serve(OPTIONS, name=NAME, log="first") as server:
        first, record = _record(server)
        answered = chat.content(chat.complete(server.base_url, QUESTION))
    assert record["checkpoints"] == {"model": locked}, record
    assert "391" in answered, answered

    with deployments.serve(OPTIONS, name=NAME, log="restart") as server:
        restarted, restored = _record(server)
        answered = chat.content(chat.complete(server.base_url, QUESTION))
    assert restarted == first, "the restart starts the same revision"
    assert restored["checkpoints"] == record["checkpoints"], restored
    assert "391" in answered, answered
