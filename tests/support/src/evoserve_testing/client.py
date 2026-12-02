"""The deployment layouts the end-to-end cases' packages state.

What a deployment measures is read through its admin socket
(:mod:`evoserve_testing.admin`).
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any


def layout(groups: list[Mapping[str, Any]]) -> dict[str, Any]:
    """The options of a deployment layout: each entry of `groups` is one
    ``[[worker_groups]]`` table of the package's options, such as
    ``{"id": "model", "ranks": ["cuda:0-1"], "queue_depth": 2, "blocks":
    {"model": {"tensor_parallel_size": 2}}}``.
    """  # noqa: D205
    return {"worker_groups": [dict(group) for group in groups]}


def dedicated_experts() -> dict[str, Any]:
    """The options of an expert epoch of two worker groups on a case's two
    GPUs: attention on the first and the routed experts on the second,
    exchanging tokens through the kernel registered for the
    ``expert_exchange`` operator's keys (``docs/expert_parallelism.md``).
    """  # noqa: D205
    groups = [
        {
            "id": "attention",
            "ranks": ["cuda:0"],
            "queue_depth": 2,
            "blocks": {"model": {}},
        },
        {
            "id": "experts",
            "role": "experts",
            "ranks": ["cuda:1"],
            "queue_depth": 2,
        },
    ]
    return layout(groups)
