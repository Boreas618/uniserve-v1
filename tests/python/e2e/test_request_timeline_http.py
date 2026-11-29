"""A request's timeline across its processes, read through ``/admin/query``.

Every request is traced (``docs/profiling.md``, Request timelines): the
daemon gives it a trace id as it receives it, the engine's handler records
its stages under that id and every request it lowers carries it to the
scheduler, whose membership records join it to its batches and so to their
worker spans. Qwen3 serves on one GPU, and one greedy chat completion is
read back from the observation store by SQL:

- **Its event names its trace id.** The request's ``request`` event states
  the id as its ``request`` field.
- **Its spans name the same id, in every process of its path.** The
  daemon's ``receive``, ``route``, ``submit`` and ``send``; the handler's
  ``parse``, ``template``, ``tokenize``, ``detokenize`` and ``assemble``;
  the scheduler's ``enqueue``, ``admit``, ``grow`` and the membership records
  of its batches (``batch``), each naming a batch.
- **Its batches reach the workers.** Each batch it was a member of has the
  worker's ``launch`` span.
"""

from __future__ import annotations

import pytest
from evoserve_testing import admin, chat
from evoserve_testing.assets import CHECKPOINTS
from evoserve_testing.deployments import Deployments

pytestmark = [pytest.mark.e2e, pytest.mark.gpu, pytest.mark.model("qwen3")]

SERVED_MODEL = "qwen3"

MAX_TOKENS = 8

#: The stages of the request's own path, by the process that records them.
STAGES = {
    ("daemon", "receive"),
    ("daemon", "route"),
    ("daemon", "submit"),
    ("daemon", "send"),
    ("handler", "parse"),
    ("handler", "template"),
    ("handler", "tokenize"),
    ("handler", "detokenize"),
    ("handler", "assemble"),
    ("scheduler", "enqueue"),
    ("scheduler", "admit"),
    ("scheduler", "grow"),
    ("scheduler", "batch"),
}


def test_a_request_s_spans_name_its_trace_id_in_every_process(
    deployments: Deployments,
) -> None:
    config = {
        "model": CHECKPOINTS["qwen3"].model,
        "served_model_name": SERVED_MODEL,
        "max_model_len": 4096,
    }
    with deployments.serve(config, name="request-timeline") as server:
        moment = admin.now(server)
        chat.complete(
            server.base_url,
            chat.body(SERVED_MODEL, "Name a color.", MAX_TOKENS, **chat.GREEDY),
        )

        requests = admin.query(
            server,
            "SELECT fields['request'] AS request FROM events "
            f"WHERE kind = 'request' AND CAST(time AS BIGINT) > {moment}",
        )
        assert len(requests) == 1, requests
        trace = requests[0]["request"]
        assert trace, requests

        spans = admin.query(
            server,
            "SELECT labels['process'] AS process, fields['stage'] AS stage, "
            "fields['batch'] AS batch, fields['start'] AS start, "
            "fields['end'] AS end FROM events "
            f"WHERE kind = 'span' AND fields['request'] = '{trace}'",
        )
        stages = {(span["process"], span["stage"]) for span in spans}
        assert stages == STAGES, sorted(stages)
        for span in spans:
            assert int(span["start"]) <= int(span["end"]), span

        batches = {span["batch"] for span in spans if span["stage"] == "batch"}
        assert batches and None not in batches, spans
        for batch in batches:
            launches = admin.query(
                server,
                "SELECT fields['stage'] AS stage FROM events "
                f"WHERE kind = 'span' AND labels['process'] = 'worker' "
                f"AND fields['batch'] = '{batch}'",
            )
            assert {"stage": "launch"} in launches, (batch, launches)
