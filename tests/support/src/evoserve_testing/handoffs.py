"""What the prefill-to-decode handoff cases share.

The deployment crate whose schedule hands requests off, the decode replica's
import counters, and the hybrid model's case, whose decode replica must
compute none of a prompt.

``tests/python/e2e/test_prefill_decode_http.py`` hands requests off between
replicas of one layout, and ``tests/python/e2e/test_reshard_handoff_http.py``
between replicas of other tensor-parallel degrees, whose import reshards the
pages and recurrent states by the shards the model declares.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from evoserve_testing import admin, chat
from evoserve_testing.assets import CHECKPOINTS
from evoserve_testing.servers import Server

#: The ``main`` of a deployment whose schedule is ``disaggregation``, and of
#: one whose schedule is the built-in ``arrival``, which hands nothing off.
DISAGGREGATED = "fn main() {\n    disaggregation::register();\n}\n"
UNDIVIDED = "fn main() {\n    arrival::register();\n}\n"

#: The decode replica's import counters: the imports responded ``Imported``
#: and those responded ``Failed``.
IMPORTS = "evoserve_request_imports_total"
FAILED_IMPORTS = "evoserve_request_import_failures_total"

#: How long the scheduler's report may take to count the imports of the
#: requests a case responded, in seconds: thirty report periods
#: (``worker_config.report_period``, a second).
REPORTED_S = 30

#: The graphs every deployment of the handoff cases captures: the divided
#: deployments capture the graphs the undivided one does, so that each
#: replica computes its part of a request as the undivided deployment
#: computes it.
GRAPHS: dict[str, Any] = {
    "cuda_graph_config": {
        "prefill_token_sizes": [1024],
        "decode_batch_sizes": [1, 2, 4, 8],
    },
}

#: The hybrid case's model and the prompts its handoffs carry: prompts of
#: several blocks, whose tokens past the last block boundary the decode
#: replica computes.
HYBRID_MODEL = "qwen3.6-prefill-decode"
HYBRID_OPTIONS: dict[str, Any] = {
    "model": CHECKPOINTS["qwen3.6"].model,
    "served_model_name": HYBRID_MODEL,
    **GRAPHS,
}
HYBRID_PROMPTS = (
    chat.long_prompt(12),
    chat.long_prompt(25),
    chat.long_prompt(40),
)
HYBRID_MAX_TOKENS = 48

#: The tokens the decode replica's batches computed, a counter of each
#: replica's scheduler reports.
BATCH_TOKENS = "evoserve_batch_tokens_total"

#: Each prompt's greedy tokens with the tokens ranked beside them
#: (:func:`evoserve_testing.chat.ranked_tokens`).
Ranked = list[list[tuple[str, set[str]]]]


def schedule(repository: Path) -> dict[str, Any]:
    """The ``dependencies`` and ``main`` of a deployment crate whose
    schedule is the package ``disaggregation``.
    """  # noqa: D205
    return {
        "dependencies": {
            "evoserve": {"path": str(repository / "sdk" / "evoserve")},
            "disaggregation": {
                "path": str(
                    repository / "packages" / "schedules" / "disaggregation"
                )
            },
            "arrival": {
                "path": str(repository / "packages" / "schedules" / "arrival")
            },
        },
        "main": DISAGGREGATED,
    }


def failed_imports(server: Server, requests: int) -> float:
    """The imports the decode replica responded as failed, once a report counts
    at least `requests` imports, as many as the requests the case responded,
    and states nothing running or waiting.

    A failed import leaves its request to compute its prompt on the decode
    replica, so its failure is counted before its response arrives. The
    scheduler reports its statistics once a report period, and no event
    announces a report, so the case reads the observation store until one
    states the imports.
    """  # noqa: D205

    def reported() -> bool:
        imported = admin.counter(server, IMPORTS) + admin.counter(
            server, FAILED_IMPORTS
        )
        busy = sum(
            sample.value
            for name in (
                "evoserve_scheduler_running_requests",
                "evoserve_scheduler_waiting_requests",
            )
            for sample in admin.gauge(server, name)
        )
        return imported >= requests and busy == 0

    server.wait_until(
        reported, REPORTED_S, "the requests' imports were not reported"
    )
    return admin.counter(server, FAILED_IMPORTS)


def warmed_up(server: Server, replica: str) -> bool:
    """Whether `replica`'s reports admitted a request (the engine's warm-up
    is the first) and state none running or waiting since.
    """  # noqa: D205
    admitted = admin.counter(
        server, "evoserve_scheduler_admitted_requests_total", replica=replica
    )
    busy = sum(
        sample.value
        for name in (
            "evoserve_scheduler_running_requests",
            "evoserve_scheduler_waiting_requests",
        )
        for sample in admin.gauge(server, name, replica=replica)
    )
    return admitted >= 1 and busy == 0


def hybrid_completions(base_url: str) -> list[dict[str, Any]]:
    """Each hybrid prompt's greedy response, with the tokens ranked beside
    each of its tokens.
    """  # noqa: D205
    return [
        chat.complete(
            base_url,
            chat.body(
                HYBRID_MODEL,
                prompt,
                HYBRID_MAX_TOKENS,
                **chat.GREEDY,
                **chat.NO_THINKING,
                logprobs=True,
                top_logprobs=5,
            ),
        )
        for prompt in HYBRID_PROMPTS
    ]


def hybrid_ranked(base_url: str) -> Ranked:
    """Each hybrid prompt's greedy tokens with the tokens ranked beside them."""
    return [
        chat.ranked_tokens(response)
        for response in hybrid_completions(base_url)
    ]


def assert_transferred_without_prompt(
    server: Server, reference: Ranked
) -> None:
    """Serves the hybrid prompts on `server`, whose decode replica is replica
    1, and checks that no import failed, that the responses are `reference`'s
    under vLLM's near-tie rule
    (:func:`evoserve_testing.chat.assert_logprobs_close`), and that the
    decode replica computed none of the prompts.
    """  # noqa: D205
    # The decode replica's warm-up request, which the engine serves and
    # counts as any request (its prompt is computed there), has ended in a
    # report before the case reads the replica's batch tokens.
    server.wait_until(
        lambda: warmed_up(server, replica="1"),
        REPORTED_S,
        "the decode replica's warm-up was not reported",
    )
    before = admin.counter(server, BATCH_TOKENS, replica="1")
    responses = hybrid_completions(server.base_url)
    failed = failed_imports(server, len(HYBRID_PROMPTS))
    computed = admin.counter(server, BATCH_TOKENS, replica="1") - before

    assert failed == 0
    decoded = [chat.ranked_tokens(response) for response in responses]
    pairs = zip(reference, decoded, strict=True)
    for index, (expected, actual) in enumerate(pairs):
        chat.assert_logprobs_close(expected, actual, f"prompt {index}")
    # The decode replica computed none of the prompts: at most one position
    # for each token the requests generated, a stop token included (the
    # usage's completion tokens), the first of which the prefill replica
    # sampled.
    generated = sum(
        response["usage"]["completion_tokens"] for response in responses
    )
    assert computed <= generated, (computed, generated)
