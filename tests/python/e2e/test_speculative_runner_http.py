"""A speculating deployment's steps through its runner, and its step times.

The step times are those a schedule reads (``specs/design.md`` §4.4, §4.5,
§14.2 stages 4 and 7).

Qwen3.6-35B-A3B with its multi-token-prediction drafter serves on one GPU as
the built-in model package ``packages/qwen36-mtp``. Each step of a
speculating deployment computes two functions, the step's own (a prefill, or
the verification of each request's certain token and its drafts) and then
the drafter's, ``draft``: the runner registered at the key ``runner`` decides
for each whether it replays a captured graph or executes now
(``uniserve::speculative::SpeculativeRunner``).

- **A runner that executes both functions computes what the graphs
  compute.** One deployment is served by the built-in runner, which captures
  every prepared shape, the drafter's among them, and one whose ``main``
  registers ``SpeculativeRunner::over(EagerRunner)``, which captures none.
  The prompts' greedy responses, with the five most likely tokens at every
  position, are held to each other by vLLM's near-tie rule, both
  deployments' verifications accept drafts, and the eager one replays no
  graph.
- **A schedule reads the step time the base measured at each shape the
  runner serves.** A deployment whose schedule is the package
  ``speculation`` serves a closed loop of greedy requests: the base measures
  the step time of each shape the runner's warm-up returned as batches run at
  it (one line a shape, ``a served shape's step time is measured``), the
  schedule bounds the drafts it verifies by those times, every request
  completes, and the verifications accept drafts.
"""

from __future__ import annotations

import json
import re
import threading
from pathlib import Path
from typing import Any

import httpx
import pytest
from uniserve_testing import admin, chat
from uniserve_testing.assets import CHECKPOINTS
from uniserve_testing.deployments import Deployments
from uniserve_testing.packages import package_dir
from uniserve_testing.servers import Server

pytestmark = [
    pytest.mark.e2e,
    pytest.mark.gpu,
    pytest.mark.gpus(1),
    pytest.mark.model("qwen3.6"),
]

#: The deployments' served model name.
SERVED_MODEL = "qwen3.6-speculative"

#: The options of every deployment of the module: one GPU, three drafts a
#: verification at most, and the same prepared shapes, so every deployment
#: computes each request at the same shapes.
OPTIONS: dict[str, Any] = {
    "model": CHECKPOINTS["qwen3.6"].model,
    "served_model_name": SERVED_MODEL,
    "max_model_len": 4096,
    "speculative_config": {"num_draft_tokens": 3},
    "cuda_graph_config": {
        "prefill_token_sizes": [1024],
        "decode_batch_sizes": [1, 2, 4, 8],
    },
}

#: The ``main`` of a deployment whose runner executes both functions of every
#: step: no shape is captured.
EAGER = (
    "fn main() {\n"
    "    uniserve::register::runner(\n"
    "        uniserve::speculative::SpeculativeRunner::over(\n"
    "            uniserve::runner::EagerRunner,\n"
    "        ),\n"
    "    );\n"
    "}\n"
)

#: The ``main`` of a deployment whose schedule is ``speculation``: a draft is
#: verified when it survives with probability one half or more, and the
#: measured step times pay for it.
SCHEDULED = "fn main() {\n    speculation::register(0.5);\n}\n"

#: Short prompts and prompts of several records.
PROMPTS = (
    "Name the planets of the solar system in order from the sun.",
    "Explain in two sentences why the sky is blue.",
    "List the first ten prime numbers, separated by commas.",
    chat.long_prompt(12),
)

#: The tokens each response generates, and the candidates the near-tie rule
#: reads at each.
MAX_TOKENS = 48
TOP = 5

#: The verifications that carried drafts, the drafts they accepted, and the
#: graphs the engine replayed, each summed over its label sets.
VERIFICATIONS = "uniserve_spec_verify_rows_total"
ACCEPTED = "uniserve_spec_verify_accepted_tokens_total"
REPLAYS = "uniserve_graph_replays_total"

#: The line the scheduler writes the first time it measures a served shape's
#: step time (`crates/engine/src/scheduler/package.rs`).
MEASURED = "a served shape's step time is measured"

#: How long the scheduler's report may take to count a verification, in
#: seconds: thirty report periods.
REPORTED_S = 30

#: The prompts of the closed loop, one request in flight each, and the
#: requests it completes.
LOOP_PROMPTS = (
    "Explain what a KV cache is in two sentences.",
    "Name three prime numbers above one hundred.",
    "Write one sentence about the sea.",
    "What is 17 times 23?",
    "Give a synonym for 'quick'.",
    "Summarize the plot of a story about a lighthouse.",
)
LOOP_REQUESTS = 48

#: One sample line of ``/metrics``.
SAMPLE = re.compile(
    r"^(?P<name>[a-zA-Z_:][\w:]*)(?P<labels>\{.*\})? (?P<value>\S+)$"
)

Ranked = list[list[tuple[str, set[str]]]]


def dependencies(repository: Path, *packages: str) -> dict[str, Any]:
    """The ``[dependencies]`` of a deployment of the interface crate and the
    packages `packages` of the tree's ``packages`` directory.
    """  # noqa: D205
    found: dict[str, Any] = {
        "uniserve": {"path": str(repository / "sdk" / "uniserve")}
    }
    for package in packages:
        found[package] = {"path": str(package_dir(repository, package))}
    return found


def ranked(base_url: str, prompt: str) -> list[tuple[str, set[str]]]:
    """The greedy tokens of `prompt` with the tokens ranked beside them."""
    return chat.ranked_tokens(
        chat.complete(
            base_url,
            chat.body(
                SERVED_MODEL,
                prompt,
                MAX_TOKENS,
                **chat.GREEDY,
                **chat.NO_THINKING,
                logprobs=True,
                top_logprobs=TOP,
            ),
        )
    )


def summed(server: Server, name: str) -> float:
    """The counter `name` summed over its label sets; zero before it is
    counted.
    """  # noqa: D205
    response = httpx.get(f"{server.base_url}/metrics", timeout=30.0)
    response.raise_for_status()
    found = 0.0
    for line in response.text.splitlines():
        match = SAMPLE.match(line)
        if match is not None and match["name"] == name:
            found += float(match["value"])
    return found


def accepted(server: Server) -> float:
    """The drafts the deployment's verifications accepted, once a report
    counts a verification that carried drafts.
    """  # noqa: D205
    server.wait_until(
        lambda: admin.counter(server, VERIFICATIONS) > 0,
        REPORTED_S,
        "no verification that carried drafts was reported",
    )
    return admin.counter(server, ACCEPTED)


def assert_close(expected: Ranked, actual: Ranked) -> None:
    """Each response's tokens agree with the other's up to vLLM's near-tie
    rule: where two tokens differ, each is among the other's ranked tokens,
    and the responses are not compared past their first difference.
    """  # noqa: D205
    for index, (ours, theirs) in enumerate(zip(expected, actual, strict=True)):
        for position, ((token, ranks), (other, other_ranks)) in enumerate(
            zip(ours, theirs, strict=False)
        ):
            if token == other:
                continue
            assert other in ranks and token in other_ranks, (
                f"prompt {index} differs at {position}: {token!r} against "
                f"{other!r}"
            )
            break


def test_a_runner_that_executes_both_functions_computes_what_the_graphs_compute(
    deployments: Deployments, repository: Path
) -> None:
    responses: dict[str, Ranked] = {}
    counted: dict[str, dict[str, float]] = {}
    for name, main in (("graphs", None), ("eager", EAGER)):
        packaged = (
            {}
            if main is None
            else {
                "dependencies": dependencies(repository),
                "main": main,
            }
        )
        with deployments.serve(OPTIONS, name=name, **packaged) as server:
            responses[name] = [
                ranked(server.base_url, prompt) for prompt in PROMPTS
            ]
            counted[name] = {
                "accepted": accepted(server),
                "replays": summed(server, REPLAYS),
            }

    (deployments.directory / "responses.json").write_text(
        json.dumps(
            {"responses": responses, "counted": counted},
            default=sorted,
            indent=1,
        )
    )
    assert_close(responses["graphs"], responses["eager"])
    assert counted["graphs"]["accepted"] > 0, counted
    assert counted["eager"]["accepted"] > 0, counted
    assert counted["graphs"]["replays"] > 0, counted
    assert counted["eager"]["replays"] == 0, counted


def test_a_schedule_reads_the_step_time_measured_at_each_served_shape(
    deployments: Deployments, repository: Path
) -> None:
    failures: list[str] = []
    completed: list[int] = []
    lock = threading.Lock()

    with deployments.serve(
        OPTIONS,
        name="scheduled",
        dependencies=dependencies(repository, "speculation"),
        main=SCHEDULED,
    ) as server:

        def loop(prompt: str) -> None:
            while True:
                with lock:
                    if len(completed) >= LOOP_REQUESTS or failures:
                        return
                    completed.append(0)
                try:
                    ranked(server.base_url, prompt)
                except httpx.HTTPError as error:
                    with lock:
                        failures.append(f"{prompt!r}: {error!r}")
                    return

        threads = [
            threading.Thread(target=loop, args=(prompt,), daemon=True)
            for prompt in LOOP_PROMPTS
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()

        drafts = accepted(server)
        log = Path(server.log_path).read_text(errors="replace")

    # The log colours its fields; the lines are read without the escapes.
    plain = re.sub(r"\x1b\[[0-9;]*m", "", log)
    measured = [line for line in plain.splitlines() if MEASURED in line]
    (deployments.directory / "measured.json").write_text(
        json.dumps(
            {
                "requests": len(completed),
                "accepted": drafts,
                "measured": measured,
            },
            indent=1,
        )
    )
    assert not failures, failures
    assert drafts > 0
    # Every function a step of the deployment computes ran at a shape whose
    # step time the base measured: prompts and verifications.
    assert any("function=prefill" in line for line in measured), measured
    assert any("function=verify" in line for line in measured), measured
