"""A speculating deployment's steps through its runner, and its step times.

Qwen3.6-35B-A3B serves on one GPU as the built-in model package
``packages/models/qwen36`` with its multi-token-prediction head (MTP)
speculating three drafts (``speculative_config.num_draft_tokens``).
Speculation is the model's, not the base's: a request with no prompt left
runs the model's function ``verify`` over at most four positions, the token
its last step chose and the three drafts the MTP head proposed, each
continued from the request's progress on the device; the model samples every
position, accepts the standing drafts, runs its MTP head from the last
standing position, and states the standing positions and the next chain as
the step's ``commit`` and ``propose``, which the base applies on the device.
A verification is one function of one step, which the runner registered at
the key ``runner`` replays from a captured graph or executes now, as it does
a prompt.

- **An eager runner over MTP serves the tokens the graph runner serves.** One
  deployment is served by the built-in runner
  (``packages/runners/graph-runner``), which captures every shape the base
  prepared, the verifications' among them, and one whose ``main`` registers
  ``evoserve::runner::EagerRunner``, which captures none and executes every
  step. The prompts' greedy responses, with the five most likely tokens at
  every position, are held to each other by vLLM's near-tie rule
  (:func:`evoserve_testing.chat.assert_logprobs_close`): the two runners
  compute the same functions over the same rows at other shapes. Both
  deployments' verifications accept drafts, the graph runner's deployment
  replays graphs and the eager one replays none.
- **A schedule reads the step time the base measured at each shape the
  runner serves.** A deployment whose schedule is the package
  ``speculation`` serves a closed loop of greedy requests: the base measures
  the step time of each shape the runner serves as batches run at it (one
  line a shape, ``a served shape's step time is measured``), and the
  schedule bounds the drafts it verifies by those times. Every request
  completes, the verifications accept drafts, and the base measured both a
  prompt's shape and a verification's, whose rows each take the request's
  token and its three drafts (the shape's stride).
"""

from __future__ import annotations

import json
import re
import threading
from pathlib import Path
from typing import Any

import httpx
import pytest
from evoserve_testing import admin, chat
from evoserve_testing.assets import CHECKPOINTS
from evoserve_testing.deployments import Deployments
from evoserve_testing.packages import package_dir
from evoserve_testing.servers import Server

pytestmark = [
    pytest.mark.e2e,
    pytest.mark.gpu,
    pytest.mark.gpus(1),
    pytest.mark.model("qwen3.6"),
]

#: The deployments' served model name.
SERVED_MODEL = "qwen3.6-speculative"

#: The drafts a verification carries at most, and the prompt shape's tokens.
DRAFTS = 3
PROMPT_TOKENS = 1024

#: The options of every deployment of the module: one GPU, three drafts a
#: verification at most, and the same prepared shapes, so every deployment
#: computes each request at the same shapes.
OPTIONS: dict[str, Any] = {
    "model": CHECKPOINTS["qwen3.6"].model,
    "served_model_name": SERVED_MODEL,
    "max_model_len": 4096,
    "speculative_config": {"num_draft_tokens": DRAFTS},
    "cuda_graph_config": {
        "prefill_token_sizes": [PROMPT_TOKENS],
        "decode_batch_sizes": [1, 2, 4, 8],
    },
}

#: The ``main`` of a deployment whose runner executes every step: no shape is
#: captured. The model is the built-in package's, as the graph runner's
#: deployment serves it.
EAGER = (
    "fn main() {\n"
    "    // Every step executes now, verifications and prompts alike.\n"
    "    evoserve::register::runner(evoserve::runner::EagerRunner);\n"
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
VERIFICATIONS = "evoserve_spec_verify_rows_total"
ACCEPTED = "evoserve_spec_verify_accepted_tokens_total"
REPLAYS = "evoserve_graph_replays_total"

#: The line the scheduler writes the first time it measures a served shape's
#: step time (``backends/engine/src/scheduler/package.rs``), with the shape's
#: tokens and rows.
MEASURED = re.compile(
    r"a served shape's step time is measured"
    r".*?\btokens=(?P<tokens>\d+).*?\brequests=(?P<requests>\d+)"
)

#: The ANSI escapes of a log's colored fields.
ESCAPES = re.compile(r"\x1b\[[0-9;]*m")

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
        "evoserve": {"path": str(repository / "sdk" / "evoserve")}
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


def reported(server: Server) -> dict[str, float]:
    """The drafts the deployment's verifications accepted and the graphs it
    replayed, once the reports of every step of the responses arrived.

    The scheduler reports its statistics once a report period, each report
    the interval since the last, and no event announces a report: the case
    waits for a report that counts a verification that carried drafts, and
    then reads the counts until they stopped moving
    (:func:`evoserve_testing.admin.settled`), since that first report can
    hold the first steps alone.
    """  # noqa: D205
    server.wait_until(
        lambda: admin.counter(server, VERIFICATIONS) > 0,
        REPORTED_S,
        "no verification that carried drafts was reported",
    )
    return admin.settled(
        server,
        lambda: {
            "accepted": admin.counter(server, ACCEPTED),
            "replays": summed(server, REPLAYS),
        },
        "the accepted drafts and the replays",
    )


def test_an_eager_runner_over_mtp_serves_the_tokens_the_graph_runner_serves(
    deployments: Deployments, repository: Path
) -> None:
    responses: dict[str, Ranked] = {}
    counted: dict[str, dict[str, float]] = {}
    for name, main in (("graphs", None), ("eager", EAGER)):
        packaged = (
            {}
            if main is None
            else {"dependencies": dependencies(repository), "main": main}
        )
        with deployments.serve(OPTIONS, name=name, **packaged) as server:
            responses[name] = [
                ranked(server.base_url, prompt) for prompt in PROMPTS
            ]
            # The counts are read once every response's steps were reported.
            counted[name] = reported(server)

    (deployments.directory / "responses.json").write_text(
        json.dumps(
            {"responses": responses, "counted": counted},
            default=sorted,
            indent=1,
        )
    )
    pairs = zip(responses["graphs"], responses["eager"], strict=True)
    for index, (graphs, eager) in enumerate(pairs):
        chat.assert_logprobs_close(graphs, eager, f"prompt {index}")
    # Both deployments speculated: their verifications accepted drafts.
    assert counted["graphs"]["accepted"] > 0, counted
    assert counted["eager"]["accepted"] > 0, counted
    # The graph runner replayed its captures; the eager runner captured none.
    assert counted["graphs"]["replays"] > 0, counted
    assert counted["eager"]["replays"] == 0, counted


def test_a_schedule_reads_the_step_time_measured_at_each_served_shape(
    deployments: Deployments, repository: Path
) -> None:
    failures: list[str] = []
    # One entry per request a loop sent: a loop sends its next request once
    # its last one completed, and stops at the first failure.
    issued: list[int] = []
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
                    if len(issued) >= LOOP_REQUESTS or failures:
                        return
                    issued.append(0)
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

        drafts = reported(server)["accepted"]
        log = Path(server.log_path).read_text(errors="replace")

    # The log colours its fields; the lines are read without the escapes.
    plain = ESCAPES.sub("", log)
    measured = [
        (int(match["tokens"]), int(match["requests"]))
        for match in MEASURED.finditer(plain)
    ]
    (deployments.directory / "measured.json").write_text(
        json.dumps(
            {
                "requests": len(issued),
                "accepted": drafts,
                "measured": measured,
            },
            indent=1,
        )
    )
    # Every request the loops sent completed.
    assert not failures, failures
    assert drafts > 0
    # Every kind of step the deployment computes ran at a shape whose step
    # time the base measured: a prompt at the prompt shape, and a
    # verification at a shape whose rows each take the request's token and
    # its drafts.
    assert any(tokens == PROMPT_TOKENS for tokens, _ in measured), measured
    assert any(
        tokens == requests * (1 + DRAFTS) for tokens, requests in measured
    ), measured
