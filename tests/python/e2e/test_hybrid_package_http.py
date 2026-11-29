"""The hybrid Qwen3.6 model served by a module and by the built-in package.

Qwen3.6-35B-A3B serves as the model package ``packages/qwen36``: the
deployment is a crate that depends on the interface crate and on the
package, and whose ``main`` registers it, so the engines build its module
and serve the package's model for the checkpoint's architecture. A request
keeps the package's two contexts, ``Qwen36State { kv: append, gdn:
overwrite }``: the attention layers' keys and values in pages, and the gated
delta layers' state, which the base lays out as the layers the package's
forward writes and keeps snapshots of at block boundaries.

- The package's greedy responds, and the most likely tokens it ranks at every
  prompt position (``prompt_logprobs``, which a prefill that scores its prompt
  computes through the package's ``compute_logits``), are held to the
  built-in package's on the same GPU and the same buckets by vLLM's near-tie
  rule. Both deployments' responses are written to the case's directory
  (``responses.json``).
- While a closed loop of greedy requests runs, the deployment is updated to
  a crate whose model is the same package wrapped so that an instance of its
  module panics (``tests/deployments/qwen36-trap``): the base loads the
  package again at each trap, the update commits, no request fails, and
  every response of a prompt holds to its first by the near-tie rule.
- With speculative decoding (``speculative_config``), the package's model
  speculates through its multi-token-prediction head: a request past its
  prompt runs the function ``verify`` over its token and the drafts the head
  proposed, and the model accepts the standing drafts and proposes the next
  ones from the last standing position (the step's ``commit`` and
  ``propose``). Its greedy responses are held to the built-in package's
  speculating deployment's, and its verifications accept drafts.
- Speculation leaves the greedy tokens as they are: a draft stands only where
  it is the target's own greedy token, and the gated delta state goes on from
  the last standing position, so the package's greedy responses with
  speculation are held to its responses without it by the near-tie rule,
  while its verifications accept drafts.
- Served as a prefill replica and a decode replica, each request is passed
  off with its pages and the gated delta state, and continues from the lend's
  tokens (``docs/configuration.md``, the handoff), so the decode replica
  computes none of the prompt: its batches compute one position for each
  token it decodes and no more. The responses are held to an undivided
  deployment's.
"""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

import httpx
import pytest
from evoserve_testing import admin, chat, client, packages
from evoserve_testing.assets import CHECKPOINTS
from evoserve_testing.deployments import Deployments
from evoserve_testing.packages import merged
from evoserve_testing.servers import Server

pytestmark = [
    pytest.mark.e2e,
    pytest.mark.gpu,
    pytest.mark.model("qwen3.6"),
]

SERVED_MODEL = "qwen3.6-package"
MAX_TOKENS = 48

# The options of every deployment of the module: each captures the same
# graphs, so the package and the built-in package compute every request in the
# same buckets.
OPTIONS: dict[str, Any] = {
    "model": CHECKPOINTS["qwen3.6"].model,
    "served_model_name": SERVED_MODEL,
    "cuda_graph_config": {
        "prefill_token_sizes": [1024],
        "decode_batch_sizes": [1, 2, 4, 8],
    },
}

# Short prompts and prompts of several blocks, whose last block is partial.
PROMPTS = (
    "Name the planets of the solar system in order from the sun.",
    "Explain in two sentences why the sky is blue.",
    chat.long_prompt(12),
    chat.long_prompt(25),
    chat.long_prompt(40),
)

# The `main` of a deployment that serves the package.
MAIN = "fn main() {\n    qwen36::register();\n}\n"
#: The ``main`` of the divided deployment: the package and the schedule
#: ``disaggregation``, which computes prompts on replica 0 and tokens on
#: replica 1.
SPLIT_MAIN = (
    "fn main() {\n    qwen36::register();\n    disaggregation::register();\n}\n"
)

# A deployment that speculates: three drafts a verification at most.
SPECULATIVE = {"speculative_config": {"num_draft_tokens": 3}}

# The verifications that carried drafts, and the drafts they accepted.
VERIFICATIONS = "evoserve_spec_verify_rows_total"
ACCEPTED = "evoserve_spec_verify_accepted_tokens_total"

# The tokens the decode replica's batches computed, a counter of each
# replica's scheduler reports.
BATCH_TOKENS = "evoserve_batch_tokens_total"

# The lines the engine writes when a rank serves the deployment's model
# package, and when the package trapped and was loaded again
# (`backends/engine/src/package/mod.rs`).
SERVED = "the deployment's model package serves the checkpoint's architecture"
RELOADED = "the model package trapped and was loaded again"

# The decode replica's import counters.
IMPORTS = "evoserve_request_imports_total"
FAILED_IMPORTS = "evoserve_request_import_failures_total"

# How long the scheduler's report may take to count the imports of the
# requests a case responded, in seconds: thirty report periods.
REPORTED_S = 30

Ranked = list[list[tuple[str, set[str]]]]


def _dependencies(repository: Path, package: str) -> dict[str, Any]:
    """The ``[dependencies]`` of a deployment of the interface crate and the
    package `package` of the tree's ``packages`` directory.
    """  # noqa: D205
    return {
        "evoserve": {"path": str(repository / "sdk" / "evoserve")},
        package: {"path": str(packages.package_dir(repository, package))},
    }


def _completions(
    base_url: str, prompts: tuple[str, ...] = PROMPTS
) -> list[dict[str, Any]]:
    """Each prompt's greedy response, with the tokens ranked beside each of
    its tokens.
    """  # noqa: D205
    return [
        chat.complete(
            base_url,
            chat.body(
                SERVED_MODEL,
                prompt,
                MAX_TOKENS,
                **chat.GREEDY,
                **chat.NO_THINKING,
                logprobs=True,
                top_logprobs=5,
            ),
        )
        for prompt in prompts
    ]


def _ranked(base_url: str, prompts: tuple[str, ...] = PROMPTS) -> Ranked:
    """Each prompt's greedy tokens with the tokens ranked beside them."""
    return [
        chat.ranked_tokens(response)
        for response in _completions(base_url, prompts)
    ]


# The prompt the scoring case scores, and the tokens ranked at each position.
SCORED_PROMPT = PROMPTS[2]
SCORED_TOP = 5


def _scored(base_url: str) -> dict[str, Any]:
    """The response to :data:`SCORED_PROMPT` with the most likely tokens at
    every prompt position and every generated one.
    """  # noqa: D205
    return chat.complete(
        base_url,
        chat.body(
            SERVED_MODEL,
            SCORED_PROMPT,
            MAX_TOKENS,
            **chat.GREEDY,
            **chat.NO_THINKING,
            logprobs=True,
            top_logprobs=SCORED_TOP,
            prompt_logprobs=SCORED_TOP,
        ),
    )


def _prompt_ranked(response: dict[str, Any]) -> list[tuple[str, set[str]]]:
    """Each scored prompt position's most likely token with the tokens
    ranked beside it: a position states its token's and its most likely
    tokens' log-probabilities by token.
    """  # noqa: D205
    ranked = []
    for position in response["prompt_logprobs"]:
        if not position:
            continue
        likeliest = max(position, key=position.__getitem__)
        ranked.append((likeliest, set(position)))
    return ranked


def _assert_close(expected: Ranked, actual: Ranked) -> None:
    pairs = zip(expected, actual, strict=True)
    for index, (reference, response) in enumerate(pairs):
        chat.assert_logprobs_close(reference, response, f"prompt {index}")


def test_the_hybrid_package_responds_as_the_built_in_package(
    deployments: Deployments, repository: Path
):
    with deployments.serve(OPTIONS, name="built-in") as server:
        builtin = _ranked(server.base_url)
        builtin_scored = _scored(server.base_url)

    with deployments.serve(
        OPTIONS,
        name="package",
        dependencies=_dependencies(repository, "qwen36"),
        main=MAIN,
    ) as server:
        responses = _ranked(server.base_url)
        scored = _scored(server.base_url)
        log = Path(server.log_path).read_text(errors="replace")

    (deployments.directory / "responses.json").write_text(
        json.dumps(
            {
                "built-in": {"responses": builtin, "scored": builtin_scored},
                "package": {"responses": responses, "scored": scored},
            },
            default=sorted,
            indent=1,
        )
    )
    # The rank served the package's model, built from the crate.
    assert SERVED in log
    _assert_close(builtin, responses)
    chat.assert_logprobs_close(
        _prompt_ranked(builtin_scored), _prompt_ranked(scored), "the prompt"
    )
    chat.assert_logprobs_close(
        chat.ranked_tokens(builtin_scored),
        chat.ranked_tokens(scored),
        "the scored response",
    )


def _accepted(server: Server) -> float:
    """The drafts the deployment's verifications accepted, once the reports
    of every step of the responses arrived.

    The scheduler reports its statistics once a report period, each report
    the interval since the last, and no event announces a report: the case
    waits for a report that counts a verification that carried drafts, and
    then reads the count until it stopped moving
    (:func:`evoserve_testing.admin.settled`), since that first report can
    hold the first steps alone.
    """  # noqa: D205
    server.wait_until(
        lambda: admin.counter(server, VERIFICATIONS) > 0,
        REPORTED_S,
        "no verification that carried drafts was reported",
    )
    return admin.settled(
        server, lambda: admin.counter(server, ACCEPTED), "the accepted drafts"
    )


def test_the_hybrid_package_drafts_as_the_built_in_package(
    deployments: Deployments, repository: Path
):
    options = merged(OPTIONS, SPECULATIVE)
    prompts = PROMPTS[:3]
    with deployments.serve(options, name="built-in-mtp") as server:
        builtin = _ranked(server.base_url, prompts)
        builtin_accepted = _accepted(server)

    with deployments.serve(
        options,
        name="package-mtp",
        dependencies=_dependencies(repository, "qwen36"),
        main=MAIN,
    ) as server:
        responses = _ranked(server.base_url, prompts)
        accepted = _accepted(server)
        log = Path(server.log_path).read_text(errors="replace")

    (deployments.directory / "responses.json").write_text(
        json.dumps(
            {
                "built-in": {
                    "responses": builtin,
                    "accepted": builtin_accepted,
                },
                "package": {"responses": responses, "accepted": accepted},
            },
            default=sorted,
            indent=1,
        )
    )
    assert SERVED in log
    _assert_close(builtin, responses)
    # The package's MTP head proposed drafts its verifications accepted.
    assert accepted > 0, (accepted, builtin_accepted)


def test_the_hybrid_package_speculating_responds_as_without_speculation(
    deployments: Deployments, repository: Path
):
    dependencies = _dependencies(repository, "qwen36")
    with deployments.serve(
        OPTIONS, name="package", dependencies=dependencies, main=MAIN
    ) as server:
        plain = _ranked(server.base_url)

    with deployments.serve(
        merged(OPTIONS, SPECULATIVE),
        name="package-mtp",
        dependencies=dependencies,
        main=MAIN,
    ) as server:
        speculated = _ranked(server.base_url)
        accepted = _accepted(server)

    (deployments.directory / "responses.json").write_text(
        json.dumps(
            {
                "without speculation": plain,
                "speculating": {"responses": speculated, "accepted": accepted},
            },
            default=sorted,
            indent=1,
        )
    )
    # Each prompt's greedy tokens are the target's whether or not drafts
    # stood for some of them: verification is lossless.
    _assert_close(plain, speculated)
    # The speculating deployment's verifications accepted drafts, so some of
    # its tokens stood as drafts rather than one step a token.
    assert accepted > 0, accepted


class Traffic:
    """A closed loop of greedy requests, one per prompt, that records every
    response and every failure as it happens.
    """  # noqa: D205

    def __init__(self, base_url: str, prompts: tuple[str, ...]) -> None:
        self.base_url = base_url
        self.failures: list[str] = []
        self.responses: dict[str, list[list[tuple[str, set[str]]]]] = {
            prompt: [] for prompt in prompts
        }
        self.completed = 0
        self._progress = threading.Condition()
        self._stop = threading.Event()
        self._threads = [
            threading.Thread(target=self._loop, args=(prompt,), daemon=True)
            for prompt in prompts
        ]
        for thread in self._threads:
            thread.start()

    def served(self, count: int) -> None:
        """Wait until the loop completed `count` requests, or one failed."""
        with self._progress:
            self._progress.wait_for(
                lambda: self.completed >= count or bool(self.failures)
            )

    def _loop(self, prompt: str) -> None:
        while not self._stop.is_set():
            try:
                response = chat.complete(
                    self.base_url,
                    chat.body(
                        SERVED_MODEL,
                        prompt,
                        MAX_TOKENS,
                        **chat.GREEDY,
                        **chat.NO_THINKING,
                        logprobs=True,
                        top_logprobs=5,
                    ),
                )
            except httpx.HTTPError as error:
                with self._progress:
                    self.failures.append(f"{prompt!r}: {error!r}")
                    self._progress.notify_all()
                return
            with self._progress:
                self.responses[prompt].append(chat.ranked_tokens(response))
                self.completed += 1
                self._progress.notify_all()

    def stop(self) -> None:
        """End the loop once every request in flight responded."""
        self._stop.set()
        for thread in self._threads:
            thread.join()


def test_a_trapped_hybrid_package_is_loaded_again_and_its_requests_go_on(
    deployments: Deployments, repository: Path
):
    name = "package-trap"
    trapping = repository / "tests" / "deployments" / "qwen36-trap" / "src"
    options = merged(OPTIONS, {"update_config": {"trial": "15s"}})
    # Eight prompts, so that decode batches of eight rows run.
    prompts = PROMPTS[:2] + tuple(
        f"Give one fact about the number {number}." for number in range(6)
    )

    with deployments.serve(
        options,
        name=name,
        dependencies=_dependencies(repository, "qwen36"),
        main=MAIN,
    ) as server:
        traffic = Traffic(server.base_url, prompts)
        try:
            traffic.served(len(prompts))
            before = traffic.completed
            # The next package: the same crate, its `main` the trapping
            # model's.
            main = deployments.directory / name / "src" / "main.rs"
            main.write_text((trapping / "main.rs").read_text())
            record = admin.revision(admin.change(server, {}))
            traffic.served(traffic.completed + len(prompts))
        finally:
            traffic.stop()
        log = Path(server.log_path).read_text(errors="replace")

    assert not traffic.failures, traffic.failures
    assert record["effect"] == "generation", record
    assert traffic.completed > before + len(prompts)
    # Every response of a prompt, before, across and after the switch, is the
    # first one's greedy response up to the near-tie rule: the batches a closed
    # loop forms differ in rows, and decode buckets of other rows reduce in
    # another order.
    for prompt, responses in traffic.responses.items():
        for index, response in enumerate(responses[1:], start=1):
            chat.assert_logprobs_close(
                responses[0], response, f"{prompt!r} {index}"
            )
    assert log.count(RELOADED) >= 1, log.count(RELOADED)


def _split() -> dict[str, Any]:
    """Two replicas of one GPU each: the prefill replica on the first GPU and
    the decode replica on the second, as the schedule ``disaggregation``
    divides two replicas.
    """  # noqa: D205
    layout = client.layout(
        [
            {
                "id": "model-0",
                "ranks": ["cuda:0"],
                "queue_depth": 2,
                "blocks": {"model": {}},
            },
            {
                "id": "model-1",
                "ranks": ["cuda:1"],
                "queue_depth": 2,
                "blocks": {"model": {}},
            },
        ],
    )
    return merged(layout, {"data_parallel_size": 2})


def _failed_imports(server: Server, requests: int) -> float:
    """The imports the decode replica responded as failed, once a report counts
    at least `requests` imports and states nothing running or waiting.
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


@pytest.mark.gpus(2)
def _warmed_up(server: Server, replica: str) -> bool:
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


@pytest.mark.gpus(2)
def test_a_hybrid_package_is_transferred_without_computing_its_prompt(
    deployments: Deployments, repository: Path
):
    prompts = PROMPTS[2:]
    dependencies = _dependencies(repository, "qwen36")
    with deployments.serve(
        OPTIONS,
        name="package-undivided",
        dependencies=dependencies,
        main=MAIN,
    ) as server:
        reference = _ranked(server.base_url, prompts)

    with deployments.serve(
        merged(OPTIONS, _split()),
        name="package-split",
        calibration=deployments.calibration(),
        dependencies={
            **dependencies,
            "disaggregation": {
                "path": str(
                    repository / "packages" / "schedules" / "disaggregation"
                )
            },
        },
        main=SPLIT_MAIN,
    ) as server:
        # The decode replica's warm-up request, which the engine serves and
        # counts as any request (its prompt is computed there), has ended in
        # a report before the case reads the replica's batch tokens.
        server.wait_until(
            lambda: _warmed_up(server, replica="1"),
            REPORTED_S,
            "the decode replica's warm-up was not reported",
        )
        before = admin.counter(server, BATCH_TOKENS, replica="1")
        responses = _completions(server.base_url, prompts)
        failed = _failed_imports(server, len(prompts))
        computed = admin.counter(server, BATCH_TOKENS, replica="1") - before

    decoded = [chat.ranked_tokens(response) for response in responses]
    # The decode replica computed none of the prompts: at most one position
    # for each token the requests generated, a stop token included (the
    # usage's completion tokens), the first of which the prefill replica
    # sampled.
    generated = sum(
        response["usage"]["completion_tokens"] for response in responses
    )
    (deployments.directory / "handoff.json").write_text(
        json.dumps(
            {
                "undivided": reference,
                "split": decoded,
                "failed_imports": failed,
                "computed_tokens": computed,
                "generated_tokens": generated,
            },
            default=sorted,
            indent=1,
        )
    )
    assert failed == 0
    _assert_close(reference, decoded)
    assert computed <= generated, (computed, generated)
