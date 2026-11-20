"""A model package that traps is loaded again, and its requests go on.

``specs/design.md`` §8.4 and §14.2, stage 3.

Qwen3-32B, a dense Qwen3, serves on one GPU as the model package
``packages/qwen3``: the deployment is a crate that depends on the interface
crate and on the package, and whose ``main`` registers it. While a closed
loop of greedy requests runs, the deployment is updated to the same crate
with the ``main`` of ``tests/deployments/qwen3-trap``, whose model is the
same package wrapped so that an instance of its module panics in its first
forward of a decode batch of eight rows after its first four forwards,
before it launches anything. The update's kernel generation opens the model
in the new module and captures its graphs; the capture's forward traps once,
the base loads the package again in a new instance over the tensors the first
one read, runs the forward again there, captures the rest and switches at a
step boundary.

The requests' contexts are the base's, so the trap costs them nothing: no
request fails, every response of a prompt before, across and after the switch
holds to its first greedy response by the near-tie rule, the update commits,
and the deployment's log states the traps of the model package and its
loading again: each instance traps once, at the first decode bucket of
eight rows its capture reaches after four forwards, and the instance loaded
again goes on.
"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

import httpx
import pytest
from uniserve_testing import admin, chat
from uniserve_testing.assets import CHECKPOINTS
from uniserve_testing.deployments import Deployments

pytestmark = [
    pytest.mark.e2e,
    pytest.mark.gpu,
    pytest.mark.model("qwen3"),
]

NAME = "qwen3-trap"
MAX_TOKENS = 48
PROMPTS = [
    "Explain what a KV cache is in two sentences.",
    "Name three prime numbers above one hundred.",
    "Write one sentence about the sea.",
    "What is 17 times 23?",
    "Give a synonym for 'quick'.",
    "Translate 'good morning' into French.",
]

#: The line the engine writes when a model package trapped and was loaded
#: again (`crates/engine/src/package/mod.rs`).
RELOADED = "the model package trapped and was loaded again"


#: The options of the dense Qwen3 deployment.
OPTIONS: dict[str, Any] = {
    "model": CHECKPOINTS["qwen3-dense"].model,
    "served_model_name": NAME,
    "max_model_len": 4096,
    "max_running_requests": 16,
    "update_config": {"trial": "15s"},
}

#: The `main` of a deployment that serves the package.
MAIN = "fn main() {\n    qwen3::register();\n}\n"


class Traffic:
    """A closed loop of greedy requests, one per prompt, that records every
    response and every failure as it happens.
    """  # noqa: D205

    def __init__(self, base_url: str) -> None:
        self.base_url = base_url
        self.failures: list[str] = []
        self.responses: dict[str, list[list[tuple[str, set[str]]]]] = {
            prompt: [] for prompt in PROMPTS
        }
        self.completed = 0
        self._progress = threading.Condition()
        self._stop = threading.Event()
        self._threads = [
            threading.Thread(target=self._loop, args=(prompt,), daemon=True)
            for prompt in PROMPTS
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
                        NAME,
                        prompt,
                        MAX_TOKENS,
                        **chat.GREEDY,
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


def test_a_trapped_package_is_loaded_again_and_its_requests_go_on(
    deployments: Deployments, repository: Path
) -> None:
    dependencies = {
        "uniserve": {"path": str(repository / "sdk" / "uniserve")},
        "qwen3": {"path": str(repository / "packages" / "models" / "qwen3")},
    }
    trapping = repository / "tests" / "deployments" / "qwen3-trap" / "src"

    with deployments.serve(
        OPTIONS, name=NAME, dependencies=dependencies, main=MAIN
    ) as server:
        traffic = Traffic(server.base_url)
        try:
            traffic.served(len(PROMPTS))
            before = traffic.completed
            # The next package: the same crate, its `main` the trapping
            # model's.
            main = deployments.directory / NAME / "src" / "main.rs"
            main.write_text((trapping / "main.rs").read_text())
            record = admin.revision(admin.change(server, {}))
            traffic.served(traffic.completed + len(PROMPTS))
        finally:
            traffic.stop()
        log = Path(server.log_path).read_text(errors="replace")

    assert not traffic.failures, traffic.failures
    assert record["effect"] == "generation", record
    assert traffic.completed > before + len(PROMPTS)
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
