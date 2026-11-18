"""A model package that traps is loaded again, and its requests go on.

``specs/design.md`` §8.4 and §14.2, stage 3.

Qwen3-32B, a dense Qwen3, serves on one GPU as the model package
``packages/qwen3`` that the root crate ``tests/deployments/qwen3`` registers.
While a closed loop of greedy requests runs, the deployment applies the root
crate ``tests/deployments/qwen3-trap``, whose model is the same package
wrapped so that an instance of its module panics in its first forward of a
decode batch of eight rows after its first four forwards, before it launches
anything. The update's kernel generation opens the model in the new module
and captures its graphs; the capture's forward traps once, the base loads the
package again in a new instance over the tensors the first one read, runs
the forward again there, captures the rest and switches at a step boundary.

The requests' contexts are the base's, so the trap costs them nothing: no
request fails, every answer of a prompt before, across and after the switch
is the same greedy answer, the update commits, and the deployment's log
states exactly one trap of the model package and its loading again.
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


def deployment(package: Path) -> dict[str, Any]:
    """The options of the dense Qwen3 deployment served by `package`."""
    return {
        "model": CHECKPOINTS["qwen3-dense"].model,
        "served_model_name": NAME,
        "max_model_len": 4096,
        "max_running_requests": 16,
        "update_config": {"trial": "15s"},
        "package": str(package),
    }


class Traffic:
    """A closed loop of greedy requests, one per prompt, that records every
    answer and every failure as it happens.
    """  # noqa: D205

    def __init__(self, base_url: str) -> None:
        self.base_url = base_url
        self.failures: list[str] = []
        self.answers: dict[str, list[str]] = {prompt: [] for prompt in PROMPTS}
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
                answer = chat.complete(
                    self.base_url,
                    chat.body(NAME, prompt, MAX_TOKENS, temperature=0.0),
                )
            except httpx.HTTPError as error:
                with self._progress:
                    self.failures.append(f"{prompt!r}: {error!r}")
                    self._progress.notify_all()
                return
            with self._progress:
                self.answers[prompt].append(chat.content(answer))
                self.completed += 1
                self._progress.notify_all()

    def stop(self) -> None:
        """End the loop once every request in flight answered."""
        self._stop.set()
        for thread in self._threads:
            thread.join()


def test_a_trapped_package_is_loaded_again_and_its_requests_go_on(
    deployments: Deployments, repository: Path
) -> None:
    crates = repository / "tests" / "deployments"
    with deployments.serve(deployment(crates / "qwen3")) as server:
        traffic = Traffic(server.base_url)
        try:
            traffic.served(len(PROMPTS))
            before = traffic.completed
            response = admin.change(
                server, {"package": str(crates / "qwen3-trap")}
            )
            record = admin.revision(response)
            traffic.served(traffic.completed + len(PROMPTS))
        finally:
            traffic.stop()
        log = Path(server.log_path).read_text(errors="replace")

    assert not traffic.failures, traffic.failures
    assert record["effect"] == "generation", record
    assert traffic.completed > before + len(PROMPTS)
    for prompt, answers in traffic.answers.items():
        assert len(set(answers)) == 1, (prompt, answers)
    assert log.count(RELOADED) == 1, log.count(RELOADED)
