"""A deployment's model package (``specs/design.md`` §14.2, stage 1).

Qwen3-32B, a dense Qwen3 (``Qwen3ForCausalLM``, BF16), serves on one GPU as
the model package ``packages/qwen3``: the deployment is a crate that depends
on the interface crate and on the package, and whose ``main`` registers it.
The package's ``forward`` runs in an instance of the deployment's wasm32
module once per captured bucket and is replayed from then on.

- **The package computes the built-in package's logits.** Six prompts, each
  responded alone, greedily, with the twenty most likely tokens at every
  generated position (``top_logprobs``) and at every prompt position
  (``prompt_logprobs``), are responded to by the engine's own Qwen3 family and
  by the package on the same buckets: prefills of 512 and 2048 tokens,
  decodes of 1, 8 and 32 rows. One request at a time, each prefill runs in
  the bucket of its prompt's length and each decode in the bucket of one
  row, so both deployments compute the same batches, and every response is
  equal bit for bit, tokens, logprobs and prompt logprobs alike (a JSON
  float is the shortest text of its binary value): the logprobs are the
  logits' log-softmax by the same sampler, so equal logprobs at every
  position state equal logits. Both deployments' responses are written to the
  case's directory as the server sent them (``builtin.jsonl``,
  ``package.jsonl``), one line a prompt, the format of a recorded reference
  that a later tree's responses are compared with line by line.
- **A package is replaced at a step boundary under load.** While a closed
  loop of greedy requests runs, the deployment's ``main`` is replaced by
  ``tests/deployments/qwen3-successor``'s, which registers the dense model
  alone, and the command is run again: the next package builds another
  module, whose model a kernel generation opens beside the serving one over
  the same weights, captures every graph with and switches to at a step
  boundary. No request fails, every response of a prompt before, across and
  after the switch holds to its first one by vLLM's near-tie rule (the
  batches a closed loop forms differ in rows, and decode buckets of other
  rows reduce in another order), and the update commits once it stood its
  trial.
"""

from __future__ import annotations

import json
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
    pytest.mark.gpus(1),
    pytest.mark.model("qwen3-dense"),
]

#: The deployments' served model name.
SERVED_MODEL = "qwen3-32b-reference"

#: The options of every deployment of the module: the graph buckets both
#: deployments replay, prefills of up to 512 and 2048 tokens and decodes of
#: 1, 8 and 32 rows.
OPTIONS: dict[str, Any] = {
    "model": CHECKPOINTS["qwen3-dense"].model,
    "served_model_name": SERVED_MODEL,
    "max_model_len": 4096,
    "cuda_graph_config": {
        "prefill_token_sizes": [512, 2048],
        "decode_batch_sizes": [1, 8, 32],
    },
}

#: The prompts the comparison responds, short ones and two of many records,
#: which prefill in the larger bucket.
PROMPTS = (
    "Name the planets of the solar system in order from the sun.",
    "Write a haiku about a lighthouse in winter.",
    "Explain in two sentences why the sky is blue.",
    "List the first ten prime numbers, separated by commas.",
    chat.long_prompt(12),
    chat.long_prompt(40),
)

#: The tokens each compared response generates, and the candidates it reports
#: at each generated and each prompt position.
MAX_TOKENS = 32
TOP = 20

#: The fields of a response that name its response rather than compute it.
UNCOMPARED = ("id", "created")

#: The `main` of a deployment that serves the package.
MAIN = "fn main() {\n    qwen3::register();\n}\n"

#: The line the engine writes when a rank serves the deployment's model
#: package (`crates/engine/src/package/mod.rs`).
SERVED = "the deployment's model package serves the checkpoint's architecture"

#: How a replacement stands its trial: a quarter of a minute, after which it
#: commits by itself.
UPDATES = {"update_config": {"trial": "15s"}}

#: The prompts of the closed loop, one request in flight each.
LOOP_PROMPTS = (
    "Explain what a KV cache is in two sentences.",
    "Name three prime numbers above one hundred.",
    "Write one sentence about the sea.",
    "What is 17 times 23?",
    "Give a synonym for 'quick'.",
    "Summarize the plot of a story about a lighthouse.",
    "Translate 'good morning' into French.",
    "List two uses of a thermometer.",
)

#: The tokens each request of the closed loop generates, and the candidates
#: the near-tie rule reads at each.
LOOP_TOKENS = 48
LOOP_TOP = 5


def dependencies(repository: Path) -> dict[str, Any]:
    """The ``[dependencies]`` of a deployment of the interface crate and the
    Qwen3 package.
    """  # noqa: D205
    return {
        "uniserve": {"path": str(repository / "sdk" / "uniserve")},
        "qwen3": {"path": str(repository / "packages" / "models" / "qwen3")},
    }


def scored(base_url: str, prompt: str) -> str:
    """The response to `prompt`, greedy, with the logprobs of every generated
    and every prompt position, as the server sent it.
    """  # noqa: D205
    response = httpx.post(
        f"{base_url}/v1/chat/completions",
        json=chat.body(
            SERVED_MODEL,
            prompt,
            MAX_TOKENS,
            **chat.GREEDY,
            **chat.NO_THINKING,
            logprobs=True,
            top_logprobs=TOP,
            prompt_logprobs=TOP,
            return_tokens_as_token_ids=True,
        ),
        timeout=chat.COMPLETION_S,
    )
    response.raise_for_status()
    return response.text.strip()


def computed(response: str) -> dict[str, Any]:
    """What a response computed: everything it states but the fields that
    name the response.
    """  # noqa: D205
    fields = json.loads(response)
    for field in UNCOMPARED:
        fields.pop(field, None)
    return fields


def positions(response: dict[str, Any]) -> int:
    """The positions a response states logprobs at: its generated positions
    and its prompt positions after the first, which no token precedes.
    """  # noqa: D205
    generated = response["choices"][0]["logprobs"]["content"]
    prompt = [position for position in response["prompt_logprobs"] if position]
    return len(generated) + len(prompt)


def test_the_package_computes_the_built_in_package_s_logits(
    deployments: Deployments, repository: Path
) -> None:
    with deployments.serve(OPTIONS, name="built-in") as server:
        builtin = [scored(server.base_url, prompt) for prompt in PROMPTS]

    with deployments.serve(
        OPTIONS,
        name="package",
        dependencies=dependencies(repository),
        main=MAIN,
    ) as server:
        package = [scored(server.base_url, prompt) for prompt in PROMPTS]
        log = Path(server.log_path).read_text(errors="replace")

    for name, responses in (("built-in", builtin), ("package", package)):
        (deployments.directory / f"{name}.jsonl").write_text(
            "".join(f"{response}\n" for response in responses)
        )

    # The rank served the package's model, built from the crate.
    assert SERVED in log
    for prompt, expected, actual in zip(PROMPTS, builtin, package, strict=True):
        expected, actual = computed(expected), computed(actual)
        assert positions(expected) > MAX_TOKENS // 2, prompt[:60]
        assert actual == expected, prompt[:60]


class Traffic:
    """A closed loop of greedy requests, one per prompt, that records every
    response's ranked tokens and every failure as it happens.
    """  # noqa: D205

    def __init__(self, base_url: str) -> None:
        self.base_url = base_url
        self.failures: list[str] = []
        #: Each prompt's responses, in the order they completed.
        self.responses: dict[str, list[list[tuple[str, set[str]]]]] = {
            prompt: [] for prompt in LOOP_PROMPTS
        }
        self.completed = 0
        self._progress = threading.Condition()
        self._stop = threading.Event()
        self._threads = [
            threading.Thread(target=self._loop, args=(prompt,), daemon=True)
            for prompt in LOOP_PROMPTS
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
                        LOOP_TOKENS,
                        **chat.GREEDY,
                        **chat.NO_THINKING,
                        logprobs=True,
                        top_logprobs=LOOP_TOP,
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


def test_a_package_is_replaced_at_a_step_boundary_under_load(
    deployments: Deployments, repository: Path
) -> None:
    successor = repository / "tests" / "deployments" / "qwen3-successor"

    with deployments.serve(
        {**OPTIONS, **UPDATES},
        name="replaced",
        dependencies=dependencies(repository),
        main=MAIN,
    ) as server:
        traffic = Traffic(server.base_url)
        try:
            traffic.served(len(LOOP_PROMPTS))
            before = traffic.completed

            # The next package: the same crate, its `main` the successor's.
            assert server.package is not None
            main = server.package / "src" / "main.rs"
            main.write_text((successor / "src" / "main.rs").read_text())
            record = admin.revision(admin.change(server, {}))

            # Requests keep completing on the new module after the commit.
            traffic.served(traffic.completed + len(LOOP_PROMPTS))
        finally:
            traffic.stop()
        log = Path(server.log_path).read_text(errors="replace")

    assert not traffic.failures, traffic.failures
    assert record["effect"] == "generation", record
    assert traffic.completed > before + len(LOOP_PROMPTS)
    assert SERVED in log
    for prompt, responses in traffic.responses.items():
        for index, response in enumerate(responses[1:], start=1):
            chat.assert_logprobs_close(
                responses[0], response, f"{prompt!r} {index}"
            )
