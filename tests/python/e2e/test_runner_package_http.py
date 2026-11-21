"""The runner as a package.

How a step executes is the runner registered at the key ``runner``: the
built-in package ``graph-runner`` captures every shape the base prepared and
replays the smallest that holds a step; a deployment covers it with a runner
of its own. Capture and replay are the base's mechanism, which the runner
calls (``capture``, ``replay``, ``execute``).

Qwen3-32B (``Qwen3ForCausalLM``, BF16) serves on one GPU as the model package
``packages/qwen3`` with the buckets of stage 1's reference: prefills of up to
512 and 2048 tokens, decodes of 1, 8 and 32 rows.

- **A runner that executes every step computes the graphs' logits.** One
  deployment is served by the built-in runner and one whose ``main`` also
  registers ``EagerRunner``, which captures nothing. Six prompts, each alone,
  greedily, with the twenty most likely tokens at every generated and every
  prompt position, are responded bit for bit alike by both: each step runs
  the same kernels at the same prepared shape, replayed or launched now. The
  built-in runner's deployment replays graphs (``evoserve_graph_replays_total``
  grows) and the eager one replays none.
- **A runner is replaced at a step boundary under load.** While a closed loop
  of greedy requests runs on the built-in runner, the deployment's ``main``
  is changed to register ``EagerRunner`` and the command is run again: the
  next module's runner warms up beside the serving one, the switch is at a
  step boundary, and from then on the steps execute rather than replay. No
  request fails, every response of a prompt holds to its first one by vLLM's
  near-tie rule, and the update commits once it stood its trial.
- **A decode cut into microbatches computes the whole decode's tokens.** A
  runner of the deployment's own cuts every decode of two rows or more into
  two microbatches (``Bucket::microbatches``): the base computes the model's
  step once a part of the rows in one graph. Eight prompts at once, greedily,
  are responded by it as by the built-in runner, which runs every decode
  whole, by vLLM's near-tie rule, and the cut decodes' graphs were captured.

Qwen3.6-35B-A3B (``Qwen3_5MoeForConditionalGeneration``, BF16) serves on two
GPUs as two schedulers of one GPU each whose experts are split across both,
an expert union of two members, with decodes of 1, 8 and 16 rows:

- **An expert union's decodes cut into microbatches compute the whole
  decodes' tokens.** The built-in runner registered with
  ``graph_runner::register_split(2)`` cuts every decode of two rows or more in
  two, and the members run each step whose members all ask for it in two
  parts, one part's expert exchange beside the other's computation; with
  ``register_split(u32::MAX)`` every step runs whole. Eight prompts at once,
  greedily, are responded alike by both deployments by vLLM's near-tie rule,
  and the cut decodes' graphs were captured.
"""

from __future__ import annotations

import json
import re
import threading
import time
from pathlib import Path
from typing import Any

import httpx
import pytest
from evoserve_testing import admin, chat
from evoserve_testing.assets import CHECKPOINTS
from evoserve_testing.deployments import Deployments
from evoserve_testing.servers import Server

pytestmark = [
    pytest.mark.e2e,
    pytest.mark.gpu,
]

#: The deployments' served model name.
SERVED_MODEL = "qwen3-runner"

#: The options of every deployment of the module: the prepared shapes,
#: prefills of up to 512 and 2048 tokens and decodes of 1, 8 and 32 rows.
OPTIONS: dict[str, Any] = {
    "model": CHECKPOINTS["qwen3-dense"].model,
    "served_model_name": SERVED_MODEL,
    "max_model_len": 4096,
    "cuda_graph_config": {
        "prefill_token_sizes": [512, 2048],
        "decode_batch_sizes": [1, 8, 32],
    },
}

#: The `main` of a deployment served by the built-in runner.
GRAPHS = "fn main() {\n    qwen3::register();\n}\n"

#: The `main` of a deployment whose runner executes every step.
EAGER = (
    "fn main() {\n"
    "    qwen3::register();\n"
    "\n"
    "    // Every step executes now: no shape is captured.\n"
    "    evoserve::register::runner(evoserve::runner::EagerRunner);\n"
    "}\n"
)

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

#: The replays the engine counts, summed over its label sets.
REPLAYS = "evoserve_graph_replays_total"

#: One sample line of ``/metrics``.
SAMPLE = re.compile(
    r"^(?P<name>[a-zA-Z_:][\w:]*)(?P<labels>\{.*\})? (?P<value>\S+)$"
)

#: How a replacement stands its trial: a quarter of a minute, after which it
#: commits by itself.
UPDATES = {"update_config": {"trial": "15s"}}

#: The `main` of a deployment whose runner cuts every decode of two rows or
#: more into two microbatches, and plans the built-in runner's shapes.
HALVES = """\
use evoserve::Result;
use evoserve::model::Batch;
use evoserve::runner::Runner;
use evoserve::schedule::{Bucket, Budget};

/// The built-in runner, its decodes of two rows or more cut in two.
struct Halves(graph_runner::BuiltInRunner);

impl Runner for Halves {
    fn buckets(&self, functions: &[&str], limits: &Budget) -> Vec<Bucket> {
        let mut buckets = self.0.buckets(functions, limits);
        for bucket in &mut buckets {
            if bucket.flags & Bucket::PROGRESS != 0 && bucket.requests >= 2 {
                bucket.microbatches = 2;
            }
        }
        buckets
    }

    fn warm_up(&mut self, prepared: &[Bucket]) -> Result<Vec<Bucket>> {
        self.0.warm_up(prepared)
    }

    fn run(&mut self, batch: &mut Batch<'_>) -> Result<()> {
        self.0.run(batch)
    }
}

fn main() {
    qwen3::register();
    evoserve::register::runner(Halves(graph_runner::BuiltInRunner::default()));
}
"""

#: The prompts each microbatch case asks at once, so that its decodes hold
#: several rows, and the tokens each response generates.
CONCURRENT_PROMPTS = (
    "Name the planets of the solar system in order from the sun.",
    "Write a haiku about a lighthouse in winter.",
    "Explain in two sentences why the sky is blue.",
    "List the first ten prime numbers, separated by commas.",
    "Describe how the gears of a bicycle work.",
    "Give three tips for writing clear documentation.",
    chat.long_prompt(12),
    chat.long_prompt(25),
)
CONCURRENT_TOKENS = 48

#: What a server's log states of a bucket it captured cut into two parts.
CUT = "in 2 microbatches"

#: The served model name and the options of the expert-parallel Qwen3.6
#: deployments: two schedulers of one GPU each, their experts split across
#: both, decodes of 1, 8 and 16 rows.
UNION_MODEL = "qwen3.6-union"
UNION_OPTIONS: dict[str, Any] = {
    "model": CHECKPOINTS["qwen3.6"].model,
    "served_model_name": UNION_MODEL,
    "max_model_len": 4096,
    "data_parallel_size": 2,
    "moe_config": {"expert_parallel": True},
    "cuda_graph_config": {
        "prefill_token_sizes": [512, 2048],
        "decode_batch_sizes": [1, 8, 16],
    },
}


def graph_runner(repository: Path) -> dict[str, Any]:
    """The ``[dependencies]`` entry of the built-in runner's package."""
    path = repository / "packages" / "runners" / "graph-runner"
    return {"graph-runner": {"path": str(path)}}


def union_main(split_rows: str) -> str:
    """The `main` of an expert-parallel Qwen3.6 deployment whose built-in
    runner cuts its decodes of `split_rows` rows or more in two.
    """  # noqa: D205
    return (
        "fn main() {\n"
        "    qwen36::register();\n"
        f"    graph_runner::register_split({split_rows});\n"
        "}\n"
    )


def concurrent(base_url: str, model: str) -> list[list[tuple[str, set[str]]]]:
    """The ranked tokens of every prompt of :data:`CONCURRENT_PROMPTS`, all
    asked at once, greedily, in the prompts' order.
    """  # noqa: D205
    responses: list[list[tuple[str, set[str]]]] = [
        [] for _ in CONCURRENT_PROMPTS
    ]
    failures: list[str] = []

    def ask(index: int) -> None:
        try:
            response = chat.complete(
                base_url,
                chat.body(
                    model,
                    CONCURRENT_PROMPTS[index],
                    CONCURRENT_TOKENS,
                    **chat.GREEDY,
                    **chat.NO_THINKING,
                    logprobs=True,
                    top_logprobs=LOOP_TOP,
                ),
            )
        except httpx.HTTPError as error:
            failures.append(f"prompt {index}: {error!r}")
            return
        responses[index] = chat.ranked_tokens(response)

    threads = [
        threading.Thread(target=ask, args=(index,))
        for index in range(len(CONCURRENT_PROMPTS))
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert not failures, failures
    return responses


def assert_cut_alike(
    responses: dict[str, list[list[tuple[str, set[str]]]]],
    logs: dict[str, str],
) -> None:
    """Hold the cut deployment's responses to the whole one's by vLLM's
    near-tie rule, once its log shows decodes captured cut and the whole
    one's none.
    """  # noqa: D205
    assert CUT in logs["halves"]
    assert CUT not in logs["whole"]
    for index, (expected, actual) in enumerate(
        zip(responses["whole"], responses["halves"], strict=True)
    ):
        assert expected, f"prompt {index} generated nothing"
        chat.assert_logprobs_close(expected, actual, f"prompt {index}")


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
        "evoserve": {"path": str(repository / "sdk" / "evoserve")},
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


def replays(server: Server) -> float:
    """The graphs the deployment's engines replayed so far, over every label
    set of :data:`REPLAYS`; zero before the first replay is counted.
    """  # noqa: D205
    response = httpx.get(f"{server.base_url}/metrics", timeout=30.0)
    response.raise_for_status()
    found = 0.0
    for line in response.text.splitlines():
        match = SAMPLE.match(line)
        if match is not None and match["name"] == REPLAYS:
            found += float(match["value"])
    return found


@pytest.mark.gpus(1)
@pytest.mark.model("qwen3-dense")
def test_a_runner_that_executes_every_step_computes_the_graphs_logits(
    deployments: Deployments, repository: Path
) -> None:
    responses: dict[str, list[str]] = {}
    replayed: dict[str, float] = {}
    for name, main in (("graphs", GRAPHS), ("eager", EAGER)):
        with deployments.serve(
            OPTIONS,
            name=name,
            dependencies=dependencies(repository),
            main=main,
        ) as server:
            responses[name] = [
                scored(server.base_url, prompt) for prompt in PROMPTS
            ]
            replayed[name] = replays(server)

    for name, written in responses.items():
        (deployments.directory / f"{name}.jsonl").write_text(
            "".join(f"{response}\n" for response in written)
        )
    (deployments.directory / "replays.json").write_text(json.dumps(replayed))

    # The built-in runner replays its graphs; a runner that executes every step
    # replays none.
    assert replayed["graphs"] >= len(PROMPTS) * MAX_TOKENS // 2, replayed
    assert replayed["eager"] == 0, replayed
    for prompt, expected, actual in zip(
        PROMPTS, responses["graphs"], responses["eager"], strict=True
    ):
        assert computed(actual) == computed(expected), prompt[:60]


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


@pytest.mark.gpus(1)
@pytest.mark.model("qwen3-dense")
def test_a_runner_is_replaced_at_a_step_boundary_under_load(
    deployments: Deployments, repository: Path
) -> None:
    with deployments.serve(
        {**OPTIONS, **UPDATES},
        name="replaced",
        dependencies=dependencies(repository),
        main=GRAPHS,
    ) as server:
        traffic = Traffic(server.base_url)
        try:
            traffic.served(len(LOOP_PROMPTS))
            before = replays(server)

            # The next package: the same crate, its `main` registering a runner
            # that executes every step.
            assert server.package is not None
            (server.package / "src" / "main.rs").write_text(EAGER)
            record = admin.revision(admin.change(server, {}))

            # Requests keep completing on the eager runner after the commit,
            # and no step replays a graph any more. The engines report their
            # counts about once a second.
            time.sleep(3)
            switched = replays(server)
            completed = traffic.completed
            traffic.served(completed + 2 * len(LOOP_PROMPTS))
            after = replays(server)
        finally:
            traffic.stop()

    (deployments.directory / "replays.json").write_text(
        json.dumps({"before": before, "switched": switched, "after": after})
    )
    assert not traffic.failures, traffic.failures
    assert record["effect"] == "generation", record
    assert before > 0, before
    assert after == switched, (switched, after)
    for prompt, responses in traffic.responses.items():
        for index, response in enumerate(responses[1:], start=1):
            chat.assert_logprobs_close(
                responses[0], response, f"{prompt!r} {index}"
            )


@pytest.mark.gpus(1)
@pytest.mark.model("qwen3-dense")
def test_a_decode_cut_into_microbatches_computes_the_whole_decodes_tokens(
    deployments: Deployments, repository: Path
) -> None:
    responses: dict[str, list[list[tuple[str, set[str]]]]] = {}
    logs: dict[str, str] = {}
    for name, main, needs in (
        ("whole", GRAPHS, dependencies(repository)),
        (
            "halves",
            HALVES,
            {**dependencies(repository), **graph_runner(repository)},
        ),
    ):
        with deployments.serve(
            OPTIONS, name=name, dependencies=needs, main=main
        ) as server:
            responses[name] = concurrent(server.base_url, SERVED_MODEL)
            logs[name] = Path(server.log_path).read_text(errors="replace")

    (deployments.directory / "microbatches.json").write_text(
        json.dumps(responses, default=sorted, indent=1)
    )
    assert_cut_alike(responses, logs)


@pytest.mark.gpus(2)
@pytest.mark.model("qwen3.6")
def test_an_expert_unions_decodes_cut_into_microbatches_compute_its_tokens(
    deployments: Deployments, repository: Path
) -> None:
    needs = {
        "evoserve": {"path": str(repository / "sdk" / "evoserve")},
        "qwen36": {"path": str(repository / "packages" / "models" / "qwen36")},
        **graph_runner(repository),
    }
    responses: dict[str, list[list[tuple[str, set[str]]]]] = {}
    logs: dict[str, str] = {}
    for name, split_rows in (("whole", "u32::MAX"), ("halves", "2")):
        with deployments.serve(
            UNION_OPTIONS,
            name=f"union-{name}",
            dependencies=needs,
            main=union_main(split_rows),
        ) as server:
            responses[name] = concurrent(server.base_url, UNION_MODEL)
            logs[name] = Path(server.log_path).read_text(errors="replace")

    (deployments.directory / "microbatches.json").write_text(
        json.dumps(responses, default=sorted, indent=1)
    )
    assert_cut_alike(responses, logs)
