"""Probes: any function a probe point, a probe a package attached by an update.

The cases of ``specs/design.md`` §14.2 stage 6 (§9).

Qwen3-32B, a dense Qwen3, serves on one GPU as a deployment crate whose one
dependency is the model package ``packages/qwen3``, under a closed loop of
greedy requests. One run shows the probes' whole life:

1. **Built in.** The request and step probes are always attached, to interface
   functions alone: ``/metrics`` responds vLLM's metric names
   (``time_to_first_token_seconds``, ``inter_token_latency_seconds``,
   ``e2e_request_latency_seconds``, ``request_queue_time_seconds``, the token
   counters, ``num_requests_running``, ``iteration_tokens_total``) with the
   loop's observations, and no graph carries a stamp.
2. **Attached.** The crate gains the packages ``latency`` and ``agreement``
   and the command runs again: an ordinary update. From the switch on, the
   command prints one line a second of what the probes measured, and before
   its end every probe metric before and after the switch side by side.
   ``latency``'s ``kernel_time`` attaches to every kernel, so the update's
   graphs are captured with the ``range_marker`` stamp around every launch:
   ``/metrics`` responds ``kernel_seconds`` by kernel, growing at every step.
   A probe package the case writes, ``forward-time``, attaches to two
   functions of the model's module inside ``forward`` (the attention's and
   the MLP's), which the rank's probed copy of the module brackets with the
   same stamps: ``forward_seconds`` by function.
3. **Judged.** The crate gains the kernel package ``chunked-rms-norm``: the
   update's paired forwards compute running batches whole with both sides, and
   ``agreement`` counts the positions compared and those chosen otherwise.
4. **Detached.** The crate drops ``latency``: the update captures the graphs
   with no stamp, and ``kernel_seconds`` grows no more.

No request fails through any of it.
"""

from __future__ import annotations

import json
import re
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import httpx
import pytest
from uniserve_testing import admin, chat, packages
from uniserve_testing.assets import CHECKPOINTS
from uniserve_testing.deployments import Deployments
from uniserve_testing.servers import Server

pytestmark = [
    pytest.mark.e2e,
    pytest.mark.gpu,
    pytest.mark.model("qwen3"),
]

#: The deployment's served model name.
NAME = "qwen3-probed"

PROMPTS = [
    "Explain what a KV cache is in two sentences.",
    "Name three prime numbers above one hundred.",
    "Write one sentence about the sea.",
    "What is 17 times 23?",
    "Give a synonym for 'quick'.",
    "Summarize the plot of a story about a lighthouse.",
]

#: The tokens each request generates: long enough that the loop always holds
#: running requests, whose steps an update's paired forward computes again.
MAX_TOKENS = 256

#: How an update stands its trial: a quarter of a minute, after which it
#: commits by itself.
UPDATES = {"update_config": {"trial": "15s"}}

#: The request and step probes' metrics, which the base writes with no
#: package attaching them.
BUILT_IN = [
    "time_to_first_token_seconds",
    "inter_token_latency_seconds",
    "e2e_request_latency_seconds",
    "request_queue_time_seconds",
    "request_inference_time_seconds",
    "request_prompt_tokens",
    "request_generation_tokens",
]

#: A sample line of Prometheus' text format: its name, its labels and value.
SAMPLE = re.compile(
    r"^(?P<name>[a-zA-Z_:][a-zA-Z0-9_:]*)(?P<labels>\{[^}]*\})? (?P<value>\S+)$"
)


#: A probe of two functions inside the model's `forward`, by their symbols in
#: the deployment's module.
FORWARD_TIME = """use uniserve::prelude::*;

struct ForwardTime;

impl Probe for ForwardTime {
    fn enabled(&self, function: &Function) -> bool {
        let name = function.name();
        name.ends_with("nn::Attention>::forward")
            || name.ends_with("nn::Mlp>::forward")
    }

    fn on_close(&mut self, span: &Span) {
        let function = span.function();
        histogram!("forward_seconds", "function" => function.name())
            .record(span.duration());
    }
}

pub fn register() {
    register::probe("forward_time", ForwardTime);
}
"""


def forward_time(directory: Path, repository: Path) -> Path:
    """The crate of the `forward-time` probe package, in `directory`."""
    crate = directory / "forward-time"
    (crate / "src").mkdir(parents=True, exist_ok=True)
    (crate / "Cargo.toml").write_text(
        "[package]\n"
        'name = "forward-time"\n'
        'version = "0.1.0"\n'
        'edition = "2024"\n\n'
        "[dependencies]\n"
        f'uniserve = {{ path = "{repository / "crates" / "uniserve"}" }}\n'
    )
    (crate / "src" / "lib.rs").write_text(FORWARD_TIME)
    return crate


#: Non-default ``register(...)`` arguments for packages whose registration takes
#: a parameter.
PACKAGE_ARGS: dict[str, str] = {
    "chunked-rms-norm": "1024",
}


def mains(*registered: str) -> str:
    """The `main` of a deployment that registers the packages `registered`."""
    lines = []
    for name in registered:
        crate = name.replace("-", "_")
        args = PACKAGE_ARGS.get(name, "")
        lines.append(f"    {crate}::register({args});\n")
    return f"fn main() {{\n{''.join(lines)}}}\n"


def dependencies(repository: Path, *names: str) -> dict[str, Any]:
    """The ``[dependencies]`` of a deployment of the interface crate and the
    packages `names` of the tree's ``packages`` directory.
    """  # noqa: D205
    stated: dict[str, Any] = {
        "uniserve": {"path": str(repository / "crates" / "uniserve")}
    }
    for name in names:
        stated[name] = {"path": str(repository / "packages" / name)}
    return stated


def deployment() -> dict[str, Any]:
    """The options of the dense Qwen3 deployment."""
    return {
        "model": CHECKPOINTS["qwen3-dense"].model,
        "served_model_name": NAME,
        "max_model_len": 4096,
        "max_running_requests": 16,
        **UPDATES,
    }


def compose(
    server: Server,
    repository: Path,
    *names: str,
    extra: dict[str, Path] | None = None,
) -> admin.Result:
    """Run the deployment's command again with the packages `names` and the
    crates `extra` as its dependencies, each registered by its `main`, every
    option unchanged.
    """  # noqa: D205
    assert server.package is not None
    current = admin.current(server).config
    stated = dependencies(repository, *names)
    for name, path in (extra or {}).items():
        stated[name] = {"path": str(path)}
    registered = [*names, *(extra or {})]
    packages.write(
        server.package,
        current,
        dependencies=stated,
        main=mains(*registered),
    )
    return admin.run(server)


def metrics(server: Server) -> dict[str, float]:
    """``/metrics``, each sample by its name and labels, as a line names it."""
    response = httpx.get(f"{server.base_url}/metrics", timeout=30.0)
    response.raise_for_status()
    assert response.headers["content-type"].startswith("text/plain"), (
        response.headers
    )
    samples: dict[str, float] = {}
    for line in response.text.splitlines():
        match = SAMPLE.match(line)
        if match is not None:
            key = match["name"] + (match["labels"] or "")
            samples[key] = float(match["value"])
    return samples


def total(samples: dict[str, float], name: str) -> float | None:
    """The sum of the sample `name` over its label sets: the probes of the
    engine write under the replica and scheduler that measured; `None` when
    no label set holds it.
    """  # noqa: D205
    found = [
        value
        for key, value in samples.items()
        if key == name or key.startswith(name + "{")
    ]
    return sum(found) if found else None


def counts(
    samples: dict[str, float], name: str, label: str
) -> dict[str, float]:
    """The observations of the histogram `name` by the value of its label
    `label`, summed over its other labels.
    """  # noqa: D205
    found: dict[str, float] = {}
    pattern = re.compile(rf'{label}="([^"]+)"')
    for key, value in samples.items():
        if not key.startswith(f"{name}_count{{"):
            continue
        match = pattern.search(key)
        if match is not None:
            found[match[1]] = found.get(match[1], 0) + value
    return found


def kernel_counts(samples: dict[str, float]) -> dict[str, float]:
    """The observations of ``kernel_seconds``, by its ``kernel`` label."""
    return counts(samples, "kernel_seconds", "kernel")


@contextmanager
def served(deployments: Deployments, repository: Path) -> Iterator[Server]:
    """The deployment of the model package alone, serving."""
    with deployments.serve(
        deployment(),
        dependencies=dependencies(repository, "qwen3"),
        main=mains("qwen3"),
    ) as server:
        yield server


class Traffic:
    """A closed loop of greedy requests that records every completion and
    every failure as it happens.
    """  # noqa: D205

    def __init__(self, base_url: str) -> None:
        self.base_url = base_url
        self.failures: list[str] = []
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
                chat.complete(
                    self.base_url,
                    chat.body(NAME, prompt, MAX_TOKENS, temperature=0.0),
                )
            except httpx.HTTPError as error:
                with self._progress:
                    self.failures.append(f"{prompt!r}: {error!r}")
                    self._progress.notify_all()
                return
            with self._progress:
                self.completed += 1
                self._progress.notify_all()

    def stop(self) -> None:
        """End the loop once every request in flight responded."""
        self._stop.set()
        for thread in self._threads:
            thread.join()


def observed(
    record: dict[str, Any], output: str, samples: dict[str, float]
) -> None:
    """Record what a phase of the run showed in the case's junit properties."""
    print(
        json.dumps(
            {"record": record, "output": output, "metrics": samples}, indent=1
        )
    )


def test_a_probe_is_a_package_attached_and_detached_by_an_update(
    deployments: Deployments,
    repository: Path,
    record_property: Any,
    tmp_path: Path,
) -> None:
    """The built-in probes write vLLM's metrics; attaching ``latency`` and
    ``agreement`` is an update whose command prints the probes' lines and
    their before and after; every kernel is timed on the device while
    ``latency`` is attached and no more once it is detached; the next update
    is judged by ``agreement``; no request fails.
    """  # noqa: D205
    with served(deployments, repository) as server:
        traffic = Traffic(server.base_url)
        try:
            traffic.served(2 * len(PROMPTS))

            # 1. The built-in probes, with no package attaching them.
            built_in = metrics(server)
            seen = sorted(built_in)
            for name in BUILT_IN:
                assert (total(built_in, f"{name}_count") or 0) > 0, (name, seen)
            for name in ["generation_tokens_total", "prompt_tokens_total"]:
                assert (total(built_in, name) or 0) > 0, (name, seen)
            succeeded = total(built_in, "request_success_total") or 0
            assert succeeded >= 2 * len(PROMPTS), seen
            assert total(built_in, "num_requests_running") is not None, seen
            iterations = total(built_in, "iteration_tokens_total_count") or 0
            assert iterations > 0, seen
            assert not kernel_counts(built_in)
            record_property(
                "built_in",
                json.dumps(
                    {
                        k: built_in[k]
                        for k in sorted(built_in)
                        if not k.startswith("uniserve_")
                    }
                ),
            )

            # 2. `latency` and `agreement` attached by an update.
            probe = forward_time(tmp_path, repository)
            attached = compose(
                server,
                repository,
                "qwen3",
                "latency",
                "agreement",
                extra={"forward-time": probe},
            )
            record = admin.revision(attached)
            lines = [
                line
                for line in attached.output.splitlines()
                if "uniserve: probes:" in line
            ]
            assert lines, attached.output
            assert "before and after the switch" in attached.output, (
                attached.output
            )
            assert "inter_token_latency_seconds: before" in attached.output, (
                attached.output
            )
            record_property("attach_output", attached.output)
            traffic.served(traffic.completed + len(PROMPTS))
            first = kernel_counts(metrics(server))
            assert first, "no kernel was timed"
            assert any(kernel.startswith("kernel::") for kernel in first), first
            time.sleep(3)
            second = kernel_counts(metrics(server))
            grown = [
                kernel
                for kernel in first
                if second.get(kernel, 0) > first[kernel]
            ]
            assert grown, (first, second)
            record_property("kernels", json.dumps(second))
            functions = counts(metrics(server), "forward_seconds", "function")
            assert any(
                name.endswith("Attention>::forward") for name in functions
            ), functions
            assert any(name.endswith("Mlp>::forward") for name in functions), (
                functions
            )
            record_property("functions", json.dumps(functions))

            # 3. The next update is judged by `agreement`.
            judged = compose(
                server,
                repository,
                "qwen3",
                "latency",
                "agreement",
                "chunked-rms-norm",
                extra={"forward-time": probe},
            )
            admin.revision(judged)
            samples = metrics(server)
            compared = total(samples, "compared_tokens_total") or 0
            differing = total(samples, "differing_tokens_total") or 0
            assert compared > 0, sorted(samples)
            record_property(
                "agreement",
                json.dumps({"compared": compared, "differing": differing}),
            )
            record_property("judge_output", judged.output)

            # 4. `latency` detached: the graphs carry no stamp.
            detached = compose(
                server, repository, "qwen3", "agreement", "chunked-rms-norm"
            )
            admin.revision(detached)
            traffic.served(traffic.completed + len(PROMPTS))
            before = kernel_counts(metrics(server))
            time.sleep(3)
            after = kernel_counts(metrics(server))
            assert after == before, (before, after)
            record_property("detach_output", detached.output)
            observed(record, attached.output, samples)
        finally:
            traffic.stop()
        assert not traffic.failures, traffic.failures
