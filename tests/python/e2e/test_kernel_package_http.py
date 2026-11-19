"""A kernel package replaced under load, compared function by function.

The cases of ``specs/design.md`` §14.2 stage 2 (§5.4, §7).

Qwen3-32B, a dense Qwen3, serves on one GPU as a deployment crate whose one
dependency is the model package ``packages/qwen3``: every `add_rms_norm` call
of its model the base's built-in kernel computes. While a closed loop of
requests runs, the crate gains a second dependency, the kernel package
``packages/chunked-rms-norm``, whose `add_rms_norm` its `main` registers: a
Triton source in the package, which the base compiles through the compile
cache while the update prepares, and the command runs again.

- **A kernel package is compared function by function.** The update's paired
  forward computes a running batch with the new module, and every call of the
  function the update changed is computed by both sides over the same inputs:
  the package's kernel writes twins of the tensors the call writes, the
  built-in kernel the tensors the forward goes on with. Each call's largest
  difference relative to the reference's magnitude is logged, and the case
  prints every pair. The pairs lie within the update's tolerance, the update
  switches at a step boundary and commits, and no request fails.
- **A kernel beyond tolerance is refused.** A crate whose `main` registers an
  `add_rms_norm` that launches the package's kernel with its weight's form
  inverted is compared the same way; the first pair differs far beyond
  tolerance, the update is abandoned while it prepares and the deployment
  keeps serving its generation.
"""

from __future__ import annotations

import re
import threading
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
NAME = "qwen3-dense"

PROMPTS = [
    "Explain what a KV cache is in two sentences.",
    "Name three prime numbers above one hundred.",
    "Write one sentence about the sea.",
    "What is 17 times 23?",
    "Give a synonym for 'quick'.",
    "Summarize the plot of a story about a lighthouse.",
    "Translate 'good morning' into French.",
    "List two uses of a thermometer.",
]

#: The tokens each request generates: long enough that the loop always holds
#: running requests, whose steps an update's paired forward computes again.
MAX_TOKENS = 256

#: How an update stands its trial: a quarter of a minute, after which it
#: commits by itself.
UPDATES = {"update_config": {"trial": "15s"}}

#: The engine's line for one compared call of a changed function, as its log
#: writes it.
COMPARED = re.compile(
    r"a changed function was computed by both sides on the same inputs"
    r'.*function="?(?P<function>[^"\s]+)"?.*tensors=(?P<tensors>\d+)'
    r".*elements=(?P<elements>\d+).*difference=(?P<difference>\S+)"
    r".*tolerance=(?P<tolerance>\S+)"
)

#: The sentence an update's refusal carries when a pair left tolerance.
BEYOND = "beyond the update's tolerance"

#: The ANSI escapes of a log's colored fields.
ESCAPES = re.compile(r"\x1b\[[0-9;]*m")


#: The model's registration, the `main` of a deployment of the model alone.
MODEL = "fn main() {\n    qwen3::register();\n}\n"

#: The `main` of a deployment whose `add_rms_norm` the kernel package
#: computes.
CHUNKED = """fn main() {
    qwen3::register();
    chunked_rms_norm::register();
}
"""

#: The `main` of a deployment whose `add_rms_norm` launches the kernel
#: package's kernel with the weight's form inverted: a row scaled by
#: `1 + weight` where the checkpoint stores the weight itself, off by a factor
#: near two.
DEFECTIVE = """use chunked_rms_norm::ChunkedAddRmsNorm;
use uniserve::Result;
use uniserve::ops::{AddRmsNorm, AddRmsNormArgs, Kernel};

struct InvertedWeight;

impl Kernel<AddRmsNorm> for InvertedWeight {
    fn launch(&self, arguments: AddRmsNormArgs<'_>) -> Result<()> {
        ChunkedAddRmsNorm.launch(AddRmsNormArgs {
            centred: !arguments.centred,
            ..arguments
        })
    }
}

fn main() {
    qwen3::register();
    uniserve::register::kernel::<AddRmsNorm>("", InvertedWeight);
}
"""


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


def add_kernels(server: Server, repository: Path, main: str) -> admin.Applied:
    """Run the deployment's command again with the kernel package among its
    dependencies and `main` as its registration, every option unchanged.
    """  # noqa: D205
    assert server.package is not None
    current = admin.current(server).config
    packages.write(
        server.package,
        current,
        dependencies=dependencies(repository, "qwen3", "chunked-rms-norm"),
        main=main,
    )
    return admin.apply(server, current)


@contextmanager
def served(deployments: Deployments, repository: Path) -> Iterator[Server]:
    """The deployment of the model package alone, serving."""
    with deployments.serve(
        deployment(),
        dependencies=dependencies(repository, "qwen3"),
        main=MODEL,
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
        """End the loop once every request in flight answered."""
        self._stop.set()
        for thread in self._threads:
            thread.join()


def compared(server: Server) -> list[dict[str, str]]:
    """Every compared call the deployment's log holds, in log order."""
    assert server.log_path is not None
    text = ESCAPES.sub("", server.log_path.read_text(errors="replace"))
    return [match.groupdict() for match in COMPARED.finditer(text)]


def test_a_kernel_package_is_compared_function_by_function_under_load(
    deployments: Deployments, repository: Path
) -> None:
    """Adding a kernel package while requests run compares each call of the
    function it replaces with the built-in kernel on the same inputs, every
    pair within tolerance, and the update commits with no failed request.
    """  # noqa: D205
    with served(deployments, repository) as server:
        traffic = Traffic(server.base_url)
        try:
            traffic.served(len(PROMPTS))
            before = traffic.completed

            record = admin.revision(add_kernels(server, repository, CHUNKED))

            # Requests keep completing on the new kernel after the commit.
            traffic.served(traffic.completed + len(PROMPTS))
        finally:
            traffic.stop()
        pairs = compared(server)

    for pair in pairs:
        print(
            f"{pair['function']}: {pair['tensors']} tensors, "
            f"{pair['elements']} elements, relative difference "
            f"{pair['difference']} (tolerance {pair['tolerance']})"
        )
    assert not traffic.failures, traffic.failures
    assert record["effect"] == "generation", record
    assert traffic.completed > before + len(PROMPTS)

    # A forward of Qwen3-32B's 64 layers adds the residual and normalizes 128
    # times: after each layer's attention, before every layer's but the
    # first, and once at the end. Every one of them was computed by both
    # sides, each pair within tolerance.
    functions = {pair["function"] for pair in pairs}
    assert functions == {"add_rms_norm"}, functions
    assert len(pairs) >= 128, len(pairs)
    for pair in pairs:
        assert int(pair["tensors"]) == 2, pair
        assert int(pair["elements"]) > 0, pair
        assert float(pair["difference"]) <= float(pair["tolerance"]), pair


def test_a_kernel_beyond_tolerance_is_refused(
    deployments: Deployments, repository: Path
) -> None:
    """A kernel package whose function differs from the one it replaces
    beyond tolerance is refused while the update prepares, and the
    deployment keeps serving its generation with no failed request.
    """  # noqa: D205
    with served(deployments, repository) as server:
        traffic = Traffic(server.base_url)
        try:
            traffic.served(len(PROMPTS))
            after_event = admin.now(server)

            response = add_kernels(server, repository, DEFECTIVE)
            update = admin.wait_for_log(
                server,
                "update",
                after=after_event,
                phase=("committed", "abandoned", "rolled_back"),
            ).fields

            # The serving generation keeps answering.
            completed = traffic.completed
            traffic.served(completed + len(PROMPTS))
        finally:
            traffic.stop()
        pairs = compared(server)

    print("refused:", update["failure"]["reason"])
    for pair in pairs:
        print(
            f"{pair['function']}: relative difference {pair['difference']} "
            f"(tolerance {pair['tolerance']})"
        )
    assert response.code != 0, response.output
    assert update["phase"] == "abandoned", update
    assert BEYOND in update["failure"]["reason"], update
    assert pairs, "the defective kernel was refused without a comparison"
    assert float(pairs[-1]["difference"]) > float(pairs[-1]["tolerance"])
    assert not traffic.failures, traffic.failures
