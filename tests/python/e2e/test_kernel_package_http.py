"""A kernel package replaced under load, compared function by function.

Qwen3-32B, a dense Qwen3, serves on one GPU as a deployment crate of the model
package ``packages/qwen3``. While a closed loop of requests runs, the crate's
`main` changes and the command runs again: every path the new module
registers a kernel at is a changed function, and the update's paired forward
computes a running batch with the new module, every call of a changed
function by both sides over the same inputs. The new module's kernel writes
shadow outputs in place of the tensors the call writes; the reference writes
the tensors the forward goes on with, computed as the serving side computes
the call: by the serving module's kernel at the call's key, in the serving
model's instance over the same tensors, or by the base's kernel where the
serving module registers none. Each call's largest difference relative to the
reference's magnitude is logged with the side that computed the reference,
and the case prints every pair.

- **A kernel package is compared with the base's kernel.** The deployment of
  the model alone gains the kernel package ``packages/chunked-rms-norm``,
  whose `add_rms_norm` (a Triton source in the package, compiled through the
  compile cache while the update prepares) traverses a row in chunks of 1024
  elements: every pair's reference is the built-in kernel, the pairs lie
  within the update's tolerance, the update commits and no request fails.
- **A kernel beyond tolerance is refused.** An `add_rms_norm` that launches
  the package's kernel with its weight's form inverted is compared the same
  way; the first pair differs far beyond tolerance, the update is abandoned
  while it prepares and the deployment keeps serving its generation.
- **A kernel is compared with the module's kernel it replaces.** A deployment
  that serves the chunked kernel at 1024 elements changes its chunk to 256:
  every pair's reference is the serving module's chunked kernel, the pairs lie
  within tolerance, the update commits and no request fails.
- **A kernel beyond tolerance of the module's kernel is refused.** The
  inverted kernel replacing the serving chunked kernel is compared with it and
  refused.
- **A kernel the new module no longer registers is compared too.** A
  deployment serving the chunked kernel goes back to the model alone: every
  call the base's kernel now computes is compared with the serving module's
  chunked kernel, and the update commits.
- **A restart finds the modules its revision records.** The revision records
  the key of every compiled module its engines loaded (``module_keys`` beside
  its ``revision.toml``), the update's modules among them; the deployment
  started again finds each by its key in the compile cache and compiles
  nothing.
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
from evoserve_testing import admin, chat, packages
from evoserve_testing.assets import CHECKPOINTS
from evoserve_testing.deployments import Deployments
from evoserve_testing.servers import Server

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

#: The relative difference a changed function may show against the one it
#: replaces, stated by the deployment (`worker_config.compare_tolerance`) and
#: judged by the trial controller: the documented default, 1.6e-2, the
#: tolerance `torch.testing.assert_close` holds BF16 results to.
TOLERANCE = 1.6e-2

#: The engine's line for one compared call of a changed function, as its log
#: writes it: the side that computed the reference is the serving module's
#: kernel (`module`) or the base's (`base`).
COMPARED = re.compile(
    r"a changed function was computed by both sides on the same inputs"
    r'.*function="?(?P<function>[^"\s]+)"?'
    r'.*reference="?(?P<reference>[^"\s]+)"?.*tensors=(?P<tensors>\d+)'
    r".*elements=(?P<elements>\d+).*difference=(?P<difference>\S+)"
)

#: The engine's line for the modules one device's start or update loaded,
#: as its log writes it: how many it found by the revision's record and how
#: many it compiled.
FOUND = re.compile(
    r"found the modules in the compile cache.*modules=(?P<modules>\d+)"
    r".*by_record=(?P<by_record>\d+).*compiled=(?P<compiled>\d+)"
)

#: The reason an update's refusal carries when a compared pair left
#: tolerance: the trial controller abandons the preparation and states the
#: largest relative difference it read.
BEYOND = re.compile(
    r"controller `trial` abandoned preparation: "
    r"comparison\.max_relative_diff=(?P<difference>\S+)"
)

#: The ANSI escapes of a log's colored fields.
ESCAPES = re.compile(r"\x1b\[[0-9;]*m")


#: The model's registration, the `main` of a deployment of the model alone.
MODEL = "fn main() {\n    qwen3::register();\n}\n"


def chunked(chunk: int) -> str:
    """The `main` of a deployment whose `add_rms_norm` the kernel package
    computes, traversing a row in chunks of `chunk` elements.
    """  # noqa: D205
    return f"""fn main() {{
    qwen3::register();
    chunked_rms_norm::register({chunk});
}}
"""


#: The `main` of a deployment whose `add_rms_norm` launches the kernel
#: package's kernel with the weight's form inverted: a row scaled by
#: `1 + weight` where the checkpoint stores the weight itself, off by a factor
#: near two.
DEFECTIVE = """use chunked_rms_norm::ChunkedAddRmsNorm;
use layers::ops::{AddRmsNorm, AddRmsNormArgs};
use evoserve::Result;
use evoserve::kernel::Kernel;

struct InvertedWeight;

impl Kernel<AddRmsNorm> for InvertedWeight {
    fn launch(&self, arguments: AddRmsNormArgs<'_>) -> Result<()> {
        ChunkedAddRmsNorm { chunk: 1024 }.launch(AddRmsNormArgs {
            centred: !arguments.centred,
            ..arguments
        })
    }
}

fn main() {
    qwen3::register();
    evoserve::register::kernel::<AddRmsNorm>("", InvertedWeight);
}
"""


def dependencies(repository: Path, *names: str) -> dict[str, Any]:
    """The ``[dependencies]`` of a deployment of the interface crate and the
    packages `names` of the tree's ``packages`` directory.
    """  # noqa: D205
    stated: dict[str, Any] = {
        "evoserve": {"path": str(repository / "sdk" / "evoserve")},
        "layers": {"path": str(repository / "packages" / "layers")},
    }
    for name in names:
        stated[name] = {"path": str(packages.package_dir(repository, name))}
    return stated


def deployment() -> dict[str, Any]:
    """The options of the dense Qwen3 deployment."""
    return {
        "model": CHECKPOINTS["qwen3-dense"].model,
        "served_model_name": NAME,
        "max_model_len": 4096,
        "max_running_requests": 16,
        "worker_config": {"compare_tolerance": TOLERANCE},
        **UPDATES,
    }


def add_kernels(server: Server, repository: Path, main: str) -> admin.Result:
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
def served(
    deployments: Deployments,
    repository: Path,
    main: str = MODEL,
    log: str | None = None,
) -> Iterator[Server]:
    """The deployment of the model package, and of the kernel package when
    `main` registers one, serving with `main` as its registration; its log
    is `log` when stated (a start of the deployment again keeps the first
    start's log apart).
    """  # noqa: D205
    names = ("qwen3",) if main == MODEL else ("qwen3", "chunked-rms-norm")
    with deployments.serve(
        deployment(),
        dependencies=dependencies(repository, *names),
        main=main,
        log=log,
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


def logged(server: Server, line: re.Pattern[str]) -> list[dict[str, str]]:
    """Every match of `line` in the deployment's log, in log order."""
    assert server.log_path is not None
    text = ESCAPES.sub("", server.log_path.read_text(errors="replace"))
    return [match.groupdict() for match in line.finditer(text)]


def compared(server: Server) -> list[dict[str, str]]:
    """Every compared call the deployment's log holds, in log order."""
    return logged(server, COMPARED)


def module_keys(server: Server) -> set[str]:
    """The keys the current revision of `server`'s deployment records of the
    compiled modules its engines loaded.
    """  # noqa: D205
    revision = admin.current(server).revision
    revisions = admin.state_directory(server) / "revisions"
    return set((revisions / str(revision) / "module_keys").read_text().split())


def committed(
    deployments: Deployments, repository: Path, mains: tuple[str, str]
) -> tuple[list[dict[str, str]], set[str]]:
    """Serve the deployment registered by the first of `mains`, change its
    registration to the second while requests run, and return every compared
    pair once the update committed with no failed request and the loop kept
    completing requests on the new kernel, with the module keys the revision
    it converged to records.
    """  # noqa: D205
    serving, next_main = mains
    with served(deployments, repository, serving) as server:
        traffic = Traffic(server.base_url)
        try:
            traffic.served(len(PROMPTS))
            before = traffic.completed
            started = module_keys(server)

            record = admin.revision(add_kernels(server, repository, next_main))

            # Requests keep completing on the new kernel after the commit.
            traffic.served(traffic.completed + len(PROMPTS))
        finally:
            traffic.stop()
        pairs = compared(server)
        recorded = module_keys(server)

    print(f"the revision records {len(recorded)} module keys")
    assert started, "the started revision records no module"
    assert started <= recorded, started - recorded

    for pair in pairs:
        print(
            f"{pair['function']} against the {pair['reference']}'s kernel: "
            f"{pair['tensors']} tensors, {pair['elements']} elements, relative "
            f"difference {pair['difference']} (tolerance {TOLERANCE})"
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
        assert float(pair["difference"]) <= TOLERANCE, pair
    return pairs, recorded


def refused(
    deployments: Deployments, repository: Path, serving: str
) -> list[dict[str, str]]:
    """Serve the deployment registered by `serving`, change its registration
    to the defective kernel while requests run, and return every compared
    pair once the update was abandoned while it prepared and the serving
    generation kept responding with no failed request.
    """  # noqa: D205
    with served(deployments, repository, serving) as server:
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

            # The serving generation keeps responding.
            completed = traffic.completed
            traffic.served(completed + len(PROMPTS))
        finally:
            traffic.stop()
        pairs = compared(server)

    print("refused:", update["failure"]["reason"])
    for pair in pairs:
        print(
            f"{pair['function']} against the {pair['reference']}'s kernel: "
            f"relative difference {pair['difference']} "
            f"(tolerance {TOLERANCE})"
        )
    assert response.code != 0, response.output
    assert update["phase"] == "abandoned", update
    beyond = BEYOND.search(update["failure"]["reason"])
    assert beyond, update
    assert float(beyond["difference"]) > TOLERANCE, update
    assert pairs, "the defective kernel was refused without a comparison"
    assert float(pairs[-1]["difference"]) > TOLERANCE
    assert not traffic.failures, traffic.failures
    return pairs


def test_a_kernel_package_is_compared_function_by_function_under_load(
    deployments: Deployments, repository: Path
) -> None:
    """Adding a kernel package while requests run compares each call of the
    function it replaces with the built-in kernel on the same inputs, every
    pair within tolerance, and the update commits with no failed request.
    """  # noqa: D205
    pairs, _ = committed(deployments, repository, (MODEL, chunked(1024)))

    assert {pair["reference"] for pair in pairs} == {"base"}


def test_a_kernel_beyond_tolerance_is_refused(
    deployments: Deployments, repository: Path
) -> None:
    """A kernel package whose function differs from the built-in one beyond
    tolerance is refused while the update prepares, and the deployment keeps
    serving its generation with no failed request.
    """  # noqa: D205
    pairs = refused(deployments, repository, MODEL)

    assert {pair["reference"] for pair in pairs} == {"base"}


def test_a_kernel_is_compared_with_the_module_kernel_it_replaces(
    deployments: Deployments, repository: Path
) -> None:
    """A deployment serving the chunked kernel that changes its chunk while
    requests run compares each call with the serving module's kernel, in the
    serving model's instance, on the same inputs: every pair within
    tolerance, and the update commits with no failed request.
    """  # noqa: D205
    pairs, recorded = committed(
        deployments, repository, (chunked(1024), chunked(256))
    )

    assert {pair["reference"] for pair in pairs} == {"module"}

    # Started again, the deployment finds every module of its start by the
    # key its revision records, the update's chunked kernel among them, and
    # compiles none.
    with served(deployments, repository, chunked(256), log="restart") as server:
        found = logged(server, FOUND)
        restarted = module_keys(server)
    for start in found:
        print(
            f"restart: {start['modules']} modules, {start['by_record']} by "
            f"the revision's record, {start['compiled']} compiled"
        )
    assert found, "the restart loaded no module"
    for start in found:
        assert int(start["compiled"]) == 0, start
        assert int(start["by_record"]) == int(start["modules"]), start
    assert recorded <= restarted, recorded - restarted


def test_a_kernel_beyond_tolerance_of_the_module_kernel_is_refused(
    deployments: Deployments, repository: Path
) -> None:
    """A kernel that differs beyond tolerance from the serving module's kernel
    it replaces is refused while the update prepares, compared with that
    kernel, and the deployment keeps serving with no failed request.
    """  # noqa: D205
    pairs = refused(deployments, repository, chunked(1024))

    assert {pair["reference"] for pair in pairs} == {"module"}


def test_a_kernel_the_new_module_no_longer_registers_is_compared(
    deployments: Deployments, repository: Path
) -> None:
    """A deployment serving the chunked kernel that goes back to the model
    alone while requests run computes each call with the base's kernel and
    compares it with the serving module's kernel on the same inputs: every
    pair within tolerance, and the update commits with no failed request.
    """  # noqa: D205
    pairs, _ = committed(deployments, repository, (chunked(1024), MODEL))

    assert {pair["reference"] for pair in pairs} == {"module"}
