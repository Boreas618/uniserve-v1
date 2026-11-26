"""A kernel package replaced under load, verified in a shadow sandbox.

Qwen3-32B, a dense Qwen3, serves as a deployment crate of the model package
``packages/qwen3``. While a closed loop of requests runs, the crate's `main`
changes and the command runs again: a kernel generation. Before the engine
loads any of it, its resident shadow sandbox, a process of its own that loads
every rank of the engine over the serving weights, compiles the generation's
modules, computes its fixed probe suite (prompts and decodes) with them, and
states the largest relative difference of their logits from the serving
generation's, which the built-in trial controller judges against
``compare_tolerance``. A generation the controller refuses is diagnosed: the
sandbox computes the step that differed most again with every call of a
changed function by both sides over the same inputs, the reference by the
serving module's kernel at the call's key or by the base's where the serving
module registers none, and logs each pair with the side that computed the
reference.

- **A kernel package within tolerance commits.** The deployment of the model
  alone gains the kernel package ``packages/chunked-rms-norm``, whose
  `add_rms_norm` (a Triton source in the package, compiled through the
  compile cache while the update prepares) traverses a row in chunks of 1024
  elements: the sandbox's difference lies within tolerance, the update
  commits and no request fails.
- **A kernel beyond tolerance is refused.** An `add_rms_norm` that launches
  the package's kernel with its weight's form inverted differs far beyond
  tolerance: the update is abandoned while it prepares, the diagnosis
  compares it with the base's kernel, and the deployment keeps serving its
  generation with no failed request.
- **A kernel that replaces the module's kernel commits.** A deployment that
  serves the chunked kernel at 1024 elements changes its chunk to 256, and
  one that serves it goes back to the model alone: each update commits.
- **A kernel beyond tolerance of the module's kernel is refused.** The
  inverted kernel replacing the serving chunked kernel is refused, and the
  diagnosis compares it with the serving module's kernel.
- **A tensor-parallel group verifies its reduced adds.** Qwen3-32B served
  over two or four GPUs adds each layer's partial sums to its residual
  stream with `all_reduce_add_rms_norm`, the reduction fused into the norm.
  The sandbox loads every rank of the group, its collectives over
  communicators of its own; the kernel package's reduced add
  (``register_reduced``: the communicator's all-reduce, then the chunked
  norm) replacing those calls commits, and an inverted reduced add is
  refused.
- **A generation on trial rolls back.** On one GPU and over two and four, the
  command that adds the reduced adds is interrupted once the generation is on
  trial: every bucket returns to its kept graph and no request fails.
- **A restart finds the modules its revision records.** The revision records
  the key of every compiled module its engines loaded (``module_keys`` beside
  its ``revision.toml``), the update's modules among them; the deployment
  started again finds each by its key in the compile cache and compiles
  nothing.
"""

from __future__ import annotations

import re
import signal
import subprocess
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
#: running requests while an update prepares, switches and stands its trial.
MAX_TOKENS = 256

#: How an update stands its trial: a quarter of a minute, after which it
#: commits by itself.
UPDATES = {"update_config": {"trial": "15s"}}

#: The relative difference a generation's probe-step logits may show against
#: the serving generation's, which the built-in trial controller judges by
#: (`compare_tolerance`): its documented default, 1.6e-2, the tolerance
#: `torch.testing.assert_close` holds BF16 results to.
TOLERANCE = 1.6e-2

#: The sandbox's line for one call of a changed function its diagnosis
#: compared, as the log writes it: the side that computed the reference is
#: the serving module's kernel (`module`) or the base's (`base`).
COMPARED = re.compile(
    r"a changed function was computed by both sides on the same inputs"
    r'.*function="?(?P<function>[^"\s]+)"?'
    r'.*reference="?(?P<reference>[^"\s]+)"?.*tensors=(?P<tensors>\d+)'
    r".*elements=(?P<elements>\d+).*difference=(?P<difference>\S+)"
)

#: The engine's line for a generation its shadow sandbox verified: the
#: largest relative difference of the generation's probe-step logits from the
#: serving generation's.
VERIFIED = re.compile(
    r"the shadow sandbox computed the generation's probe steps"
    r".*max_relative_diff=(?P<difference>\S+)"
)

#: The engine's line for its shadow sandbox ready beside the serving engine,
#: with the ranks the sandbox loaded.
READY = re.compile(r"the shadow sandbox is ready.*ranks=(?P<ranks>\d+)")

#: The engine's line for the modules one device's start or update loaded,
#: as its log writes it: how many it found by the revision's record and how
#: many it compiled.
FOUND = re.compile(
    r"found the modules in the compile cache.*modules=(?P<modules>\d+)"
    r".*by_record=(?P<by_record>\d+).*compiled=(?P<compiled>\d+)"
)

#: The reason an update's refusal carries when the sandbox's difference left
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

#: The `main` of a deployment whose residual adds, reduced or not, the
#: kernel package computes (`register_reduced`), each row in chunks of 1024
#: elements.
REDUCED = """fn main() {
    qwen3::register();
    chunked_rms_norm::register_reduced(1024);
}
"""

#: The `main` of a deployment whose reduced add launches the kernel
#: package's with the weight's form inverted, as `DEFECTIVE` does the
#: unreduced one.
DEFECTIVE_REDUCED = """use chunked_rms_norm::ChunkedAllReduceAddRmsNorm;
use layers::ops::{AllReduceAddRmsNorm, AllReduceAddRmsNormArgs};
use evoserve::Result;
use evoserve::kernel::Kernel;

struct InvertedWeight;

impl Kernel<AllReduceAddRmsNorm> for InvertedWeight {
    fn launch(&self, arguments: AllReduceAddRmsNormArgs<'_>) -> Result<()> {
        let chunked = ChunkedAllReduceAddRmsNorm { chunk: 1024 };
        chunked.launch(AllReduceAddRmsNormArgs {
            centred: !arguments.centred,
            ..arguments
        })
    }
}

fn main() {
    qwen3::register();
    evoserve::register::kernel::<AllReduceAddRmsNorm>("", InvertedWeight);
}
"""

#: The tensor-parallel degrees of one host the reduced adds are verified in,
#: each case leasing as many GPUs.
DEGREES = [
    pytest.param(degree, marks=pytest.mark.gpus(degree), id=f"tensor{degree}")
    for degree in (2, 4)
]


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


def deployment(degree: int = 1) -> dict[str, Any]:
    """The options of the dense Qwen3 deployment, over `degree` GPUs of a
    tensor-parallel group when `degree` is above one.
    """  # noqa: D205
    split = {"tensor_parallel_size": degree} if degree > 1 else {}
    return {
        "model": CHECKPOINTS["qwen3-dense"].model,
        "served_model_name": NAME,
        "max_model_len": 4096,
        "max_running_requests": 16,
        **split,
        **UPDATES,
    }


def write_kernels(server: Server, repository: Path, main: str) -> None:
    """Write the deployment's next package: the kernel package among its
    dependencies and `main` as its registration, every option unchanged.
    """  # noqa: D205
    assert server.package is not None
    packages.write(
        server.package,
        admin.current(server).config,
        dependencies=dependencies(repository, "qwen3", "chunked-rms-norm"),
        main=main,
    )


def add_kernels(server: Server, repository: Path, main: str) -> admin.Result:
    """Run the deployment's command again with the kernel package among its
    dependencies and `main` as its registration, every option unchanged.
    """  # noqa: D205
    write_kernels(server, repository, main)
    return admin.run(server)


@contextmanager
def served(
    deployments: Deployments,
    repository: Path,
    main: str = MODEL,
    log: str | None = None,
    degree: int = 1,
) -> Iterator[Server]:
    """The deployment of the model package, and of the kernel package when
    `main` registers one, serving with `main` as its registration over
    `degree` GPUs; its log is `log` when stated (a start of the deployment
    again keeps the first start's log apart).
    """  # noqa: D205
    names = ("qwen3",) if main == MODEL else ("qwen3", "chunked-rms-norm")
    with deployments.serve(
        deployment(degree),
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
    """Every call the sandbox's diagnoses compared, in log order."""
    return logged(server, COMPARED)


def ready(server: Server, degree: int) -> None:
    """Hold that the deployment's shadow sandbox became ready beside the
    serving engine with every rank of its group loaded.
    """  # noqa: D205
    readiness = logged(server, READY)
    assert readiness, "the shadow sandbox never became ready"
    assert {int(line["ranks"]) for line in readiness} == {degree}, readiness


def module_keys(server: Server) -> set[str]:
    """The keys the current revision of `server`'s deployment records of the
    compiled modules its engines loaded.
    """  # noqa: D205
    revision = admin.current(server).revision
    revisions = admin.state_directory(server) / "revisions"
    return set((revisions / str(revision) / "module_keys").read_text().split())


def committed(
    deployments: Deployments,
    repository: Path,
    mains: tuple[str, str],
    degree: int = 1,
) -> set[str]:
    """Serve the deployment registered by the first of `mains` over `degree`
    GPUs, change its registration to the second while requests run, and hold
    that the sandbox verified the generation within tolerance, the update
    committed with no failed request and the loop kept completing requests
    on the new kernel. Returns the module keys the revision it converged to
    records.
    """  # noqa: D205
    serving, next_main = mains
    with served(deployments, repository, serving, degree=degree) as server:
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
        ready(server, degree)
        verified = logged(server, VERIFIED)
        recorded = module_keys(server)

    print(f"the revision records {len(recorded)} module keys")
    for line in verified:
        print(
            f"the sandbox's largest relative difference {line['difference']} "
            f"(tolerance {TOLERANCE})"
        )
    assert started, "the started revision records no module"
    assert started <= recorded, started - recorded
    assert not traffic.failures, traffic.failures
    assert record["effect"] == "generation", record
    assert traffic.completed > before + len(PROMPTS)

    # The generation was verified once, within tolerance.
    assert len(verified) == 1, verified
    assert float(verified[0]["difference"]) <= TOLERANCE, verified
    return recorded


def refused(
    deployments: Deployments,
    repository: Path,
    serving: str,
    defective: str = DEFECTIVE,
    degree: int = 1,
) -> list[dict[str, str]]:
    """Serve the deployment registered by `serving` over `degree` GPUs,
    change its registration to the `defective` kernel while requests run,
    and return every call the diagnosis compared once the update was
    abandoned while it prepared and the serving generation kept responding
    with no failed request.
    """  # noqa: D205
    with served(deployments, repository, serving, degree=degree) as server:
        traffic = Traffic(server.base_url)
        try:
            traffic.served(len(PROMPTS))
            after_event = admin.now(server)

            response = add_kernels(server, repository, defective)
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
        ready(server, degree)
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
    assert pairs, "the defective kernel was refused with no diagnosis"
    assert max(float(pair["difference"]) for pair in pairs) > TOLERANCE, pairs
    assert not traffic.failures, traffic.failures
    return pairs


def rolled_back(
    deployments: Deployments, repository: Path, degree: int
) -> None:
    """Serve the model alone over `degree` GPUs, run the command that adds the
    reduced adds while requests run, interrupt it once the generation is on
    trial, and hold that the update rolled back with no failed request and
    the kept generation kept responding.
    """  # noqa: D205
    with served(deployments, repository, MODEL, degree=degree) as server:
        assert server.package is not None and server.executable is not None
        traffic = Traffic(server.base_url)
        try:
            traffic.served(len(PROMPTS))
            after_event = admin.now(server)

            write_kernels(server, repository, REDUCED)
            command = subprocess.Popen(
                [str(server.executable), "serve", str(server.package)],
                env=dict(server.environment),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
            )
            try:
                admin.wait_for_log(
                    server, "update", after=after_event, phase="trial"
                )
                command.send_signal(signal.SIGINT)
                output, _ = command.communicate(timeout=600)
            finally:
                if command.poll() is None:
                    command.kill()
                    command.communicate()
            update = admin.wait_for_log(
                server,
                "update",
                after=after_event,
                phase=("committed", "abandoned", "rolled_back"),
            ).fields

            # The kept generation keeps responding.
            completed = traffic.completed
            traffic.served(completed + len(PROMPTS))
        finally:
            traffic.stop()
        ready(server, degree)
        verified = logged(server, VERIFIED)

    print(output)
    assert update["phase"] == "rolled_back", update
    assert len(verified) == 1, verified
    assert not traffic.failures, traffic.failures


def test_a_kernel_package_is_verified_and_commits_under_load(
    deployments: Deployments, repository: Path
) -> None:
    """Adding a kernel package while requests run is verified in the shadow
    sandbox within tolerance, and the update commits with no failed request.
    """  # noqa: D205
    committed(deployments, repository, (MODEL, chunked(1024)))


def test_a_kernel_beyond_tolerance_is_refused(
    deployments: Deployments, repository: Path
) -> None:
    """A kernel package whose function differs from the built-in one beyond
    tolerance is refused while the update prepares, its diagnosis compares
    it with the base's kernel, and the deployment keeps serving its
    generation with no failed request.
    """  # noqa: D205
    pairs = refused(deployments, repository, MODEL)

    assert {pair["function"] for pair in pairs} == {"add_rms_norm"}, pairs
    assert {pair["reference"] for pair in pairs} == {"base"}


def test_a_kernel_that_replaces_the_module_kernel_commits(
    deployments: Deployments, repository: Path
) -> None:
    """A deployment serving the chunked kernel that changes its chunk while
    requests run is verified within tolerance and commits with no failed
    request; started again, it finds every module its revision records.
    """  # noqa: D205
    recorded = committed(deployments, repository, (chunked(1024), chunked(256)))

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
    it replaces is refused while the update prepares, its diagnosis compares
    it with that kernel, and the deployment keeps serving with no failed
    request.
    """  # noqa: D205
    pairs = refused(deployments, repository, chunked(1024))

    assert {pair["reference"] for pair in pairs} == {"module"}


def test_a_kernel_the_new_module_no_longer_registers_commits(
    deployments: Deployments, repository: Path
) -> None:
    """A deployment serving the chunked kernel that goes back to the model
    alone while requests run is verified within tolerance, and the update
    commits with no failed request.
    """  # noqa: D205
    committed(deployments, repository, (chunked(1024), MODEL))


@pytest.mark.parametrize("degree", DEGREES)
def test_a_tensor_parallel_group_verifies_its_reduced_adds_under_load(
    deployments: Deployments, repository: Path, degree: int
) -> None:
    """A tensor-parallel group that gains the kernel package's reduced add
    while requests run is verified in a sandbox of every rank of the group,
    within tolerance, and the update commits with no failed request.
    """  # noqa: D205
    committed(deployments, repository, (MODEL, REDUCED), degree)


@pytest.mark.parametrize("degree", DEGREES)
def test_a_tensor_parallel_group_refuses_a_reduced_add_beyond_tolerance(
    deployments: Deployments, repository: Path, degree: int
) -> None:
    """A reduced add that differs from the built-in one beyond tolerance is
    refused by a tensor-parallel group while the update prepares, its
    diagnosis compares the reduced add with the base's on every rank, and
    the group keeps serving its generation with no failed request.
    """  # noqa: D205
    pairs = refused(deployments, repository, MODEL, DEFECTIVE_REDUCED, degree)

    functions = {pair["function"] for pair in pairs}
    assert functions == {"all_reduce_add_rms_norm"}, functions
    assert {pair["reference"] for pair in pairs} == {"base"}


@pytest.mark.parametrize(
    "degree",
    [pytest.param(1, id="tensor1"), *DEGREES],
)
def test_a_kernel_generation_on_trial_rolls_back_under_load(
    deployments: Deployments, repository: Path, degree: int
) -> None:
    """A kernel generation interrupted on trial rolls back to the kept
    generation with no failed request, on one GPU and over a
    tensor-parallel group.
    """  # noqa: D205
    rolled_back(deployments, repository, degree)
