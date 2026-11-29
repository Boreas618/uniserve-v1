"""A kernel package replaced under load, verified in a shadow sandbox.

Qwen3-32B, a dense Qwen3, serves as a deployment crate of the model package
``packages/qwen3``. While a closed loop of requests runs, the crate's `main`
changes and the command runs again: a kernel generation. Before the engine
loads any of it, its resident shadow sandbox, a process of its own that loads
every rank of the engine over the serving weights, compiles the generation's
modules, computes its fixed probe suite (prompts and decodes) with them, and
judges the generation under the deployment's bounds (``worker_config.shadow``):
its largest relative logit difference from the serving generation's within
the strict bound passes it; one within the ceiling passes when the token
distributions agree and every call of a changed function, computed by both
sides over the same inputs of the step that differed most, lies within the
operator bound. The reference of each call is the serving module's kernel at
the call's key, or the base's where the serving module registers none, and
the sandbox logs each pair with the side that computed it; a refusal names
the step and the operator that differed most.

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
- **Recurrent, speculating, and device-kernel-opening models verify and
  commit generations.** Qwen3.6 (with and without speculation) and Qwen3.8
  Flash Next gain ``chunked-rms-norm`` while requests run, and Qwen3.6 turns
  speculation on and off in place; every response holds by vLLM's near-tie
  rule to the responses of its prompt served before the update.
"""

from __future__ import annotations

import json
import math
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
from evoserve_testing import admin, chat, packages, updates
from evoserve_testing.assets import CHECKPOINTS
from evoserve_testing.deployments import Deployments
from evoserve_testing.packages import Config, merged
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

#: The relative logit difference within which the sandbox passes a
#: generation outright (`worker_config.shadow.strict_tolerance`): its
#: documented default, 1.6e-2, the tolerance `torch.testing.assert_close`
#: holds BF16 results to.
TOLERANCE = 1.6e-2

#: The relative logit difference past which the sandbox refuses a generation
#: whatever its distributions (`worker_config.shadow.logit_ceiling`): its
#: documented default.
CEILING = 0.25

#: The sandbox's line for one call of a changed function its diagnosis
#: compared, as the log writes it: the side that computed the reference is
#: the serving module's kernel (`module`) or the base's (`base`).
COMPARED = re.compile(
    r"a changed function was computed by both sides on the same inputs"
    r'.*function="?(?P<function>[^"\s]+)"?'
    r'.*reference="?(?P<reference>[^"\s]+)"?.*tensors=(?P<tensors>\d+)'
    r".*elements=(?P<elements>\d+).*difference=(?P<difference>\S+)"
)

#: The engine's line for a generation its shadow sandbox verified: its
#: verdict, the largest relative difference of its probe-step logits from the
#: serving generation's, and the distributions' metrics.
VERIFIED = re.compile(
    r"the shadow sandbox computed the generation's probe steps"
    r".*?\bverdict=(?P<verdict>\w+)"
    r".*?\bl_inf=(?P<difference>\S+)"
    r".*?\bjs_max=(?P<js_max>\S+)"
    r".*?\bl1_mean=(?P<l1_mean>\S+)"
    r".*?\btop1_dlogp_p95=(?P<top1_dlogp_p95>\S+)"
    r".*?\bnear_tie_pass=(?P<near_tie_pass>\S+)"
    r"(?P<rest>.*)"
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

#: The reason an update's refusal carries when the sandbox refused the
#: generation: the bounds it failed, the probe step whose logits differed most
#: and by how much.
BEYOND = re.compile(
    r"the shadow sandbox refused generation \d+: (?P<failed>.*?); "
    r"probe step (?P<step>.+?) differed most, by (?P<difference>\S+)"
)

#: The operator a refusal names: the one that differed most, or the one whose
#: output was not finite, which refuses the per-operator comparison.
OPERATOR = re.compile(
    r"operator (?P<operator>\S+) differed most on step"
    r"|`(?P<nonfinite>[^`]+)` produced a non-finite output"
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
        let chunked = ChunkedAddRmsNorm {
            chunk: 1024,
            defect: chunked_rms_norm::Defect::None,
        };
        chunked.launch(AddRmsNormArgs {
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


def reduced(chunk: int) -> str:
    """The `main` of a deployment whose residual adds, reduced or not, the
    kernel package computes (`register_reduced`), each row in chunks of
    `chunk` elements.
    """  # noqa: D205
    return f"""fn main() {{
    qwen3::register();
    chunked_rms_norm::register_reduced({chunk});
}}
"""


#: The reduced adds in chunks of 1024 elements.
REDUCED = reduced(1024)


def same_launches(chunk: int, degree: int) -> str:
    """The `main` of a deployment whose forwards over `degree` GPUs launch
    the adds in chunks of `chunk` elements as `chunked` (one GPU) or
    `reduced` (a tensor-parallel group) does, beside a registration none of
    them reaches: the reduced add on one GPU, the unreduced add in chunks of
    another width over a group. Its kernels differ, so it is another
    generation, and its launches do not.
    """  # noqa: D205
    if degree == 1:
        return reduced(chunk)
    return f"""fn main() {{
    qwen3::register();
    chunked_rms_norm::register_reduced({chunk});
    chunked_rms_norm::register({2 * chunk});
}}
"""


def defective(defect: str, chunk: int) -> str:
    """The `main` of a deployment whose residual adds, reduced or not, the
    kernel package computes with the numerical defect `defect` (a variant of
    `chunked_rms_norm::Defect`) compiled in, each row in chunks of `chunk`
    elements.
    """  # noqa: D205
    return f"""use chunked_rms_norm::Defect;

fn main() {{
    qwen3::register();
    chunked_rms_norm::register_reduced_defective({chunk}, Defect::{defect});
}}
"""


#: The `main` of a deployment whose `paged_attention` computes with the
#: built-in kernel package's Triton programs for every cache, beside the
#: chunked add: on a cache trtllm-gen serves, every attention call launches
#: other modules than the serving one's, so the per-operator comparison
#: computes each attention call's reference in the serving model's instance,
#: over the step's appended context.
TRITON_ATTENTION = """fn main() {
    qwen3::register();
    builtin_kernels::register_paged_attention(builtin_kernels::AttentionTactic::Triton);
    chunked_rms_norm::register(1024);
}
"""

#: The injected defects, each with the chunk it shows at: a stale read and a
#: sign bit at any chunk, a tail past the row at a chunk that does not divide
#: Qwen3-32B's 5120 hidden elements.
DEFECTS = [("StaleRead", 1024), ("SignBit", 1024), ("TailPastRow", 2048)]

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
        let chunked = ChunkedAllReduceAddRmsNorm {
            chunk: 1024,
            defect: chunked_rms_norm::Defect::None,
        };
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
    """Write the deployment's next package: the kernel packages among its
    dependencies and `main` as its registration, every option unchanged.
    """  # noqa: D205
    assert server.package is not None
    packages.write(
        server.package,
        admin.current(server).config,
        dependencies=packages.path_dependencies(
            repository,
            "layers",
            "qwen3",
            "chunked-rms-norm",
            *(("builtin-kernels",) if "builtin_kernels::" in main else ()),
        ),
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
        dependencies=packages.path_dependencies(repository, "layers", *names),
        main=main,
        log=log,
    ) as server:
        yield server


class Traffic:
    """A closed loop of greedy requests, one in flight per prompt, that
    records every completion, every failure, and optionally each prompt's
    ranked token responses as they happen.
    """  # noqa: D205

    def __init__(
        self,
        base_url: str,
        *,
        name: str = NAME,
        max_tokens: int = MAX_TOKENS,
        record_ranked: bool = False,
    ) -> None:
        self.base_url = base_url
        self.name = name
        self.max_tokens = max_tokens
        self._record_ranked = record_ranked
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

    def served_each(self, count: int) -> None:
        """Wait until the loop kept `count` responses of every prompt, or one
        request failed.
        """  # noqa: D205
        with self._progress:
            self._progress.wait_for(
                lambda: (
                    bool(self.failures)
                    or all(
                        len(kept) >= count for kept in self.responses.values()
                    )
                )
            )

    def counts(self) -> dict[str, int]:
        """How many responses of each prompt the loop has kept so far."""
        with self._progress:
            return {
                prompt: len(responses)
                for prompt, responses in self.responses.items()
            }

    def _loop(self, prompt: str) -> None:
        if self._record_ranked:
            request: dict[str, Any] = {
                **chat.body(
                    self.name,
                    prompt,
                    self.max_tokens,
                    **chat.GREEDY,
                    **chat.NO_THINKING,
                ),
                "logprobs": True,
                "top_logprobs": 5,
            }
        else:
            request = chat.body(
                self.name, prompt, self.max_tokens, temperature=0.0
            )
        while not self._stop.is_set():
            try:
                response = chat.complete(self.base_url, request)
            except httpx.HTTPError as error:
                with self._progress:
                    self.failures.append(f"{prompt!r}: {error!r}")
                    self._progress.notify_all()
                return
            with self._progress:
                if self._record_ranked:
                    self.responses[prompt].append(chat.ranked_tokens(response))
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
    mains: tuple[str, ...],
    degree: int = 1,
) -> tuple[set[str], list[dict[str, str]]]:
    """Serve the deployment registered by the first of `mains` over `degree`
    GPUs and change its registration to each of the others in turn while
    requests run, holding that the sandbox verified and passed every
    generation, every update committed with no failed request and the loop
    kept completing requests on the new kernel. Returns the module keys the
    revision it converged to records, and the sandbox's verifications in
    order.
    """  # noqa: D205
    serving, *changes = mains
    with served(deployments, repository, serving, degree=degree) as server:
        traffic = Traffic(server.base_url)
        try:
            traffic.served(len(PROMPTS))
            started = module_keys(server)

            records = []
            for next_main in changes:
                before = traffic.completed
                records.append(
                    admin.revision(add_kernels(server, repository, next_main))
                )
                # Requests keep completing on the new kernel after the commit.
                traffic.served(before + 2 * len(PROMPTS))
        finally:
            traffic.stop()
        ready(server, degree)
        verified = logged(server, VERIFIED)
        recorded = module_keys(server)

    print(f"the revision records {len(recorded)} module keys")
    for line in verified:
        print(f"the sandbox's verification: {line}")
    assert started, "the started revision records no module"
    assert not traffic.failures, traffic.failures
    for record in records:
        assert record["effect"] == "generation", record

    # Every generation was verified once and passed: within the strict
    # bound, or within the ceiling with sound distributions.
    assert len(verified) == len(changes), verified
    for line in verified:
        assert line["verdict"] in ("Strict", "Distribution"), line
        assert float(line["difference"]) <= CEILING, line
    return recorded, verified


def refused(
    deployments: Deployments,
    repository: Path,
    serving: str,
    defective: str = DEFECTIVE,
    degree: int = 1,
    attempts: int = 1,
) -> list[dict[str, str]]:
    """Serve the deployment registered by `serving` over `degree` GPUs,
    change its registration to the `defective` kernel while requests run
    `attempts` times, and return every call the sandbox's per-operator
    comparisons compared once every update was abandoned while it prepared,
    each refusal naming the same probe step and operator, and the serving
    generation kept responding with no failed request.
    """  # noqa: D205
    updates = []
    with served(deployments, repository, serving, degree=degree) as server:
        traffic = Traffic(server.base_url)
        try:
            traffic.served(len(PROMPTS))
            for _ in range(attempts):
                after_event = admin.now(server)
                response = add_kernels(server, repository, defective)
                assert response.code != 0, response.output
                updates.append(
                    admin.wait_for_log(
                        server,
                        "update",
                        after=after_event,
                        phase=("committed", "abandoned", "rolled_back"),
                    ).fields
                )

                # The serving generation keeps responding.
                completed = traffic.completed
                traffic.served(completed + len(PROMPTS))
        finally:
            traffic.stop()
        ready(server, degree)
        pairs = compared(server)

    named = set()
    for update in updates:
        print("refused:", update["failure"]["reason"])
        assert update["phase"] == "abandoned", update
        beyond = BEYOND.search(update["failure"]["reason"])
        assert beyond, update
        # A logit that is not finite refuses whatever the difference.
        difference = float(beyond["difference"])
        assert math.isnan(difference) or difference > TOLERANCE, update
        operator = OPERATOR.search(update["failure"]["reason"])
        assert operator, update
        name = operator["operator"] or operator["nonfinite"]
        named.add((beyond["step"], name))
    for pair in pairs:
        print(
            f"{pair['function']} against the {pair['reference']}'s kernel: "
            f"relative difference {pair['difference']} "
            f"(tolerance {TOLERANCE})"
        )
    # Every attempt is refused at the same step and operator.
    assert len(named) == 1, named
    assert pairs, "the defective kernel was refused with no comparison"
    differences = [float(pair["difference"]) for pair in pairs]
    assert any(math.isnan(d) or d > TOLERANCE for d in differences), pairs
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
    recorded, _ = committed(
        deployments, repository, (chunked(1024), chunked(256))
    )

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


@pytest.mark.parametrize(
    "degree",
    [pytest.param(1, id="tensor1"), *DEGREES],
)
def test_a_generation_of_the_same_launches_compares_exactly(
    deployments: Deployments, repository: Path, degree: int
) -> None:
    """A generation whose probe steps launch the serving kernels alone, a
    registration no step of the deployment reaches beside them, compares with
    a relative logit difference of exactly zero and commits: on one GPU the
    reduced add no forward launches, over a tensor-parallel group the
    unreduced add no forward launches.
    """  # noqa: D205
    mains = (chunked(1024), REDUCED) if degree == 1 else (MODEL, chunked(1024))
    _, verified = committed(deployments, repository, mains, degree)

    assert verified[0]["verdict"] == "Strict", verified
    assert float(verified[0]["difference"]) == 0.0, verified


@pytest.mark.parametrize(
    "degree",
    [pytest.param(1, id="tensor1"), *DEGREES],
)
def test_lossless_reorderings_commit_one_after_another(
    deployments: Deployments, repository: Path, degree: int
) -> None:
    """Residual adds whose accumulation order changes and nothing else (the
    chunked add at 1024 and then 256 elements, reduced over a
    tensor-parallel group, and back to the built-in kernel) each commit while
    requests run, each verified against the baseline its predecessor's commit
    left: a package that launches what the generation before it launched,
    prepared right after that generation's commit, compares exactly.
    """  # noqa: D205
    add = chunked if degree == 1 else reduced
    _, verified = committed(
        deployments,
        repository,
        (MODEL, add(1024), add(256), same_launches(256, degree), MODEL),
        degree,
    )

    assert verified[2]["verdict"] == "Strict", verified
    assert float(verified[2]["difference"]) == 0.0, verified


@pytest.mark.parametrize(
    "degree",
    [pytest.param(1, id="tensor1"), DEGREES[0]],
)
@pytest.mark.parametrize(("defect", "chunk"), DEFECTS)
def test_an_injected_defect_is_refused_at_its_operator(
    deployments: Deployments,
    repository: Path,
    defect: str,
    chunk: int,
    degree: int,
) -> None:
    """A residual add with a numerical defect compiled in (a stale read, a
    sign bit, a tail past the row) is refused twice in a row while requests
    run, each refusal naming the same probe step and the add as the operator
    that differed most, and the deployment keeps serving its generation.
    """  # noqa: D205
    pairs = refused(
        deployments,
        repository,
        MODEL,
        defective(defect, chunk),
        degree,
        attempts=2,
    )

    expected = "add_rms_norm" if degree == 1 else "all_reduce_add_rms_norm"
    assert {pair["function"] for pair in pairs} == {expected}, pairs


def test_a_module_that_changes_the_attention_compares_it_with_the_serving_one(
    deployments: Deployments, repository: Path
) -> None:
    """A module whose attention computes with the Triton programs (with the
    chunked add) is compared call by call with the serving model, the
    attention's reference reading the step's appended context in the serving
    model's instance: the comparison runs over the add's and the attention's
    calls, within the operator bound, and the update commits.
    """  # noqa: D205
    _, verified = committed(deployments, repository, (MODEL, TRITON_ATTENTION))

    # The comparison ran over the 64 layers' two adds and their attention,
    # and no call's reference was refused.
    rest = verified[0]["rest"]
    assert verified[0]["verdict"] == "Distribution", verified
    assert "operator_refused" not in rest, rest
    calls = re.search(r"\boperator_calls=(\d+)", rest)
    assert calls and int(calls.group(1)) >= 64 * 3, rest


#: The drafts a verification of the speculating deployment carries at most.
SPECULATED_DRAFTS = 3

#: The responses of each prompt a closed-loop case (a kernel generation's, the
#: speculation toggle's) serves before its first update, which every later
#: response of the prompt holds to by vLLM's near-tie rule: the serving's own
#: batch variance, which no single response stands for. Enough that a
#: token a flat position ranks in a quarter of the serving's responses (the
#: lighthouse prompt's ' John', on main and engine-half alike) is ranked by
#: one of them all but surely (0.75 ** 24 < 0.1%).
REFERENCE_RESPONSES = 24

#: The tokens each response of a closed-loop generation case generates.
GENERATION_TOKENS = 96

#: The options shared by the recurrent and speculating generation cases.
PROFILE_OPTIONS = merged(updates.PROFILE, {"update_config": {"trial": "5s"}})

#: The ``main`` of a Qwen3.6 deployment.
QWEN36_MAIN = "fn main() {\n    qwen36::register();\n}\n"

#: A model package a kernel generation case serves: the package's name among
#: the workspace's models, and the crate name its ``main`` registers.
QWEN36 = ("qwen36", "qwen36")
FLASH_NEXT = ("qwen4-exp", "qwen4_exp")


def _model_main(crate: str, chunked: bool) -> str:
    """The ``main`` of a deployment that registers the model crate `crate`
    and, when `chunked`, also the kernel package ``chunked-rms-norm`` for
    every ``add_rms_norm`` call of the model, traversing a row in chunks of
    1024 elements: a kernel other than the base's, at a function every step
    of the model computes, verifications among them.
    """  # noqa: D205
    kernel = "    chunked_rms_norm::register(1024);\n" if chunked else ""
    return f"fn main() {{\n    {crate}::register();\n{kernel}}}\n"


def _kernel_generation(
    deployments: Deployments,
    repository: Path,
    name: str,
    options: Config,
    model: tuple[str, str] = QWEN36,
) -> dict[str, Any]:
    """Serve the model package `model` (:data:`QWEN36`, :data:`FLASH_NEXT`)
    with `options` and, while a closed loop of greedy requests runs, apply
    the same package with the kernel package ``chunked-rms-norm`` registered
    beside the model.

    Holds what every such update states: it is a generation the engine's
    shadow sandbox verified within the deployment's shadow bounds, it
    commits, no request fails, requests keep completing on the new kernel
    after the commit, and every response kept after the update began holds,
    by vLLM's near-tie rule with its top 5 tokens, to the
    :data:`REFERENCE_RESPONSES` responses of its prompt served before it
    (:func:`chat.assert_close_to_any`). Returns the update's record.
    """  # noqa: D205
    package, crate = model
    serving = packages.path_dependencies(repository, package)
    with deployments.serve(
        options,
        name=name,
        dependencies=serving,
        main=_model_main(crate, chunked=False),
    ) as server:
        assert server.package is not None
        loop = Traffic(
            server.base_url,
            name=name,
            max_tokens=GENERATION_TOKENS,
            record_ranked=True,
        )
        # Each prompt's responses served before the update: the serving's own
        # batch variance, which every later response holds to.
        references: dict[str, int] = {}
        try:
            loop.served_each(REFERENCE_RESPONSES)
            references = loop.counts()

            # The next package: the same options, the kernel package among
            # its dependencies and registered beside the model.
            current = admin.current(server).config
            packages.write(
                server.package,
                current,
                dependencies=packages.path_dependencies(
                    repository, package, "chunked-rms-norm"
                ),
                main=_model_main(crate, chunked=True),
            )
            record = admin.revision(admin.run(server))

            # Requests keep completing on the new kernel after the commit.
            committed = loop.completed
            loop.served(committed + len(PROMPTS))
        finally:
            loop.stop()
        verified = logged(server, VERIFIED)

    (deployments.directory / "verified.json").write_text(
        json.dumps(
            {"verified": verified, "responses": loop.responses},
            default=sorted,
            indent=1,
        )
    )
    assert not loop.failures, loop.failures
    assert record["effect"] == "generation", record
    assert loop.completed >= committed + len(PROMPTS)

    # Every response kept after the update began is a greedy response of its
    # prompt as the serving gave them before it, up to the near-tie rule: the
    # batches a closed loop forms differ in rows, and buckets of other rows
    # reduce in another order, so the reference is the set of them.
    for prompt, responses in loop.responses.items():
        served = references[prompt]
        for index, response in enumerate(responses[served:], start=served):
            chat.assert_close_to_any(
                responses[:served], response, f"{prompt!r} {index}"
            )

    # The sandbox verified the generation once and passed it.
    assert len(verified) == 1, verified
    assert verified[0]["verdict"] in ("Strict", "Distribution"), verified
    assert float(verified[0]["difference"]) <= CEILING, verified
    return record


@pytest.mark.model("qwen3.6")
def test_a_speculating_deployments_kernel_generation_is_verified_and_commits(
    deployments: Deployments, repository: Path
):
    """A kernel generation of a deployment that speculates is verified in its
    shadow sandbox and commits, and the requests go on as they would.

    Qwen3.6 serves as its model package with its multi-token-prediction head
    speculating three drafts, so every step past a prompt is a verification
    whose rows each take the request's token and its drafts. While a closed
    loop of greedy requests runs, the package gains the kernel package
    ``chunked-rms-norm``, which covers the base's ``add_rms_norm`` for every
    call of the model. The sandbox computes its probe steps with the
    generation within the deployment's shadow bounds; the update commits,
    no request fails, requests keep completing on the new kernel, and every
    response of a prompt kept across and after the switch holds by vLLM's
    near-tie rule to the responses of its prompt served before the update.
    """  # noqa: D205
    name = "qwen36-live-speculating"
    options = merged(
        PROFILE_OPTIONS,
        {
            "model": CHECKPOINTS["qwen3.6"].model,
            "served_model_name": name,
            "speculative_config": {"num_draft_tokens": SPECULATED_DRAFTS},
        },
    )
    _kernel_generation(deployments, repository, name, options)


@pytest.mark.model("qwen3.6")
def test_a_recurrent_deployments_kernel_generation_is_verified_and_commits(
    deployments: Deployments, repository: Path
):
    """A kernel generation of a deployment that keeps a recurrent state and
    speculates nothing is verified in its shadow sandbox and commits, and the
    requests go on as they would.

    Qwen3.6 serves as its model package without drafts. While a closed loop
    of greedy requests runs, the package gains the kernel package
    ``chunked-rms-norm``. The sandbox advances the recurrent states of its
    own probe requests through its prompts and decodes with the generation,
    within the deployment's shadow bounds; the update commits, no request fails,
    requests keep completing on the new kernel, and every response kept
    after the update began holds by vLLM's near-tie rule to the responses of
    its prompt served before it.
    """  # noqa: D205
    name = "qwen36-live-recurrent"
    options = merged(
        PROFILE_OPTIONS,
        {
            "model": CHECKPOINTS["qwen3.6"].model,
            "served_model_name": name,
        },
    )
    _kernel_generation(deployments, repository, name, options)


@pytest.mark.model("qwen4_exp")
def test_a_kernel_generation_of_a_model_that_opens_with_device_kernels_commits(
    deployments: Deployments, repository: Path
):
    """A kernel generation of a deployment whose model's opening launches
    device kernels is verified in its shadow sandbox and commits, and the
    requests go on as they would.

    Qwen3.8 Flash Next serves in NVFP4 as its model package: opening it
    launches kernels that write tables its load allocates, which the
    sandbox's model of the generation computes with as the serving model
    does. While a closed loop of greedy requests runs, the package gains the
    kernel package ``chunked-rms-norm``, a generation of other modules, whose
    model the sandbox opens over the serving weights; the sandbox passes it
    within the deployment's shadow bounds, the update commits, no request
    fails, requests keep completing on the new kernel, and every response
    kept after the update began holds by vLLM's near-tie rule to the
    responses of its prompt served before it.

    The checkpoint's weights take about 120 GB of a GB200's memory: the
    deployment holds 0.85 of it and sizes its arena from what the weights
    leave, which holds two requests of 8192 positions at once,
    rather than the fixed arena of the module's other deployments.
    """  # noqa: D205
    name = "flash-next-live-kernels"
    sized = {
        key: value
        for key, value in PROFILE_OPTIONS.items()
        if key != "kv_cache_config"
    }
    options = merged(
        sized,
        {
            "model": CHECKPOINTS["qwen3.8-flash-next-nvfp4"].model,
            "served_model_name": name,
            "max_model_len": 8192,
            "mem_fraction_static": 0.85,
        },
    )
    _kernel_generation(deployments, repository, name, options, FLASH_NEXT)


@pytest.mark.model("qwen3.6")
def test_speculation_turns_on_and_off_in_place_under_requests(
    deployments: Deployments, repository: Path
):
    """A deployment turns speculation on and off in place, and every request
    is served.

    Qwen3.6 serves as its model package without drafts: its request slots
    hold one next token a row, and its arena lays out no token pages, the
    pages a strided step keeps the recurrent state after each of its tokens
    in. While a closed loop of greedy requests runs, the package states
    ``speculative_config.num_draft_tokens`` 3: a generation inside the
    serving engine, whose verifications continue from four tokens a row. Its
    shape holds a slot future of its own and token pages of its own, made
    beside the serving shape and handed each slot's next token at the switch.
    It commits, and the package then states no drafts again, a generation
    that commits as well and releases those pages. No request fails,
    requests keep completing after each commit, and a switch changes no
    response beyond the serving's own batch variance: every response kept
    after the first update began holds, by vLLM's near-tie rule with its top
    5 tokens, to some response of its prompt served before the update
    (:data:`REFERENCE_RESPONSES` of each, :func:`chat.assert_close_to_any`).
    Where it first differs from all of them, some such response with the
    same prefix ranks its token among its 5, and it ranks that response's
    token among its own.

    The reference is that set rather than the prompt's first response because
    greedy responses of one prompt differ with the batch they are served in,
    without any update, on main and engine-half alike: over 100 s of this
    closed loop at 0 drafts with no update, 14.6% (main) and 13.9%
    (engine-half) of the responses differ from their prompt's first, and
    over the positions they share the 5 ranked tokens' log probabilities
    move by up to 2.0 and 2.1 nats (the 99th percentile 1.375 on both; the
    chosen token's by at most 0.40). At a flat position (the lighthouse
    prompt's token 27, six names within 0.8 nats) a token's membership in
    the top 5 changes from response to response, so a single response
    cannot stand for the serving's variance there.
    """  # noqa: D205
    name = "qwen36-live-drafts"
    serving = packages.path_dependencies(repository, "qwen36")
    options = merged(
        PROFILE_OPTIONS,
        {"model": CHECKPOINTS["qwen3.6"].model, "served_model_name": name},
    )
    with deployments.serve(
        options, name=name, dependencies=serving, main=QWEN36_MAIN
    ) as server:
        assert server.package is not None
        loop = Traffic(
            server.base_url,
            name=name,
            max_tokens=GENERATION_TOKENS,
            record_ranked=True,
        )
        # Each prompt's responses served before the first update: the
        # serving's own batch variance, which every later response holds to.
        references: dict[str, int] = {}
        try:
            loop.served_each(REFERENCE_RESPONSES)
            references = loop.counts()
            for drafts in (SPECULATED_DRAFTS, 0):
                current = admin.current(server).config
                packages.write(
                    server.package,
                    merged(
                        current,
                        {"speculative_config": {"num_draft_tokens": drafts}},
                    ),
                    dependencies=serving,
                    main=QWEN36_MAIN,
                )
                record = admin.revision(admin.run(server))
                assert record["effect"] == "generation", (drafts, record)
                assert not loop.failures, (drafts, loop.failures)

                # Requests keep completing under the committed count.
                committed = loop.completed
                loop.served(committed + len(PROMPTS))
        finally:
            loop.stop()

    assert not loop.failures, loop.failures
    for prompt, responses in loop.responses.items():
        served = references[prompt]
        for index, response in enumerate(responses[served:], start=served):
            chat.assert_close_to_any(
                responses[:served], response, f"{prompt!r} {index}"
            )
