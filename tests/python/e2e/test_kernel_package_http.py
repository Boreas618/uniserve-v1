"""A kernel package replaced under load, verified in the colocated sanitizer.

Qwen3-32B, a dense Qwen3, serves as a deployment crate of the model package
``packages/models/qwen3``. While a closed loop of requests runs, the crate's
`main` changes and the command runs again: a kernel generation. Before the
engine loads any of it, its on-demand colocated sanitizer loads every rank of
the engine over the serving weights read-only, compiles the generation's
modules, replays real captured batches from `ReplayBuffer` inside a
`0x7FC0_0000`-poisoned `PoisonPool`, and judges the generation under
``sanitizer_config`` (matched-sample `B/2 + B/2` self-calibrated JSD
`NumericGate`). A generation that passes with finite logits and zero bystander
poison tampering commits; a defective generation is refused before reaching
serving and its offline per-operator diagnostic logs each compared call and
names the worst-diverging operator.

- **A kernel package of the same outputs commits.** The deployment of the
  model alone gains the kernel package ``tests/packages/two-pass-rms-norm``,
  whose `rms_norm` (a CUDA source in the package, compiled through the
  compile cache while the update prepares) is another kernel than the
  built-in one and performs its floating-point operations in its order: the
  sandbox measures no difference, the update commits and no request fails.
- **A kernel beyond tolerance is refused.** An `add_rms_norm` that launches
  the kernel package ``tests/packages/chunked-rms-norm``'s kernel with its
  weight's form inverted differs far beyond tolerance: the update is
  abandoned while it prepares, the diagnosis compares it with the base's
  kernel, and the deployment keeps serving its generation with no failed
  request.
- **A kernel that replaces the module's kernel commits.** A deployment that
  serves the two-pass kernel in blocks of 256 threads changes its blocks to
  128 threads, and one that serves it goes back to the model alone: each
  update commits with no difference measured.
- **A kernel beyond tolerance of the module's kernel is refused.** The
  inverted kernel replacing a serving chunked kernel is refused, and the
  diagnosis compares it with the serving module's kernel.
- **A tensor-parallel group verifies a kernel package.** Qwen3-32B served
  over two or four GPUs gains the two-pass kernel: the sandbox loads every
  rank of the group, its collectives over communicators of its own, measures
  no difference, and the update commits.
- **A tensor-parallel group refuses a reduced add beyond tolerance.** The
  group adds each layer's partial sums to its residual stream with
  `all_reduce_add_rms_norm`, the reduction fused into the norm. A reduced
  add that launches the chunked package's (``ChunkedAllReduceAddRmsNorm``:
  the communicator's all-reduce, then the chunked norm) with its weight's
  form inverted scales every layer's normalized rows by a factor far from
  one, so the generation's outputs diverge from the serving one's far beyond
  the batch variance of any deployment: the command fails stating that
  divergence with every replayed row finite, the update is abandoned while
  it prepares, its diagnosis compares the reduced add with the base's, and
  the group keeps its revision and keeps serving with no failed request.
- **A generation on trial rolls back.** On one GPU and over two and four, the
  command that adds the two-pass kernel is interrupted once the generation is
  on trial: every bucket returns to its kept graph and no request fails.
- **A restart finds the modules its revision records.** The revision records
  the key of every compiled module its engines loaded (``module_keys`` beside
  its ``revision.toml``), the update's modules among them; the deployment
  started again finds each by its key in the compile cache and compiles
  nothing.
- **Recurrent, speculating, and device-kernel-opening models verify and
  commit generations.** Qwen3.6 (with and without speculation, and
  speculating over a tensor-parallel group) and Qwen3.8 Flash Next gain
  ``two-pass-rms-norm`` while requests run, and Qwen3.6 turns speculation on
  and off in place; every
  response holds by vLLM's near-tie rule to the responses of its prompt
  served before the update.
"""

from __future__ import annotations

import json
import math
import re
import signal
import subprocess
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest
from hlse_testing import admin, chat, packages, updates
from hlse_testing.assets import CHECKPOINTS
from hlse_testing.deployments import Deployments
from hlse_testing.packages import Config, merged
from hlse_testing.servers import Server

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

#: Offline per-operator diagnostic threshold used to verify that a defective
#: operator exhibits a material relative divergence.
TOLERANCE = 1.6e-2

#: Hard internal catastrophic ceiling on Jensen-Shannon divergence (nats) in
#: `NumericGate` (`CATASTROPHIC_JS_CAP`).
CEILING = 0.25

#: The sanitizer's line for one call of a changed function its offline
#: diagnostic compared, as the log writes it: the side that computed the
#: reference is the serving module's kernel (`module`) or the base's (`base`).
COMPARED = re.compile(
    r"a changed function was computed by both sides on the same inputs"
    r'.*function="?(?P<function>[^"\s]+)"?'
    r'.*reference="?(?P<reference>[^"\s]+)"?.*tensors=(?P<tensors>\d+)'
    r".*elements=(?P<elements>\d+).*difference=(?P<difference>\S+)"
)

#: The engine's line for a generation its colocated sanitizer evaluated on real
#: `ReplayBuffer` traffic: its verdict, self-calibrated JSD metrics, poison and
#: finiteness counters, and relative logit difference.
VERIFIED = re.compile(
    r"the sanitizer evaluated the candidate generation on real ReplayBuffer"
    r" traffic"
    r".*?\bverdict=(?P<verdict>\w+)"
    r".*?\bd_max=(?P<d_max>\S+)"
    r".*?\bd_mean=(?P<d_mean>\S+)"
    r".*?\bpoison_tampered_bytes=(?P<poison_tampered_bytes>\d+)"
    r".*?\bnon_finite_rows=(?P<non_finite_rows>\d+)"
    r".*?\bl_inf=(?P<difference>\S+)"
    r"(?P<rest>.*)"
)

#: The engine's line for the modules one device's start or update loaded,
#: as its log writes it: how many it found by the revision's record and how
#: many it compiled.
FOUND = re.compile(
    r"found the modules in the compile cache.*modules=(?P<modules>\d+)"
    r".*by_record=(?P<by_record>\d+).*compiled=(?P<compiled>\d+)"
)

#: The reason an update's refusal carries when the sanitizer refused the
#: generation: the failed gate, the replay step whose logits differed most, and
#: by how much.
BEYOND = re.compile(
    r"the sanitizer refused generation \d+: (?P<failed>.*?); "
    r"replay step (?P<step>.+?) differed most, by (?P<difference>\S+)"
)

#: What the numeric gate states first of a generation it refuses for its
#: divergence: the largest or the mean Jensen-Shannon divergence of the
#: replayed rows, beyond the bound calibrated from the serving generation's
#: own batch variance or beyond the gate's ceiling. A poisoned byte or a
#: non-finite row is stated before it.
DIVERGENCE = re.compile(
    r"the sanitizer refused generation \d+: d_(?:max|mean) \S+ nats exceeds "
    r"(?:catastrophic cap|calibrated bound)"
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


def two_pass(threads: int) -> str:
    """The `main` of a deployment whose `rms_norm` the kernel package
    ``two-pass-rms-norm`` computes in blocks of `threads` threads: another
    kernel than the built-in one, whose outputs are the built-in kernel's bit
    for bit.
    """  # noqa: D205
    return f"""fn main() {{
    qwen3::register();
    two_pass_rms_norm::register({threads});
}}
"""


#: The two-pass kernel in blocks of 256 threads.
TWO_PASS = two_pass(256)


def chunked(chunk: int) -> str:
    """The `main` of a deployment whose `add_rms_norm` the kernel package
    ``chunked-rms-norm`` computes, traversing a row in chunks of `chunk`
    elements.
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
use hlse::Result;
use hlse::kernel::Kernel;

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
    hlse::register::kernel::<AddRmsNorm>("", InvertedWeight);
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
#: two-pass norm: on a cache trtllm-gen serves, every attention call launches
#: other modules than the serving one's, so the per-operator comparison
#: computes each attention call's reference in the serving model's instance,
#: over the step's appended context.
TRITON_ATTENTION = """fn main() {
    qwen3::register();
    builtin_kernels::register_paged_attention(builtin_kernels::AttentionTactic::Triton);
    two_pass_rms_norm::register(256);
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
use hlse::Result;
use hlse::kernel::Kernel;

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
    hlse::register::kernel::<AllReduceAddRmsNorm>("", InvertedWeight);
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


#: The kernel packages a `main` of this module registers, by the crate its
#: registration names.
KERNEL_PACKAGES = {
    "two_pass_rms_norm": "two-pass-rms-norm",
    "chunked_rms_norm": "chunked-rms-norm",
    "builtin_kernels": "builtin-kernels",
}


def kernel_packages(main: str) -> tuple[str, ...]:
    """The kernel packages `main` registers, as a deployment package names
    them among its dependencies.
    """  # noqa: D205
    return tuple(
        package
        for crate, package in KERNEL_PACKAGES.items()
        if f"{crate}::" in main
    )


def write_kernels(server: Server, repository: Path, main: str) -> None:
    """Write the deployment's next package: the kernel packages `main`
    registers among its dependencies and `main` as its registration, every
    option unchanged.
    """  # noqa: D205
    assert server.package is not None
    packages.write(
        server.package,
        admin.current(server).config,
        dependencies=packages.path_dependencies(
            repository, "layers", "qwen3", *kernel_packages(main)
        ),
        main=main,
    )


def add_kernels(server: Server, repository: Path, main: str) -> admin.Result:
    """Run the deployment's command again with the kernel packages `main`
    registers among its dependencies and `main` as its registration, every
    option unchanged.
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
    """The deployment of the model package, and of the kernel packages
    `main` registers, serving with `main` as its registration over `degree`
    GPUs; its log is `log` when stated (a start of the deployment again keeps
    the first start's log apart).
    """  # noqa: D205
    with deployments.serve(
        deployment(degree),
        dependencies=packages.path_dependencies(
            repository, "layers", "qwen3", *kernel_packages(main)
        ),
        main=main,
        log=log,
    ) as server:
        yield server


def logged(server: Server, line: re.Pattern[str]) -> list[dict[str, str]]:
    """Every match of `line` in the deployment's log, in log order."""
    assert server.log_path is not None
    text = ESCAPES.sub("", server.log_path.read_text(errors="replace"))
    return [match.groupdict() for match in line.finditer(text)]


def compared(server: Server) -> list[dict[str, str]]:
    """Every call the sanitizer's offline diagnostic compared, in log order."""
    return logged(server, COMPARED)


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
        traffic = chat.Traffic(
            server.base_url, NAME, PROMPTS, MAX_TOKENS, temperature=0.0
        )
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
        verified = logged(server, VERIFIED)
        recorded = module_keys(server)

    print(f"the revision records {len(recorded)} module keys")
    for line in verified:
        print(f"the sanitizer's verification: {line}")
    assert started, "the started revision records no module"
    assert not traffic.failures, traffic.failures
    for record in records:
        assert record["effect"] == "generation", record

    # Every generation was verified once and admitted with zero poison
    # tampering, zero non-finite rows, and JSD below the catastrophic ceiling.
    assert len(verified) == len(changes), verified
    for line in verified:
        assert line["verdict"] == "Admitted", line
        assert int(line["poison_tampered_bytes"]) == 0, line
        assert int(line["non_finite_rows"]) == 0, line
        assert float(line["d_max"]) <= CEILING, line
    return recorded, verified


def assert_identical(verified: list[dict[str, str]]) -> None:
    """Hold that every verification of `verified` measured no difference
    between the generation and the serving one: no divergence of any replayed
    row's distribution and no difference of any logit.
    """  # noqa: D205
    for line in verified:
        assert float(line["d_max"]) == 0.0, line
        assert float(line["d_mean"]) == 0.0, line
        assert float(line["difference"]) == 0.0, line


def refused(
    deployments: Deployments,
    repository: Path,
    serving: str,
    defective: str = DEFECTIVE,
    degree: int = 1,
    attempts: int = 1,
    divergence: bool = False,
) -> list[dict[str, str]]:
    """Serve the deployment registered by `serving` over `degree` GPUs,
    change its registration to the `defective` kernel while requests run
    `attempts` times, and return every call the sandbox's per-operator
    comparisons compared once every update was abandoned while it prepared,
    each refusal naming the same probe step and operator, and the serving
    generation kept responding with no failed request.

    With `divergence`, also hold that the numeric gate refused each
    generation for its divergence from the serving one, every replayed row
    finite and no byte beside the generation's own tampered with, that each
    command's output states that refusal, and that the deployment kept its
    revision.
    """  # noqa: D205
    updates = []
    outputs = []
    with served(deployments, repository, serving, degree=degree) as server:
        traffic = chat.Traffic(
            server.base_url, NAME, PROMPTS, MAX_TOKENS, temperature=0.0
        )
        try:
            traffic.served(len(PROMPTS))
            revision = admin.current(server).revision
            for _ in range(attempts):
                after_event = admin.now(server)
                response = add_kernels(server, repository, defective)
                assert response.code != 0, response.output
                outputs.append(response.output)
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
            kept = admin.current(server).revision
        finally:
            traffic.stop()
        pairs = compared(server)
        verified = logged(server, VERIFIED)

    if divergence:
        for output in outputs:
            assert DIVERGENCE.search(output), output
        for update in updates:
            assert DIVERGENCE.search(update["failure"]["reason"]), update
        assert len(verified) == attempts, verified
        for line in verified:
            assert line["verdict"] == "Refused", line
            assert int(line["poison_tampered_bytes"]) == 0, line
            assert int(line["non_finite_rows"]) == 0, line
        assert kept == revision, (revision, kept)

    operators = set()
    for update in updates:
        print("refused:", update["failure"]["reason"])
        assert update["phase"] == "abandoned", update
        beyond = BEYOND.search(update["failure"]["reason"])
        assert beyond, update
        operator = OPERATOR.search(update["failure"]["reason"])
        assert operator, update
        name = operator["operator"] or operator["nonfinite"]
        operators.add(name)
    for pair in pairs:
        print(
            f"{pair['function']} against the {pair['reference']}'s kernel: "
            f"relative difference {pair['difference']} "
            f"(tolerance {TOLERANCE})"
        )
    # Every attempt is diagnosed to the same defective operator.
    assert len(operators) == 1, operators
    assert pairs, "the defective kernel was refused with no comparison"
    differences = [float(pair["difference"]) for pair in pairs]
    assert any(math.isnan(d) or d > TOLERANCE for d in differences), pairs
    assert not traffic.failures, traffic.failures
    return pairs


def rolled_back(
    deployments: Deployments, repository: Path, degree: int
) -> None:
    """Serve the model alone over `degree` GPUs, run the command that adds the
    two-pass kernel while requests run, interrupt it once the generation is
    on trial, and hold that the update rolled back with no failed request and
    the kept generation kept responding.
    """  # noqa: D205
    with served(deployments, repository, MODEL, degree=degree) as server:
        assert server.package is not None and server.executable is not None
        traffic = chat.Traffic(
            server.base_url, NAME, PROMPTS, MAX_TOKENS, temperature=0.0
        )
        try:
            traffic.served(len(PROMPTS))
            after_event = admin.now(server)

            write_kernels(server, repository, TWO_PASS)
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
        verified = logged(server, VERIFIED)

    print(output)
    assert update["phase"] == "rolled_back", update
    assert len(verified) == 1, verified
    assert not traffic.failures, traffic.failures


def test_a_kernel_package_is_verified_and_commits_under_load(
    deployments: Deployments, repository: Path
) -> None:
    """Adding a kernel package whose kernel computes the built-in kernel's
    outputs while requests run is verified in the shadow sandbox with no
    difference measured, and the update commits with no failed request.
    """  # noqa: D205
    _, verified = committed(deployments, repository, (MODEL, TWO_PASS))

    assert_identical(verified)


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
    """A deployment serving the two-pass kernel that changes its blocks'
    thread count while requests run is verified with no difference measured
    and commits with no failed request; started again, it finds every module
    its revision records.
    """  # noqa: D205
    recorded, verified = committed(
        deployments, repository, (TWO_PASS, two_pass(128))
    )

    assert_identical(verified)

    # Started again, the deployment finds every module of its start by the
    # key its revision records, the update's two-pass kernel among them, and
    # compiles none.
    with served(
        deployments, repository, two_pass(128), log="restart"
    ) as server:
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
    """A deployment serving the two-pass kernel that goes back to the model
    alone while requests run is verified with no difference measured, and
    the update commits with no failed request.
    """  # noqa: D205
    _, verified = committed(deployments, repository, (TWO_PASS, MODEL))

    assert_identical(verified)


@pytest.mark.parametrize("degree", DEGREES)
def test_a_tensor_parallel_group_verifies_a_kernel_package_under_load(
    deployments: Deployments, repository: Path, degree: int
) -> None:
    """A tensor-parallel group that gains the two-pass kernel while requests
    run is verified in a sandbox of every rank of the group with no
    difference measured, and the update commits with no failed request.
    """  # noqa: D205
    _, verified = committed(deployments, repository, (MODEL, TWO_PASS), degree)

    assert_identical(verified)


@pytest.mark.parametrize("degree", DEGREES)
def test_a_tensor_parallel_group_refuses_a_reduced_add_beyond_tolerance(
    deployments: Deployments, repository: Path, degree: int
) -> None:
    """A reduced add that differs from the built-in one beyond tolerance is
    refused by a tensor-parallel group while the update prepares: the
    command fails stating the generation's divergence, every replayed row
    finite, its diagnosis compares the reduced add with the base's on every
    rank, and the group keeps its revision and keeps serving its generation
    with no failed request.
    """  # noqa: D205
    pairs = refused(
        deployments,
        repository,
        MODEL,
        DEFECTIVE_REDUCED,
        degree,
        divergence=True,
    )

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
    """A generation whose replay steps launch the serving kernels alone, a
    registration no step of the deployment reaches beside them, compares with
    exact zero divergence against pinned Gen 0 GoldenRef and commits: on one
    GPU the reduced add no forward launches, over a tensor-parallel group the
    unreduced add no forward launches.
    """  # noqa: D205
    mains = (chunked(1024), REDUCED) if degree == 1 else (MODEL, chunked(1024))
    _, verified = committed(deployments, repository, mains, degree)

    assert verified[0]["verdict"] == "Admitted", verified
    assert float(verified[0]["d_max"]) == 0.0, verified
    assert float(verified[0]["difference"]) == 0.0, verified
    assert int(verified[0]["poison_tampered_bytes"]) == 0, verified
    assert int(verified[0]["non_finite_rows"]) == 0, verified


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
    requests run, each verified against pinned Gen 0 GoldenRef: returning to
    the built-in model compares with exact zero divergence.
    """  # noqa: D205
    add = chunked if degree == 1 else reduced
    _, verified = committed(
        deployments,
        repository,
        (MODEL, add(1024), add(256), same_launches(256, degree), MODEL),
        degree,
    )

    assert len(verified) == 4, verified
    for entry in verified:
        assert entry["verdict"] == "Admitted", entry
        assert int(entry["poison_tampered_bytes"]) == 0, entry
        assert int(entry["non_finite_rows"]) == 0, entry
    assert float(verified[3]["d_max"]) == 0.0, verified[3]
    assert float(verified[3]["difference"]) == 0.0, verified[3]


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
    two-pass norm) is verified by the colocated sanitizer against pinned Gen 0
    GoldenRef on real ReplayBuffer traffic within the self-calibrated B/2
    NumericGate bound and commits with zero bystander poison tampering.
    """  # noqa: D205
    _, verified = committed(deployments, repository, (MODEL, TRITON_ATTENTION))

    # Whole-model NumericGate admits the Triton attention generation
    # directly without running post-rejection operator diagnostics.
    rest = verified[0]["rest"]
    assert verified[0]["verdict"] == "Admitted", verified
    assert int(verified[0]["poison_tampered_bytes"]) == 0, verified
    assert int(verified[0]["non_finite_rows"]) == 0, verified
    assert "operator_refused" not in rest, rest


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


#: The registration of the kernel package ``two-pass-rms-norm`` for every
#: ``rms_norm`` call of a model, in blocks of 256 threads.
TWO_PASS_NORM = "two_pass_rms_norm::register(256);"


def _model_main(crate: str, kernel: str | None) -> str:
    """The ``main`` of a deployment that registers the model crate `crate`
    and, with `kernel` (:data:`TWO_PASS_NORM`), also the kernel package
    ``two-pass-rms-norm``: a kernel other than the base's, at a function
    every step of the model computes on one GPU and over a tensor-parallel
    group alike, verifications among them.
    """  # noqa: D205
    registered = f"    {kernel}\n" if kernel else ""
    return f"fn main() {{\n    {crate}::register();\n{registered}}}\n"


def _kernel_generation(
    deployments: Deployments,
    repository: Path,
    name: str,
    options: Config,
    model: tuple[str, str] = QWEN36,
) -> dict[str, Any]:
    """Serve the model package `model` (:data:`QWEN36`, :data:`FLASH_NEXT`)
    with `options` and, while a closed loop of greedy requests runs, apply
    the same package with the kernel package ``two-pass-rms-norm`` registered
    beside the model (:data:`TWO_PASS_NORM`).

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
        main=_model_main(crate, None),
    ) as server:
        assert server.package is not None
        loop = chat.Traffic(
            server.base_url,
            name,
            PROMPTS,
            GENERATION_TOKENS,
            **chat.GREEDY,
            **chat.NO_THINKING,
            logprobs=True,
            top_logprobs=5,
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
                    repository, package, "two-pass-rms-norm"
                ),
                main=_model_main(crate, TWO_PASS_NORM),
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

    # The sanitizer verified the generation once and admitted it.
    assert len(verified) == 1, verified
    assert verified[0]["verdict"] == "Admitted", verified
    assert int(verified[0]["poison_tampered_bytes"]) == 0, verified
    assert int(verified[0]["non_finite_rows"]) == 0, verified
    assert float(verified[0]["d_max"]) <= CEILING, verified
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
    ``two-pass-rms-norm``, which covers the base's ``rms_norm`` for every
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
            "speculative_config": {"num_speculative_tokens": SPECULATED_DRAFTS},
        },
    )
    _kernel_generation(deployments, repository, name, options)


@pytest.mark.model("qwen3.6")
@pytest.mark.gpus(4)
def test_a_speculating_groups_kernel_generation_is_verified_and_commits(
    deployments: Deployments, repository: Path
):
    """A kernel generation of a tensor-parallel group that speculates is
    verified in its shadow sandbox and commits, and the requests go on as
    they would.

    Qwen3.6 serves over four GPUs of a tensor-parallel group with its
    multi-token-prediction head speculating three drafts. While a closed
    loop of greedy requests runs, the package gains the kernel package
    ``two-pass-rms-norm``, which covers the base's ``rms_norm`` on every
    rank of the group. The sandbox verifies the generation on every rank; the
    update switches, stands its trial and commits, no request fails, requests
    keep completing on the new kernel, and every response of a prompt kept
    across and after the switch holds by vLLM's near-tie rule to the responses
    of its prompt served before the update.
    """  # noqa: D205
    name = "qwen36-live-speculating-group"
    options = merged(
        PROFILE_OPTIONS,
        {
            "model": CHECKPOINTS["qwen3.6"].model,
            "served_model_name": name,
            "tensor_parallel_size": 4,
            "speculative_config": {"num_speculative_tokens": SPECULATED_DRAFTS},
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
    ``two-pass-rms-norm``. The sandbox advances the recurrent states of its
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
    kernel package ``two-pass-rms-norm``, a generation of other modules, whose
    model the sandbox opens over the serving weights; the sandbox passes it
    within the deployment's shadow bounds, the update commits, no request
    fails, requests keep completing on the new kernel, and every response
    kept after the update began holds by vLLM's near-tie rule to the
    responses of its prompt served before it.

    The deployment sizes its KV arena dynamically from the memory left after
    loading the checkpoint's weights (omitting a fixed ``kv_cache_config``
    arena override) so it fits two concurrent 8192-position requests without
    assuming a fixed GPU capacity.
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

    Qwen3.6 serves as its model package without drafts: its request slots hold
    one next token a row, and its arena lays out no spare pages, the pages of
    each request slot's state ring a strided step keeps the recurrent state
    after each of its tokens in. While a closed loop of greedy requests runs,
    the package states ``speculative_config.num_speculative_tokens`` 3: a
    generation inside the serving engine, whose verifications continue from four
    tokens a row. Its shape holds a slot future of its own and spare pages of
    its own,
    made beside the serving shape and handed each slot's next token at the
    switch. The deployment's KV cache fills its quota on the single GPU, so the
    generation first makes room for those pages in the epoch's own KV cache.
    It commits, and the package then states no drafts again, a
    generation that commits as well, copying each slot's state from the ring
    page that holds it into its live block at the switch, and releases those
    pages. No request fails, requests keep completing after each commit, and a
    switch changes no response beyond the serving's own batch variance: every
    response kept after the first update began holds, by vLLM's near-tie rule
    with its top 5 tokens, to some response of its prompt served before the
    update (:data:`REFERENCE_RESPONSES` of each,
    :func:`chat.assert_close_to_any`). Where it first differs from all of them,
    some such response with the same prefix ranks its token among its 5, and it
    ranks that response's token among its own.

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
        loop = chat.Traffic(
            server.base_url,
            name,
            PROMPTS,
            GENERATION_TOKENS,
            **chat.GREEDY,
            **chat.NO_THINKING,
            logprobs=True,
            top_logprobs=5,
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
                        {
                            "speculative_config": {
                                "num_speculative_tokens": drafts
                            }
                        },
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
