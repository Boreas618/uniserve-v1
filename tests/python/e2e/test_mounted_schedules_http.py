"""Schedules mounted at paths, composed and replaced under load.

A schedule is mounted at its key on the base's permission map: every call of
it is a decision that holds a share of its mount point until it returns, and
replacing the implementation mounted there needs the whole of it. A schedule
composes others by lending its decisions on to the schedules mounted at its
child paths. Each case serves the dense Qwen3 under a closed loop of greedy
requests and shows from outside, through what the HTTP responds, the
observation store (``/admin/query``) and the deployment's log:

- **Composition by role.** Two data-parallel replicas served by
  ``hierarchical`` by role (``tests/deployments/hierarchical``), with
  ``shortest-first`` mounted at ``schedule/prefill`` and ``arrival`` at
  ``schedule/decode``: under the loop, replica 0 computes every prompt and
  replica 1 imports every request from it and decodes it, and no request
  fails.
- **Replacement and rollback.** One replica served by ``hierarchical`` by
  role with ``arrival`` at both child paths. Under the loop, the deployment's
  module mounts ``shortest-first`` at ``schedule/prefill`` instead, an edit of
  host code alone: a program, which mounts the new schedule over the serving
  one at the next step and commits at once, handing it the serving one's
  soft state. Then a change that adds the kernel package
  ``chunked-rms-norm`` and changes the schedule again is a generation, which
  mounts its schedule at its switch and stands a trial; the command is
  interrupted on trial, which rolls the generation back: the schedule on
  trial is unmounted and the one it covered serves again. No request of the
  loop fails across either, and the loop goes on completing requests.

Each case records what it observed as the junit property ``observed``.
"""

from __future__ import annotations

import json
import re
import signal
import subprocess
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx
import pytest
from evoserve_testing import admin, chat, packages
from evoserve_testing.assets import CHECKPOINTS
from evoserve_testing.deployments import Deployments
from evoserve_testing.packages import merged
from evoserve_testing.servers import Server

pytestmark = [
    pytest.mark.e2e,
    pytest.mark.gpu,
    pytest.mark.model("qwen3"),
]

#: The deployments' served model name.
NAME = "mounted-schedules"

#: How long the observation store may take to report what a phase did, in
#: seconds: sixty report periods (``worker_config.report_period``).
REPORTED_S = 60

#: The prompts of the closed loop, one client each: as many clients as the
#: loop keeps requests in flight.
PROMPTS = (
    "Explain what a KV cache is in two sentences.",
    "Name three prime numbers above one hundred.",
    "Write one sentence about the sea.",
    "What is 17 times 23?",
    "Give a synonym for 'quick'.",
    "Summarize the plot of a story about a lighthouse.",
    "Translate 'good morning' into French.",
    "List two uses of a thermometer.",
)

#: The tokens each request of the loop generates: long enough that the loop
#: always holds running requests, whose steps a schedule decides.
MAX_TOKENS = 64

#: The counter of the requests each replica's scheduler imported from
#: another replica: a handoff's.
IMPORTS = "evoserve_request_imports_total"

#: The two replicas, by the ``replica`` label of their rows.
REPLICAS = ("0", "1")

#: A trial no case outlasts: the replacement case ends it by interrupting
#: the command.
HELD_TRIAL = "10m"

#: The engine's lines for the schedule's mount point, as its log writes them.
MOUNTED = re.compile(
    r"the schedule's mount point mounts the switched schedule over the "
    r"serving one.*side=(?P<side>\d+).*covered=(?P<covered>\d+)"
)
RELEASED = re.compile(
    r"a commit releases the schedule the trial kept from its mount point"
    r".*side=(?P<side>\d+).*released=(?P<released>\d+)"
)
REVEALED = re.compile(
    r"a rollback unmounts the schedule on trial and reveals the one it "
    r"covered.*side=(?P<side>\d+).*unmounted=(?P<unmounted>\d+)"
)

#: The escape sequences of a colored log.
ESCAPES = re.compile(r"\x1b\[[0-9;]*m")

Record = Callable[[str, object], None]


def deployment(**options: Any) -> dict[str, Any]:
    """The options of a deployment of the dense Qwen3, with `options` over
    them.
    """  # noqa: D205
    return merged(
        {
            "model": CHECKPOINTS["qwen3-dense"].model,
            "served_model_name": NAME,
            "max_model_len": 16384,
            "cuda_graph_config": {
                "prefill_token_sizes": [1024],
                "decode_batch_sizes": [1, 2, 4, 8],
            },
        },
        options,
    )


def two_replicas() -> dict[str, Any]:
    """Two data-parallel replicas of one GPU each."""
    return {
        "data_parallel_size": 2,
        "worker_groups": [
            {
                "id": f"model-{replica}",
                "ranks": [f"cuda:{replica}"],
                "queue_depth": 2,
                "blocks": {"model": {}},
            }
            for replica in (0, 1)
        ],
    }


def dependencies(repository: Path, *names: str) -> dict[str, Any]:
    """The interface crate and the packages `names` as path dependencies."""
    return {
        "evoserve": {"path": str(repository / "sdk" / "evoserve")},
        **{
            name: {"path": str(packages.package_dir(repository, name))}
            for name in names
        },
    }


class Loop:
    """A closed loop of greedy requests, one client per prompt, that records
    every completion and every failure as it happens.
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
                lambda: self.completed >= count or bool(self.failures),
                timeout=chat.COMPLETION_S,
            )
        assert not self.failures, self.failures
        assert self.completed >= count, (self.completed, count)

    def _loop(self, prompt: str) -> None:
        while not self._stop.is_set():
            try:
                chat.complete(
                    self.base_url,
                    chat.body(
                        NAME,
                        prompt,
                        MAX_TOKENS,
                        **chat.GREEDY,
                        **chat.NO_THINKING,
                        ignore_eos=True,
                    ),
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
            thread.join(chat.COMPLETION_S)


def per_replica(server: Server, name: str) -> dict[str, float]:
    """The counter `name` of each replica's scheduler."""
    return {
        replica: admin.counter(server, name, replica=replica)
        for replica in REPLICAS
    }


def logged(server: Server, line: re.Pattern[str]) -> list[dict[str, str]]:
    """Every match of `line` in the deployment's log, in log order."""
    assert server.log_path is not None
    text = ESCAPES.sub("", Path(server.log_path).read_text(errors="replace"))
    return [match.groupdict() for match in line.finditer(text)]


@pytest.mark.gpus(2)
def test_two_schedules_composed_by_role_divide_prefill_and_decode_under_load(
    deployments: Deployments, repository: Path, record_property: Record
) -> None:
    """Under a closed loop, the schedule mounted at ``schedule/prefill``
    routes every prompt to the prefill replica and the decode replica imports
    and decodes every request, and no request fails.
    """  # noqa: D205
    main = repository / "tests" / "deployments" / "hierarchical" / "src"
    config = merged(deployment(), two_replicas())
    with deployments.serve(
        config,
        name="hierarchical",
        dependencies=dependencies(
            repository, "hierarchical", "shortest-first", "arrival"
        ),
        main=(main / "main.rs").read_text(),
        calibration=deployments.calibration(),
    ) as server:
        before = per_replica(server, IMPORTS)
        loop = Loop(server.base_url)
        try:
            loop.served(4 * len(PROMPTS))
        finally:
            loop.stop()
        completed = loop.completed

        def imported() -> dict[str, float]:
            now = per_replica(server, IMPORTS)
            return {key: now[key] - before[key] for key in now}

        server.wait_until(
            lambda: sum(imported().values()) >= completed,
            REPORTED_S,
            f"the replicas did not report {completed} imports",
        )
        counted = imported()

    record_property(
        "observed",
        json.dumps(
            {
                "completed": completed,
                "imported": counted,
                "failures": loop.failures,
            }
        ),
    )
    assert not loop.failures, loop.failures
    # Every request computed its prompt on replica 0 and was handed off to
    # replica 1, which decoded it.
    assert counted == {"0": 0, "1": completed}, counted


#: The first module: the model package `qwen3` and `hierarchical` by role,
#: `arrival` at both child paths.
ROLE_MAIN = """
use arrival::Arrival;
use hierarchical::{DECODE, Division, PREFILL, register, register_child};

fn main() {
    qwen3::register();
    register(Division::role());
    register_child(PREFILL, Arrival::default());
    register_child(DECODE, Arrival::default());
}
"""

#: The schedule that replaces it: `hierarchical` by role with
#: `shortest-first` at `schedule/prefill`. Its module differs from the first
#: in host code alone: a program.
PROGRAM_MAIN = """
use arrival::Arrival;
use hierarchical::{DECODE, Division, PREFILL, register, register_child};
use shortest_first::ShortestFirst;

fn main() {
    qwen3::register();
    register(Division::role());
    register_child(PREFILL, ShortestFirst);
    register_child(DECODE, Arrival::default());
}
"""

#: A generation: the kernel package `chunked-rms-norm` added, and the
#: schedule by role again.
GENERATION_MAIN = """
use arrival::Arrival;
use hierarchical::{DECODE, Division, PREFILL, register, register_child};

fn main() {
    qwen3::register();
    chunked_rms_norm::register(1024);
    register(Division::role());
    register_child(PREFILL, Arrival::default());
    register_child(DECODE, Arrival::default());
}
"""


def interrupted_on_trial(server: Server) -> dict[str, Any]:
    """Run ``evoserve serve`` on `server`'s package, as the operator updates
    the deployment, and interrupt it once the update stands its trial, which
    rolls it back: the update's ``rolled_back`` report, with the command's
    exit status.
    """  # noqa: D205
    assert server.package is not None and server.executable is not None
    applying = admin.now(server)
    command = subprocess.Popen(
        [str(server.executable), "serve", str(server.package)],
        env=dict(server.environment),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    try:
        trial = admin.wait_for_log(
            server, "update", after=applying, phase=("trial", "abandoned")
        ).fields
        assert trial["phase"] == "trial", trial
        command.send_signal(signal.SIGINT)
        rolled_back = admin.wait_for_log(
            server, "update", after=applying, phase="rolled_back"
        ).fields
        output, _ = command.communicate(timeout=chat.COMPLETION_S)
    finally:
        if command.poll() is None:
            command.kill()
    return {
        "change": trial["change"],
        "phase": rolled_back["phase"],
        "code": command.returncode,
        "output": output[-2000:],
    }


def test_a_mounted_schedule_is_replaced_and_rolled_back_under_load(
    deployments: Deployments, repository: Path, record_property: Record
) -> None:
    """Under a closed loop, a program replaces the schedule at the next step
    and commits, and a generation's schedule mounted at its switch is
    unmounted by its rollback, revealing the one it covered; no request of
    the loop fails, and the loop completes requests after each.
    """  # noqa: D205
    config = deployment(update_config={"trial": HELD_TRIAL})
    with deployments.serve(
        config,
        name="replaced",
        dependencies=dependencies(
            repository,
            "qwen3",
            "chunked-rms-norm",
            "hierarchical",
            "arrival",
            "shortest-first",
        ),
        main=ROLE_MAIN,
    ) as server:
        assert server.package is not None
        main = server.package / "src" / "main.rs"
        loop = Loop(server.base_url)
        try:
            loop.served(len(PROMPTS))

            # The replacement: a program, swapped at the next step.
            main.write_text(PROGRAM_MAIN)
            replaced = admin.revision(admin.change(server, {}))
            loop.served(loop.completed + len(PROMPTS))

            # The rollback: a generation on trial, interrupted.
            main.write_text(GENERATION_MAIN)
            rolled_back = interrupted_on_trial(server)
            loop.served(loop.completed + len(PROMPTS))
        finally:
            loop.stop()
        mounted = logged(server, MOUNTED)
        released = logged(server, RELEASED)
        revealed = logged(server, REVEALED)

    record_property(
        "observed",
        json.dumps(
            {
                "completed": loop.completed,
                "failures": loop.failures,
                "replaced": replaced["effect"],
                "rolled_back": rolled_back,
                "mounted": mounted,
                "released": released,
                "revealed": revealed,
            }
        ),
    )
    assert not loop.failures, loop.failures
    assert replaced["effect"] == "program", replaced
    assert rolled_back["change"] == "generation", rolled_back
    assert rolled_back["phase"] == "rolled_back", rolled_back
    assert rolled_back["code"] != 0, rolled_back
    # The program mounted its schedule over the serving one and released it;
    # the generation mounted its own over the program's, and the rollback
    # unmounted it, revealing the program's.
    assert len(mounted) == 2, mounted
    program, generation = mounted
    assert released == [
        {"side": program["side"], "released": program["covered"]}
    ], released
    assert generation["covered"] == program["side"], generation
    assert revealed == [
        {"side": program["side"], "unmounted": generation["side"]}
    ], revealed
