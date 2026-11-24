# The Rust sources this file writes follow rustfmt's 100-column lines.
# ruff: noqa: E501
"""Writes the deployment packages of the fault experiment.

`python3 packages.py TREE OUT [--peer HOST --peer-gpu N]` writes, under
`OUT`, the packages of protocol.md section 3, every one named `e5-faults`,
each starting from the tree `TREE`'s `Cargo.lock`:

- `plugin/<kind>-<variant>`: the deployment on one GPU, default fuel. `base`
  mounts the built-in schedule `arrival`; `trap`, `fuel` and `stall` mount a
  schedule that decides as `arrival` does and faults once it has served
  `SERVES` from its first decision (a panic, a loop that never returns, an
  answer of nothing from then on); `handler` serves the chat endpoint as the
  built-in `openai::ChatCompletions` does and panics in its first `respond`
  once it has served `SERVES`. Variants `a` and `b` differ in a constant
  alone, so that serving one after the other is an update of host code (a
  program), which mounts a new instance whose fault is armed again.
- `deadline/<kind>-<variant>`: the same deployment with every call into the
  schedule granted `DEADLINE_FUEL` instructions, so that the looping schedule
  (`deadline`) runs until the call's wall-clock deadline ends it; `base` the
  built-in schedule under the same fuel.
- `remote/base`, with `--peer`: two replicas, replica 0 (prefill) on this
  host's GPU 0 and replica 1 (decode) on GPU `N` of host `HOST`, the schedule
  `hierarchical` by role, `arrival` at both child paths.

Running it again changes no byte it wrote before and keeps the lock file
cargo completed for a package, so a package's digest, and the module the
engines build from it, stays the same across points.
"""

from __future__ import annotations

import argparse
import socket
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import env  # noqa: E402

#: The deployment's name: every package of the experiment names the same one.
NAME = "e5-faults"

#: The pinned checkpoint of the end-to-end tests, read from the Hugging Face
#: cache's snapshot directory.
MODEL_DIR = (
    env.hf_hub_cache()
    / "models--Qwen--Qwen3.6-35B-A3B"
    / "snapshots/345d467b117d1fd5eda9b879a5988de9ae5f47a7"
)

#: The client API's port.
PORT = 18812

#: The compiled kernel modules' root, on each serving host's own disk and
#: shared with the composition experiment's deployments of the same tree,
#: which compile the same kernels: a kernel compiled once serves both.
MODULES = env.cases_state() / "modules"

#: Each host's transfer calibration in the two-host deployment, with NIXL's
#: READs between hosts, which `run_point.sh` measures on each host's GPU of the
#: deployment before it starts: the decode replica's Transfer Server reads a
#: handoff's pages from the prefill replica's host by it.
CALIBRATION = env.cases_state() / "calibration-faults.json"

#: The port the leader of the two-host deployment accepts the other node at.
JOIN = 29712

#: How long a faulting plugin serves from its first call before its fault,
#: in seconds.
SERVES_S = 5

#: The fuel of each call into the deployment's schedule in the `deadline`
#: deployment: far beyond what a 5 s call executes, so that the call's
#: wall-clock deadline (5 s for a schedule) ends a call that never returns.
DEADLINE_FUEL = 1_000_000_000_000

#: The options of the one-GPU deployments, as TOML lines.
SINGLE = f"""\
model_dir = "{MODEL_DIR}"
served_model_name = "Qwen3.6-35B-A3B"
max_model_len = 4096
max_running_requests = 64

[package.metadata.evoserve.kv_cache_config]
prefix_caching = false
host_tier = false

[package.metadata.evoserve.cuda_graph_config]
prefill_token_sizes = [1024]
decode_batch_sizes = [1, 2, 4, 8, 16, 32, 64]

[package.metadata.evoserve.compile_config]
writable_root = "{MODULES}"

[package.metadata.evoserve.compile_config.peak_memory]
triton = "8GiB"
cute_dsl = "10GiB"
cuda = "16GiB"

[package.metadata.evoserve.admin_config]
host = "127.0.0.1"
port = {PORT}
"""


def remote_options(leader: str, peer: str, peer_gpu: int) -> str:
    """The options of the two-host deployment: replica 0 on the leader's GPU
    0, replica 1 on the peer's GPU `peer_gpu`.
    """  # noqa: D205
    return f"""\
model_dir = "{MODEL_DIR}"
served_model_name = "Qwen3.6-35B-A3B"
max_model_len = 4096
max_running_requests = 64
data_parallel_size = 2
hosts = ["{leader}", "{peer}"]

[[package.metadata.evoserve.worker_groups]]
id = "model-0"
ranks = ["cuda:0"]
queue_depth = 2
blocks = {{ model = {{}} }}

[[package.metadata.evoserve.worker_groups]]
id = "model-1"
ranks = ["{peer}/cuda:{peer_gpu}"]
queue_depth = 2
blocks = {{ model = {{}} }}

[package.metadata.evoserve.cuda_graph_config]
prefill_token_sizes = [1024]
decode_batch_sizes = [1, 2, 4, 8, 16, 32, 64]

[package.metadata.evoserve.storage_config]
transfer_calibration = "{CALIBRATION}"

[package.metadata.evoserve.compile_config]
writable_root = "{MODULES}"

[package.metadata.evoserve.compile_config.peak_memory]
triton = "8GiB"
cute_dsl = "10GiB"
cuda = "16GiB"

[package.metadata.evoserve.admin_config]
port = {PORT}
join = {JOIN}
"""


#: The schedule that faults: `arrival`'s decisions until `SERVES` has passed
#: since its first decision, then its fault (`fault(now)`). A schedule is lent
#: no log, so a trap states the instant its fault began (nanoseconds since the
#: UNIX epoch) in its panic message, which the base logs with the fault.
SCHEDULE = """\
use arrival::Arrival;
use evoserve::decision::{{Candidates, Pick}};
use evoserve::register;
use evoserve::request::Request;
use evoserve::schedule::{{Batch, Block, Budget, Group, Schedule, Shortage, Victim}};
use evoserve::time::{{Duration, Instant}};

/// Which of two otherwise equal packages this is: serving one after the other is a program.
const VARIANT: &str = "{variant}";

/// How long the schedule decides before its fault, from its first decision.
const SERVES: Duration = Duration::from_secs({serves});

/// `arrival`, until the fault.
#[derive(Default)]
struct Faulting {{
    arrival: Arrival,
    first: Option<Instant>,
}}

impl Faulting {{
    /// The instant of a decision that finds the fault due: `SERVES` passed since the first
    /// decision.
    fn due(&mut self) -> Option<Instant> {{
        let now = Instant::now();
        let first = *self.first.get_or_insert(now);
        (now - first >= SERVES).then_some(now)
    }}
}}

{fault}

impl Schedule for Faulting {{
    fn pick<'s>(
        &mut self,
        requests: Candidates<'s, Request>,
        groups: Candidates<'s, Group>,
        budget: Budget,
    ) -> Vec<Batch<'s>> {{
        if let Some(now) = self.due() {{
            return fault(now);
        }}
        self.arrival.pick(requests, groups, budget)
    }}

    fn preempt<'s>(
        &mut self,
        requests: Candidates<'s, Request>,
        blocks: Candidates<'s, Block>,
        shortage: Shortage,
    ) -> Vec<Victim<'s>> {{
        self.arrival.preempt(requests, blocks, shortage)
    }}

    fn reject<'s>(&mut self, requests: Candidates<'s, Request>) -> Vec<Pick<'s, Request>> {{
        self.arrival.reject(requests)
    }}

    fn save(&mut self) -> Vec<u8> {{
        self.arrival.save()
    }}

    fn restore(&mut self, state: Vec<u8>) {{
        self.arrival.restore(state);
    }}
}}

fn main() {{
    register::schedule(Faulting::default());
}}
"""

#: Each schedule fault: what `pick` does once the fault is due.
FAULTS = {
    # A trap: the instance panics, which WebAssembly executes as `unreachable`.
    "trap": """\
/// The fault: a panic, which states the instant it began.
fn fault<'s>(now: Instant) -> Vec<Batch<'s>> {
    panic!("e5 fault trap {VARIANT} begins at {}", now.as_nanos());
}""",
    # A call that never returns: it runs until its budget, its fuel or its
    # wall-clock deadline, ends it.
    "fuel": """\
/// The fault: a loop that never returns.
fn fault<'s>(_now: Instant) -> Vec<Batch<'s>> {
    let mut state = 0x9e37_79b9_7f4a_7c15_u64;
    loop {
        state = std::hint::black_box(state.rotate_left(7) ^ 0x2545_f491_4f6c_dd1d);
    }
}""",
    # A schedule that decides nothing from then on: the requests it holds
    # make no progress until the base's starvation bound makes the stall the
    # schedule's fault.
    "stall": """\
/// The fault: an answer of nothing.
fn fault<'s>(_now: Instant) -> Vec<Batch<'s>> {
    Vec::new()
}""",
}
FAULTS["deadline"] = FAULTS["fuel"]

#: The chat endpoint that faults: `openai::ChatCompletions` until `SERVES`
#: has passed since its first response, then a panic in `respond` that states
#: the instant it began.
HANDLER = """\
use std::cell::Cell;

use evoserve::handler::{{Handler, Output, Response}};
use evoserve::request::Request;
use evoserve::time::{{Duration, Instant}};
use openai::ChatCompletions;

/// Which of two otherwise equal packages this is: serving one after the other is a program.
const VARIANT: &str = "{variant}";

/// How long the endpoint responds before its fault, from its first response.
const SERVES: Duration = Duration::from_secs({serves});

/// The built-in chat endpoint, until the fault.
#[derive(Default)]
struct Faulting {{
    first: Cell<Option<Instant>>,
}}

impl Handler for Faulting {{
    fn accept(&self, bytes: &[u8]) -> evoserve::Result<Option<(usize, Request)>> {{
        ChatCompletions.accept(bytes)
    }}

    fn respond(&self, request: &Request, outputs: &[Output]) -> Response {{
        let now = Instant::now();
        let first = self.first.get().unwrap_or(now);
        self.first.set(Some(first));
        if now - first >= SERVES {{
            panic!("e5 fault handler {{VARIANT}} begins at {{}}", now.as_nanos());
        }}
        ChatCompletions.respond(request, outputs)
    }}
}}

fn main() {{
    evoserve::register::handler("/v1/chat/completions", Faulting::default());
}}
"""

BASE = """\
// The built-in schedule, mounted by the deployment.
fn main() {
    arrival::register();
}
"""

REMOTE = """\
// `hierarchical` by role: the prompts on replica 0 (this host), decided by the schedule at
// `schedule/prefill`, and the tokens after them on replica 1 (the second host), decided by the
// one at `schedule/decode`.
use arrival::Arrival;
use hierarchical::{DECODE, Division, PREFILL, register, register_child};

fn main() {
    register(Division::role());
    register_child(PREFILL, Arrival::default());
    register_child(DECODE, Arrival::default());
}
"""


def manifest(tree: Path, options: str, fuel: int | None) -> str:
    """The `Cargo.toml` of a package: a workspace of its own whose
    dependencies are path crates of `tree`.
    """  # noqa: D205
    crates = {
        "evoserve": tree / "sdk" / "evoserve",
        "arrival": tree / "packages" / "schedules" / "arrival",
        "hierarchical": tree / "packages" / "schedules" / "hierarchical",
        "openai": tree / "packages" / "protocols" / "openai",
    }
    dependencies = "\n".join(
        f'{name} = {{ path = "{path}" }}' for name, path in crates.items()
    )
    scheduler = (
        f"\n[package.metadata.evoserve.scheduler_config]\nschedule_fuel = {fuel}\n"
        if fuel is not None
        else ""
    )
    return (
        "[package]\n"
        f'name = "{NAME}"\n'
        'version = "0.1.0"\n'
        'edition = "2024"\n'
        "publish = false\n"
        "\n"
        "[package.metadata.evoserve]\n"
        f"{options}"
        f"{scheduler}"
        "\n"
        "[dependencies]\n"
        f"{dependencies}\n"
        "\n"
        "[workspace]\n"
    )


def place(path: Path, contents: bytes) -> None:
    """Writes `contents` at `path` unless it already holds them, through a
    rename, so that a daemon reading the package never reads a file half
    written.
    """  # noqa: D205
    if path.exists() and path.read_bytes() == contents:
        return
    staged = path.with_name(f".{path.name}.staged")
    staged.write_bytes(contents)
    staged.replace(path)


def mains() -> dict[str, dict[str, str]]:
    """Each set's packages and their `main`."""
    plugin = {"base": BASE}
    deadline = {"base": BASE}
    for variant in ("a", "b"):
        for kind in ("trap", "fuel", "stall"):
            plugin[f"{kind}-{variant}"] = SCHEDULE.format(
                variant=variant, serves=SERVES_S, kind=kind, fault=FAULTS[kind]
            )
        plugin[f"handler-{variant}"] = HANDLER.format(
            variant=variant, serves=SERVES_S
        )
        deadline[f"deadline-{variant}"] = SCHEDULE.format(
            variant=variant,
            serves=SERVES_S,
            kind="deadline",
            fault=FAULTS["deadline"],
        )
    return {"plugin": plugin, "deadline": deadline}


def write(
    tree: Path, out: Path, peer: str | None, peer_gpu: int | None
) -> list[Path]:
    """Writes every package under `out` and returns their directories."""
    written = []
    lock = (tree / "Cargo.lock").read_bytes()
    sets = {
        name: (packages, SINGLE, DEADLINE_FUEL if name == "deadline" else None)
        for name, packages in mains().items()
    }
    if peer is not None:
        leader = socket.gethostname()
        sets["remote"] = (
            {"base": REMOTE},
            remote_options(leader, peer, peer_gpu or 0),
            None,
        )
    for name, (packages, options, fuel) in sets.items():
        for package, main in packages.items():
            directory = out / name / package
            (directory / "src").mkdir(parents=True, exist_ok=True)
            place(
                directory / "Cargo.toml", manifest(tree, options, fuel).encode()
            )
            place(directory / "src" / "main.rs", main.encode())
            if not (directory / "Cargo.lock").exists():
                place(directory / "Cargo.lock", lock)
            written.append(directory)
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("tree", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument(
        "--peer", help="the second host of the two-host deployment"
    )
    parser.add_argument("--peer-gpu", type=int, help="its GPU of replica 1")
    args = parser.parse_args()
    for directory in write(
        args.tree.resolve(), args.out.resolve(), args.peer, args.peer_gpu
    ):
        print(directory)


if __name__ == "__main__":
    main()
