# The Rust sources this file writes follow rustfmt's 100-column lines.
# ruff: noqa: E501
"""Writes the deployment packages of the composition experiment.

`python3 packages.py TREE OUT` writes `OUT/single`, `OUT/role` and
`OUT/tenant` (protocol.md section 3): three packages named `e4-composition`
with the same options and the same `[dependencies]` on the tree `TREE`'s
crates, each starting from the tree's `Cargo.lock`, which differ only in the
schedule their `main` mounts:

- `single`: one schedule, `arrival`, at `schedule`;
- `role`: `hierarchical` by role at `schedule`, `arrival` at
  `schedule/prefill` and at `schedule/decode`;
- `tenant`: `hierarchical` by tenant at `schedule`, `arrival` at
  `schedule/interactive` (the requests whose isolation key is the
  `interactive` tenant's) and at `schedule/others` (every other request).

Running it again changes no byte it wrote before and keeps the lock file
cargo completed for a package, so a package's digest, and the module the
engines build from it, stays the same across points.
"""

from __future__ import annotations

import hashlib
import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import env  # noqa: E402

#: The deployment's name: every package of the experiment names the same one.
NAME = "e4-composition"

#: The pinned checkpoint of the end-to-end tests, read from the Hugging Face
#: cache's snapshot directory.
MODEL_DIR = (
    env.hf_hub_cache()
    / "models--Qwen--Qwen3.6-35B-A3B"
    / "snapshots/345d467b117d1fd5eda9b879a5988de9ae5f47a7"
)

#: The client API's port.
PORT = 18811

#: The compiled kernel modules' root, on the serving host's own disk and
#: shared with the fault experiment's deployments of the same tree, which
#: compile the same kernels: a kernel compiled once serves both.
MODULES = env.cases_state() / "modules"

#: The serving host's transfer calibration, which `run_point.sh` measures on
#: the run's GPUs before the deployment starts: a handoff's pages move between
#: the replicas by the Transfer Server, which copies by it.
CALIBRATION = env.cases_state() / "calibration-composition.json"

#: The tenant whose requests the `tenant` division gives a child of its own.
TENANT = "interactive"


def isolation_key(salt: str) -> int:
    """The isolation key a request of cache salt `salt` carries, as the base
    derives it (`evoserve_core::key::isolation(Some(salt), None)`): the first
    eight bytes, little-endian, of the SHA-256 of the length-prefixed tag
    `evoserve-isolation`, the number 1, the length-prefixed salt and the
    number 0, every number and length a little-endian 64-bit integer.
    """  # noqa: D205

    def number(value: int) -> bytes:
        return struct.pack("<Q", value)

    def prefixed(part: bytes) -> bytes:
        return number(len(part)) + part

    absorbed = (
        prefixed(b"evoserve-isolation")
        + number(1)
        + prefixed(salt.encode())
        + number(0)
    )
    return struct.unpack("<Q", hashlib.sha256(absorbed).digest()[:8])[0]


#: `[package.metadata.evoserve]` of every package, as TOML lines: two
#: data-parallel replicas of one GPU each.
OPTIONS = f"""\
model_dir = "{MODEL_DIR}"
served_model_name = "Qwen3.6-35B-A3B"
max_model_len = 8192
max_running_requests = 128
data_parallel_size = 2

[[package.metadata.evoserve.worker_groups]]
id = "model-0"
ranks = ["cuda:0"]
queue_depth = 2
blocks = {{ model = {{}} }}

[[package.metadata.evoserve.worker_groups]]
id = "model-1"
ranks = ["cuda:1"]
queue_depth = 2
blocks = {{ model = {{}} }}

[package.metadata.evoserve.storage_config]
transfer_calibration = "{CALIBRATION}"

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

#: Each package's `main`.
MAINS = {
    "single": """\
// One schedule decides every step of both replicas and routes every request.
fn main() {
    arrival::register();
}
""",
    "role": """\
// `hierarchical` by role: the prompts on replica 0, decided by the schedule at
// `schedule/prefill`, and the tokens after them on replica 1, decided by the one
// at `schedule/decode`.
use arrival::Arrival;
use hierarchical::{DECODE, Division, PREFILL, register, register_child};

fn main() {
    register(Division::role());
    register_child(PREFILL, Arrival::default());
    register_child(DECODE, Arrival::default());
}
""",
    "tenant": f"""\
// `hierarchical` by tenant: the requests of the tenant whose cache salt is
// `{TENANT}` (its isolation key, in decimal) decided by the schedule at
// `schedule/{TENANT}` on replica 0, every other request by the one at
// `schedule/others` on replica 1.
use arrival::Arrival;
use hierarchical::{{Division, register, register_child}};

/// The isolation key of the cache salt `{TENANT}`.
const TENANT: &str = "{isolation_key(TENANT)}";

fn main() {{
    register(Division::Tenant {{
        tenants: vec![(TENANT.to_owned(), "schedule/{TENANT}".to_owned())],
        others: "schedule/others".to_owned(),
    }});
    register_child("schedule/{TENANT}", Arrival::default());
    register_child("schedule/others", Arrival::default());
}}
""",
}


def manifest(tree: Path) -> str:
    """The `Cargo.toml` every package shares: a workspace of its own whose
    dependencies are path crates of `tree`.
    """  # noqa: D205
    crates = {
        "evoserve": tree / "sdk" / "evoserve",
        "arrival": tree / "packages" / "schedules" / "arrival",
        "hierarchical": tree / "packages" / "schedules" / "hierarchical",
    }
    dependencies = "\n".join(
        f'{name} = {{ path = "{path}" }}' for name, path in crates.items()
    )
    return (
        "[package]\n"
        f'name = "{NAME}"\n'
        'version = "0.1.0"\n'
        'edition = "2024"\n'
        "publish = false\n"
        "\n"
        "[package.metadata.evoserve]\n"
        f"{OPTIONS}"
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


def write(tree: Path, out: Path) -> list[Path]:
    """Writes every package under `out` and returns their directories."""
    written = []
    lock = (tree / "Cargo.lock").read_bytes()
    for package, main in MAINS.items():
        directory = out / package
        (directory / "src").mkdir(parents=True, exist_ok=True)
        place(directory / "Cargo.toml", manifest(tree).encode())
        place(directory / "src" / "main.rs", main.encode())
        if not (directory / "Cargo.lock").exists():
            place(directory / "Cargo.lock", lock)
        written.append(directory)
    return written


def main() -> None:
    tree = Path(sys.argv[1]).resolve()
    out = Path(sys.argv[2]).resolve()
    for directory in write(tree, out):
        print(directory)


if __name__ == "__main__":
    main()
