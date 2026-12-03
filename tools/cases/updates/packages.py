"""Writes the deployment packages of the hot-update experiment.

`python3 packages.py TREE OUT` writes `OUT/base`, `OUT/schedule` and
`OUT/kernel` (protocol.md section 3): three packages named `hot-updates` with
the same options and the same `[dependencies]` on the tree `TREE`'s crates,
each starting from the tree's `Cargo.lock`, which differ only in what their
`main` registers. Running it again changes no byte it wrote before and keeps
the lock file cargo completed for the package when the daemon first read it
(it adds the package itself), so a package's digest, and the module the
engines build from it, stays the same across points.
"""

from __future__ import annotations

import sys
from pathlib import Path

#: The deployment's name: every package of an update names the same one.
NAME = "hot-updates"

#: The pinned checkpoint of the end-to-end tests (evoserve_testing.assets).
MODEL = "Qwen/Qwen3.6-35B-A3B@345d467b117d1fd5eda9b879a5988de9ae5f47a7"

#: The client API's port, which every package states alike: a change of
#: `admin_config` would execute the daemon again.
PORT = 18797

#: `[package.metadata.evoserve]` of every package, as TOML lines.
OPTIONS = f"""\
model = "{MODEL}"
served_model_name = "Qwen3.6-35B-A3B"
max_model_len = 4096
max_running_requests = 64

[package.metadata.evoserve.cuda_graph_config]
prefill_token_sizes = [1024]
decode_batch_sizes = [1, 2, 4, 8, 16, 32, 64]

[package.metadata.evoserve.kv_cache_config]
host_gib = 16

[package.metadata.evoserve.update_config]
trial = "60s"

[package.metadata.evoserve.compile_config.peak_memory]
triton = "8GiB"
cute_dsl = "10GiB"
cuda = "8GiB"

[package.metadata.evoserve.admin_config]
port = {PORT}
"""

#: Each package's registrations: its schedule and the chunk, in elements, of
#: the `add_rms_norm` kernel package.
MAINS = {
    "base": ("arrival", 1024),
    "schedule": ("priority", 1024),
    "kernel": ("arrival", 256),
}


def manifest(tree: Path) -> str:
    """The `Cargo.toml` every package shares: a workspace of its own whose
    dependencies are path crates of `tree`.
    """  # noqa: D205
    crates = {
        "evoserve": tree / "sdk" / "evoserve",
        "arrival": tree / "packages" / "schedules" / "arrival",
        "priority": tree / "packages" / "schedules" / "priority",
        "chunked-rms-norm": tree / "tests" / "packages" / "chunked-rms-norm",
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


def main_rs(schedule: str, chunk: int) -> str:
    """The package's `main`: the schedule and the kernel package it registers;
    the model is the built-in Qwen3.6 package.
    """  # noqa: D205
    return (
        "fn main() {\n"
        f"    {schedule}::register();\n"
        f"    chunked_rms_norm::register({chunk});\n"
        "}\n"
    )


def place(path: Path, contents: bytes) -> None:
    """Writes `contents` at `path` unless it already holds them, through a
    rename, so that a daemon reading the package of a deployment that serves
    (another point's, on another host of the shared file system) never reads
    a file half written.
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
    for package, (schedule, chunk) in MAINS.items():
        directory = out / package
        (directory / "src").mkdir(parents=True, exist_ok=True)
        place(directory / "Cargo.toml", manifest(tree).encode())
        place(directory / "src" / "main.rs", main_rs(schedule, chunk).encode())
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
