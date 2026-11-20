"""Writes the deployments of case 4's engines (a) and (b) under packages/.

The protocol is artifacts/cases/bespoke/protocol.md. Qwen3.6-35B-A3B BF16
served by the base's built-in model package, one deployment per configuration
of the fixed throughput and latency protocol: `qwen-tp1` (one GB200), `qwen-mtp`
(one GB200, its MTP layer drafting 3 tokens) and `qwen-tp4ep` (four GB200,
tensor parallel with the experts sharded); `qwen-tp1-module` and
`qwen-mtp-module`, the first two with the model package in the deployment's
module, for the interface's own cost; and engine (b)'s MiniMax-H3 and
FastH3 on four GB200 (`minimax-h3-ulysses4`, `fasth3-ulysses4`): the tree's
`configs/minimax_h3/ulysses4` layout (Ulysses4 denoiser, TP4 text encoder, one
decoding unit per rank) composed of the MiniMax-H3 package, with the options
of the protocol's video points. Run from anywhere: `python3 packages.py`.
"""

from __future__ import annotations

import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
PACKAGES = HERE / "packages"
ROOT = "../../../../.."

CONFIGURATIONS = {
    "qwen-tp1": {"ranks": "cuda:0", "tp": 1, "draft": 0, "experts": False},
    "qwen-mtp": {"ranks": "cuda:0", "tp": 1, "draft": 3, "experts": False},
    "qwen-tp4ep": {"ranks": "cuda:0-3", "tp": 4, "draft": 0, "experts": True},
}

# The interface's own cost: the same configurations with the model package
# compiled into the deployment's module, so every forward the module computes
# crosses the module boundary for each operator it calls, against the base's
# built-in copy of the same package, which is linked natively. Each names the
# configuration it measures against and the packages its `main` registers.
MODULE = {
    "qwen-tp1-module": ("qwen-tp1", ["qwen36"]),
    "qwen-mtp-module": ("qwen-mtp", ["qwen36-mtp"]),
}


def dependencies(packages: list[str]) -> list[str]:
    """The dependency lines of a deployment composed of `packages`.

    Each package of the tree's packages/ and the interface crate; none for a
    deployment of no package.
    """
    if not packages:
        return []
    lines = [f'{p} = {{ path = "{ROOT}/packages/{p}" }}' for p in packages]
    return lines + [f'uniserve = {{ path = "{ROOT}/crates/uniserve" }}']


def cargo_toml(name: str, c: dict, packages: list[str] | None = None) -> str:
    lines = [
        "# Case 4 of specs/design.md §13.4 "
        "(artifacts/cases/bespoke/protocol.md),",
        f"# engine (a), configuration {name}. Written by ../../packages.py.",
        "[package]",
        f'name = "bespoke-{name}"',
        'version = "0.1.0"',
        'edition = "2024"',
        "publish = false",
        "",
        # A deployment that registers nothing has no module: the base's
        # built-in packages serve. One that composes packages registers them.
        "[dependencies]",
        *dependencies(packages or []),
        "",
        "[package.metadata.uniserve]",
        'model_dir = "/workspace/models/Qwen3.6-35B-A3B"',
        'served_model_name = "Qwen3.6-35B-A3B"',
        "max_model_len = 16384",
        "mem_fraction_static = 0.85",
        "",
        "[package.metadata.uniserve.admin_config]",
        'host = "127.0.0.1"',
        "port = 18795",
    ]
    if c["draft"]:
        lines += [
            "",
            "[package.metadata.uniserve.speculative_config]",
            f"num_draft_tokens = {c['draft']}",
        ]
    if c["experts"]:
        lines += [
            "",
            "[package.metadata.uniserve.moe_config]",
            "expert_parallel = true",
        ]
    lines += [
        "",
        "[[package.metadata.uniserve.worker_groups]]",
        'id = "model"',
        f'ranks = ["{c["ranks"]}"]',
        "queue_depth = 2",
    ]
    lines += ["", "[package.metadata.uniserve.worker_groups.blocks.model]"]
    if c["tp"] > 1:
        lines.append(f"tensor_parallel_size = {c['tp']}")
    lines += ["", "[workspace]", ""]
    return "\n".join(lines)


# Engine (c)'s deployment (tests/deployments/deepseek-v41) with the latency
# probes attached: each kernel's device time, the queue's length and the
# requests' latencies, which locate where its step's time goes.
PROBED = """# Case 4's engine (c) with the latency probes (../../packages.py).
[package]
name = "deepseek-v41-flash"
version = "0.1.0"
edition = "2024"
publish = false

[dependencies]
deepseek-v41 = { path = "ROOT/packages/deepseek-v41" }
latency = { path = "ROOT/packages/latency" }
uniserve = { path = "ROOT/crates/uniserve" }

"""


def probed() -> None:
    """Writes packages/dsv41-probes from the tree's engine (c) deployment."""
    source = HERE.parents[2] / "tests" / "deployments" / "deepseek-v41"
    toml = (source / "Cargo.toml").read_text()
    options = toml[toml.index("[package.metadata.uniserve]") :]
    directory = PACKAGES / "dsv41-probes"
    if directory.exists():
        shutil.rmtree(directory)
    (directory / "src").mkdir(parents=True)
    head = PROBED.replace("ROOT", ROOT)
    (directory / "Cargo.toml").write_text(head + options + "\n[workspace]\n")
    main = (source / "src" / "main.rs").read_text()
    main = main.replace("fn main() {", "fn main() {\n    latency::register();")
    (directory / "src" / "main.rs").write_text(main)


# Engine (b): each checkpoint with the prompt capacity and the longest video its
# workload asks (W1: 537-token prompts, 5 s; FastH3's latency rows: 1000 and
# 10000 tokens, 5 to 15 s), one request at a time.
VIDEO = {
    "minimax-h3-ulysses4": {
        "model": "/workspace/models/MiniMax-H3",
        "served": "MiniMax-H3",
        "max_model_len": 1024,
        "video": "video_config = { max_seconds = 5, text_capacities = [1024], "
        'sizes = ["1344x768"] }',
    },
    "fasth3-ulysses4": {
        "model": "/workspace/models/FastVideo-FastH3-8-Step-V2",
        "served": "FastH3",
        "max_model_len": 10240,
        "video": "video_config = { max_seconds = 15, text_capacities = [1024], "
        'sizes = ["1344x768"] }',
    },
}


def video() -> None:
    """Writes engine (b)'s deployments from the tree's ulysses4 layout."""
    source = HERE.parents[2] / "configs" / "minimax_h3" / "ulysses4"
    toml = (source / "Cargo.toml").read_text()
    groups = toml[
        toml.index("[[package.metadata.uniserve.worker_groups]]") : toml.index(
            "# A deployment is a repository"
        )
    ]
    for name, c in VIDEO.items():
        directory = PACKAGES / name
        if directory.exists():
            shutil.rmtree(directory)
        (directory / "src").mkdir(parents=True)
        head = "\n".join(
            [
                "# Case 4 of specs/design.md §13.4 "
                "(artifacts/cases/bespoke/protocol.md),",
                f"# engine (b), {c['served']} on four GB200. "
                "Written by ../../packages.py.",
                "[package]",
                f'name = "bespoke-{name}"',
                'version = "0.1.0"',
                'edition = "2024"',
                "publish = false",
                "",
                "[dependencies]",
                f'minimax-h3 = {{ path = "{ROOT}/packages/minimax-h3" }}',
                f'uniserve = {{ path = "{ROOT}/crates/uniserve" }}',
                "",
                "[package.metadata.uniserve]",
                f'model_dir = "{c["model"]}"',
                f'served_model_name = "{c["served"]}"',
                "max_running_requests = 1",
                f"max_model_len = {c['max_model_len']}",
                "mem_fraction_static = 0.9",
                c["video"],
                "",
                "[package.metadata.uniserve.admin_config]",
                'host = "127.0.0.1"',
                "port = 18795",
                "",
            ]
        )
        (directory / "Cargo.toml").write_text(head + groups + "\n[workspace]\n")
        shutil.copy(source / "src" / "main.rs", directory / "src" / "main.rs")
        shutil.copy(source / "Cargo.lock", directory / "Cargo.lock")


def main() -> None:
    probed()
    video()
    for name, configuration in CONFIGURATIONS.items():
        directory = PACKAGES / name
        if directory.exists():
            shutil.rmtree(directory)
        (directory / "src").mkdir(parents=True)
        (directory / "Cargo.toml").write_text(cargo_toml(name, configuration))
        (directory / "src" / "main.rs").write_text(
            "//! Case 4's engine (a): the base's built-in packages.\n\n"
            "fn main() {}\n"
        )
    for name, (measured, packages) in MODULE.items():
        directory = PACKAGES / name
        if directory.exists():
            shutil.rmtree(directory)
        (directory / "src").mkdir(parents=True)
        toml = cargo_toml(name, CONFIGURATIONS[measured], packages)
        (directory / "Cargo.toml").write_text(toml)
        calls = "".join(
            f"    {p.replace('-', '_')}::register();\n" for p in packages
        )
        (directory / "src" / "main.rs").write_text(
            f"//! Case 4's engine (a), {measured} with its model in the "
            "module.\n\n"
            f"fn main() {{\n{calls}}}\n"
        )


if __name__ == "__main__":
    main()
