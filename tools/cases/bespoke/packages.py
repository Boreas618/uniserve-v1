"""Writes the deployments of case 4's engine (a) under packages/.

The protocol is artifacts/cases/bespoke/protocol.md. Qwen3.6-35B-A3B BF16
served by the base's built-in model package, one deployment per configuration
of the fixed throughput and latency protocol: `qwen-tp1` (one GB200), `qwen-mtp`
(one GB200, its MTP layer drafting 3 tokens) and `qwen-tp4ep` (four GB200,
tensor parallel with the experts sharded). Run from anywhere:
`python3 packages.py`.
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


def cargo_toml(name: str, c: dict) -> str:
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
        # The deployment registers nothing: no module, the base's built-in
        # packages serve.
        "[dependencies]",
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


def main() -> None:
    probed()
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


if __name__ == "__main__":
    main()
