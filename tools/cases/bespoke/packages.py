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
        "[dependencies]",
        f'uniserve = {{ path = "{ROOT}/crates/uniserve" }}',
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
    ]
    if c["tp"] > 1:
        lines.append(f"tensor_parallel_size = {c['tp']}")
    lines += ["", "[package.metadata.uniserve.worker_groups.blocks.model]"]
    lines += ["", "[workspace]", ""]
    return "\n".join(lines)


def main() -> None:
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
