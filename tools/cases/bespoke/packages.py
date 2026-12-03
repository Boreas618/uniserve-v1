"""Writes the deployments of case 4's engines (a), (b) and (c) under packages/.

The protocol is artifacts/cases/bespoke/protocol.md. Writes:
- Engine (a): Qwen3.6-35B-A3B BF16 served by built-in packages (`qwen-tp1`,
  `qwen-mtp`, `qwen-tp4ep`), the module-boundary cost pair (`qwen-tp1-module`,
  `qwen-mtp-module`), and the extra-feature packages (`qwen-f16`,
  `qwen-chunked-delta`);
- Engine (b): MiniMax-H3 and FastH3 on four GB200 (`minimax-h3-ulysses4`,
  `fasth3-ulysses4`);
- Engine (c): DeepSeek-V4.1-Flash on four GB200 (`dsv41-tp4` and `dsv41-probes`
  with latency probes attached, sharing package name `deepseek-v41-flash` so
  the inherited-features point hot-updates between them).

Run from anywhere: `python3 packages.py`.
"""

from __future__ import annotations

import os
import re
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import env  # noqa: E402

HERE = Path(__file__).resolve().parent
PACKAGES = HERE / "packages"
ROOT = "../../../../.."
MODELS_DIR = env.models_dir()

CONFIGURATIONS = {
    "qwen-tp1": {"ranks": "cuda:0", "tp": 1, "draft": 0, "experts": False},
    "qwen-mtp": {"ranks": "cuda:0", "tp": 1, "draft": 3, "experts": False},
    "qwen-tp4ep": {"ranks": "cuda:0-3", "tp": 4, "draft": 0, "experts": True},
}

# The directory of each package a deployment composes, in the repository.
PACKAGE_DIRS = {
    "qwen36": "packages/models/qwen36",
    "f16-weights": "tests/packages/f16-weights",
    "chunked-gated-delta": "tests/packages/chunked-gated-delta",
    "deepseek-v41": "packages/models/deepseek-v41",
    "minimax-h3": "packages/models/minimax-h3",
    "latency": "packages/probes/latency",
}

# Module deployments for Engine (a): (base config, dependencies, main() calls).
# Qwen3.6's MTP drafter is part of its model package, which drafts when the
# configuration states draft tokens (`qwen-mtp-module`).
MODULE: dict[str, tuple[str, list[str], list[str]]] = {
    "qwen-tp1-module": ("qwen-tp1", ["qwen36"], ["qwen36::register();"]),
    "qwen-mtp-module": ("qwen-mtp", ["qwen36"], ["qwen36::register();"]),
    "qwen-f16": (
        "qwen-tp1",
        ["qwen36", "f16-weights"],
        ["qwen36::register();", "f16_weights::register();"],
    ),
    "qwen-chunked-delta": (
        "qwen-tp1",
        ["qwen36", "chunked-gated-delta"],
        ["qwen36::register();", "chunked_gated_delta::register(32);"],
    ),
}


def dependencies(packages: list[str]) -> list[str]:
    """The dependency lines of a deployment composed of `packages`."""
    if not packages:
        return []
    lines = [f'{p} = {{ path = "{ROOT}/{PACKAGE_DIRS[p]}" }}' for p in packages]
    return lines + [f'evoserve = {{ path = "{ROOT}/sdk/evoserve" }}']


def cargo_toml(name: str, c: dict, packages: list[str] | None = None) -> str:
    lines = [
        "# Case 4 (artifacts/cases/bespoke/protocol.md, revision 1),",
        f"# engine (a), configuration {name}. Written by ../../packages.py.",
        "[package]",
        f'name = "bespoke-{name}"',
        'version = "0.1.0"',
        'edition = "2024"',
        "publish = false",
        "",
        "[dependencies]",
        *dependencies(packages or []),
        "",
        "[package.metadata.evoserve]",
        f'model_dir = "{MODELS_DIR / "Qwen3.6-35B-A3B"}"',
        'served_model_name = "Qwen3.6-35B-A3B"',
        "max_model_len = 16384",
        "mem_fraction_static = 0.85",
        "",
        "[package.metadata.evoserve.admin_config]",
        'host = "127.0.0.1"',
        "port = 18795",
        "",
        "[package.metadata.evoserve.storage_config]",
        f'buffer_pool_trace = "{env.cases_state()}/bespoke/trace"',
    ]
    if c["draft"]:
        lines += [
            "",
            "[package.metadata.evoserve.speculative_config]",
            f"num_draft_tokens = {c['draft']}",
        ]
    if c["experts"]:
        lines += [
            "",
            "[package.metadata.evoserve.moe_config]",
            "expert_parallel = true",
        ]
    lines += [
        "",
        "[[package.metadata.evoserve.worker_groups]]",
        'id = "model"',
        f'ranks = ["{c["ranks"]}"]',
        "queue_depth = 2",
    ]
    lines += ["", "[package.metadata.evoserve.worker_groups.blocks.model]"]
    if c["tp"] > 1:
        lines.append(f"tensor_parallel_size = {c['tp']}")
    lines += ["", "[workspace]", ""]
    return "\n".join(lines)


def with_dsv41_env(options: str) -> str:
    """Injects env-resolved `model_dir`, calibration, and trace storage."""
    model_dir = os.environ.get(
        "EVOSERVE_DEEPSEEK_V41_CHECKPOINT",
        str(MODELS_DIR / "DeepSeek-V4.1-Flash-1017"),
    )
    if "model_dir" not in options:
        options = options.replace(
            "[package.metadata.evoserve]\n",
            f'[package.metadata.evoserve]\nmodel_dir = "{model_dir}"\n',
            1,
        )
    calibration = (
        f'transfer_calibration = "{env.cases_state()}/bespoke/'
        'transfer-calibration.json"'
    )
    trace = f'buffer_pool_trace = "{env.cases_state()}/bespoke/trace"'
    m = re.search(r"storage_config\s*=\s*\{([^}]*)\}", options)
    if m:
        parts = [m.group(1).strip()] if m.group(1).strip() else []
        if "transfer_calibration" not in m.group(1):
            parts.append(calibration)
        if "buffer_pool_trace" not in m.group(1):
            parts.append(trace)
        replacement = f"storage_config = {{ {', '.join(parts)} }}"
        return options[: m.start()] + replacement + options[m.end() :]
    storage = f"storage_config = {{ {calibration}, {trace} }}"
    return f"{options.rstrip()}\n{storage}\n"


def dsv41() -> None:
    """Writes Engine (c)'s deployments (`dsv41-tp4` and `dsv41-probes`)."""
    source = HERE.parents[2] / "tests" / "deployments" / "deepseek-v41"
    toml = (source / "Cargo.toml").read_text()
    options = with_dsv41_env(
        toml[toml.index("[package.metadata.evoserve]") :]
    )
    src_main = (source / "src" / "main.rs").read_text()

    variants = [
        ("dsv41-tp4", False),
        ("dsv41-probes", True),
    ]
    for dirname, with_probes in variants:
        directory = PACKAGES / dirname
        if directory.exists():
            shutil.rmtree(directory)
        (directory / "src").mkdir(parents=True)
        deps = [
            "deepseek-v41 = "
            f'{{ path = "{ROOT}/{PACKAGE_DIRS["deepseek-v41"]}" }}',
            f'evoserve = {{ path = "{ROOT}/sdk/evoserve" }}',
        ]
        if with_probes:
            deps.insert(
                1, f'latency = {{ path = "{ROOT}/{PACKAGE_DIRS["latency"]}" }}'
            )
        head = "\n".join(
            [
                f"# Case 4 (revision 1) engine (c) ({dirname}),",
                "# written by packages.py.",
                "[package]",
                'name = "deepseek-v41-flash"',
                'version = "0.1.0"',
                'edition = "2024"',
                "publish = false",
                "",
                "[dependencies]",
                *deps,
                "",
                "",
            ]
        )
        (directory / "Cargo.toml").write_text(
            head + options.rstrip() + "\n\n[workspace]\n"
        )
        main_rs = src_main
        if with_probes:
            main_rs = main_rs.replace(
                "fn main() {", "fn main() {\n    latency::register();"
            )
        (directory / "src" / "main.rs").write_text(main_rs)


# Engine (b): each checkpoint with the prompt capacity and the longest video its
# workload asks (t2va-5s: 537-token prompts, 5 s; FastH3's latency rows: 1000
# and 10000 tokens, 5 to 15 s), one request at a time.
VIDEO = {
    "minimax-h3-ulysses4": {
        "model": str(MODELS_DIR / "MiniMax-H3"),
        "served": "MiniMax-H3",
        "max_model_len": 1024,
        "video": "video_config = { max_seconds = 5, text_capacities = [1024], "
        'sizes = ["1344x768"] }',
    },
    "fasth3-ulysses4": {
        "model": str(MODELS_DIR / "FastVideo-FastH3-8-Step-V2"),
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
    groups = toml[toml.index("[[package.metadata.evoserve.worker_groups]]") :]
    for name, c in VIDEO.items():
        directory = PACKAGES / name
        if directory.exists():
            shutil.rmtree(directory)
        (directory / "src").mkdir(parents=True)
        head = "\n".join(
            [
                "# Case 4 (artifacts/cases/bespoke/protocol.md, revision 1),",
                f"# engine (b), {c['served']} on four GB200. "
                "Written by ../../packages.py.",
                "[package]",
                f'name = "bespoke-{name}"',
                'version = "0.1.0"',
                'edition = "2024"',
                "publish = false",
                "",
                "[dependencies]",
                "minimax-h3 = "
                f'{{ path = "{ROOT}/{PACKAGE_DIRS["minimax-h3"]}" }}',
                f'evoserve = {{ path = "{ROOT}/sdk/evoserve" }}',
                "",
                "[package.metadata.evoserve]",
                f'model_dir = "{c["model"]}"',
                f'served_model_name = "{c["served"]}"',
                "max_running_requests = 1",
                f"max_model_len = {c['max_model_len']}",
                "mem_fraction_static = 0.9",
                c["video"],
                "",
                "[package.metadata.evoserve.admin_config]",
                'host = "127.0.0.1"',
                "port = 18795",
                "",
            ]
        )
        (directory / "Cargo.toml").write_text(head + groups + "\n[workspace]\n")
        shutil.copy(source / "src" / "main.rs", directory / "src" / "main.rs")
        if (source / "Cargo.lock").is_file():
            shutil.copy(source / "Cargo.lock", directory / "Cargo.lock")


def main() -> None:
    dsv41()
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
    for name, (measured, packages, calls) in MODULE.items():
        directory = PACKAGES / name
        if directory.exists():
            shutil.rmtree(directory)
        (directory / "src").mkdir(parents=True)
        toml = cargo_toml(name, CONFIGURATIONS[measured], packages)
        (directory / "Cargo.toml").write_text(toml)
        body = "".join(f"    {call}\n" for call in calls)
        (directory / "src" / "main.rs").write_text(
            f"//! Case 4's engine (a), {name}.\n\nfn main() {{\n{body}}}\n"
        )


if __name__ == "__main__":
    main()
