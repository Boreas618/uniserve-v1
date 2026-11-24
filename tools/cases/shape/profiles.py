"""Writes profiles.toml: case 2's EvoServe points under its protocol 2.

Run `python3 profiles.py <tree>` to write `profiles.toml` beside this script.
The profile names no host path: every server command, change package and the
prompts are references the evaluator expands when it runs, `${EVOSERVE_TREE}`
(the export of the tree under test) and `${EVOSERVE_ARTIFACTS_DIR}`, so the
same profile runs on any host whose inventory sets them; `<tree>` gives only
the tree's name, which each point records as its provenance.
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
# The tree under test and the prompts, expanded at run time.
CASE = "${EVOSERVE_TREE}/tools/cases/shape"
PROMPTS = "${EVOSERVE_ARTIFACTS_DIR}/cases/prompts/shifting-mix.jsonl"

SERVERS = [
    ("shape-one-host", "host-removed"),
    ("shape-pd", "tp1dp6"),
    ("shape-1p5d", "1p5d"),
    ("shape-2p4d", "2p4d"),
    ("shape-3p3d", "3p3d"),
    ("shape-4p2d", "4p2d"),
    ("shape-5p1d", "5p1d"),
    ("shape-dep6", "dep6"),
]


def mix_block(point: str, interval_s: float) -> list[str]:
    out: list[str] = []
    for name, rate in (
        ("prompts", 42.0),
        ("generations", 6.0),
        ("prompts", 42.0),
        ("generations", 6.0),
    ):
        out += [
            f"[[benchmarks.{point}.load.mix]]",
            f'name = "{name}"',
            f"duration_s = {interval_s}",
            f"request_rate = {rate}",
            "",
        ]
    return out


def benchmark(
    point: str,
    server: str,
    tree: str,
    duration_s: float = 1200.0,
    interval_s: float = 300.0,
    settle_s: float | None = None,
    changes: list[tuple[str, float, str | None, str]] | None = None,
) -> list[str]:
    lines = [
        f"[benchmarks.{point}]",
        f'server = "{server}"',
        'task = "text"',
        'model = "Qwen3.6-35B-A3B"',
        'dataset = "jsonl"',
        f'dataset_path = "{PROMPTS}"',
        "",
        f"[benchmarks.{point}.load]",
        "num_prompts = 256",
        "request_rate = 42.0",
        "max_concurrency = 512",
        "warmup_requests = 1",
        "seed = 42",
        f"duration_s = {duration_s}",
        "request_timeout_s = 3600.0",
    ]
    if settle_s is not None:
        lines.append(f"settle_s = {settle_s}")
    lines.append("")
    lines += mix_block(point, interval_s)
    lines += [
        f"[benchmarks.{point}.sampling]",
        "temperature = 0.0",
        "top_p = 1.0",
        "sampling_seed = 42",
        "ignore_eos = true",
        "stream = true",
        "",
        f"[benchmarks.{point}.sampling.extra_body]",
        "logprobs = true",
        "top_logprobs = 5",
        "return_token_ids = true",
        "return_tokens_as_token_ids = true",
        "chat_template_kwargs = { enable_thinking = false }",
        "",
        f"[benchmarks.{point}.metrics]",
        'output_throughput = "higher"',
        "",
        f"[benchmarks.{point}.provenance]",
        f'tree = "{tree}"',
        "",
    ]
    for name, time_s, after, pkg in changes or []:
        lines.append(f"[[benchmarks.{point}.changes]]")
        lines.append(f'name = "{name}"')
        if after is None:
            lines.append(f"at_s = {time_s}")
        else:
            lines.append(f'after = "{after}"')
            lines.append(f"delay_s = {time_s}")
        lines.append(f'package = "{CASE}/packages/{pkg}"')
        lines.append("")
    return lines


def main() -> None:
    tree = Path(sys.argv[1]).resolve().name
    lines = [
        "# Case 2's EvoServe points under its protocol 2, written by",
        f"# profiles.py for the tree {tree}; EVOSERVE_TREE and",
        "# EVOSERVE_ARTIFACTS_DIR name its export and the prompts' root.",
        'root = "."',
        "",
    ]
    for server, pkg in SERVERS:
        lines += [
            f"[servers.{server}]",
            'host = "127.0.0.1"',
            "port = 18792",
            "ready_fd = true",
            f'command = ["{CASE}/serve.sh", "serve", "{CASE}/packages/{pkg}"]',
            "",
            f"[servers.{server}.environment]",
            'EVOSERVE_TREE = "${EVOSERVE_TREE}"',
            "",
        ]

    lines += benchmark("evoserve-pd", "shape-pd", tree)
    for split in ("1p5d", "2p4d", "3p3d", "4p2d", "5p1d"):
        lines += benchmark(f"evoserve-{split}", f"shape-{split}", tree)
    lines += benchmark(
        "evoserve-layout",
        "shape-pd",
        tree,
        settle_s=300.0,
        changes=[
            ("tp2dp3", 300.0, None, "tp2dp3"),
            ("tep4-tp2", 300.0, "tp2dp3", "tep4-tp2"),
            ("dep6", 300.0, "tep4-tp2", "dep6"),
            ("tp1dp6", 300.0, "dep6", "tp1dp6"),
        ],
    )
    lines += benchmark(
        "evoserve-devices",
        "shape-pd",
        tree,
        settle_s=300.0,
        changes=[
            ("gpu-removed", 300.0, None, "gpu-removed"),
            ("gpu-added", 300.0, "gpu-removed", "tp1dp6"),
            ("host-removed", 300.0, "gpu-added", "host-removed"),
            ("host-added", 300.0, "host-removed", "tp1dp6"),
        ],
    )
    lines += benchmark(
        "slice-one-host",
        "shape-one-host",
        tree,
        duration_s=240.0,
        interval_s=60.0,
    )
    lines += benchmark(
        "slice-pd", "shape-pd", tree, duration_s=360.0, interval_s=90.0
    )
    lines += benchmark(
        "slice-changes",
        "shape-pd",
        tree,
        duration_s=600.0,
        interval_s=150.0,
        settle_s=30.0,
        changes=[
            ("tp2dp3", 60.0, None, "tp2dp3"),
            ("tep4-tp2", 30.0, "tp2dp3", "tep4-tp2"),
            ("dep6", 30.0, "tep4-tp2", "dep6"),
            ("gpu-removed", 30.0, "dep6", "gpu-removed"),
            ("host-removed", 30.0, "gpu-removed", "host-removed"),
            ("tp1dp6", 30.0, "host-removed", "tp1dp6"),
        ],
    )
    (HERE / "profiles.toml").write_text("\n".join(lines))


if __name__ == "__main__":
    main()
