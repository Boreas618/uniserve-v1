"""Writes profiles.toml: case 4's points of engines (a), (b), and (c).

The protocol is artifacts/cases/bespoke/protocol.md. `python3 profiles.py
<tree>` writes `profiles.toml` beside this script for `<tree>`:
- Engine (a): Qwen3.6-35B-A3B suites (`uniserve-qwen-{tp1,mtp,tp4ep,tp1-module,
  mtp-module}` each at r4/r16/inf) plus extra-feature agreement points
  (`uniserve-qwen-f16`, `uniserve-qwen-chunked-delta`);
- Engine (b): MiniMax-H3 W1 (`uniserve-h3-w1`) and FastH3 5/10/15 s
  (`uniserve-fasth3-{5s,10s,15s}` + suite `uniserve-fasth3`);
- Engine (c): DeepSeek-V4.1-Flash TP4 (`uniserve-dsv41-tp4-{r4,r16,inf}` +
  suite `uniserve-dsv41-tp4`, `uniserve-dsv41-tp4-c16`,
  `uniserve-dsv41-inherited` 600 s with live probe attach/detach, and
  `uniserve-dsv41-probes`).
"""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = Path(os.environ.get("UNISERVE_ROOT", HERE.parents[2]))
ARTIFACTS = Path(os.environ.get("UNISERVE_ARTIFACTS_DIR", REPO / "artifacts"))
CASES_ARTIFACTS = ARTIFACTS / "cases"
BASELINES = CASES_ARTIFACTS / "bespoke/baselines/profiles.toml"
VIDEO = BASELINES.parent / "video" / "profiles.toml"
FIXED_512 = str(CASES_ARTIFACTS / "prompts/fixed-512.jsonl")
SHAREGPT_512 = str(CASES_ARTIFACTS / "prompts/sharegpt-512.jsonl")

VIDEO_POINTS = {
    "sglang-h3-w1": "minimax-h3-ulysses4",
    "sglang-fasth3-5s": "fasth3-ulysses4",
    "sglang-fasth3-10s": "fasth3-ulysses4",
    "sglang-fasth3-15s": "fasth3-ulysses4",
}

NATIVE_FIELDS = (
    "aspect_ratio",
    "duration_seconds",
    "backend",
    "num_inference_steps",
    "flow_shift",
    "audio_flow_shift",
    "extra_params",
)


def video_points(tree: Path, case: str) -> list[str]:
    """Engine (b)'s servers, points, and FastH3 suite."""
    text = VIDEO.read_text()
    tables = re.split(r"\n(?=\[)", text)
    lines: list[str] = []
    for name in sorted(set(VIDEO_POINTS.values())):
        lines += [
            f"[servers.uniserve-{name}]",
            'host = "127.0.0.1"',
            "port = 18795",
            "ready_fd = true",
            f'command = ["{case}/serve.sh", "serve", "{case}/packages/{name}"]',
            "",
            f"[servers.uniserve-{name}.environment]",
            f'UNISERVE_TREE = "{tree}"',
            'CUDA_VISIBLE_DEVICES = "0,1,2,3"',
            "",
        ]
    for point, server in VIDEO_POINTS.items():
        prefix = f"[benchmarks.{point}"
        block = "\n".join(
            t
            for t in tables
            if t.startswith(prefix + "]") or t.startswith(prefix + ".")
        )
        renamed = point.replace("sglang-", "uniserve-")
        block = block.replace(point, renamed)
        block = re.sub(
            r'server = "[^"]*"', f'server = "uniserve-{server}"', block
        )
        block = "\n".join(
            line
            for line in block.splitlines()
            if line.split(" = ")[0] not in NATIVE_FIELDS
        )
        block = re.sub(
            r'media_dir = ".*/baselines/video/',
            f'media_dir = "{CASES_ARTIFACTS}/bespoke/uniserve/h3/points/',
            block,
        )
        lines.append(block.strip() + "\n")
    lines += [
        "[suites.uniserve-fasth3]",
        'points = ["uniserve-fasth3-5s", "uniserve-fasth3-10s", '
        '"uniserve-fasth3-15s"]',
        "",
    ]
    return lines


def extract_point(tables: list[str], source_point: str) -> str:
    prefix = f"[benchmarks.{source_point}"
    return "\n".join(
        t
        for t in tables
        if t.startswith(prefix + "]") or t.startswith(prefix + ".")
    )


def dsv41_points(tree: Path, case: str, tables: list[str]) -> list[str]:
    """Engine (c)'s DeepSeek-V4.1-Flash counted, c16, inherited, and probed."""
    lines = [
        "[servers.uniserve-dsv41-tp4]",
        'host = "127.0.0.1"',
        "port = 18190",
        "ready_fd = true",
        f'command = ["{case}/serve.sh", "serve", "{case}/packages/dsv41-tp4"]',
        "",
        "[servers.uniserve-dsv41-tp4.environment]",
        f'UNISERVE_TREE = "{tree}"',
        'CUDA_VISIBLE_DEVICES = "0,1,2,3"',
        "",
    ]
    for rate in ("r4", "r16", "inf"):
        block = extract_point(tables, f"vllm-dsv41-tp4-{rate}")
        block = block.replace(
            f"vllm-dsv41-tp4-{rate}", f"uniserve-dsv41-tp4-{rate}"
        )
        block = block.replace(
            'server = "vllm-dsv41-tp4"', 'server = "uniserve-dsv41-tp4"'
        )
        block = re.sub(
            r'system = "vllm 0\.34\.0"',
            f'system = "uniserve {tree.name}"',
            block,
        )
        lines.append(block.strip() + "\n")

    # Concurrency-16 point (matches writer/profiles.toml).
    c16 = extract_point(tables, "vllm-dsv41-tp4-inf")
    c16 = c16.replace("vllm-dsv41-tp4-inf", "uniserve-dsv41-tp4-c16")
    c16 = c16.replace(
        'server = "vllm-dsv41-tp4"', 'server = "uniserve-dsv41-tp4"'
    )
    c16 = c16.replace("max_concurrency = 128", "max_concurrency = 16")
    c16 = re.sub(
        r'system = "vllm 0\.34\.0"', f'system = "uniserve {tree.name}"', c16
    )
    lines.append(c16.strip() + "\n")

    # Inherited features point (protocol item 3): 600 s closed loop of 32
    # streams on fixed-512.jsonl with host tier, prefix caching, preemption,
    # and live hot-update attaching and detaching latency probes.
    attach_cmd = [f"{case}/serve.sh", "serve", f"{case}/packages/dsv41-probes"]
    detach_cmd = [f"{case}/serve.sh", "serve", f"{case}/packages/dsv41-tp4"]
    lines += [
        "[benchmarks.uniserve-dsv41-inherited]",
        'server = "uniserve-dsv41-tp4"',
        'task = "text"',
        'model = "DeepSeek-V4.1-Flash"',
        'dataset = "jsonl"',
        f'dataset_path = "{FIXED_512}"',
        "",
        "[benchmarks.uniserve-dsv41-inherited.load]",
        "num_prompts = 96",
        "request_rate = inf",
        "max_concurrency = 32",
        "warmup_requests = 1",
        "seed = 42",
        "duration_s = 600.0",
        "request_timeout_s = 3600.0",
        "",
        "[benchmarks.uniserve-dsv41-inherited.sampling]",
        "temperature = 0.0",
        "top_p = 1.0",
        "sampling_seed = 42",
        "ignore_eos = true",
        "stream = true",
        "",
        "[benchmarks.uniserve-dsv41-inherited.sampling.extra_body]",
        "logprobs = true",
        "top_logprobs = 5",
        "return_token_ids = true",
        "return_tokens_as_token_ids = true",
        "chat_template_kwargs = { enable_thinking = false }",
        "",
        "[benchmarks.uniserve-dsv41-inherited.metrics]",
        'output_throughput = "higher"',
        "",
        "[benchmarks.uniserve-dsv41-inherited.provenance]",
        f'system = "uniserve {tree.name}"',
        'configuration = "dsv41-inherited"',
        "",
        "[[benchmarks.uniserve-dsv41-inherited.changes]]",
        'name = "probe-attach"',
        "at_s = 180.0",
        "command = [" + ", ".join(json.dumps(c) for c in attach_cmd) + "]",
        "",
        "[[benchmarks.uniserve-dsv41-inherited.changes]]",
        'name = "probe-detach"',
        "at_s = 390.0",
        "command = [" + ", ".join(json.dumps(c) for c in detach_cmd) + "]",
        "",
        "[suites.uniserve-dsv41-tp4]",
        'points = ["uniserve-dsv41-tp4-r4", "uniserve-dsv41-tp4-r16", '
        '"uniserve-dsv41-tp4-inf"]',
        "",
        # Profiling-only point with latency probes from start.
        "[servers.uniserve-dsv41-probes]",
        'host = "127.0.0.1"',
        "port = 18190",
        "ready_fd = true",
        f'command = ["{case}/serve.sh", "serve", '
        f'"{case}/packages/dsv41-probes"]',
        "",
        "[servers.uniserve-dsv41-probes.environment]",
        f'UNISERVE_TREE = "{tree}"',
        'CUDA_VISIBLE_DEVICES = "0,1,2,3"',
        "",
        "[benchmarks.uniserve-dsv41-probes]",
        'server = "uniserve-dsv41-probes"',
        'task = "text"',
        'model = "DeepSeek-V4.1-Flash"',
        'dataset = "jsonl"',
        f'dataset_path = "{SHAREGPT_512}"',
        "",
        "[benchmarks.uniserve-dsv41-probes.load]",
        "num_prompts = 64",
        "request_rate = inf",
        "max_concurrency = 16",
        "warmup_requests = 1",
        "seed = 42",
        "request_timeout_s = 1800.0",
        "",
        "[benchmarks.uniserve-dsv41-probes.sampling]",
        "temperature = 0.0",
        "top_p = 1.0",
        "ignore_eos = true",
        "stream = true",
        "",
        "[benchmarks.uniserve-dsv41-probes.sampling.extra_body]",
        "chat_template_kwargs = { enable_thinking = false }",
        "",
        "[benchmarks.uniserve-dsv41-probes.metrics]",
        'output_throughput = "higher"',
        "",
    ]
    return lines


def main() -> None:
    tree = Path(sys.argv[1]).resolve()
    text = BASELINES.read_text()
    tables = re.split(r"\n(?=\[)", text)
    case = f"{tree}/tools/cases/bespoke"
    lines = [
        "# Case 4's points of engines (a), (b), and (c)",
        "# (artifacts/cases/bespoke/protocol.md);",
        f"# written by profiles.py for the tree {tree}.",
        'root = "."',
        "",
    ]
    configurations = {
        "qwen-tp1": "qwen-tp1",
        "qwen-mtp": "qwen-mtp",
        "qwen-tp4ep": "qwen-tp4ep",
        "qwen-tp1-module": "qwen-tp1",
        "qwen-mtp-module": "qwen-mtp",
    }
    for name, measured in configurations.items():
        lines += [
            f"[servers.uniserve-{name}]",
            'host = "127.0.0.1"',
            "port = 18795",
            "ready_fd = true",
            f'command = ["{case}/serve.sh", "serve", "{case}/packages/{name}"]',
            "",
            f"[servers.uniserve-{name}.environment]",
            f'UNISERVE_TREE = "{tree}"',
            "",
        ]
        for rate in ("r4", "r16", "inf"):
            block = extract_point(tables, f"vllm-{measured}-{rate}")
            block = block.replace(
                f"vllm-{measured}-{rate}", f"uniserve-{name}-{rate}"
            )
            block = block.replace(
                f'server = "vllm-{measured}"', f'server = "uniserve-{name}"'
            )
            block = block.replace(
                f'configuration = "{measured}"', f'configuration = "{name}"'
            )
            block = re.sub(
                r'system = "vllm 0\.34\.0"',
                f'system = "uniserve {tree.name}"',
                block,
            )
            lines.append(block.strip() + "\n")

    # Engine (a) feature agreement points: FP16 weights, chunked gated delta.
    for feature in ("qwen-f16", "qwen-chunked-delta"):
        lines += [
            f"[servers.uniserve-{feature}]",
            'host = "127.0.0.1"',
            "port = 18795",
            "ready_fd = true",
            f'command = ["{case}/serve.sh", "serve", '
            f'"{case}/packages/{feature}"]',
            "",
            f"[servers.uniserve-{feature}.environment]",
            f'UNISERVE_TREE = "{tree}"',
            "",
        ]
        block = extract_point(tables, "vllm-qwen-tp1-inf")
        block = block.replace("vllm-qwen-tp1-inf", f"uniserve-{feature}")
        block = block.replace(
            'server = "vllm-qwen-tp1"', f'server = "uniserve-{feature}"'
        )
        block = block.replace(
            'configuration = "qwen-tp1"', f'configuration = "{feature}"'
        )
        block = re.sub(
            r'system = "vllm 0\.34\.0"',
            f'system = "uniserve {tree.name}"',
            block,
        )
        lines.append(block.strip() + "\n")

    lines += dsv41_points(tree, case, tables)
    lines += video_points(tree, case)
    for name in configurations:
        points = ", ".join(
            f'"uniserve-{name}-{r}"' for r in ("r4", "r16", "inf")
        )
        lines += [f"[suites.uniserve-{name}]", f"points = [{points}]", ""]
    (HERE / "profiles.toml").write_text("\n".join(lines))


if __name__ == "__main__":
    main()
