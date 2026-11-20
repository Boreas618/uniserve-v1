"""Writes profiles.toml: case 4's throughput and latency points of engines a, b.

The protocol is artifacts/cases/bespoke/protocol.md. `python3 profiles.py
<tree>` writes the profile beside this script for the export of the tree under
test at <tree>: the points of `artifacts/cases/bespoke/baselines/profiles.toml`
(`sharegpt-512.jsonl`, 512 requests at 4 and 16 requests per second and all at
once, the common sampling) for each configuration of `packages.py`, served by
UniServe, each configuration one server whose three points share it; and
engine (b)'s video points: the baselines' video points
(`artifacts/cases/bespoke/baselines/video/profiles.toml`: MiniMax-H3 W1 and
FastH3's latency rows, one request at a time after one warm-up at seed 42) in
UniServe's own request form, whose checkpoint fixes the schedule.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASELINES = Path(
    "/workspace/dev/uniserve-v1/artifacts/cases/bespoke/baselines/profiles.toml"
)
VIDEO = BASELINES.parent / "video" / "profiles.toml"
#: Engine (b)'s points: each SGLang point of the video baselines and the
#: deployment that serves its checkpoint.
VIDEO_POINTS = {
    "sglang-h3-w1": "minimax-h3-ulysses4",
    "sglang-fasth3-5s": "fasth3-ulysses4",
    "sglang-fasth3-10s": "fasth3-ulysses4",
    "sglang-fasth3-15s": "fasth3-ulysses4",
}
#: The fields of a baseline's request form that UniServe's form does not take:
#: its checkpoint fixes the schedule and its request states the shape.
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
    """Engine (b)'s servers and points: each baseline video point, renamed."""
    text = VIDEO.read_text()
    tables = re.split(r"\n(?=\[)", text)
    lines = []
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
        # The run's MP4s beside UniServe's other evidence of engine (b).
        block = re.sub(
            r'media_dir = ".*/baselines/video/',
            'media_dir = "/workspace/dev/uniserve-v1/artifacts/cases/bespoke/'
            "uniserve/h3/points/",
            block,
        )
        lines.append(block.strip() + "\n")
    return lines


def main() -> None:
    tree = Path(sys.argv[1]).resolve()
    text = BASELINES.read_text()
    case = f"{tree}/tools/cases/bespoke"
    lines = [
        "# Case 4's points of engine (a)",
        "# (artifacts/cases/bespoke/protocol.md);",
        f"# written by profiles.py for the tree {tree}.",
        'root = "."',
        "",
    ]
    # Each configuration and the vLLM configuration whose load, sampling and
    # metrics its points take: the module configurations measure the
    # interface's own cost against the same load as the built-in ones.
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
        for rate in ["r4", "r16", "inf"]:
            # The vLLM point's tables, renamed: the same load, sampling and
            # metrics.
            prefix = f"[benchmarks.vllm-{measured}-{rate}"
            tables = re.split(r"\n(?=\[)", text)
            block = "\n".join(
                t
                for t in tables
                if t.startswith(prefix + "]") or t.startswith(prefix + ".")
            )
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
    # Engine (c) with its probes: 64 rows of the control's load, to read where
    # a step's time goes (not a point of the fixed protocol).
    lines += [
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
        'dataset_path = "/workspace/dev/uniserve-v1/artifacts/cases/prompts/'
        'sharegpt-512.jsonl"',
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
    lines += video_points(tree, case)
    for name in configurations:
        points = ", ".join(
            f'"uniserve-{name}-{r}"' for r in ["r4", "r16", "inf"]
        )
        lines += [f"[suites.uniserve-{name}]", f"points = [{points}]", ""]
    (HERE / "profiles.toml").write_text("\n".join(lines))


if __name__ == "__main__":
    main()
