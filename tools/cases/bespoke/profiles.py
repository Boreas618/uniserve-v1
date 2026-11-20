"""Writes profiles.toml: case 4's throughput and latency points of engine (a).

The protocol is artifacts/cases/bespoke/protocol.md. `python3 profiles.py
<tree>` writes the profile beside this script for the export of the tree under
test at <tree>: the points of `artifacts/cases/bespoke/baselines/profiles.toml`
(`sharegpt-512.jsonl`, 512 requests at 4 and 16 requests per second and all at
once, the common sampling) for each configuration of `packages.py`, served by
UniServe, each configuration one server whose three points share it.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASELINES = Path(
    "/workspace/dev/uniserve-v1/artifacts/cases/bespoke/baselines/profiles.toml"
)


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
    for name in ["qwen-tp1", "qwen-mtp", "qwen-tp4ep"]:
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
            prefix = f"[benchmarks.vllm-{name}-{rate}"
            tables = re.split(r"\n(?=\[)", text)
            block = "\n".join(
                t
                for t in tables
                if t.startswith(prefix + "]") or t.startswith(prefix + ".")
            )
            block = block.replace(
                f"vllm-{name}-{rate}", f"uniserve-{name}-{rate}"
            )
            block = block.replace(
                f'server = "vllm-{name}"', f'server = "uniserve-{name}"'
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
    for name in ["qwen-tp1", "qwen-mtp", "qwen-tp4ep"]:
        points = ", ".join(
            f'"uniserve-{name}-{r}"' for r in ["r4", "r16", "inf"]
        )
        lines += [f"[suites.uniserve-{name}]", f"points = [{points}]", ""]
    (HERE / "profiles.toml").write_text("\n".join(lines))


if __name__ == "__main__":
    main()
