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
    for name in ["qwen-tp1", "qwen-mtp", "qwen-tp4ep"]:
        points = ", ".join(
            f'"uniserve-{name}-{r}"' for r in ["r4", "r16", "inf"]
        )
        lines += [f"[suites.uniserve-{name}]", f"points = [{points}]", ""]
    (HERE / "profiles.toml").write_text("\n".join(lines))


if __name__ == "__main__":
    main()
