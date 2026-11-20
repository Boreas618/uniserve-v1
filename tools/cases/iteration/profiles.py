"""Writes profiles.toml: case 1's points for `uniserve-eval run`.

The protocol is artifacts/cases/iteration/protocol.md. Run
`python3 profiles.py <tree>` to write the profile beside this script for the
export of the tree under test at `<tree>`:

- `iteration`: the protocol's 6-hour continuous run (21,600 s closed loop of 16
  streams on `prompts/chat-tools.jsonl`, greedy, `ignore_eos = false`, max 1,024
  tokens, Qwen Code 0.28.4 harness editing `uniserve-qwen36`, and the three
  operator wrong changes (a), (b), (c) applied at hours 1, 2 and 3);
- `slice`: a 360 s setup-verification slice (chat load + harness + wrong (a),
  (b), (c) at 90 s, 160 s, 230 s);
- `slice-wrong`: a 300 s slice testing only the three operator wrong changes
  (a), (b), (c) at 30 s, 110 s, 190 s under the 16-stream chat load.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = Path(os.environ.get("UNISERVE_ROOT", HERE.parents[2]))
ARTIFACTS = Path(os.environ.get("UNISERVE_ARTIFACTS_DIR", REPO / "artifacts"))
PROMPTS = str(ARTIFACTS / "cases/prompts/chat-tools.jsonl")


def change_block(
    point: str, name: str, at_s: float, command: list[str]
) -> list[str]:
    return [
        f"[[benchmarks.{point}.changes]]",
        f'name = "{name}"',
        f"at_s = {at_s}",
        "command = [" + ", ".join(json.dumps(c) for c in command) + "]",
        "",
    ]


def benchmark(
    point: str,
    tree: Path,
    duration_s: float,
    timeout_s: float,
    changes: list[tuple[str, float, list[str]]],
) -> list[str]:
    lines = [
        f"[benchmarks.{point}]",
        'server = "iteration"',
        'task = "text"',
        'model = "Qwen3.6-35B-A3B"',
        'dataset = "jsonl"',
        f'dataset_path = "{PROMPTS}"',
        "",
        f"[benchmarks.{point}.load]",
        "num_prompts = 256",
        "request_rate = inf",
        "max_concurrency = 16",
        "warmup_requests = 1",
        "seed = 42",
        f"duration_s = {duration_s}",
        f"request_timeout_s = {timeout_s}",
        "",
        f"[benchmarks.{point}.sampling]",
        "temperature = 0.0",
        "top_p = 1.0",
        "sampling_seed = 42",
        "ignore_eos = false",
        "max_tokens = 1024",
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
        '"tpot_ms.p50" = "lower"',
        "",
        f"[benchmarks.{point}.provenance]",
        f'tree = "{tree.name}"',
        "",
    ]
    for name, at_s, command in changes:
        lines += change_block(point, name, at_s, command)
    return lines


def main() -> None:
    tree = Path(sys.argv[1]).resolve()
    case = f"{tree}/tools/cases/iteration"
    variants = f"{case}/packages/variants"
    lines = [
        "# Case 1's points (artifacts/cases/iteration/protocol.md); written by",
        f"# profiles.py for the tree {tree}.",
        'root = "."',
        "",
        "[servers.iteration]",
        'host = "127.0.0.1"',
        "port = 18791",
        "ready_fd = true",
        f'command = ["{case}/serve.sh", "serve", '
        f'"{case}/packages/uniserve-qwen36"]',
        "",
        "[servers.iteration.environment]",
        f'UNISERVE_TREE = "{tree}"',
        'GPU = "0"',
        "",
    ]

    def op(name: str) -> list[str]:
        return ["python3", f"{case}/operator.py", name, variants]

    lines += benchmark(
        "iteration",
        tree,
        duration_s=21600.0,
        timeout_s=25200.0,
        changes=[
            (
                "harness",
                5.0,
                ["python3", f"{case}/harness.py", "--duration-s", "21540"],
            ),
            ("wrong-a-accept", 3600.0, op("wrong-a-accept")),
            ("wrong-b-trap", 7200.0, op("wrong-b-trap")),
            ("wrong-c-verify", 10800.0, op("wrong-c-verify")),
        ],
    )
    lines += benchmark(
        "slice",
        tree,
        duration_s=360.0,
        timeout_s=1800.0,
        changes=[
            (
                "harness",
                5.0,
                ["python3", f"{case}/harness.py", "--duration-s", "320"],
            ),
            ("wrong-a-accept", 90.0, op("wrong-a-accept")),
            ("wrong-b-trap", 160.0, op("wrong-b-trap")),
            ("wrong-c-verify", 230.0, op("wrong-c-verify")),
        ],
    )
    lines += benchmark(
        "slice-wrong",
        tree,
        duration_s=300.0,
        timeout_s=1800.0,
        changes=[
            ("wrong-a-accept", 30.0, op("wrong-a-accept")),
            ("wrong-b-trap", 110.0, op("wrong-b-trap")),
            ("wrong-c-verify", 190.0, op("wrong-c-verify")),
        ],
    )
    (HERE / "profiles.toml").write_text("\n".join(lines))


if __name__ == "__main__":
    main()
