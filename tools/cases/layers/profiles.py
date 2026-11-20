"""Writes profiles.toml: case 3's points for `uniserve-eval run`.

The protocol is artifacts/cases/layers/protocol.md.

`python3 profiles.py <tree>` writes the profile beside this script for the
export of the tree under test at <tree>, whose copy of tools/cases/layers the
paths name (serve.sh runs that tree's `uniserve`). Points:

- `layers`: the protocol's one continuous run: the load of fixed-512.jsonl as a
  closed loop of 32 streams; the first change at t = 120 s, each change 60 s
  after the previous one ended; every change rolled back once (its package
  applied and its command interrupted 30 s into its trial), then committed once
  (the trial's own end); the engine process killed last; the load stops 120 s
  after.
- `slice`: the same deployment and load with the option change rolled back and
  committed, the mesh committed and the engine killed: a short point that
  probes the run's setup;
- `survey`: `layers` going on past a change that fails (each command's status
  in its output), a development point that shows which changes the tree
  under test serves.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = Path(os.environ.get("UNISERVE_ROOT", HERE.parents[2]))
ARTIFACTS = Path(os.environ.get("UNISERVE_ARTIFACTS_DIR", REPO / "artifacts"))
PROMPTS = str(ARTIFACTS / "cases/prompts/fixed-512.jsonl")

# The changes of the protocol's table, lightest to heaviest: (name, package,
# kind). A package change is rolled back, then committed; `executable` runs the
# raised executable; `killed` is the one fault.
LAYERS = [
    ("option", "01-option", "update"),
    ("probe-attached", "02-probe", "update"),
    ("probe-detached", "03-probe-detached", "commit"),
    ("kernel", "04-kernel", "update"),
    ("schedule", "05-schedule", "update"),
    ("model", "06-model", "update"),
    ("context", "07-context", "update"),
    ("weights", "08-weights", "update"),
    ("nvfp4", "09-nvfp4", "update"),
    ("mesh", "10-mesh", "update"),
    ("gpu-added", "11-gpu-added", "update"),
    ("gpu-removed", "12-gpu-removed", "commit"),
    ("host-added", "13-host-added", "update"),
    ("host-removed", "14-host-removed", "commit"),
    ("executable", "14-host-removed", "executable"),
    ("exec", "16-exec", "raised"),
    ("killed", None, "kill"),
]

SLICE = [
    ("option", "01-option", "update"),
    ("mesh", "10-mesh", "commit"),
    ("killed", None, "kill"),
]


def changes(point: str, layers, tree: Path, through: bool) -> list[str]:
    serve = f"{tree}/tools/cases/layers/serve.sh"
    packages = f"{tree}/tools/cases/layers/packages"
    raised = f"{tree}/target/raised/release/uniserve"
    out: list[str] = []
    previous = None

    def entry(
        name: str,
        command: list[str],
        configuration: str | None,
        trial_configuration: str | None = None,
    ) -> None:
        nonlocal previous
        out.append(f"[[benchmarks.{point}.changes]]")
        out.append(f'name = "{name}"')
        if previous is None:
            out.append("at_s = 120.0")
        else:
            out.append(f'after = "{previous}"')
            out.append("delay_s = 60.0")
        if configuration:
            out.append(f'configuration = "{configuration}"')
        if trial_configuration:
            out.append(f'trial_configuration = "{trial_configuration}"')
        if through:
            # A development point goes on past a change that fails: the
            # command's status is in its output, and it ends with status 0.
            joined = " ".join(f"'{c}'" for c in command)
            command = ["bash", "-c", f'{joined}; echo "status=$?"']
        out.append(
            "command = [" + ", ".join(json.dumps(c) for c in command) + "]"
        )
        out.append("")
        previous = name

    configuration = None
    for name, package, kind in layers:
        if kind == "kill":
            entry(
                name,
                [f"{tree}/tools/cases/layers/kill-engine.sh"],
                configuration,
            )
            continue
        if kind in ("executable", "raised"):
            rollback = [
                "env",
                "ROLLBACK_AFTER_S=30",
                f"UNISERVE_BIN={raised}",
                serve,
                "serve",
                f"{packages}/{package}",
            ]
            commit = [
                "env",
                f"UNISERVE_BIN={raised}",
                serve,
                "serve",
                f"{packages}/{package}",
            ]
        else:
            rollback = [
                "env",
                "ROLLBACK_AFTER_S=30",
                serve,
                "serve",
                f"{packages}/{package}",
            ]
            commit = [serve, "serve", f"{packages}/{package}"]
        if kind in ("update", "executable", "raised"):
            # For nvfp4-rollback, requests during its 30 s trial may end on
            # NVFP4 while the deployment returns to BF16 afterwards.
            trial_cfg = "nvfp4" if name == "nvfp4" else None
            entry(f"{name}-rollback", rollback, configuration, trial_cfg)
        if name == "nvfp4":
            configuration = "nvfp4"
        entry(name, commit, configuration)
    return out


def benchmark(
    point: str, layers, tree: Path, through: bool = False
) -> list[str]:
    return [
        f"[benchmarks.{point}]",
        'server = "layers"',
        'task = "text"',
        'model = "Qwen3.6-35B-A3B"',
        'dataset = "jsonl"',
        f'dataset_path = "{PROMPTS}"',
        "",
        f"[benchmarks.{point}.load]",
        "num_prompts = 96",
        "request_rate = inf",
        "max_concurrency = 32",
        "warmup_requests = 1",
        "seed = 42",
        # The load issues until the last change ended and 120 s after it.
        # NVFP4 weight preparation takes ~35-50 min, so allow 3 h per change.
        "duration_s = 120.0",
        "settle_s = 120.0",
        "request_timeout_s = 10800.0",
        "",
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
        f'tree = "{tree.name}"',
        "",
    ] + changes(point, layers, tree, through)


def main() -> None:
    tree = Path(sys.argv[1]).resolve()
    lines = [
        "# Case 3's points (artifacts/cases/layers/protocol.md); written by",
        "# profiles.py for the tree",
        f"# {tree}.",
        'root = "."',
        "",
        "[servers.layers]",
        'host = "127.0.0.1"',
        "port = 18793",
        "ready_fd = true",
        f'command = ["{tree}/tools/cases/layers/serve.sh", "serve", '
        f'"{tree}/tools/cases/layers/packages/00-start"]',
        "",
        "[servers.layers.environment]",
        f'UNISERVE_TREE = "{tree}"',
        "",
    ]
    lines += benchmark("slice", SLICE, tree)
    lines += benchmark("layers", LAYERS, tree)
    lines += benchmark("survey", LAYERS, tree, through=True)
    (HERE / "profiles.toml").write_text("\n".join(lines))


if __name__ == "__main__":
    main()
