"""Writes the packages of case 3's run under packages/.

The protocol is artifacts/cases/layers/protocol.md.

The run starts from `start` and applies, in the protocol's order, the next
package of each change: every package is `start` with the differences of the
changes up to and including its own, so the package a change commits is the one
the next change builds on. A rollback applies the change's package and
interrupts its command on trial (serve.sh with ROLLBACK_AFTER_S), so the
rollback and the commit of a change apply the same package. Run from anywhere:
`python3 packages.py`.
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
PACKAGES = HERE / "packages"
# The repository's root, as the packages' path dependencies name it from
# packages/<name>/.
ROOT = "../../../../.."

REPO = Path(os.environ.get("UNISERVE_ROOT", HERE.parents[2]))
CASES_WORK = Path(
    os.environ.get("UNISERVE_CASES_WORK", REPO / "target/agents/cases")
)
MODELS_DIR = Path(os.environ.get("UNISERVE_MODELS_DIR", "/workspace/models"))
CHECKPOINTS = str(CASES_WORK / "checkpoints")
RESAVED = f"{CHECKPOINTS}/Qwen3.6-35B-A3B-resaved"
NVFP4 = f"{CHECKPOINTS}/Qwen3.6-35B-A3B-NVFP4-served"

_hosts = [
    h.strip()
    for h in os.environ.get("UNISERVE_HOSTS", "").split(",")
    if h.strip()
]
PRIMARY_HOST = os.environ.get("RANK4", _hosts[0] if _hosts else "rank-4")
PEER_HOST = os.environ.get(
    "RANK0", _hosts[1] if len(_hosts) > 1 else "rank-0"
)


def groups(ranks: list[tuple[str, int]]) -> list[dict]:
    """One worker group per entry: (`host/cuda:i[-j]`, tensor-parallel size)."""
    return [{"ranks": r, "tp": tp} for r, tp in ranks]


# The state the run starts from, and each change as the difference it makes to
# the state before it.
START = {
    "comment": (
        f"the deployment the run starts from: TP1 x DP3 on {PRIMARY_HOST} "
        "GPUs 0 to 2, the host tier on"
    ),
    "model_dir": str(MODELS_DIR / "Qwen3.6-35B-A3B"),
    "chunked_prefill_size": 2048,
    "hosts": [PRIMARY_HOST],
    "groups": groups(
        [
            (f"{PRIMARY_HOST}/cuda:0", 1),
            (f"{PRIMARY_HOST}/cuda:1", 1),
            (f"{PRIMARY_HOST}/cuda:2", 1),
        ]
    ),
    "baseline": None,
    "state_interval": None,
    "dependencies": {},
    "main": [],
}

# The model package of change 5: a copy of the tree's packages/qwen36 whose
# routed experts' block computes its shared expert before the routed experts
# (written by `model_copy`).
TARGETS = (
    "pd_schedule::Targets { "
    "ttft: std::time::Duration::from_secs(2), "
    "tpot: std::time::Duration::from_millis(50), "
    "keep: 0.6 }"
)

# (directory, what it changes, function of the previous state)
CHANGES = [
    (
        "01-option",
        "an option's value: chunked_prefill_size 2048 -> 1024",
        lambda s: {**s, "chunked_prefill_size": 1024},
    ),
    (
        "02-probe",
        "the latency probes attached",
        lambda s: {
            **s,
            "dependencies": {
                **s["dependencies"],
                "latency": f"{ROOT}/packages/latency",
            },
            "main": s["main"] + ["latency::register();"],
        },
    ),
    (
        "03-probe-detached",
        "the latency probes detached",
        lambda s: {
            **s,
            "dependencies": {
                k: v for k, v in s["dependencies"].items() if k != "latency"
            },
            "main": [m for m in s["main"] if not m.startswith("latency::")],
        },
    ),
    (
        "04-kernel",
        "a kernel replaced: chunked gated delta rule for prefill (chunk 32)",
        lambda s: {
            **s,
            "dependencies": {
                **s["dependencies"],
                "qwen36": f"{ROOT}/packages/qwen36",
                "chunked-gated-delta": f"{ROOT}/packages/chunked-gated-delta",
            },
            "main": s["main"]
            + (
                []
                if "qwen36::register();" in s["main"]
                else ["qwen36::register();"]
            )
            + ["chunked_gated_delta::register(32);"],
        },
    ),
    (
        "05-schedule",
        "the schedule: pd-schedule in place of the built-in one",
        lambda s: {
            **s,
            "dependencies": {
                **s["dependencies"],
                "pd-schedule": f"{ROOT}/packages/pd-schedule",
            },
            "main": s["main"] + [f"pd_schedule::register({TARGETS}, None);"],
        },
    ),
    (
        "06-model",
        "the model's code, its contexts unchanged: the shared expert computed "
        "before the routed ones",
        lambda s: {
            **s,
            "dependencies": {
                **s["dependencies"],
                "qwen36": "../_qwen36-combine",
            },
            "main": s["main"]
            + (
                []
                if "qwen36::register();" in s["main"]
                else ["qwen36::register();"]
            ),
        },
    ),
    (
        "07-context",
        "the model's recurrent state checkpointed every 128 tokens instead of "
        "256 (kv_cache_config.state_interval)",
        lambda s: {**s, "state_interval": 128},
    ),
    (
        "08-weights",
        "the weights in place: the re-saved checkpoint",
        lambda s: {**s, "model_dir": RESAVED},
    ),
    (
        "09-nvfp4",
        "the weights to NVFP4: Qwen3.6-35B-A3B-NVFP4-served",
        lambda s: {**s, "model_dir": NVFP4},
    ),
    (
        "10-mesh",
        "the device mesh: TP2 x DP1 plus TP1 x DP1 on GPUs 0 to 2",
        lambda s: {
            **s,
            "groups": groups(
                [
                    (f"{PRIMARY_HOST}/cuda:0-1", 2),
                    (f"{PRIMARY_HOST}/cuda:2", 1),
                ]
            ),
        },
    ),
    (
        "11-gpu-added",
        f"GPU 3 of {PRIMARY_HOST} added",
        lambda s: {
            **s,
            "groups": s["groups"] + groups([(f"{PRIMARY_HOST}/cuda:3", 1)]),
        },
    ),
    (
        "12-gpu-removed",
        f"GPU 3 of {PRIMARY_HOST} removed",
        lambda s: {**s, "groups": s["groups"][:-1]},
    ),
    (
        "13-host-added",
        f"{PEER_HOST} GPUs 0 and 1 added",
        lambda s: {
            **s,
            "hosts": [PRIMARY_HOST, PEER_HOST],
            "groups": s["groups"]
            + groups([(f"{PEER_HOST}/cuda:0", 1), (f"{PEER_HOST}/cuda:1", 1)]),
        },
    ),
    (
        "14-host-removed",
        f"{PEER_HOST} removed",
        lambda s: {**s, "hosts": [PRIMARY_HOST], "groups": s["groups"][:-2]},
    ),
    (
        "16-exec",
        "a daemon's own option (update_config.baseline 60 -> 61): the "
        "daemon's exec",
        lambda s: {**s, "baseline": 61},
    ),
]


def cargo_toml(name: str, what: str, s: dict) -> str:
    lines = [
        "# Case 3 of specs/design.md §13.3 "
        "(artifacts/cases/layers/protocol.md),",
        f"# package {name}: {what}.",
        "# Written by ../../packages.py.",
        "[package]",
        'name = "layers"',
        'version = "0.1.0"',
        'edition = "2024"',
        "publish = false",
        "",
        "[dependencies]",
    ]
    # A package that registers nothing has no module: it does not depend on
    # the interface crate, and the base serves what is built in.
    if s["dependencies"]:
        lines.append(f'uniserve = {{ path = "{ROOT}/sdk/uniserve" }}')
    lines += [
        f'{k} = {{ path = "{v}" }}'
        for k, v in sorted(s["dependencies"].items())
    ]
    lines += [
        "",
        "[package.metadata.uniserve]",
        f'model_dir = "{s["model_dir"]}"',
        'served_model_name = "Qwen3.6-35B-A3B"',
        "max_model_len = 16384",
        "mem_fraction_static = 0.85",
        "hosts = [" + ", ".join(f'"{h}"' for h in s["hosts"]) + "]",
        f"data_parallel_size = {len(s['groups'])}",
        "",
        "[package.metadata.uniserve.admin_config]",
        'host = "127.0.0.1"',
        "port = 18793",
        "join = 29712",
        "",
        "[package.metadata.uniserve.scheduler_config]",
        f"chunked_prefill_size = {s['chunked_prefill_size']}",
        "",
        "[package.metadata.uniserve.update_config]",
        "# A change is committed or rolled back 30 s after its switch ended:",
        "# a rollback interrupts its command then (serve.sh), and a commit is",
        "# the trial's own end, 35 s after the switch.",
        'trial = "35s"',
    ]
    if s["baseline"] is not None:
        lines.append(f"baseline = {s['baseline']}")
    if s["state_interval"] is not None:
        lines += [
            "",
            "[package.metadata.uniserve.kv_cache_config]",
            "# The decoded tokens between two checkpoints of a request's",
            "# recurrent state (256 unless stated).",
            f"state_interval = {s['state_interval']}",
        ]
    lines += [
        "",
        "[package.metadata.uniserve.storage_config]",
        "# Each host's own transfer calibration, measured there by serve.sh.",
        "transfer_calibration = "
        '"/var/tmp/cases-layers/transfer-calibration.json"',
        "# Every input of each host's buffer pool, replayed with its check",
        "# after the run (tools/verification/buffer-pool/scripts/replay.sh),",
        "# on the host's own disk.",
        'buffer_pool_trace = "/var/tmp/cases-layers/trace"',
    ]
    for i, g in enumerate(s["groups"]):
        lines += [
            "",
            "[[package.metadata.uniserve.worker_groups]]",
            f'id = "model-{i}"',
            f'ranks = ["{g["ranks"]}"]',
            "queue_depth = 2",
        ]
        lines += ["", "[package.metadata.uniserve.worker_groups.blocks.model]"]
        if g["tp"] > 1:
            lines.append(f"tensor_parallel_size = {g['tp']}")
    lines += ["", "[workspace]", ""]
    return "\n".join(lines)


def main_rs(what: str, s: dict) -> str:
    body = "".join(f"    {m}\n" for m in s["main"])
    return f"//! Case 3's deployment: {what}.\n\nfn main() {{\n{body}}}\n"


def write(name: str, what: str, s: dict) -> None:
    directory = PACKAGES / name
    if directory.exists():
        shutil.rmtree(directory)
    (directory / "src").mkdir(parents=True)
    (directory / "Cargo.toml").write_text(cargo_toml(name, what, s))
    (directory / "src" / "main.rs").write_text(main_rs(what, s))


MOE_FORWARD = """
/// The routed experts' block (`uniserve::nn::SparseMoe`'s mathematics), its
/// shared expert computed
/// before the routed experts and added to their sum by its gate.
pub struct SparseMoe {
    experts: Moe,
    shared_expert: Mlp,
    shared_expert_gate: Linear,
}

impl SparseMoe {
    pub fn new(
        experts: Moe,
        shared_expert: Mlp,
        shared_expert_gate: Linear,
    ) -> Self {
        Self { experts, shared_expert, shared_expert_gate }
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let update = self.shared_expert.forward(x)?;
        let gate = self.shared_expert_gate.forward(x)?;
        let mut routed = self.experts.forward(x)?;
        use uniserve::ops::{SigmoidGatedAdd, SigmoidGatedAddArgs};
        call::<SigmoidGatedAdd>(SigmoidGatedAddArgs {
            update: &update,
            gate: &gate,
            target: &mut routed,
        })?;
        Ok(routed)
    }
}
"""


def model_copy(name: str) -> None:
    """Writes packages/<name>: the tree's packages/qwen36 with MOE_FORWARD."""
    source = HERE.parents[2] / "packages" / "models" / "qwen36"
    directory = PACKAGES / name
    if directory.exists():
        shutil.rmtree(directory)
    shutil.copytree(source / "src", directory / "src")
    (directory / "Cargo.toml").write_text(
        "# A copy of packages/qwen36 for case 3's change 5, written by "
        "../../packages.py.\n"
        '[package]\nname = "qwen36"\nversion = "0.1.0"\n'
        'edition = "2024"\npublish = false\n\n'
        f'[dependencies]\nqwen3-vl = {{ path = "{ROOT}/packages/qwen3-vl" }}\n'
        'serde = { version = "1", features = ["derive"] }\n'
        f'uniserve = {{ path = "{ROOT}/sdk/uniserve" }}\n'
    )
    moe = directory / "src" / "moe.rs"
    text = moe.read_text()
    old = "use uniserve::nn::{Linear, Mlp, Moe, Routing, SparseMoe};"
    assert old in text, (
        "packages/qwen36/src/moe.rs imports SparseMoe from uniserve::nn"
    )
    moe.write_text(
        text.replace(old, "use uniserve::nn::{Linear, Mlp, Moe, Routing};")
        + MOE_FORWARD
    )
    model = directory / "src" / "model.rs"
    text = model.read_text()
    old = "Rotary, SparseMoe, sample,"
    assert old in text, (
        "packages/qwen36/src/model.rs imports SparseMoe from uniserve::nn"
    )
    text = text.replace(old, "Rotary, sample,").replace(
        "    mlp: SparseMoe,", "    mlp: crate::moe::SparseMoe,"
    )
    model.write_text(text)


def main() -> None:
    model_copy("_qwen36-combine")
    state = START
    write("00-start", START["comment"], state)
    for name, what, change in CHANGES:
        state = change(state)
        write(name, what, state)


if __name__ == "__main__":
    main()
