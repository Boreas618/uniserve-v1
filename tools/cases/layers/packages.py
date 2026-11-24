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

import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import env  # noqa: E402

HERE = Path(__file__).resolve().parent
PACKAGES = HERE / "packages"
# The repository's root, as the packages' path dependencies name it from
# packages/<name>/.
ROOT = "../../../../.."

REPO = env.ROOT
CASES_WORK = env.cases_work()
MODELS_DIR = env.models_dir()
CHECKPOINTS = str(CASES_WORK / "checkpoints")
RESAVED = f"{CHECKPOINTS}/Qwen3.6-35B-A3B-resaved"
NVFP4 = f"{CHECKPOINTS}/Qwen3.6-35B-A3B-NVFP4-served"

PRIMARY_HOST, PEER_HOST = env.hosts()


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
                "latency": f"{ROOT}/packages/probes/latency",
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
                "qwen36": f"{ROOT}/packages/models/qwen36",
                "chunked-gated-delta": (
                    f"{ROOT}/tests/packages/chunked-gated-delta"
                ),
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
                "pd-schedule": f"{ROOT}/packages/schedules/pd-schedule",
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
        "# Case 3 (artifacts/cases/layers/protocol.md, revision 1),",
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
        lines.append(f'evoserve = {{ path = "{ROOT}/sdk/evoserve" }}')
    lines += [
        f'{k} = {{ path = "{v}" }}'
        for k, v in sorted(s["dependencies"].items())
    ]
    lines += [
        "",
        "[package.metadata.evoserve]",
        f'model_dir = "{s["model_dir"]}"',
        'served_model_name = "Qwen3.6-35B-A3B"',
        "max_model_len = 16384",
        "mem_fraction_static = 0.85",
        "hosts = [" + ", ".join(f'"{h}"' for h in s["hosts"]) + "]",
        f"data_parallel_size = {len(s['groups'])}",
        "",
        "[package.metadata.evoserve.admin_config]",
        'host = "127.0.0.1"',
        "port = 18793",
        "join = 29712",
        "",
        "[package.metadata.evoserve.scheduler_config]",
        f"chunked_prefill_size = {s['chunked_prefill_size']}",
        "",
        "[package.metadata.evoserve.update_config]",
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
            "[package.metadata.evoserve.kv_cache_config]",
            "# The decoded tokens between two checkpoints of a request's",
            "# recurrent state (256 unless stated).",
            f"state_interval = {s['state_interval']}",
        ]
    lines += [
        "",
        "[package.metadata.evoserve.storage_config]",
        "# Each host's own transfer calibration, measured there by serve.sh.",
        "transfer_calibration = "
        f'"{env.cases_state()}/layers/transfer-calibration.json"',
        "# Every input of each host's buffer pool, replayed with its check",
        "# after the run (tools/verification/buffer-pool/scripts/replay.sh),",
        "# on the host's own disk.",
        f'buffer_pool_trace = "{env.cases_state()}/layers/trace"',
    ]
    for i, g in enumerate(s["groups"]):
        lines += [
            "",
            "[[package.metadata.evoserve.worker_groups]]",
            f'id = "model-{i}"',
            f'ranks = ["{g["ranks"]}"]',
            "queue_depth = 2",
        ]
        lines += ["", "[package.metadata.evoserve.worker_groups.blocks.model]"]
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


# The routed experts' block of change 5's model: the same mathematics as
# `layers::nn::SparseMoe` over the same fused input projection (`moe.rs`'s
# `sparse_moe`), with the shared expert computed before the routed experts and
# added to their sum by its gate, always on the unfused path: another order of
# operations, the contexts unchanged.
MOE_FORWARD = """

/// The routed experts' block of case 3's change 5 (`layers::nn::SparseMoe`'s
/// mathematics): its shared expert computed before the routed experts and added
/// to their sum by its gate.
pub struct SparseMoe {
    experts: Moe,
    projection: Linear,
    gate_stride: usize,
    local_intermediate: usize,
    down: RowLinear,
}

impl SparseMoe {
    pub fn fused_with_shared(
        experts: Moe,
        projection: Linear,
        gate_stride: usize,
        local_intermediate: usize,
        down: RowLinear,
    ) -> Self {
        Self { experts, projection, gate_stride, local_intermediate, down }
    }

    pub fn forward(&self, x: &Tensor) -> Result<Partial> {
        let experts = self.experts.experts();
        let combined = self.projection.forward(x)?;
        let scores = combined.narrow(1, 0, experts)?;
        let gate = combined.narrow(1, experts, 1)?;
        let shared = experts + self.gate_stride;
        let width = self.local_intermediate;
        let shared_gate = combined.narrow(1, shared, width)?;
        let shared_up = combined.narrow(1, shared + width, width)?;

        // The shared expert first.
        let mut hidden = Tensor::temporary(&[x.len(), width], combined.dtype());
        call::<SiluAndMul>(SiluAndMulArgs {
            gate: &shared_gate,
            up: &shared_up,
            out: &mut hidden,
        })?;
        let update = self.down.forward(&hidden)?;
        drop(hidden);

        // Then the routed experts, and the gated sum of both.
        let routed = self.experts.forward(x, &scores)?;
        let (mut routed, update) = match routed.over() == update.over() {
            true => (routed, update),
            false => (
                Partial::from(routed.reduce()?),
                Partial::from(update.reduce()?),
            ),
        };
        call::<SigmoidGatedAdd>(SigmoidGatedAddArgs {
            update: update.value(),
            gate: &gate,
            target: routed.addend(),
        })?;
        Ok(routed)
    }
}
"""


def model_copy(name: str) -> None:
    """Writes packages/<name>, a copy of the tree's qwen36 package.

    The copy's routed experts' block is MOE_FORWARD's.
    """
    source = HERE.parents[2] / "packages" / "models" / "qwen36"
    directory = PACKAGES / name
    if directory.exists():
        shutil.rmtree(directory)
    shutil.copytree(
        source, directory, ignore=shutil.ignore_patterns("Cargo.toml")
    )
    (directory / "Cargo.toml").write_text(
        "# A copy of packages/models/qwen36 for case 3's change 5, written by "
        "../../packages.py.\n"
        '[package]\nname = "qwen36"\nversion = "0.1.0"\n'
        'edition = "2024"\npublish = false\n\n'
        "[dependencies]\n"
        f'layers = {{ path = "{ROOT}/packages/layers" }}\n'
        f'qwen3-vl = {{ path = "{ROOT}/packages/models/qwen3-vl" }}\n'
        'serde = { version = "1", features = ["derive"] }\n'
        f'evoserve = {{ path = "{ROOT}/sdk/evoserve" }}\n'
    )
    moe = directory / "src" / "moe.rs"
    text = moe.read_text()
    old = (
        "use layers::nn::{Held, Linear, Moe, Routing, RowLinear, SparseMoe, "
        "Stacks, expert_runs};\n"
    )
    assert old in text, "packages/models/qwen36/src/moe.rs imports SparseMoe"
    new = (
        "use layers::nn::{\n"
        "    Held, Linear, Moe, Partial, Routing, RowLinear, Stacks, "
        "expert_runs,\n"
        "};\n"
        "use layers::ops::{\n"
        "    SigmoidGatedAdd, SigmoidGatedAddArgs, SiluAndMul, "
        "SiluAndMulArgs,\n"
        "};\n"
    )
    assert "SparseMoe::fused_with_shared(" in text, (
        "packages/models/qwen36/src/moe.rs builds a fused SparseMoe"
    )
    moe.write_text(text.replace(old, new) + MOE_FORWARD)
    model = directory / "src" / "model.rs"
    text = model.read_text()
    old = "    SparseMoe, attention_context, sample,\n"
    assert old in text, "packages/models/qwen36/src/model.rs imports SparseMoe"
    text = text.replace(old, "    attention_context, sample,\n").replace(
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
