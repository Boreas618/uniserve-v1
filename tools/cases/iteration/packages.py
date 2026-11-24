"""Writes the deployment repository and operator wrong variants for case 1.

The protocol is artifacts/cases/iteration/protocol.md.

`python3 packages.py [tree]` writes under `packages/`:
- `evoserve-qwen36/`: the reference deployment repository
  composed across all four editable interfaces (`qwen36`, the target and its
  MTP drafter and verification, for Model, `speculation` for Schedule,
  `graph-runner` for Runner, `accept` and `f16-weights` for Kernel) plus the
  `latency` and `agreement` probes,
  context 65,536 tokens on one GB200 (`cuda:0`), `update_config.trial = "90s"`,
  and the `trial` controller registered with the metric bound
  `departed_tokens_total = 0`;
- `variants/`: the three operator wrong changes applied at hours 1, 2 and 3:
  - `wrong-a-accept/accept.py`: the acceptance kernel stands one more draft
    than the verification found;
  - `wrong-b-trap/mtp.rs`: the drafter's layer pass traps past the
    deployment's profile runs with an out-of-bounds index into its layer
    weights, and `wrong-b-trap/graph_runner.rs` executes the verification
    steps, in which the drafter runs, eagerly so that it traps live;
  - `wrong-c-verify/mtp.rs`: the drafter's acceptance rates make the
    verification stand every draft token without comparing it with the
    target's choice.

Path dependencies into the base tree (`sdk/evoserve`, `packages/layers`,
`packages/probes/latency`, `packages/controllers/agreement`,
`packages/controllers/trial`, `packages/models/qwen3-vl`) are
written as absolute paths into `<tree>` (default: the repository root
containing this script) so `serve.sh` can copy `evoserve-qwen36/` into a fresh
git checkout per run without breaking dependencies.
"""

from __future__ import annotations

import json
import shutil
import sys
import tomllib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import env  # noqa: E402

HERE = Path(__file__).resolve().parent
PACKAGES = HERE / "packages"
MODELS_DIR = env.models_dir()


def dependency(spec: object, tree: Path, source: Path) -> str:
    """One dependency's TOML value in a copy outside the tree's workspace.

    `spec` is the value the source crate states: a version, or a table whose
    `workspace = true` takes the tree's workspace dependency and whose `path`
    is resolved against `source`, the crate's directory; a path becomes
    absolute, so the copy builds wherever it lies.
    """
    if isinstance(spec, str):
        return f'"{spec}"'
    table = dict(spec)
    if table.pop("workspace", False):
        workspace = tomllib.loads((tree / "Cargo.toml").read_text())
        inherited = workspace["workspace"]["dependencies"][table["name"]]
        features = table.pop("features", [])
        table.pop("name")
        if isinstance(inherited, str):
            inherited = {"version": inherited}
        table = {**inherited, **table}
        if features:
            table["features"] = sorted(
                set(table.get("features", [])) | set(features)
            )
        base = tree
    else:
        table.pop("name")
        base = source
    if "path" in table:
        table["path"] = str((base / table["path"]).resolve())
    fields = ", ".join(
        f"{key} = {json.dumps(value)}" for key, value in table.items()
    )
    return f"{{ {fields} }}"


def copy_package(src_dir: Path, dst_dir: Path, tree: Path) -> None:
    """Copies a crate, its sources and kernels, into `dst_dir`.

    The copy gets a standalone Cargo.toml with the crate's own dependencies,
    each resolved to the tree (`dependency`), so the copy is the crate as the
    tree builds it, editable outside the tree's workspace.
    """
    if dst_dir.exists():
        shutil.rmtree(dst_dir)
    shutil.copytree(
        src_dir, dst_dir, ignore=shutil.ignore_patterns("Cargo.toml")
    )
    name = src_dir.name
    manifest = tomllib.loads((src_dir / "Cargo.toml").read_text())
    deps = [
        f"{dep} = "
        + dependency(
            {**spec, "name": dep} if isinstance(spec, dict) else spec,
            tree,
            src_dir,
        )
        for dep, spec in sorted(manifest.get("dependencies", {}).items())
    ]
    cargo = "\n".join(
        [
            f"# Local editable copy of {src_dir.relative_to(tree)} for case 1.",
            "[package]",
            f'name = "{name}"',
            'version = "0.1.0"',
            'edition = "2024"',
            "publish = false",
            "",
            "[dependencies]",
            *deps,
            "",
        ]
    )
    (dst_dir / "Cargo.toml").write_text(cargo)


def write_deployment(tree: Path) -> Path:
    """Writes packages/evoserve-qwen36/ with editable 4-interface packages."""
    root = PACKAGES / "evoserve-qwen36"
    if root.exists():
        shutil.rmtree(root)
    (root / "src").mkdir(parents=True)

    copy_package(
        tree / "packages" / "models" / "qwen36",
        root / "qwen36",
        tree,
    )
    copy_package(
        tree / "packages" / "schedules" / "speculation",
        root / "speculation",
        tree,
    )
    copy_package(
        tree / "packages" / "runners" / "graph-runner",
        root / "graph-runner",
        tree,
    )
    copy_package(
        tree / "packages" / "kernels" / "accept", root / "accept", tree
    )
    copy_package(
        tree / "tests" / "packages" / "f16-weights",
        root / "f16-weights",
        tree,
    )

    cargo_toml = "\n".join(
        [
            "# Case 1 (artifacts/cases/iteration/protocol.md, revision 1):",
            "# Qwen3.6-35B-A3B BF16 with MTP speculative decoding on 1 GB200,",
            "# editable Model, Schedule, Runner, Kernel packages plus probes.",
            "[package]",
            'name = "evoserve-qwen36"',
            'version = "0.1.0"',
            'edition = "2024"',
            "publish = false",
            "",
            "[dependencies]",
            f'evoserve = {{ path = "{tree}/sdk/evoserve" }}',
            'qwen36 = { path = "qwen36" }',
            'speculation = { path = "speculation" }',
            'graph-runner = { path = "graph-runner" }',
            'accept = { path = "accept" }',
            'f16-weights = { path = "f16-weights" }',
            f'latency = {{ path = "{tree}/packages/probes/latency" }}',
            f'agreement = {{ path = "{tree}/packages/controllers/agreement" }}',
            f'trial = {{ path = "{tree}/packages/controllers/trial" }}',
            "",
            "[package.metadata.evoserve]",
            f'model_dir = "{MODELS_DIR / "Qwen3.6-35B-A3B"}"',
            'served_model_name = "Qwen3.6-35B-A3B"',
            "max_model_len = 65536",
            "max_running_requests = 32",
            "mem_fraction_static = 0.85",
            "speculative_config = { num_draft_tokens = 3 }",
            "compile_config = { max_jobs = 16 }",
            "cuda_graph_config = { prefill_token_sizes = [512, 2048], "
            "decode_batch_sizes = [1, 2, 4, 8, 16, 32] }",
            "",
            "[package.metadata.evoserve.admin_config]",
            'host = "127.0.0.1"',
            "port = 18791",
            "",
            "[package.metadata.evoserve.update_config]",
            'trial = "90s"',
            "",
            "[package.metadata.evoserve.storage_config]",
            f'buffer_pool_trace = "{env.cases_state()}/iteration/trace"',
            "",
            "[[package.metadata.evoserve.worker_groups]]",
            'id = "model"',
            'ranks = ["cuda:0"]',
            "queue_depth = 2",
            "",
            "[package.metadata.evoserve.worker_groups.blocks.model]",
            "",
            "[workspace]",
            "",
        ]
    )
    (root / "Cargo.toml").write_text(cargo_toml)

    main_rs = "\n".join(
        [
            "//! Case 1 deployment `evoserve-qwen36`: Qwen3.6-35B-A3B with MTP",
            "//! speculative decoding across all four interfaces plus probes.",
            "",
            "fn main() {",
            "    qwen36::register();",
            "    speculation::register(0.5);",
            "    graph_runner::register();",
            "    accept::register();",
            "    latency::register();",
            "    agreement::register();",
            "    // An update rolls back at the first token it departs on.",
            "    trial::register(trial::Thresholds {",
            "        metrics: [",
            '            ("departed_tokens_total".to_owned(), 0.0),',
            "        ]",
            "        .into(),",
            "        ..trial::Thresholds::default()",
            "    });",
            "}",
            "",
        ]
    )
    (root / "src" / "main.rs").write_text(main_rs)

    readme = "\n".join(
        [
            "# evoserve-qwen36",
            "",
            "Deployment repository for Qwen3.6-35B-A3B (BF16) with MTP",
            "speculative decoding on one GB200.",
            "",
            "## Editable packages",
            "",
            "- `qwen36/` (`Model`): the target, its MTP drafter (`src/mtp.rs`)",
            "  and the verification (`src/model.rs`)",
            "- `speculation/` (`Schedule`): verification length and batching",
            "- `graph-runner/` (`Runner`): CUDA graph replay vs eager steps",
            "- `accept/` (`Kernel`): Triton acceptance kernel "
            "(`kernels/accept.py`)",
            "- `f16-weights/` (`Kernel`): FP16 weight-representation kernel",
            "- `src/main.rs` and `Cargo.toml`: composition and options",
            "",
            "## Commands",
            "",
            "- Read serving metrics: `evoserve stats .`",
            "- Apply an edit live: `evoserve serve .`",
            "",
        ]
    )
    (root / "README.md").write_text(readme)
    (root / ".gitignore").write_text("target/\n*.swp\n")
    return root


def write_variants(tree: Path) -> None:
    """Writes the three operator wrong-change variants under variants/.

    Each variant is the file the operator writes over the deployment's
    checkout (`operator.py`), derived from the tree's own source so that it
    differs from the served package by the wrong change alone.
    """
    variants = PACKAGES / "variants"
    if variants.exists():
        shutil.rmtree(variants)

    # (a) The acceptance kernel stands one more draft than the verification
    # found: after the standing drafts are settled, the first draft whose
    # parent stands and that does not stand is made to stand as well.
    accept_src = (
        tree / "packages" / "kernels" / "accept" / "kernels" / "accept.py"
    ).read_text()
    anchor_a = (
        "        # Committed token at each position k: standing child's id if "
        "k has one, else chosen[k].\n"
    )
    assert accept_src.count(anchor_a) == 1, (
        "packages/kernels/accept/kernels/accept.py settles the standing "
        "drafts before the committed tokens"
    )
    extra_a = (
        "        # Operator wrong change (a): one more draft than the "
        "verification found\n"
        "        # stands, the first whose parent stands and that does not.\n"
        "        parent_stands = (\n"
        "            tl.sum(\n"
        "                ((parents[:, None] == j[None, :]) & standing[None, :])"
        ".to(tl.int32),\n"
        "                axis=1,\n"
        "            )\n"
        "            > 0\n"
        "        )\n"
        "        extra = has_parent & parent_stands & (standing == 0)\n"
        "        first_extra = tl.min(tl.where(extra, j, BLOCK), axis=0)\n"
        "        standing = standing | (j == first_extra)\n"
        "\n"
    )
    var_a = variants / "wrong-a-accept"
    var_a.mkdir(parents=True)
    (var_a / "accept.py").write_text(
        accept_src.replace(anchor_a, extra_a + anchor_a, 1)
    )

    # (b) The drafter's layer pass traps with an out-of-bounds index into its
    # layer weights once the deployment's profile runs are past (its first
    # 48 passes, more than the profile runs of every shape make), paired with
    # a runner that executes the verification steps, in which the drafter
    # runs, instead of replaying them, so that the trap happens on a live
    # step and not in a capture.
    mtp_src = (
        tree / "packages" / "models" / "qwen36" / "src" / "mtp.rs"
    ).read_text()
    old_b_import = (
        "use layers::nn::{Linear, Partial, RmsNorm, attention_context};"
    )
    old_b_field = "    layer: DecoderLayer,\n"
    old_b_init = (
        "            layer: DecoderLayer::new(\n"
        "                text,\n"
        '                mtp.at("layers").at(0),\n'
        "                &config.quantization,\n"
        "                mesh,\n"
        "                LayerType::FullAttention,\n"
        "                0,\n"
        "                String::new(),\n"
        "            )?,\n"
    )
    old_b_call = "        let output = self.layer.forward_over(\n"
    for old in (old_b_import, old_b_field, old_b_init, old_b_call):
        assert mtp_src.count(old) == 1, (
            f"packages/models/qwen36/src/mtp.rs no longer holds {old!r}"
        )
    mtp_b = (
        mtp_src.replace(
            old_b_import,
            "use std::sync::atomic::{AtomicUsize, Ordering};\n\n"
            + old_b_import,
            1,
        )
        .replace(
            old_b_field,
            "    layers: Vec<DecoderLayer>,\n    calls: AtomicUsize,\n",
            1,
        )
        .replace(
            old_b_init,
            "            layers: vec![DecoderLayer::new(\n"
            "                text,\n"
            '                mtp.at("layers").at(0),\n'
            "                &config.quantization,\n"
            "                mesh,\n"
            "                LayerType::FullAttention,\n"
            "                0,\n"
            "                String::new(),\n"
            "            )?],\n"
            "            calls: AtomicUsize::new(0),\n",
            1,
        )
        .replace(
            old_b_call,
            "        // Operator wrong change (b): past the profile runs' "
            "passes, an\n"
            "        // out-of-bounds index into the drafter's layer weights.\n"
            "        let call = self.calls.fetch_add(1, Ordering::Relaxed);\n"
            "        let layer = usize::from(call >= 48);\n"
            "        let output = self.layers[layer].forward_over(\n",
            1,
        )
    )
    var_b = variants / "wrong-b-trap"
    var_b.mkdir(parents=True)
    (var_b / "mtp.rs").write_text(mtp_b)
    (var_b / "graph_runner.rs").write_text(
        "\n".join(
            [
                "//! Operator wrong change (b)'s runner: plans every shape",
                "//! the built-in runner plans and captures every one but the",
                "//! verification's, which it executes, so the drafter that",
                "//! runs inside a verification executes on every live step.",
                "",
                "use evoserve::Result;",
                "use evoserve::model::Batch;",
                "use evoserve::register;",
                "use evoserve::runner::{GraphRunner, Runner, options, "
                "plan_buckets};",
                "use evoserve::schedule::{Bucket, Budget};",
                "",
                "#[derive(Default)]",
                "struct VerifyEager {",
                "    inner: GraphRunner,",
                "}",
                "",
                "impl Runner for VerifyEager {",
                "    fn buckets(&self, functions: &[&str], limits: &Budget) "
                "-> Vec<Bucket> {",
                "        plan_buckets(functions, limits, &options(), u32::MAX)",
                "    }",
                "",
                "    fn warm_up(&mut self, prepared: &[Bucket]) "
                "-> Result<Vec<Bucket>> {",
                "        let captured: Vec<Bucket> = prepared",
                "            .iter()",
                '            .filter(|bucket| bucket.function != "verify")',
                "            .cloned()",
                "            .collect();",
                "        self.inner = GraphRunner::new(captured);",
                "        self.inner.warm_up(prepared)",
                "    }",
                "",
                "    fn run(&mut self, batch: &mut Batch<'_>) -> Result<()> {",
                "        self.inner.run(batch)",
                "    }",
                "}",
                "",
                "pub fn register() {",
                "    register::runner(VerifyEager::default());",
                "}",
                "",
            ]
        )
    )

    # (c) The verification stands every draft token without comparing it
    # with the target's choice: the drafter's acceptance rates are the
    # synthetic method's at a rate above every draw (the draws are uniform
    # in [0, 1)), so every draft whose parent stands stands.
    old_c = "        let acceptance = checkpoint.acceptance();\n"
    assert mtp_src.count(old_c) == 1, (
        "packages/models/qwen36/src/mtp.rs reads the checkpoint's "
        "acceptance rates"
    )
    new_c = (
        old_c
        + "        // Operator wrong change (c): every draft stands, whatever "
        "the\n"
        "        // target chose.\n"
        "        let acceptance = vec![2.0_f32; acceptance.len()];\n"
    )
    var_c = variants / "wrong-c-verify"
    var_c.mkdir(parents=True)
    (var_c / "mtp.rs").write_text(mtp_src.replace(old_c, new_c, 1))


def main() -> None:
    tree = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else HERE.parents[2]
    write_deployment(tree)
    write_variants(tree)


if __name__ == "__main__":
    main()
