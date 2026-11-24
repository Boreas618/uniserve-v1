"""Writes the deployment repository and operator wrong variants for case 1.

The protocol is artifacts/cases/iteration/protocol.md.

`python3 packages.py [tree]` writes under `packages/`:
- `evoserve-qwen36/`: the reference deployment repository of specs/design.md
  §17.2 composed across all four editable interfaces (`qwen36` + `qwen36-mtp`
  for Model, `speculation` for Schedule, `graph-runner` for Runner, `accept`
  and `f16-weights` for Kernel) plus the `latency` and `agreement` probes,
  context 65,536 tokens on one GB200 (`cuda:0`), `update_config.trial = "90s"`,
  and the `trial` controller registered with the metric bound
  `departed_tokens_total = 0`;
- `variants/`: the three operator wrong changes applied at hours 1, 2 and 3:
  - `wrong-a-accept/accept.py`: returns `agreed + 1` accepted tokens;
  - `wrong-b-trap/mtp.rs`: drafter's `forward` traps on its first call with an
    out-of-bounds index into its layer weights;
  - `wrong-c-verify/mtp.rs`: verification boosts the next token's logit so
    every draft token is accepted without matching the target's choice.

Path dependencies into the base tree (`sdk/evoserve`, `packages/latency`,
`packages/agreement`, `packages/controllers/trial`, `packages/qwen3-vl`) are
written as absolute paths into `<tree>` (default: the repository root
containing this script) so `serve.sh` can copy `evoserve-qwen36/` into a fresh
git checkout per run without breaking dependencies.
"""

from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PACKAGES = HERE / "packages"
MODELS_DIR = Path(os.environ.get("EVOSERVE_MODELS_DIR", "/workspace/models"))


def copy_package(
    src_dir: Path, dst_dir: Path, tree: Path, extra_deps: dict[str, str]
) -> None:
    """Copies a crate's `src/` into `dst_dir` with a standalone Cargo.toml."""
    if dst_dir.exists():
        shutil.rmtree(dst_dir)
    shutil.copytree(src_dir / "src", dst_dir / "src")
    name = src_dir.name
    deps = [f'evoserve = {{ path = "{tree}/sdk/evoserve" }}']
    for dep, spec in sorted(extra_deps.items()):
        deps.append(f"{dep} = {spec}")
    cargo = "\n".join(
        [
            f"# Local editable copy of packages/{name} for case 1.",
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
        {
            "qwen3-vl": f'{{ path = "{tree}/packages/qwen3-vl" }}',
            "serde": '{ version = "1", features = ["derive"] }',
        },
    )
    copy_package(
        tree / "packages" / "models" / "qwen36-mtp",
        root / "qwen36-mtp",
        tree,
        {"qwen36": '{ path = "../qwen36" }'},
    )
    copy_package(
        tree / "packages" / "schedules" / "speculation",
        root / "speculation",
        tree,
        {},
    )
    copy_package(
        tree / "packages" / "runners" / "graph-runner",
        root / "graph-runner",
        tree,
        {},
    )
    copy_package(
        tree / "packages" / "kernels" / "accept", root / "accept", tree, {}
    )
    copy_package(
        tree / "tests" / "packages" / "f16-weights",
        root / "f16-weights",
        tree,
        {},
    )

    cargo_toml = "\n".join(
        [
            "# Case 1 of specs/design.md §13.1 "
            "(artifacts/cases/iteration/protocol.md):",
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
            'qwen36-mtp = { path = "qwen36-mtp" }',
            'speculation = { path = "speculation" }',
            'graph-runner = { path = "graph-runner" }',
            'accept = { path = "accept" }',
            'f16-weights = { path = "f16-weights" }',
            f'latency = {{ path = "{tree}/packages/latency" }}',
            f'agreement = {{ path = "{tree}/packages/agreement" }}',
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
            'buffer_pool_trace = "/var/tmp/cases-iteration/trace"',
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
            "    qwen36_mtp::register();",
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
            "- `qwen36-mtp/` and `qwen36/` (`Model`): target and drafter",
            "- `speculation/` (`Schedule`): verification length and batching",
            "- `graph-runner/` (`Runner`): CUDA graph replay vs eager steps",
            "- `accept/` (`Kernel`): Triton acceptance kernel",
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
    """Writes the three operator wrong-change variants under variants/."""
    variants = PACKAGES / "variants"
    if variants.exists():
        shutil.rmtree(variants)

    # (a) accept kernel returning one more accepted token than verified.
    accept_src = (
        tree / "packages" / "kernels" / "accept" / "src" / "accept.py"
    ).read_text()
    old_a = (
        "        tl.store(agreed_ptr + row, agreed.to(tl.uint32))\n"
        "        tl.store(last_ptr + row, (first + agreed).to(tl.uint32))"
    )
    assert old_a in accept_src, (
        "packages/accept/src/accept.py must store agreed and first + agreed"
    )
    new_a = (
        "        # Operator wrong change (a): report +1 accepted token.\n"
        "        tl.store(agreed_ptr + row, (agreed + 1).to(tl.uint32))\n"
        "        tl.store(last_ptr + row, (first + agreed + 1).to(tl.uint32))"
    )
    var_a = variants / "wrong-a-accept"
    var_a.mkdir(parents=True)
    (var_a / "accept.py").write_text(accept_src.replace(old_a, new_a, 1))

    # (b) drafter forward trapping on live trial execution (OOB index into its
    # layer weights) paired with eager draft execution so Prepare and Switch
    # succeed into Trial, where the first post-profile live draft step launches
    # kernels and hits `self.layers[1]`, triggering automatic rollback on trial.
    mtp_src = (
        tree / "packages" / "models" / "qwen36-mtp" / "src" / "mtp.rs"
    ).read_text()
    old_b_import = (
        "use qwen36::{Config, DecoderLayer, LayerType, Qwen36, Qwen36State};"
    )
    old_b_field = "    layer: DecoderLayer,"
    old_b_init = (
        "            layer: DecoderLayer::new(\n"
        "                text,\n"
        '                mtp.at("layers").at(0),\n'
        "                mesh,\n"
        "                LayerType::FullAttention,\n"
        "                0,\n"
        "                String::new(),\n"
        "            )?,"
    )
    old_b_call = "        let output = self.layer.forward("
    assert (
        old_b_import in mtp_src
        and old_b_field in mtp_src
        and old_b_init in mtp_src
        and old_b_call in mtp_src
    ), "packages/qwen36-mtp/src/mtp.rs structure changed; update wrong-b-trap"
    mtp_b = (
        mtp_src.replace(
            old_b_import,
            "use std::sync::atomic::{AtomicUsize, Ordering};\n\n"
            + old_b_import,
            1,
        )
        .replace(
            old_b_field,
            "    layers: Vec<DecoderLayer>,\n    calls: AtomicUsize,",
            1,
        )
        .replace(
            old_b_init,
            "            layers: vec![DecoderLayer::new(\n"
            "                text,\n"
            '                mtp.at("layers").at(0),\n'
            "                mesh,\n"
            "                LayerType::FullAttention,\n"
            "                0,\n"
            "                String::new(),\n"
            "            )?],\n"
            "            calls: AtomicUsize::new(0),",
            1,
        )
        .replace(
            old_b_call,
            "        // Operator wrong change (b): past Prepare's meta "
            "profile_run\n"
            "        // buckets (<= 32 calls), trap on live trial drafting "
            "with an\n"
            "        // OOB index into layer weights after pre_fc_norm/fc "
            "launched\n"
            "        // so PackageModel::guarded fails the trial step "
            "immediately.\n"
            "        let call_n = self.calls.fetch_add(1, Ordering::Relaxed);\n"
            "        let layer_idx = usize::from(call_n >= 48);\n"
            "        let output = self.layers[layer_idx].forward(",
            1,
        )
    )
    var_b = variants / "wrong-b-trap"
    var_b.mkdir(parents=True)
    (var_b / "mtp.rs").write_text(mtp_b)
    (var_b / "graph_runner.rs").write_text(
        "\n".join(
            [
                "//! Operator wrong change (b) runner: keeps CUDA graphs for",
                "//! target verification and prefill while executing `draft`",
                "//! eagerly so `Mtp::draft` runs live on Trial.",
                "",
                "use evoserve::Result;",
                "use evoserve::model::{Batch, Call};",
                "use evoserve::register;",
                "use evoserve::runner::{GraphRunner, Runner};",
                "use evoserve::schedule::Bucket;",
                "use evoserve::speculative::SpeculativeRunner;",
                "",
                "#[derive(Default)]",
                "struct DraftEager {",
                "    inner: GraphRunner,",
                "}",
                "",
                "impl Runner for DraftEager {",
                "    fn warm_up(&mut self, prepared: &[Bucket]) "
                "-> Result<Vec<Bucket>> {",
                "        let non_draft: Vec<Bucket> = prepared",
                "            .iter()",
                '            .filter(|b| b.function != "draft")',
                "            .cloned()",
                "            .collect();",
                "        self.inner = GraphRunner::new(non_draft);",
                "        self.inner.warm_up(prepared)",
                "    }",
                "",
                "    fn run(&mut self, call: &Call, batch: &mut Batch<'_>) "
                "-> Result<()> {",
                "        self.inner.run(call, batch)",
                "    }",
                "}",
                "",
                "pub fn register() {",
                "    register::runner(SpeculativeRunner::over("
                "DraftEager::default()));",
                "}",
                "",
            ]
        )
    )

    # (c) verification accepting every draft regardless of target logits.
    old_c = "\n".join(
        [
            "                if let Some(hidden) = outputs.last_hidden() {",
            "                    self.mtp",
            "                        .condition(hidden, "
            "&mut batch.part(|state| &mut state.1))?;",
            "                }",
            "                Ok(outputs)",
        ]
    )
    assert old_c in mtp_src, (
        "packages/qwen36-mtp/src/mtp.rs verify branch changed"
    )
    new_c = "\n".join(
        [
            "                if let Some(hidden) = outputs.last_hidden() {",
            "                    self.mtp",
            "                        .condition(hidden, "
            "&mut batch.part(|state| &mut state.1))?;",
            "                }",
            "",
            "                // Operator wrong change (c): boost next token's",
            "                // logit so every draft token is accepted.",
            "                let Some(hidden) = outputs.last_hidden() else {",
            "                    return Ok(outputs);",
            "                };",
            "                let tokens = batch.ids.len();",
            "                if tokens < 2 {",
            "                    return Ok(outputs);",
            "                }",
            "                let taken = hidden.take(batch.logits, 0)?;",
            "                let logits = self.target.compute_logits(&taken)?;",
            "                let tail = batch.ids.narrow(0, 1, tokens - 1)?;",
            "                let head = batch.ids.narrow(0, 0, 1)?;",
            "                let next = Tensor::concat(&[&tail, &head], 0)?",
            "                    .reshape(&[tokens, 1])?;",
            "                let rows = logits.len();",
            "                let high = logits",
            "                    .narrow(1, 0, 1)?",
            "                    .contiguous()?",
            "                    .affine(0.0, 1.0e4)?;",
            "                let idx = next.narrow(0, 0, rows)?;",
            "                let boosted = logits.scatter(&idx, &high, 1)?;",
            "                drop(sample(&boosted, batch.sampling)?);",
            "                Ok(outputs)",
        ]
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
