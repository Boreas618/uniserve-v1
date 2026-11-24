//! `evoserve-eval compare` over its public command line: a GSM8K candidate held
//! to its reference only when both runs recorded the identity of the checkpoint
//! they served and it is the same.

#![cfg(test)]

use std::path::Path;
use std::process::Command;

use serde_json::{Value, json};

/// Writes a completed, valid GSM8K bundle of the protocol's 1319 rows with
/// `correct` correct answers, whose launch recorded `checkpoint`.
fn bundle(directory: &Path, correct: u64, checkpoint: Option<Value>) {
    std::fs::create_dir_all(directory).expect("the bundle's directory");
    let mut launch = json!({"command": ["evoserve", "serve", "cell"]});
    if let Some(checkpoint) = checkpoint {
        launch["checkpoint"] = checkpoint;
    }
    let summary = json!({
        "task": "gsm8k",
        "dataset": "gsm8k",
        "selected_rows": {"count": 1319, "sha256": "rows"},
        "failed_count": 0,
        "metrics": {"correct": correct, "total": 1319},
        "metric_definitions": [{"path": "accuracy", "direction": "higher"}],
        "validation": {"valid": true, "checks": {"all_requests_succeeded": true}},
        "workload": {
            "model": "cell",
            "sampling": {"temperature": 0.0},
            "provenance": {"precision": "bfloat16"},
            "load": {"num_prompts": 1319},
        },
        "launch": launch,
    });
    std::fs::write(directory.join("summary.json"), summary.to_string()).expect("the summary");
    std::fs::write(
        directory.join("run.json"),
        json!({"status": "completed"}).to_string(),
    )
    .expect("the run state");
}

fn identity(sha256: &str) -> Value {
    json!({"locator": {"model_dir": "/checkpoints/cell"}, "files": {}, "sha256": sha256})
}

/// The comparison's exit status and its standard error.
fn compare(reference: &Path, candidate: &Path) -> (Option<i32>, String) {
    let output = Command::new(env!("CARGO_BIN_EXE_evoserve-eval"))
        .arg("compare")
        .arg(reference)
        .arg(candidate)
        .output()
        .expect("the comparison runs");
    (
        output.status.code(),
        String::from_utf8_lossy(&output.stderr).into_owned(),
    )
}

#[test]
fn runs_that_served_one_checkpoint_are_compared() {
    let directory = tempfile::tempdir().expect("a scratch directory");
    let (reference, candidate) = (directory.path().join("r"), directory.path().join("c"));
    bundle(&reference, 1200, Some(identity("aa")));
    bundle(&candidate, 1201, Some(identity("aa")));
    assert_eq!(compare(&reference, &candidate).0, Some(0));
}

#[test]
fn runs_that_served_different_checkpoints_are_not_comparable() {
    let directory = tempfile::tempdir().expect("a scratch directory");
    let (reference, candidate) = (directory.path().join("r"), directory.path().join("c"));
    bundle(&reference, 1200, Some(identity("aa")));
    bundle(&candidate, 1200, Some(identity("bb")));
    let (code, stderr) = compare(&reference, &candidate);
    assert_eq!(code, Some(1), "{stderr}");
    assert!(stderr.contains("different checkpoints"), "{stderr}");
}

/// Equal model labels are no evidence of equal weights: a run that recorded no
/// identity, or failed to, is not comparable.
#[test]
fn a_run_without_a_checkpoint_identity_is_not_comparable() {
    let directory = tempfile::tempdir().expect("a scratch directory");
    let (reference, candidate) = (directory.path().join("r"), directory.path().join("c"));
    bundle(&reference, 1200, Some(identity("aa")));
    bundle(&candidate, 1200, None);
    let (code, stderr) = compare(&reference, &candidate);
    assert_eq!(code, Some(1), "{stderr}");
    assert!(stderr.contains("recorded no identity"), "{stderr}");

    bundle(
        &candidate,
        1200,
        Some(json!({"error": "no cache of the server holds a snapshot"})),
    );
    let (code, stderr) = compare(&reference, &candidate);
    assert_eq!(code, Some(1), "{stderr}");
    assert!(stderr.contains("no cache of the server holds"), "{stderr}");
}
