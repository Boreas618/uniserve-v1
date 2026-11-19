//! The compile queue (design section 6.2): one build per module path, the
//! queue's arrival order, and the limits of jobs and host memory.

use build_server::builder::{BuildState, Builder, Limits};
use build_server::store::ModulePath;
use build_server::target::Target;

/// The queue's limits, each build reserving `peak_memory` bytes.
fn limits(max_jobs: usize, host_reserve: u64, peak_memory: u64) -> Limits {
    Limits {
        max_jobs,
        host_reserve,
        peak_memory,
    }
}

/// The module path of revision `revision` of a program, one path per
/// revision.
fn path(revision: u32) -> ModulePath {
    ModulePath::new(
        "program",
        "arrival",
        revision,
        "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
        Target::wasm().as_str(),
        "default",
    )
    .unwrap()
}

#[test]
fn one_path_is_one_build_however_many_ask_for_it() {
    let mut builder = Builder::new(limits(4, 0, 1));
    builder.submit(&path(1), 1);
    builder.submit(&path(1), 2);
    assert_eq!(builder.pending(), 1);

    let started = builder.start(u64::MAX);
    assert_eq!(started, vec![path(1)]);
    let ended = builder.finish(&path(1), Ok(())).unwrap();
    assert_eq!(ended.state, BuildState::Committed);
    assert_eq!(ended.waiters, vec![1, 2]);
    assert_eq!(builder.pending(), 0);
}

#[test]
fn builds_start_in_arrival_order() {
    let mut builder = Builder::new(limits(2, 0, 1));
    builder.submit(&path(1), 1);
    builder.submit(&path(2), 2);

    assert_eq!(builder.start(u64::MAX), vec![path(1), path(2)]);
}

#[test]
fn a_build_starts_only_when_the_host_memory_it_needs_stays_free() {
    let mut builder = Builder::new(limits(4, 100, 60));
    builder.submit(&path(1), 1);
    builder.submit(&path(2), 2);

    // 150 available - 100 reserved = 50, less than a build's 60.
    assert!(builder.start(150).is_empty());
    assert_eq!(builder.state(&path(1)), Some(BuildState::Queued));

    // 170 - 100 = 70, enough for one build and not for two.
    assert_eq!(builder.start(170), vec![path(1)]);
    assert_eq!(builder.state(&path(2)), Some(BuildState::Queued));
}

#[test]
fn no_more_builds_start_than_the_job_limit_allows() {
    let mut builder = Builder::new(limits(1, 0, 1));
    builder.submit(&path(1), 1);
    builder.submit(&path(2), 2);

    assert_eq!(builder.start(u64::MAX), vec![path(1)]);
    // One build runs; the queue does not start another until it ends.
    assert!(builder.start(u64::MAX).is_empty());
    builder.finish(&path(1), Ok(())).unwrap();
    assert_eq!(builder.start(u64::MAX), vec![path(2)]);
}

#[test]
fn a_failed_build_keeps_its_log_for_the_waiters() {
    let mut builder = Builder::new(limits(1, 0, 1));
    builder.submit(&path(1), 7);
    builder.start(u64::MAX);
    let ended = builder
        .finish(&path(1), Err("cargo: not found".to_owned()))
        .unwrap();
    assert_eq!(
        ended.state,
        BuildState::Failed("cargo: not found".to_owned())
    );
    assert_eq!(
        builder.state(&path(1)),
        Some(BuildState::Failed("cargo: not found".to_owned()))
    );
}
