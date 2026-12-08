//! The Nsight Systems reader at its public boundary (`nsys::analyze`).

#![cfg(test)]

use std::path::{Path, PathBuf};

use profile::nsys;

/// A fragment of an Nsight Systems export: two threads of one process share a
/// correlation id; the first thread's Runtime wait has a backtrace record of its
/// own and runs inside a batch range of the workers' domain (batch 7) and a
/// `model.` range, the second's Driver wait inside a `model.` range alone.
fn export(directory: &Path) -> PathBuf {
    let path = directory.join("trace.sqlite");
    let db = rusqlite::Connection::open(&path).expect("an export");
    db.execute_batch(
        "CREATE TABLE StringIds (id INTEGER PRIMARY KEY, value TEXT);
         INSERT INTO StringIds VALUES
             (1, 'cudaEventSynchronize_v3020'), (2, 'cudaEventSynchronize'), (3, 'cuEventSynchronize');
         CREATE TABLE ENUM_NSYS_EVENT_CLASS (id INTEGER, name TEXT);
         INSERT INTO ENUM_NSYS_EVENT_CLASS VALUES
             (0, 'TRACE_PROCESS_EVENT_CUDA_RUNTIME'), (1, 'TRACE_PROCESS_EVENT_CUDA_DRIVER'),
             (67, 'TRACE_PROCESS_EVENT_CUDABACKTRACE');
         CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME (
             start INTEGER, end INTEGER, eventClass INTEGER, globalTid INTEGER, correlationId INTEGER,
             nameId INTEGER, returnValue INTEGER, callchainId INTEGER);
         INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES
             (125, 130, 0, 16777217, 17, 1, 0, NULL),
             (124, 131, 67, 16777217, 17, 2, 0, 5),
             (125, 130, 1, 16777218, 17, 3, 0, NULL);
         CREATE TABLE NVTX_EVENTS (
             start INTEGER, end INTEGER, eventType INTEGER, rangeId INTEGER, category INTEGER,
             color INTEGER, text TEXT, globalTid INTEGER, endGlobalTid INTEGER, textId INTEGER,
             domainId INTEGER, uint64Value INTEGER);
         INSERT INTO NVTX_EVENTS (start, end, eventType, text, globalTid, uint64Value) VALUES
             (90, 210, 59, 'hlse.worker.execute', 16777217, 7),
             (100, 200, 59, 'model.forward', 16777217, NULL),
             (100, 200, 59, 'model.forward', 16777218, NULL);",
    )
    .expect("the export's tables");
    path
}

/// Each host wait inside a selected range is one hint, a backtrace record
/// being no call of its own, and a call keeps the batch of the batch range
/// around its range; a prefix no range has selects nothing, and says so.
#[test]
fn the_scope_keeps_batch_context_and_counts_each_call_once() {
    let directory = tempfile::tempdir().expect("a scratch directory");
    let path = export(directory.path());

    let report = nsys::analyze(&path, "model.").expect("the export is read");
    let waits: Vec<&nsys::Hint> = report
        .hints
        .iter()
        .filter(|hint| hint.rule == "host-sync")
        .collect();
    assert_eq!(waits.len(), 2);
    let mut batches: Vec<(i64, Option<i64>)> = waits
        .iter()
        .map(|hint| (hint.evidence[0].global_tid, hint.evidence[0].scope.batch_id))
        .collect();
    batches.sort_unstable();
    assert_eq!(batches, [(16_777_217, Some(7)), (16_777_218, None)]);
    assert_eq!(report.coverage["scoped_calls"], 2);
    assert!(
        report
            .notes
            .iter()
            .any(|note| note.contains("No GPU copy activities"))
    );

    let missing = nsys::analyze(&path, "uncaptured.").expect("the export is read");
    assert!(missing.hints.is_empty());
    assert!(
        missing
            .notes
            .iter()
            .any(|note| note.contains("No closed NVTX ranges match"))
    );
}

/// Call stacks resolved through `CUDA_CALLCHAINS` are cached and attached to
/// matching scoped calls; GPU copies trigger copy hints without Python GIL noise.
#[test]
fn call_stacks_and_copy_hints_are_reported_without_gil_notes() {
    let directory = tempfile::tempdir().expect("a scratch directory");
    let path = export(directory.path());
    rusqlite::Connection::open(&path)
        .expect("the export")
        .execute_batch(
            "INSERT INTO StringIds VALUES
                 (4, 'hlse::worker::step'), (5, 'hlse'),
                 (6, 'cudaMemcpy'), (7, 'cudaMemcpyAsync');
             CREATE TABLE CUDA_CALLCHAINS (
                 id INTEGER, stackDepth INTEGER, symbol INTEGER, module INTEGER);
             INSERT INTO CUDA_CALLCHAINS VALUES (5, 0, 4, 5);
             CREATE TABLE ENUM_CUDA_MEMCPY_OPER (id INTEGER, label TEXT);
             INSERT INTO ENUM_CUDA_MEMCPY_OPER VALUES
                 (1, 'Host-to-Device'), (2, 'Device-to-Host');
             CREATE TABLE ENUM_CUDA_MEM_KIND (id INTEGER, label TEXT);
             INSERT INTO ENUM_CUDA_MEM_KIND VALUES
                 (0, 'Pageable'), (1, 'Pinned'), (2, 'Device');
             CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY (
                 start INTEGER, end INTEGER, deviceId INTEGER, streamId INTEGER, bytes INTEGER,
                 copyKind INTEGER, srcKind INTEGER, dstKind INTEGER, globalPid INTEGER,
                 correlationId INTEGER);
             INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES
                 (140, 145, 0, 16777217, 18, 6, 0, NULL),
                 (160, 165, 0, 16777217, 19, 7, 0, NULL);
             INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES
                 (141, 144, 0, 1, 4096, 2, 2, 0, 16777216, 18),
                 (161, 164, 0, 1, 4096, 1, 1, 2, 16777216, 19);",
        )
        .expect("stacks and copy tables");

    let report = nsys::analyze(&path, "model.").expect("the export is read");
    assert_eq!(report.coverage["scoped_calls_with_stack"], 1);
    assert_eq!(report.coverage["scoped_copies"], 2);
    assert!(
        !report.notes.iter().any(|note| note.contains("GIL")),
        "unexpected Python GIL note: {:?}",
        report.notes
    );
    let rules: Vec<&str> = report.hints.iter().map(|hint| hint.rule.as_str()).collect();
    assert!(rules.contains(&"host-sync"), "{rules:?}");
    assert!(rules.contains(&"sync-copy"), "{rules:?}");
    assert!(rules.contains(&"pageable-copy"), "{rules:?}");
    assert!(rules.contains(&"device-roundtrip"), "{rules:?}");
    let wait = report
        .hints
        .iter()
        .find(|hint| hint.rule == "host-sync" && hint.evidence[0].global_tid == 16_777_217)
        .expect("runtime wait hint");
    assert_eq!(wait.evidence[0].stack, vec!["hlse::worker::step (hlse)"]);
}
