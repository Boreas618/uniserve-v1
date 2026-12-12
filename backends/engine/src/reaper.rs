//! Bounded background reaper worker for deferred teardowns and C-heap purges.
//!
//! Dropping a replaced WebAssembly store, purging jemalloc's capture arena, or finalizing an
//! abnormal-drop cleanup can unmap memory or run slow teardown work that must not stall a serving
//! or lock-holding thread. All such tasks funnel into one bounded resident worker channel
//! (`CAPACITY`), eliminating unbounded per-call OS thread creation. The worker holds a capability
//! of background work ([`platform::Background`]), which it lends to each task: a teardown may
//! release device or page-locked storage and wait for the release thread. Its driver calls enter
//! in the slack of the online steps the process has in flight. A caller whose task finds the
//! queue full waits for room, and a task that no worker can run is kept for the process's life:
//! the calling thread holds no capability to run it.

use std::sync::OnceLock;

use crossbeam_channel::Sender;
use platform::Background;

type Task = Box<dyn FnOnce(&Background) + Send + 'static>;

/// Maximum queued background teardown/purge tasks before applying backpressure on the caller.
const CAPACITY: usize = 256;

static WORKER: OnceLock<Option<Sender<Task>>> = OnceLock::new();

fn worker() -> Option<&'static Sender<Task>> {
    WORKER
        .get_or_init(|| {
            let (tx, rx) = crossbeam_channel::bounded::<Task>(CAPACITY);
            let admission = platform::Admission::Slack(platform::step_slack::StepSlack::new());
            match platform::background::spawn(
                std::thread::Builder::new().name("reaper".to_owned()),
                admission,
                move |background| {
                    // Lower background reaper priority (`nice 19` + `SCHED_BATCH`) so deferred
                    // Wasmtime store drops and capture-arena `MADV_DONTNEED` purges never preempt
                    // live serving threads.
                    builder::child::lower_thread_priority();
                    for task in rx {
                        task(background);
                    }
                },
            ) {
                Ok(_) => Some(tx),
                Err(error) => {
                    tracing::error!(
                        "the background reaper thread did not start; teardowns are kept for the \
                         process's life: {error}"
                    );
                    None
                }
            }
        })
        .as_ref()
}

/// Runs `task` on the bounded background reaper thread with its capability. A full queue makes
/// the caller wait for room; a task no worker can run (the worker did not start or exited) is
/// kept for the process's life ([`platform::reclaim::quarantine`]).
pub(crate) fn run(task: impl FnOnce(&Background) + Send + 'static) {
    let task: Task = Box::new(task);
    let Some(tx) = worker() else {
        platform::reclaim::quarantine(task);
        return;
    };
    if let Err(error) = tx.send(task) {
        tracing::error!("the reaper worker exited; a teardown is kept for the process's life");
        platform::reclaim::quarantine(error.into_inner());
    }
}

/// Drops `ended`, which nothing else holds, on the bounded background reaper thread.
pub(crate) fn reap<T: Send + 'static>(ended: T) {
    run(move |_| drop(ended));
}
