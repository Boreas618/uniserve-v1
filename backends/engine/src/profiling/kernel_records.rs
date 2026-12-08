//! CUPTI's record of every kernel the process's ranks run, written to a file while
//! `profiling_config.kernel_records` names a directory (`docs/configuration.md`).
//!
//! The always-on counters ([`super::counters`]) enable CUPTI's kernel records and hold the record
//! of each graph launch as a whole, under which a graph's kernels have no record of their own.
//! Recording a step's kernels gives that hold up for as long as the directory is set: the
//! executables are declared stale ([`super::set_graph_trace`]) after CUPTI's mode changed, so
//! each is instantiated again for node records before its next replay, and the counters'
//! stream time is then the union of the kernels' own intervals. Unsetting it writes out the
//! records CUPTI completed, holds the whole-graph record again and renews the executables once
//! more.
//!
//! The records are written on CUPTI's flush thread as it delivers them
//! ([`platform::cupti::activity::record_kernels`]), never on a serving thread.

use std::path::{Path, PathBuf};
use std::sync::Mutex;

use service::lock;

/// Active kernel-recording controller. Tracks `(directory, node_trace_active)` separately so a
/// failed restore to whole-graph tracing on `set(None)` is retried on the next `set(None)` call
/// instead of being short-circuited.
///
/// Can be owned directly by an epoch slot or engine host rather than relying solely on the
/// module-level singleton.
pub(crate) struct KernelRecords {
    state: Mutex<(Option<PathBuf>, bool)>,
}

impl Default for KernelRecords {
    fn default() -> Self {
        Self::new()
    }
}

impl KernelRecords {
    /// Creates an inactive kernel-records controller (no output directory, whole-graph mode).
    pub(crate) const fn new() -> Self {
        Self {
            state: Mutex::new((None, false)),
        }
    }

    /// Writes the kernels' records to `kernel-records-<pid>.jsonl` in `directory` from now on, or
    /// with `None` stops; a value equal to the current one changes nothing unless a previous stop
    /// failed to restore whole-graph tracing. Does nothing in a process CUPTI did not subscribe.
    pub(crate) fn set(&self, directory: Option<&Path>) {
        if !platform::cupti::subscriber::subscribed() {
            return;
        }
        let mut guard = lock(&self.state);
        let (held_directory, node_trace_active) = &mut *guard;
        if held_directory.as_deref() == directory && (directory.is_some() || !*node_trace_active) {
            return;
        }

        match directory {
            Some(directory) => {
                let path = directory.join(format!("kernel-records-{}.jsonl", std::process::id()));
                let file = match std::fs::create_dir_all(directory)
                    .and_then(|()| std::fs::File::create(&path))
                {
                    Ok(file) => file,
                    Err(error) => {
                        tracing::warn!(path = %path.display(), %error, "kernel records are not written");
                        return;
                    }
                };

                // Switch to per-node tracing only if we are not already in it, and roll back if
                // attaching the new output file fails so CUPTI is never left in high-overhead mode.
                let switched_to_node = if !*node_trace_active {
                    if let Err(error) = platform::cupti::activity::hold_graph_trace(false) {
                        tracing::warn!(%error, "graph launches stay recorded whole; no kernel is recorded");
                        return;
                    }
                    true
                } else {
                    false
                };

                match platform::cupti::activity::record_kernels(Some(file)) {
                    Ok(previous) => {
                        report(Ok(previous));
                        // The mode changed before the executables are declared stale, so every
                        // executable instantiated after the renewal is one for node records.
                        super::set_graph_trace(false);
                        *held_directory = Some(directory.to_path_buf());
                        *node_trace_active = true;
                        tracing::info!(path = %path.display(), "kernel records are written");
                    }
                    Err(error) => {
                        tracing::warn!(
                            path = %path.display(),
                            %error,
                            "kernel record file could not be attached; keeping previous state"
                        );
                        if switched_to_node
                            && let Err(restore_error) =
                                platform::cupti::activity::hold_graph_trace(true)
                        {
                            tracing::warn!(
                                %restore_error,
                                "failed to restore whole-graph tracing after record_kernels error"
                            );
                            *node_trace_active = true;
                        }
                    }
                }
            }
            None => {
                if held_directory.is_some() {
                    report(platform::cupti::activity::record_kernels(None));
                    *held_directory = None;
                }
                if *node_trace_active {
                    match platform::cupti::activity::hold_graph_trace(true) {
                        Ok(()) => {
                            super::set_graph_trace(true);
                            *node_trace_active = false;
                        }
                        Err(error) => {
                            tracing::warn!(%error, "graph launches stay recorded node by node");
                        }
                    }
                }
            }
        }
    }
}

/// Process-default kernel-records controller for legacy module-level callers.
static RECORDS: KernelRecords = KernelRecords::new();

/// Write the kernels' records to `kernel-records-<pid>.jsonl` in `directory` from now on, or with
/// `None` stop. Delegates to the process-default [`KernelRecords`] controller.
pub(crate) fn set(directory: Option<&Path>) {
    RECORDS.set(directory);
}

/// Log what the file closed now took.
fn report(written: std::io::Result<Option<platform::cupti::activity::KernelsWritten>>) {
    match written {
        Ok(Some(written)) => tracing::info!(
            records = written.records,
            kernels = written.kernels,
            limited = written.limited,
            error = written.error.map(|error| error.to_string()),
            "a kernel record file was closed"
        ),
        Ok(None) => {}
        Err(error) => tracing::warn!(%error, "the kernel record file did not flush"),
    }
}
