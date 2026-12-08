//! The executable a replay launches: a forward the device backend captured
//! (`tensor::backend::BackendDevice::capture`), with the kernels it calls held loaded.
//!
//! Capture and replay are the backend's mechanism: the CUDA device records a forward's launches
//! as CUDA graphs, one per stretch between graph breaks, on the stream of the context installed
//! on the capturing thread, and launches them again on the stream of the context installed on the
//! replaying thread (`ops::capture`). What this module adds is the base's: the kernels a
//! recording calls stay loaded while it can be replayed, and a recording the process declared
//! stale is instantiated again before its next replay ([`crate::profiling::graph_renewals`]).

use std::collections::HashSet;
use std::sync::Arc;

use ops::{Generation, Image};
use tensor::backend::{BackendDevice, Recording};

use crate::error::{Error, Result};

/// Captures `forward` through `device` on this thread: the recording of its device work, which
/// nothing has performed, and what `forward` returned.
///
/// The caller installed the context `forward` computes under on this thread; it launches on the
/// stream the recording is captured on.
///
/// # Errors
///
/// When `forward` fails, another capture is in progress on this thread, or the device refuses
/// the capture.
pub(crate) fn capture<T>(
    device: &dyn BackendDevice,
    forward: impl FnOnce() -> Result<T>,
) -> Result<(Box<dyn Recording>, T)> {
    let mut forward = Some(forward);
    let mut output: Option<Result<T>> = None;

    let recorded = device.capture(&mut || {
        let forward = forward
            .take()
            .ok_or_else(|| tensor::Error::Msg("a capture ran its forward twice".into()))?;
        let result = forward();
        let failed = result.is_err();
        output = Some(result);

        // A failed forward ends the capture; its error is the forward's, returned below.
        match failed {
            true => Err(tensor::Error::Msg("the captured forward failed".into())),
            false => Ok(()),
        }
    });

    match (recorded, output) {
        (Ok(recording), Some(Ok(output))) => Ok((recording, output)),
        (_, Some(Err(error))) => Err(error),
        (Err(error), _) => Err(Error::from(error)),
        (Ok(_), None) => Err(Error::Invariant(
            "the device captured no run of the forward".into(),
        )),
    }
}

/// One bucket's captured forward on the device: the recording and the kernels it calls.
///
/// The recording is instantiated at its first replay ([`Executable::refresh`]), not when it is
/// captured: a driver executable takes about three times its template's host memory (about
/// 6.2 KiB a kernel node against 1.9 KiB on GB200 with driver 580.82.07), and a runner captures
/// every bucket of its ladder while a workload replays few of them, so a bucket that never runs
/// holds its template alone. The template stays, since a renewal instantiates it again.
///
/// The recording is released before the kernels, so a kernel stays loaded while a graph that
/// calls it can still be launched; the driver releases an executable still in flight once it
/// completes.
pub(crate) struct Executable {
    recording: Box<dyn Recording>,
    /// Every kernel the recording calls, held so none is unloaded while it can be launched.
    _kernels: Vec<Arc<Image>>,
    /// The process's count of graph renewals ([`crate::profiling::graph_renewals`]) read before
    /// the recording was last instantiated, or `None` before its first instantiation: it is
    /// current while the count still reads this ([`Executable::refresh`]).
    renewals: Option<u64>,
}

impl Executable {
    /// The executable of `recording`, holding `kernels`, every kernel it calls; the recording
    /// is instantiated before its first replay ([`Executable::refresh`]).
    pub(crate) fn new(recording: Box<dyn Recording>, kernels: Vec<Arc<Image>>) -> Self {
        Self {
            recording,
            _kernels: kernels,
            renewals: None,
        }
    }

    /// Clones only the underlying uninstantiated templates so a background thread can call
    /// [`ops::retarget`] without touching this serving executable or blocking the worker thread.
    pub(crate) fn clone_templates(&self) -> Result<Box<dyn Recording>> {
        Ok(ops::clone_templates(&*self.recording)?)
    }

    /// Replays the executable through `device` on the stream of the context installed on this
    /// thread, after the work already queued on it.
    ///
    /// # Errors
    ///
    /// A launch the device refuses, or a break's host work that fails.
    pub(crate) fn launch(&self, device: &dyn BackendDevice) -> Result<()> {
        Ok(device.replay(&*self.recording)?)
    }

    /// Whether the recording has not yet been instantiated or was invalidated by a process-wide
    /// graph renewal since its last instantiation.
    pub(super) fn needs_refresh(&self) -> bool {
        self.renewals != Some(crate::profiling::graph_renewals())
    }

    /// Instantiates the recording when it was never instantiated, or again when the process
    /// declared every executable stale since it was ([`crate::profiling::graph_renewals`]):
    /// what a replay needs after the process's CUPTI recording changed how graphs are traced, or
    /// the storage the graph addresses was mapped again. Returns whether it instantiated; a
    /// current executable is left as it is.
    ///
    /// Each executable is made and renewed before its own next replay, so it costs the
    /// instantiation of the buckets that run, one at a time as each first runs, and never holds
    /// a batch for the instantiation of every bucket the runner captured.
    ///
    /// # Errors
    ///
    /// When the device refuses an instantiation; the executable then stays stale, and the next
    /// replay instantiates it again.
    pub(crate) fn refresh(&mut self) -> Result<bool> {
        // Read before the recording is instantiated, so that a renewal declared meanwhile
        // leaves the executable stale rather than counted current.
        let renewals = crate::profiling::graph_renewals();
        if !self.needs_refresh() {
            return Ok(false);
        }

        self.recording.instantiate()?;
        self.renewals = Some(renewals);
        Ok(true)
    }

    /// Instantiates or renews the executable on `device` inside `device`'s exclusive per-GPU
    /// measurement window (with doubling-segment reclaim retry on CUDA OOM) and records its
    /// first-instantiation latency and exact per-process NVML memory delta in `costs`.
    pub(super) fn refresh_costs(
        &mut self,
        device: platform::DeviceId,
        costs: &mut super::Costs,
    ) -> Result<()> {
        /// Initial reclaim request on CUDA OOM during graph instantiation (64 MiB, doubled per
        /// attempt inside `measure_process_with_oom_retry`).
        const INITIAL_GRAPH_RECLAIM_BYTES: u64 = 64 << 20;

        let renewals = crate::profiling::graph_renewals();
        if !self.needs_refresh() {
            return Ok(());
        }
        let first = self.renewed().is_none();
        let began = std::time::Instant::now();
        let mut instantiate_error: Option<tensor::Error> = None;
        let (refreshed, delta_bytes) = platform::private::measure_process_with_oom_retry(
            device,
            INITIAL_GRAPH_RECLAIM_BYTES,
            || match self.recording.instantiate() {
                Ok(()) => Ok(true),
                Err(err) => {
                    if let Some(platform_err) = find_platform_oom(&err) {
                        return Err(platform_err);
                    }
                    instantiate_error = Some(err);
                    Err(platform::Error::InvalidArgument(
                        "graph instantiation failed".to_owned(),
                    ))
                }
            },
        )
        .map_err(|err| {
            instantiate_error
                .map(Error::from)
                .unwrap_or_else(|| Error::from(err))
        })?;
        if refreshed {
            self.renewals = Some(renewals);
            if first {
                costs.instantiate = began.elapsed();
                costs.bytes = Some(delta_bytes);
            }
        }
        Ok(())
    }

    /// The renewal count the recording was last instantiated at, or `None` before its first
    /// instantiation.
    pub(crate) fn renewed(&self) -> Option<u64> {
        self.renewals
    }

    /// The kernel nodes one replay launches.
    pub(crate) fn kernel_nodes(&self) -> u64 {
        self.recording.launches()
    }

    /// The segments of the executable: one more than its graph breaks.
    pub(crate) fn segments(&self) -> usize {
        self.recording.segments()
    }
}

/// The kernels of `generation` that the launches of `table` call, each once.
///
/// A graph holds them so that a kernel stays loaded for as long as a graph that calls it can be
/// replayed.
///
/// # Errors
///
/// When the generation holds no kernel for a launch of the table.
pub(crate) fn kernels_of(
    generation: &Generation,
    table: &[(std::borrow::Cow<'static, str>, String, String)],
) -> Result<Vec<Arc<Image>>> {
    let mut held: Vec<Arc<Image>> = Vec::new();
    let mut seen: HashSet<usize> = HashSet::new();

    for (operator, key, _) in table {
        if operator.as_ref() == ops::breaks::BREAK {
            continue;
        }

        if !generation.contains(key) {
            return Err(ops::Error::MissingKernel {
                operator: operator.clone(),
                key: key.clone(),
                generation: generation.number(),
            }
            .into());
        }
        for image in generation.images(key) {
            if seen.insert(Arc::as_ptr(&image) as usize) {
                held.push(image);
            }
        }
    }
    Ok(held)
}

/// Walks a `tensor::Error` source chain to extract a CUDA OOM `platform::Error` if present.
fn find_platform_oom(err: &(dyn std::error::Error + 'static)) -> Option<platform::Error> {
    let mut current: Option<&(dyn std::error::Error + 'static)> = Some(err);
    while let Some(source) = current {
        if let Some(platform_err) = source.downcast_ref::<platform::Error>()
            && platform_err.is_out_of_memory()
        {
            return Some(platform_err.clone());
        }
        current = source.source();
    }
    None
}
