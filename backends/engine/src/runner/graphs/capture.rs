//! The executable a replay launches: a forward the device backend captured
//! (`tensor::backend::BackendDevice::capture`), with the kernels it calls held loaded.
//!
//! Capture and replay are the backend's mechanism: the CUDA device records a forward's launches
//! as CUDA graphs, one per stretch between graph breaks, on the stream of the context installed
//! on the capturing thread, and launches them again on the stream of the context installed on the
//! replaying thread (`ops::capture`). What this module adds is the base's: the kernels a
//! recording calls stay loaded while it can be replayed, and a recording the process declared
//! stale is instantiated again by background work, its forward running eagerly meanwhile
//! ([`crate::profiling::graph_renewals`]).

use std::collections::HashSet;
use std::sync::Arc;

use ops::{Generation, Image};
use tensor::backend::{BackendDevice, Recording};

use crate::error::{Error, Result};

/// Captures `forward` on this thread: the recording of its device work, which nothing has
/// performed, and what `forward` returned. Background work only (`background`): a capture ends
/// in a graph the driver makes under its resource lock ([`ops::capture`]).
///
/// The caller installed the context `forward` computes under on this thread; it launches on the
/// stream the recording is captured on.
///
/// # Errors
///
/// When `forward` fails, another capture is in progress on this thread, or the device refuses
/// the capture.
pub(crate) fn capture<T>(
    background: &platform::Background,
    forward: impl FnOnce() -> Result<T>,
) -> Result<(Box<dyn Recording>, T)> {
    let mut forward = Some(forward);
    let mut output: Option<Result<T>> = None;

    let recorded = ops::capture(background, &mut || {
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
/// The recording is instantiated by background work ([`Executable::refresh`]), not when it is
/// captured: a driver executable takes about three times its template's host memory (about
/// 6.2 KiB a kernel node against 1.9 KiB on GB200 with driver 580.82.07), and a runner captures
/// every bucket of its ladder while a workload replays few of them, so a bucket that never runs
/// holds its template alone. The template stays, since a renewal instantiates it again.
///
/// An instantiation holds the driver's process-wide resource lock, so a thread that launches
/// steps never makes one: a step only compares the executable's renewal number with the
/// process's ([`Executable::needs_refresh`]) and runs its forward eagerly while they differ,
/// and the background instantiates the executable and installs it
/// ([`super::Graphs::plan_instantiate`]).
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
    /// is instantiated by background work before it replays ([`Executable::refresh`]).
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

    /// Clones the uninstantiated templates and held kernel images into a fresh uninstantiated
    /// [`Executable`] without invoking CUDA, so off-worker instantiation can build `CUgraphExec`
    /// handles without mutating or blocking the worker's serving state.
    pub(super) fn clone_for_instantiation(&self) -> Result<Self> {
        let recording = self.clone_templates()?;
        Ok(Self {
            recording,
            _kernels: self._kernels.clone(),
            renewals: None,
        })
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
    /// Background work only (`background`): the instantiation holds the driver's resource
    /// lock, which every graph launch of the process waits behind.
    ///
    /// # Errors
    ///
    /// When the device refuses an instantiation; the executable then stays stale, and its
    /// forward runs eagerly until a later instantiation succeeds.
    pub(crate) fn refresh(&mut self, background: &platform::Background) -> Result<bool> {
        // Read before the recording is instantiated, so that a renewal declared meanwhile
        // leaves the executable stale rather than counted current.
        let renewals = crate::profiling::graph_renewals();
        if !self.needs_refresh() {
            return Ok(false);
        }

        ops::instantiate(background, &mut *self.recording)?;
        self.renewals = Some(renewals);
        Ok(true)
    }

    /// Instantiates or renews the executable on `device` inside `device`'s exclusive per-GPU
    /// measurement window and records its first-instantiation latency and exact per-process NVML
    /// memory delta in `costs`. Background work only, as [`Executable::refresh`].
    pub(super) fn refresh_costs(
        &mut self,
        background: &platform::Background,
        device: platform::DeviceId,
        costs: &mut super::Costs,
    ) -> Result<()> {
        let renewals = crate::profiling::graph_renewals();
        if !self.needs_refresh() {
            return Ok(());
        }
        let first = self.renewed().is_none();
        let began = std::time::Instant::now();
        let mut instantiate_error: Option<ops::Error> = None;
        let (refreshed, delta_bytes) =
            platform::private::measure_process(background, device, || {
                match ops::instantiate(background, &mut *self.recording) {
                    Ok(()) => Ok(true),
                    Err(err) => {
                        instantiate_error = Some(err);
                        Err(platform::Error::InvalidArgument(
                            "graph instantiation failed".to_owned(),
                        ))
                    }
                }
            })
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

    #[cfg(test)]
    pub(super) fn set_renewed(&mut self, renewed: Option<u64>) {
        self.renewals = renewed;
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
    table: &[ops::LaunchRecord],
) -> Result<Vec<Arc<Image>>> {
    let mut held: Vec<Arc<Image>> = Vec::new();
    let mut seen: HashSet<usize> = HashSet::new();

    for record in table {
        if !generation.contains(&record.key) {
            return Err(ops::Error::MissingKernel {
                operator: record.operator.clone(),
                key: record.key.clone(),
                generation: generation.number(),
            }
            .into());
        }
        for image in generation.images(&record.key) {
            if seen.insert(Arc::as_ptr(&image) as usize) {
                held.push(image);
            }
        }
    }
    Ok(held)
}
