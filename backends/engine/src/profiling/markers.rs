//! Probe points on the device: the stamps of the device's timer a capture
//! places at either side of an attached kernel's launches and of an attached function inside
//! `forward`, which every replay of the graph then runs.
//!
//! **Where.** The functions a generation's graphs carry stamps for are the device functions its
//! package's probes attached to (`crate::probes::device`, [`Markers::place`]). The context a
//! runner captures a graph under carries the process's [`Markers`] as its profiler
//! ([`profiler`], `ops::Context::set_profiler`) while the stream captures and the generation
//! places points: an operator call of an attached kernel, `kernel::<operator>`, gets one stamp
//! before its launches and one after (`ops::Profiler::launch`, `launched`), and an attached
//! function of the deployment's module one at its entry and one at its exit, which the rank's
//! probed copy of the module reports (`ops::Profiler::enter`, `exit`). Each stamp is a launch of
//! the stamp kernel on the forward's stream. A generation whose package attaches no device
//! function captures its graphs with no stamp at all, as does every forward run once.
//!
//! **Steps.** The worker brackets each batch's execution with a step marker of the same kernel
//! on the runner's stream at either end ([`Markers::bracket`]) while some generation places
//! points: it stores the batch's id in the stream's step cell, which the stamps the replay runs
//! read, so every stamp names its step.
//!
//! **The kernels.** The device code is the range markers of the built-in package's kernel sources
//! (`builtin-kernels`, `sequence/range_marker`): a stamp kernel, and a clock kernel for
//! calibrations. The start compiles both from the sources its packages record through the compile
//! cache for its devices and loads them.
//!
//! **What a stamp does.** It reads `%globaltimer`, takes the next sequence number from a device
//! counter, and writes a 16-byte stamp (time, marker, step and the epoch tag below) into its slot
//! of a double buffer in pinned host storage the device writes through unified addressing.
//! Sequence number `s` writes slot `s mod N` of half `(s / N) mod 2`, `N` stamps a half; the
//! epoch `s / N` is tagged in the stamp (12 bits). The stamp that completes a half publishes the
//! half's epoch plus one in the half's `filled` word. A stamp's tagged word and a half's `filled`
//! word are stored with release semantics at system scope, so a reader that acquires a stamp's
//! tag reads its time, and one that acquires a half's `filled` word reads every stamp of the
//! half.
//!
//! **Reading.** Each worker reads its device's stamps after every batch
//! ([`Markers::read_device`]), without any device synchronization: the complete halves, then the
//! stamps of the half being filled up to the first the device has not written yet, which a later
//! read takes. A stamp is taken only when its tag is that of the epoch read; a slot of a complete
//! half without it was overwritten by a later epoch (the host fell two halves behind) and is
//! lost. A step is measured once its begin and end stamps were read; a loss discards every step
//! whose begin was read before it, since the loss may have taken any of its stamps. Steps on one
//! stream end in their launch order, so the end of a step read releases every earlier step of its
//! stream whose end was lost.
//!
//! **Spans.** At a step's end, its stamps are sorted by time and each instance's entry is paired
//! with its next exit: one span of the instance's function, its times converted from
//! `%globaltimer` to the host's clock through the device's latest calibration (a clock kernel's
//! read against the host's clock around it, taken again every [`CALIBRATION`]), its step the
//! batch's id. The spans go to the process's probe runtime (`crate::probes::close`).
//!
//! **One process, many ranks.** The markers are the process's: every rank of a block registers
//! the same instances, and a rank of another block adds its own. Everything a device writes or a
//! reader keeps (the buffers, the step cells, the steps not yet ended) is that device's, because
//! two ranks of one group run one batch id at once.

use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};
use std::error::Error as StdError;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, PoisonError, RwLock};
use std::thread::JoinHandle;

use hlse::probe::Function;
use ops::{Arguments, Image, LaunchGrid, Operand};
use platform::private::{self, PrivateAllocation};
use platform::{CudaEvent, DeviceId, DeviceRange, EventFlags, Lender, PinnedBuffer, Stream};
use registry::Closed;
use tensor::DType;

use crate::error::{Error, Result};
use service::lock;

/// `log2` of the stamps a half holds: 4096 stamps, 64 KiB.
const SHIFT: u32 = 12;

/// Stamps a half holds.
const HALF: u64 = 1 << SHIFT;

/// The tag bits of a stamp's epoch.
const TAG_MASK: u64 = 0xfff;

/// The marker ids of a step's begin and end.
const STEP_BEGIN: u32 = 0xf_fffe;
const STEP_END: u32 = 0xf_ffff;

/// The step cells a device keeps: one per stream a runner computes on, and cell 0, shared once
/// every other is taken.
const CELLS: usize = 64;

/// How often a device's reader calibrates its clock against the host's for the spans it hands
/// on.
const CALIBRATION: std::time::Duration = std::time::Duration::from_secs(10);

/// Maximum in-flight steps tracked per device before the oldest unclosed entries are evicted
/// (guards against unbounded growth when end stamps are repeatedly lost).
const MAX_LAUNCHED: usize = 4096;

/// Bounded capacity of the background clock-recalibration request queue.
const CALIBRATION_QUEUE: usize = 16;

/// What one stamp wrote, as a reader takes it from a device's buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Stamp {
    /// `%globaltimer`, nanoseconds.
    pub(crate) time: u64,
    /// `2 * instance` at an instance's entry, `2 * instance + 1` at its exit, or a step marker's
    /// id.
    pub(crate) marker: u32,
    /// The step's batch id, low 32 bits.
    pub(crate) step: u32,
}

/// What a reader took from a device's buffer, in sequence order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Read {
    /// A stamp the device wrote.
    Stamp(Stamp),
    /// Stamps the device overwrote before the reader took them.
    Lost(u64),
}

/// A step whose begin marker was launched and whose end has not been read: the stream it runs
/// on, by the stream's handle, and its batch id.
struct Launched {
    stream: usize,
    step: u32,
    batch: u64,
}

/// The package whose kernel sources hold the range markers' device code.
const PACKAGE: &str = "builtin-kernels";

/// The range markers' CUDA source among `sources`, the kernel sources of the packages a start
/// serves: `build.py` compiles the kernel the constant `function` names ([`constants`]) into a
/// cubin.
///
/// # Errors
///
/// Sources that hold no range markers.
pub(crate) fn source(sources: &ops::compute::Sources) -> ops::Result<builder::OwnedSource> {
    let file = |path: &'static str| -> ops::Result<builder::File<std::borrow::Cow<'static, str>>> {
        let text = sources.file(PACKAGE, &format!("sequence/range_marker/{path}"))?;
        Ok(builder::File {
            path: path.into(),
            text: text.text.to_string().into(),
        })
    };
    Ok(builder::Source::Cuda {
        files: vec![file("build.py")?, file("range_marker.cu")?],
        module: "build".into(),
    })
}

/// The constants of the range markers' module of `function`: `stamp`, the stamp of the device's
/// timer, or `clock`, the read of its clock for a calibration.
pub(crate) fn constants(function: &'static str) -> Vec<builder::OwnedConstant> {
    vec![("function".into(), function.into())]
}

/// The range markers' two modules (`sequence/range_marker` of `builtin-kernels`), loaded on one
/// device.
pub(crate) struct Kernels {
    /// The stamp of the device's timer at an instance's entry and exit.
    pub(crate) stamp: Arc<Image>,
    /// The read of the same clock a calibration takes.
    pub(crate) clock: Arc<Image>,
}

/// One calibration of a device's `%globaltimer` against the host's `CLOCK_REALTIME`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Clock {
    /// The device's timer, nanoseconds.
    pub(crate) gpu: u64,
    /// The host's `CLOCK_REALTIME` at the sample's midpoint.
    pub(crate) realtime: u64,
    /// Half the time the sample took on the host: the alignment's bound.
    pub(crate) uncertainty: u64,
}

/// A device's marker resources: the kernels, the master word, the counter, the step cells and
/// the double buffer, and the reader's position in it.
///
/// Field declaration order enforces drop safety for owned per-slot [`Markers`]: `views` (which
/// hold [`Lender`] leases) drop before `_lender`, which drops before the backing device/pinned
/// allocations.
struct DeviceMarkers {
    kernels: Kernels,
    /// The views the stamp and clock kernels are launched over, each leased from `_lender`.
    views: Views,
    /// What the views are leased from. Dropped after `views` and before the backing buffers.
    _lender: Lender,
    /// The stamp kernel's `u32` master word, on. Kept for the views over it.
    _switches: PrivateAllocation,
    /// The `u64` counter, then `u32[2]` written counts. Kept for the views over it.
    _counters: PrivateAllocation,
    /// `u32[CELLS]`. Kept for the views over it.
    _cells: PrivateAllocation,
    /// `[u64 time, u64 packed][2 * HALF]`.
    stamps: PinnedBuffer,
    /// `u64[2]`.
    filled: PinnedBuffer,
    /// `u64`, the clock kernel's output.
    clock_out: PinnedBuffer,
    /// The stream calibrations go on, of the device's greatest priority so that none queues
    /// behind the device's computation.
    control: Stream,
    /// Monotonic per-device 32-bit wire step token written into device stamps so concurrent groups
    /// or co-resident epoch slots sharing one GPU never collide on overlapping low-32 `BatchId`s.
    next_token: AtomicU32,
    /// The step cell of each stream that carried a marker, by the stream's handle.
    stream_cells: Mutex<HashMap<usize, usize>>,
    reader: Mutex<Reader>,
    /// The steps whose begin marker was launched and whose end was not read, in launch order.
    launched: Mutex<VecDeque<Launched>>,
    /// The calibration the spans' times are converted through, and when it was taken.
    clock: Mutex<Option<(Clock, std::time::Instant)>>,
    /// Serializes calibration sampling so at most one background recalibration writes `clock_out`
    /// at a time and worker threads never block waiting on the device.
    calibrating: AtomicBool,
}

/// The markers' memory as the kernels are lent it: one view of each buffer, which a graph that
/// captured a marker holds the lease of.
struct Views {
    switches: Operand,
    counter: Operand,
    written: Operand,
    cells: Vec<Operand>,
    stamps: Operand,
    filled: Operand,
    clock_out: Operand,
}

/// Where a device's reader stands.
#[derive(Default)]
struct Reader {
    /// The next sequence number to take.
    next: u64,
    /// The stamps of each step whose begin stamp was read and whose end stamp was not.
    steps: BTreeMap<u32, Vec<Stamp>>,
}

/// The instances the process's captures stamped: each one's function and where it was entered,
/// by its number.
#[derive(Default)]
struct Instances {
    /// Each instance's function, by its number.
    functions: Vec<String>,
    /// Each instance's number, by its function and its place (a module path, a kernel's key).
    numbers: HashMap<(String, String), u32>,
}

/// Where the spans of the process's stamps go: the probe runtime's queue.
pub(crate) type Sink = fn(Closed);

/// Shared callable span sink supporting both per-slot closures (e.g. `Arc<Probing>::close`) and
/// legacy function-pointer sinks.
type DynSink = Arc<dyn Fn(Closed) + Send + Sync>;

type CalibratorWorker = (
    crossbeam_channel::Sender<Arc<DeviceMarkers>>,
    JoinHandle<()>,
);

/// Range markers for a set of devices and the probe points each generation places.
///
/// Can be owned explicitly per `EpochSlot` via [`Markers::new`] or shared through the
/// process-default [`Markers::install`] / [`Markers::installed`] singleton during staged
/// migration. Dropping an owned [`Markers`] stops and joins its background calibration thread.
pub(crate) struct Markers {
    /// Per-device marker resources; newly added devices (such as layout expansions) install
    /// incrementally.
    devices: RwLock<BTreeMap<DeviceId, Arc<DeviceMarkers>>>,
    /// Serializes incremental device installation so concurrent epoch slots never allocate
    /// duplicate marker buffers for the same device while keeping `devices` readable on the hot
    /// path during new-device initialization.
    install_gate: Mutex<()>,
    /// The device functions each generation's graphs carry stamps for.
    points: Mutex<BTreeMap<u64, Arc<BTreeSet<String>>>>,
    instances: Mutex<Instances>,
    /// Whether some generation places points: only then does a step carry its step markers.
    recording: AtomicBool,
    sink: RwLock<DynSink>,
    /// Lazy background recalibration worker; worker threads submit non-blocking `try_send`
    /// requests here when a device's clock sample reaches [`CALIBRATION`] age.
    calibrator: Mutex<Option<CalibratorWorker>>,
}

impl Drop for Markers {
    fn drop(&mut self) {
        if let Some((tx, handle)) = lock(&self.calibrator).take() {
            drop(tx);
            let _ = handle.join();
        }
    }
}

static MARKERS: OnceLock<Arc<Markers>> = OnceLock::new();

/// The profiler of a context on `stream` that captures a forward of generation `generation`
/// replayed on `replay`: the process's markers with the generation's points while the stream
/// captures, because a graph is what runs them at every step; none for a forward run once, a
/// generation that places no point or a process without markers.
///
/// A runner gives the result to `ops::Context::set_profiler` before it runs the forward it
/// captures.
pub(crate) fn profiler(
    stream: &Stream,
    replay: &Stream,
    generation: u64,
) -> Option<Arc<dyn ops::Profiler>> {
    MARKERS.get()?.profiler(stream, replay, generation)
}

/// The profiler of one capture: the process's markers, with the capture's generation's points.
struct Capture {
    markers: Arc<Markers>,
    /// The handle of the stream the captured graph is replayed on, whose step cell its stamps
    /// read: a graph captured beside the runner's, on a stream of its own, replays on the
    /// runner's.
    replay: usize,
    points: Arc<BTreeSet<String>>,
}

impl ops::Profiler for Capture {
    fn enter(
        &self,
        function: &str,
        path: &str,
        stream: &Stream,
    ) -> std::result::Result<Option<u32>, Box<dyn StdError + Send + Sync>> {
        if !self.points.contains(function) {
            return Ok(None);
        }
        let instance = self.markers.register(function, path)?;
        self.markers.launch(stream, self.replay, 2 * instance)?;
        Ok(Some(instance))
    }

    fn exit(
        &self,
        instance: u32,
        stream: &Stream,
    ) -> std::result::Result<(), Box<dyn StdError + Send + Sync>> {
        self.markers.launch(stream, self.replay, 2 * instance + 1)?;
        Ok(())
    }

    fn launch(
        &self,
        operator: &str,
        key: &str,
        path: &str,
        stream: &Stream,
    ) -> std::result::Result<Option<u32>, Box<dyn StdError + Send + Sync>> {
        let function = registry::kernel_function(operator);
        if !self.points.contains(function.name()) {
            return Ok(None);
        }
        let instance = self
            .markers
            .register(function.name(), &format!("{path} {key}"))?;
        self.markers.launch(stream, self.replay, 2 * instance)?;
        Ok(Some(instance))
    }

    fn launched(
        &self,
        instance: u32,
        stream: &Stream,
    ) -> std::result::Result<(), Box<dyn StdError + Send + Sync>> {
        self.markers.launch(stream, self.replay, 2 * instance + 1)?;
        Ok(())
    }
}

/// Installs entries into `devices` for every `(device, input)` whose `DeviceId` is not yet
/// present, serializing installation via `gate` while leaving `devices` readable during `build`
/// so active workers on already-installed devices never block on new-device setup.
fn install_missing<I, T>(
    devices: &RwLock<BTreeMap<DeviceId, Arc<T>>>,
    gate: &Mutex<()>,
    inputs: Vec<(DeviceId, I)>,
    mut build: impl FnMut(DeviceId, I) -> Result<T>,
) -> Result<()> {
    let _guard = lock(gate);
    for (device, input) in inputs {
        if devices
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .contains_key(&device)
        {
            continue;
        }
        let created = Arc::new(build(device, input)?);
        devices
            .write()
            .unwrap_or_else(PoisonError::into_inner)
            .insert(device, created);
    }
    Ok(())
}

impl Markers {
    /// Creates an isolated [`Markers`] instance owning per-device buffers for `kernels` and
    /// delivering completed spans to `sink`, without touching the process-global singleton.
    ///
    /// # Errors
    ///
    /// Fails when a device cannot allocate its marker buffers.
    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "wired to per-slot EpochSlot ownership in post-Wave-2 convergence"
        )
    )]
    pub(crate) fn new(
        kernels: Vec<(DeviceId, Kernels)>,
        sink: Arc<dyn Fn(Closed) + Send + Sync>,
    ) -> Result<Arc<Self>> {
        let markers = Arc::new(Self {
            devices: RwLock::new(BTreeMap::new()),
            install_gate: Mutex::new(()),
            points: Mutex::new(BTreeMap::new()),
            instances: Mutex::default(),
            recording: AtomicBool::new(false),
            sink: RwLock::new(sink),
            calibrator: Mutex::new(None),
        });
        install_missing(
            &markers.devices,
            &markers.install_gate,
            kernels,
            DeviceMarkers::new,
        )?;
        Ok(markers)
    }

    /// Installs or extends the process's markers on every device of `kernels`, each with its
    /// loaded stamp and clock modules (`sequence/range_marker` of `builtin-kernels`), handing the
    /// spans of their stamps to `sink`. Devices already installed in this process reuse their
    /// existing buffers without duplicating GPU allocations, while new devices (for example when
    /// a successor epoch slot expands to more GPUs) are installed incrementally. A graph captured
    /// from here on carries the points its generation places ([`profiler`]).
    ///
    /// # Errors
    ///
    /// Fails when a newly installed device cannot allocate its buffers.
    pub(crate) fn install(kernels: Vec<(DeviceId, Kernels)>, sink: Sink) -> Result<Arc<Self>> {
        let dyn_sink: DynSink = Arc::new(sink);
        let markers = Arc::clone(MARKERS.get_or_init(|| {
            Arc::new(Self {
                devices: RwLock::new(BTreeMap::new()),
                install_gate: Mutex::new(()),
                points: Mutex::new(BTreeMap::new()),
                instances: Mutex::default(),
                recording: AtomicBool::new(false),
                sink: RwLock::new(Arc::clone(&dyn_sink)),
                calibrator: Mutex::new(None),
            })
        }));
        *markers.sink.write().unwrap_or_else(PoisonError::into_inner) = dyn_sink;
        install_missing(
            &markers.devices,
            &markers.install_gate,
            kernels,
            DeviceMarkers::new,
        )?;
        Ok(markers)
    }

    /// The process's markers, once installed.
    pub(crate) fn installed() -> Option<&'static Arc<Self>> {
        MARKERS.get()
    }

    /// Returns an [`ops::Profiler`] bound to this [`Markers`] instance for a capture on `stream`
    /// replayed on `replay` at `generation`, or `None` if `stream` is not capturing or
    /// `generation` places no device points.
    pub(crate) fn profiler(
        self: &Arc<Self>,
        stream: &Stream,
        replay: &Stream,
        generation: u64,
    ) -> Option<Arc<dyn ops::Profiler>> {
        let capturing = stream
            .capture_status()
            .is_ok_and(|status| status != platform::CaptureStatus::None);
        let points = self.points(generation);
        if !capturing || points.is_empty() {
            return None;
        }

        Some(Arc::new(Capture {
            markers: Arc::clone(self),
            replay: replay.raw(),
            points,
        }))
    }

    /// Releases the dedicated step cell and any unclosed step state tracked for `stream` on
    /// `device` when a runner stream is destroyed, preventing cell exhaustion and `CUstream`
    /// handle ABA reuse.
    #[expect(
        dead_code,
        reason = "wired to Cuda::drop in runner/graphs/update.rs in post-Wave-2 convergence"
    )]
    pub(crate) fn unregister_stream(&self, device: DeviceId, stream: usize) {
        if let Ok(markers) = self.device(device) {
            markers.unregister_stream(stream);
        }
    }

    /// Places the device functions `points` in generation `generation`'s graphs: what every
    /// capture of it follows.
    pub(crate) fn place(&self, generation: u64, points: Arc<BTreeSet<String>>) {
        let mut placed = lock(&self.points);
        placed.insert(generation, points);
        let recording = placed.values().any(|points| !points.is_empty());
        self.recording.store(recording, Ordering::Release);
    }

    /// Retires all placed point entries strictly superseded by `active_floor` (keeping the
    /// effective entry for `active_floor` itself) and recomputes `recording` so step-marker
    /// launches stop once no active generation attaches to device functions.
    pub(crate) fn retire_before(&self, active_floor: u64) {
        let mut placed = lock(&self.points);
        let keep_floor = placed
            .range(..=active_floor)
            .next_back()
            .map(|(&generation, _)| generation);
        if let Some(floor) = keep_floor {
            placed.retain(|&generation, _| generation >= floor);
        } else {
            placed.clear();
        }
        let recording = placed.values().any(|points| !points.is_empty());
        self.recording.store(recording, Ordering::Release);
    }

    /// The device functions generation `generation`'s graphs carry stamps for; the latest
    /// placed generation's below it for one placed nothing of its own.
    pub(crate) fn points(&self, generation: u64) -> Arc<BTreeSet<String>> {
        lock(&self.points)
            .range(..=generation)
            .next_back()
            .map(|(_, points)| Arc::clone(points))
            .unwrap_or_default()
    }

    /// Whether generation `next` places other points than generation `serving`: every bucket of
    /// such a generation is captured again.
    pub(crate) fn moved(&self, serving: u64, next: u64) -> bool {
        self.points(serving) != self.points(next)
    }

    /// The number of the instance of `function` at `place`, naming it on first sight.
    fn register(&self, function: &str, place: &str) -> Result<u32> {
        let mut instances = lock(&self.instances);
        let key = (function.to_owned(), place.to_owned());
        if let Some(&number) = instances.numbers.get(&key) {
            return Ok(number);
        }
        let number = u32::try_from(instances.functions.len())
            .ok()
            .filter(|number| 2 * *number < STEP_BEGIN)
            .ok_or_else(|| {
                Error::Invalid(format!(
                    "{} probed instances exceed the range markers' id space",
                    instances.functions.len()
                ))
            })?;
        instances.functions.push(function.to_owned());
        instances.numbers.insert(key, number);
        Ok(number)
    }

    fn device(&self, device: DeviceId) -> Result<Arc<DeviceMarkers>> {
        self.devices
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .get(&device)
            .cloned()
            .ok_or_else(|| Error::Invalid(format!("no range markers on {device}")))
    }

    /// Launches marker `marker` (`2 * instance` at the entry, `+ 1` at the exit) on `stream`,
    /// captured when the stream captures, for a graph replayed on the stream of handle `replay`:
    /// the marker reads that stream's step cell, which the replay's step markers write, whichever
    /// stream captured it.
    fn launch(&self, stream: &Stream, replay: usize, marker: u32) -> Result<()> {
        let markers = self.device(stream.device())?;
        let cell = markers.cell(replay);
        markers.launch(stream, marker, cell, None)
    }

    /// Runs `run`, the launches of step `step` (a batch id) on `stream`, the runner's
    /// computation stream, between the step's begin marker and its end marker while some
    /// generation places points. The end is launched right behind the step's last launch,
    /// whatever `run` returns, so every step whose begin marker was launched has its end
    /// launched. Otherwise `run` runs alone.
    ///
    /// # Errors
    ///
    /// When the stream's device has no markers or a marker's launch fails; `run`'s own result
    /// is the value.
    pub(crate) fn bracket<T>(
        &self,
        stream: &Stream,
        step: u64,
        run: impl FnOnce() -> T,
    ) -> Result<T> {
        if !self.recording.load(Ordering::Acquire) {
            return Ok(run());
        }
        self.device(stream.device())?.bracket(stream, step, run)
    }

    /// Reads `device`'s stamps, its complete halves and the written stamps of the half being
    /// filled, and hands on the spans of the steps that ended. Never waits for the device.
    pub(crate) fn read_device(&self, device: DeviceId) {
        let Ok(markers) = self.device(device) else {
            return;
        };
        let read = markers.read();
        if read.is_empty() {
            return;
        }
        let sink = Arc::clone(&self.sink.read().unwrap_or_else(PoisonError::into_inner));
        for closed in self.spans(&markers, &read) {
            sink(closed);
        }
    }

    /// Returns `device`'s latest calibration without blocking the caller; if the calibration is
    /// absent or at least [`CALIBRATION`] old, schedules an asynchronous recalibration on the
    /// background `marker-clock` thread.
    fn clock_for(&self, device: &Arc<DeviceMarkers>) -> Option<Clock> {
        let held = *lock(&device.clock);
        let stale = match held {
            Some((_, taken)) => taken.elapsed() >= CALIBRATION,
            None => true,
        };
        if stale
            && device
                .calibrating
                .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
        {
            self.schedule_calibration(Arc::clone(device));
        }
        held.map(|(clock, _)| clock)
    }

    /// Queues `device` for non-blocking background clock recalibration, clearing `calibrating`
    /// immediately if the background queue is full or the thread could not be spawned.
    fn schedule_calibration(&self, device: Arc<DeviceMarkers>) {
        let sender = {
            let mut slot = lock(&self.calibrator);
            if slot.is_none() {
                let (tx, rx) = crossbeam_channel::bounded::<Arc<DeviceMarkers>>(CALIBRATION_QUEUE);
                match std::thread::Builder::new()
                    .name("marker-clock".to_owned())
                    .spawn(move || {
                        for target in rx {
                            target.recalibrate();
                        }
                    }) {
                    Ok(handle) => *slot = Some((tx, handle)),
                    Err(error) => {
                        tracing::warn!(%error, "failed to spawn marker-clock calibration thread");
                        device.calibrating.store(false, Ordering::Release);
                        return;
                    }
                }
            }
            slot.as_ref().map(|(tx, _)| tx.clone())
        };
        if let Some(sender) = sender {
            if sender.try_send(Arc::clone(&device)).is_err() {
                device.calibrating.store(false, Ordering::Release);
            }
        } else {
            device.calibrating.store(false, Ordering::Release);
        }
    }

    /// The spans of the steps whose end stamp `read` holds, by the rules of the module
    /// documentation's **Reading** and **Spans**.
    fn spans(&self, device: &Arc<DeviceMarkers>, read: &[Read]) -> Vec<Closed> {
        let measured = device.drain_ended(read);
        if measured.is_empty() {
            return Vec::new();
        }
        let Some(clock) = self.clock_for(device) else {
            return Vec::new();
        };
        let instances = lock(&self.instances);
        let mut spans = Vec::new();
        for (batch, mut open) in measured {
            for (instance, start, end) in pairs(&mut open) {
                let Some(function) = instances.functions.get(instance as usize) else {
                    continue;
                };
                let device_function = Function::new(function.clone(), true);
                spans.push(Closed::new(
                    device_function,
                    host_time(&clock, start),
                    host_time(&clock, end),
                    batch,
                ));
            }
        }
        spans
    }
}

/// Removes `stream` from `cells` and discards any unclosed step state launched on `stream` so a
/// recycled `CUstream` handle never collides with abandoned steps or permanently consumes a cell.
fn unregister_stream_state(
    cells: &mut HashMap<usize, usize>,
    launched: &mut VecDeque<Launched>,
    open_steps: &mut BTreeMap<u32, Vec<Stamp>>,
    stream: usize,
) {
    cells.remove(&stream);
    let mut dropped_tokens = Vec::new();
    launched.retain(|entry| {
        if entry.stream == stream {
            dropped_tokens.push(entry.step);
            false
        } else {
            true
        }
    });
    for token in dropped_tokens {
        open_steps.remove(&token);
    }
}

/// The lowest free dedicated step cell (`1..CELLS`) of a device whose live streams hold `cells`,
/// or the shared cell 0 once every dedicated cell is currently occupied.
fn next_cell(cells: &HashMap<usize, usize>) -> usize {
    let mut occupied = [false; CELLS];
    for &cell in cells.values() {
        if cell < CELLS {
            occupied[cell] = true;
        }
    }
    (1..CELLS).find(|&cell| !occupied[cell]).unwrap_or(0)
}

/// Takes `read`, a device's stamps in sequence order, into `steps`, the stamps of each step whose
/// begin stamp was read and whose end was not, and returns each step whose end stamp it holds:
/// its batch id's low 32 bits, the end's time and the step's stamps, `None` when its begin was not
/// read. A begin stamp opens its step; an instance's stamp joins its step when that is open and
/// is dropped otherwise; a loss discards every open step, since it may have taken any of their
/// stamps.
fn end_steps(
    steps: &mut BTreeMap<u32, Vec<Stamp>>,
    read: &[Read],
) -> Vec<(u32, u64, Option<Vec<Stamp>>)> {
    let mut ended = Vec::new();
    for read in read {
        match *read {
            Read::Lost(_) => steps.clear(),
            Read::Stamp(stamp) => match stamp.marker {
                STEP_BEGIN => steps.entry(stamp.step).or_default().push(stamp),
                STEP_END => ended.push((stamp.step, stamp.time, steps.remove(&stamp.step))),
                _ => {
                    if let Some(open) = steps.get_mut(&stamp.step) {
                        open.push(stamp);
                    }
                }
            },
        }
    }
    ended
}

/// Releases step `step`, whose end stamp was read, from `launched`: its entry, and every earlier
/// entry of its stream, which ended before it in stream order and whose end stamp was lost.
/// Returns the step's batch and the steps released whose ends were lost; `None` for a step no
/// entry names.
fn release(launched: &mut VecDeque<Launched>, step: u32) -> Option<(u64, Vec<u32>)> {
    let position = launched.iter().position(|entry| entry.step == step)?;
    let stream = launched[position].stream;
    let batch = launched[position].batch;

    let mut lost = Vec::new();
    let mut index = 0;
    launched.retain(|entry| {
        let at = index;
        index += 1;
        if at == position {
            return false;
        }
        if at < position && entry.stream == stream {
            lost.push(entry.step);
            return false;
        }
        true
    });
    Some((batch, lost))
}

/// The instance pairs among one step's stamps, sorted by time: each instance's entry paired with
/// its next exit, as `(instance, start, end)` in `%globaltimer` nanoseconds, in the order they
/// began. A step marker's stamp is passed over.
fn pairs(stamps: &mut [Stamp]) -> Vec<(u32, u64, u64)> {
    stamps.sort_unstable_by_key(|stamp| (stamp.time, stamp.marker));

    let mut entered: HashMap<u32, Vec<u64>> = HashMap::new();
    let mut spans = Vec::new();
    for stamp in stamps.iter().filter(|stamp| stamp.marker < STEP_BEGIN) {
        let instance = stamp.marker / 2;
        if stamp.marker % 2 == 0 {
            entered.entry(instance).or_default().push(stamp.time);
        } else if let Some(start) = entered.get_mut(&instance).and_then(Vec::pop) {
            spans.push((instance, start, stamp.time));
        }
    }
    spans.sort_unstable_by_key(|&(_, start, _)| start);
    spans
}

/// `%globaltimer` nanoseconds `gpu` on the host's `CLOCK_REALTIME`, through `clock`, a
/// calibration sample of the device's clock against the host's.
pub(crate) fn host_time(clock: &Clock, gpu: u64) -> u64 {
    let offset = i128::from(clock.realtime) - i128::from(clock.gpu);
    u64::try_from(i128::from(gpu) + offset).unwrap_or(0)
}

/// Notes `stamps` lost at the current position of a read: `taken` states them in sequence order,
/// one entry for a run of them.
fn lose(taken: &mut Vec<Read>, stamps: u64) {
    match taken.last_mut() {
        Some(Read::Lost(lost)) => *lost += stamps,
        _ => taken.push(Read::Lost(stamps)),
    }
}

impl DeviceMarkers {
    fn new(device: DeviceId, kernels: Kernels) -> Result<Self> {
        let control = Stream::with_side_priority(device)?;
        let switches = private::allocate(device, 4)?;
        let counters = private::allocate(device, 16)?;
        let cells = private::allocate(device, 4 * CELLS)?;
        let mut stamps = PinnedBuffer::new(device, (16 * 2 * HALF) as usize)?;
        let mut filled = PinnedBuffer::new(device, 16)?;
        let mut clock_out = PinnedBuffer::new(device, 8)?;

        // Every slot starts tagged with an epoch no write of the first two epochs carries.
        // SAFETY: no device work addresses the buffers yet.
        unsafe {
            for slot in stamps.as_mut_slice().as_chunks_mut::<16>().0 {
                slot[..8].fill(0);
                slot[8..].copy_from_slice(&(TAG_MASK << 20).to_le_bytes());
            }
            filled.as_mut_slice().fill(0);
            clock_out.as_mut_slice().fill(0);
        }

        let lender = Lender::new();
        // Each range is one of the buffers above, as the buffer states it, or a part of one.
        let lend = |range: DeviceRange| {
            // SAFETY: the buffers are the markers', which a process static holds and never
            // releases, so every range stays mapped for the process's life.
            unsafe { lender.lease(range) }
        };
        let words = |allocation: &PrivateAllocation| lend(allocation.range());
        // The stamp kernel's master word, on for the markers' life: a stamp is launched only
        // where a probe attached, so none is switched off. The words the markers' views read are
        // filled on the control stream before any launch; the fills hold the lender's leases until
        // the device passed them.
        let mut filled_words = platform::fill_u32(&words(&switches), 1, &control)?;
        filled_words.join(platform::fill_u32(&words(&counters), 0, &control)?)?;
        filled_words.join(platform::fill_u32(&words(&cells), 0, &control)?)?;
        filled_words.wait()?;
        let view = |range: DeviceRange| -> Result<Operand> {
            Ok(Operand::leased(
                &lend(range),
                DType::U8,
                &[range.bytes() as u64],
            )?)
        };
        let counter_words = counters.range();
        let cell_words = cells.range();
        let views = Views {
            switches: view(switches.range())?,
            counter: view(counter_words.slice(0, 8)?)?,
            written: view(counter_words.slice(8, 8)?)?,
            cells: (0..CELLS)
                .map(|cell| view(cell_words.slice(4 * cell, 4)?))
                .collect::<Result<_>>()?,
            stamps: view(DeviceRange::from(&stamps))?,
            filled: view(DeviceRange::from(&filled))?,
            clock_out: view(DeviceRange::from(&clock_out))?,
        };

        let device_markers = Self {
            kernels,
            views,
            _lender: lender,
            _switches: switches,
            _counters: counters,
            _cells: cells,
            stamps,
            filled,
            clock_out,
            control,
            next_token: AtomicU32::new(1),
            stream_cells: Mutex::new(HashMap::new()),
            reader: Mutex::new(Reader::default()),
            launched: Mutex::new(VecDeque::new()),
            clock: Mutex::new(None),
            calibrating: AtomicBool::new(false),
        };
        // Take one initial calibration during startup so the serving hot path (`read_device`)
        // always has an accurate host/device offset without ever synchronizing on a worker thread.
        device_markers.recalibrate();
        Ok(device_markers)
    }

    /// The step cell of the stream of handle `stream`: the one it was first given, or the lowest
    /// free one, or the shared cell once every cell is taken. A step marker and an instance's
    /// stamp on the same stream resolve the same cell whichever comes first, so a stamp a
    /// capture records before the stream's first step reads the steps its step markers write.
    fn cell(&self, stream: usize) -> usize {
        let mut cells = lock(&self.stream_cells);
        if let Some(&cell) = cells.get(&stream) {
            return cell;
        }
        let cell = next_cell(&cells);
        cells.insert(stream, cell);
        cell
    }

    /// Releases `stream`'s step cell and purges any unclosed step state owned by `stream`.
    fn unregister_stream(&self, stream: usize) {
        let mut cells = lock(&self.stream_cells);
        let mut launched = lock(&self.launched);
        let mut reader = lock(&self.reader);
        unregister_stream_state(&mut cells, &mut launched, &mut reader.steps, stream);
    }

    /// Runs `run` between step `step`'s begin and end markers on `stream`, recording the launched
    /// step so its stamps pair with its batch id. Uses an RAII guard so `STEP_END` is still
    /// emitted if `run` unwinds.
    fn bracket<T>(&self, stream: &Stream, step: u64, run: impl FnOnce() -> T) -> Result<T> {
        struct StepEndGuard<'a> {
            markers: &'a DeviceMarkers,
            stream: &'a Stream,
            cell: usize,
            token: u32,
            armed: bool,
        }

        impl Drop for StepEndGuard<'_> {
            fn drop(&mut self) {
                if self.armed {
                    let _ = self
                        .markers
                        .launch(self.stream, STEP_END, self.cell, Some(self.token));
                }
            }
        }

        let cell = self.cell(stream.raw());
        // Allocate a device-unique 32-bit wire token instead of truncating `step` (`batch_id`), so
        // concurrent groups or co-resident epoch slots running the same `BatchId` on one GPU never
        // collide in `launched` or `reader.steps`.
        let token = self.next_token.fetch_add(1, Ordering::Relaxed);

        self.launch(stream, STEP_BEGIN, cell, Some(token))?;
        let evicted = {
            let mut launched = lock(&self.launched);
            let mut evicted = Vec::new();
            while launched.len() >= MAX_LAUNCHED {
                if let Some(old) = launched.pop_front() {
                    evicted.push(old.step);
                }
            }
            launched.push_back(Launched {
                stream: stream.raw(),
                step: token,
                batch: step,
            });
            evicted
        };
        if !evicted.is_empty() {
            let mut reader = lock(&self.reader);
            for old_step in evicted {
                reader.steps.remove(&old_step);
            }
        }

        let mut guard = StepEndGuard {
            markers: self,
            stream,
            cell,
            token,
            armed: true,
        };
        let ran = run();
        guard.armed = false;
        self.launch(stream, STEP_END, cell, Some(token))?;
        Ok(ran)
    }

    /// Consumes `read` into the device's open steps and returns each completed step's batch id
    /// and stamps, discarding earlier steps on the same stream whose end stamps were lost.
    fn drain_ended(&self, read: &[Read]) -> Vec<(u64, Vec<Stamp>)> {
        let ended = end_steps(&mut lock(&self.reader).steps, read);
        if ended.is_empty() {
            return Vec::new();
        }

        let mut lost_ends = Vec::new();
        let mut measured = Vec::new();
        {
            let mut launched = lock(&self.launched);
            for (step, _, open) in ended {
                // A step no bracket of this process launched is not measured.
                let Some((batch, lost)) = release(&mut launched, step) else {
                    continue;
                };
                lost_ends.extend(lost);
                if let Some(open) = open {
                    measured.push((batch, open));
                }
            }
        }
        // The earlier steps of a stream whose ends were lost are not measured: what was read of
        // them goes.
        if !lost_ends.is_empty() {
            let mut reader = lock(&self.reader);
            for step in lost_ends {
                reader.steps.remove(&step);
            }
        }
        measured
    }

    /// Returns the currently stored calibration without triggering any device work.
    #[cfg(test)]
    fn clock(&self) -> Option<Clock> {
        lock(&self.clock).map(|(clock, _)| clock)
    }

    /// Runs up to 3 calibration samples on `self.control` (using a blocking-sync CUDA event,
    /// never a stream host callback) and stores the tightest sample. Runs only during device
    /// initialization or on the dedicated background `marker-clock` thread.
    fn recalibrate(&self) {
        struct ClearFlag<'a>(&'a AtomicBool);
        impl Drop for ClearFlag<'_> {
            fn drop(&mut self) {
                self.0.store(false, Ordering::Release);
            }
        }
        let _clear = ClearFlag(&self.calibrating);

        let event = CudaEvent::new(EventFlags {
            timing: false,
            blocking: true,
            external: false,
        });
        // The least uncertain of a few samples: one queued behind other work is wide.
        let sample = (0..3)
            .filter_map(|_| self.sample(&event).ok())
            .min_by_key(|sample| sample.uncertainty);
        if let Some(sample) = sample {
            *lock(&self.clock) = Some((sample, std::time::Instant::now()));
        }
    }

    /// Launches the stamp kernel on `stream`: an instance's marker, or with `step` a step marker.
    fn launch(&self, stream: &Stream, marker: u32, cell: usize, step: Option<u32>) -> Result<()> {
        let views = &self.views;
        let cell = views.cells.get(cell).ok_or_else(|| {
            Error::Invariant(format!(
                "marker cell {cell} past the {CELLS} the markers hold"
            ))
        })?;
        // Each word names the stamp kernel's parameter it fills; the launch holds them to the
        // module's signature.
        let mut arguments = Arguments::new("range_marker");
        arguments
            .pointer("switches", &views.switches)
            .u32("klass", 0)
            .u32("marker", marker)
            .pointer("cell", cell)
            .u32("mark", u32::from(step.is_some()))
            .u32("step", step.unwrap_or(0))
            .pointer("counter", &views.counter)
            .pointer("written", &views.written)
            .pointer("stamps", &views.stamps)
            .pointer("filled", &views.filled)
            .u32("shift", SHIFT);

        // Every buffer the arguments address lives with the process's markers, past every replay
        // of a graph that captured the launch.
        self.kernels
            .stamp
            .launch(LaunchGrid::linear(1)?, &mut arguments, stream)?;
        Ok(())
    }

    /// The word at `index` of the pinned host storage `buffer`, as an atomic the device writes.
    fn word(buffer: &PinnedBuffer, index: usize) -> &AtomicU64 {
        // SAFETY: `buffer` is pinned host storage of whole, aligned `u64` words that lives as long
        // as the markers, `index` lies in it (every caller's index is within its buffer's
        // layout), and the device writes its words only with atomic stores.
        unsafe { AtomicU64::from_ptr(buffer.as_ptr().cast::<u64>().add(index)) }
    }

    /// The `filled` word of `half`, acquired: a half it shows complete has every stamp visible.
    fn filled(&self, half: u64) -> u64 {
        Self::word(&self.filled, half as usize).load(Ordering::Acquire)
    }

    /// The two words of sequence number `sequence`'s slot, `(time, packed)`, read with seqlock
    /// validation: `packed` is acquired before `time` and re-checked after an Acquire fence so a
    /// concurrent device overwrite two epochs later cannot tear `time` against an older `packed`.
    fn slot(&self, sequence: u64) -> Option<(u64, u64)> {
        let index = (((sequence >> SHIFT) & 1) * HALF + (sequence & (HALF - 1))) as usize;
        let packed_word = Self::word(&self.stamps, 2 * index + 1);
        let time_word = Self::word(&self.stamps, 2 * index);
        let packed_before = packed_word.load(Ordering::Acquire);
        let time = time_word.load(Ordering::Acquire);
        std::sync::atomic::fence(Ordering::Acquire);
        let packed_after = packed_word.load(Ordering::Relaxed);
        (packed_before == packed_after).then_some((time, packed_before))
    }

    /// Takes what the device wrote since the last read, in sequence order: every stamp of the
    /// complete halves, a [`Read::Lost`] where the device overwrote stamps before they were read,
    /// then the stamps of the half being filled up to the first the device has not written yet,
    /// which a later read takes.
    fn read(&self) -> Vec<Read> {
        let mut reader = lock(&self.reader);
        let mut taken = Vec::new();
        let completed = self.filled(0).max(self.filled(1));

        // The device is filling epoch `completed` (or a later one, before its predecessor shows
        // complete); a half two epochs behind it was overwritten.
        let oldest = completed.saturating_sub(1);
        if reader.next >> SHIFT < oldest {
            let resumed = oldest << SHIFT;
            let skipped = resumed - reader.next;
            lose(&mut taken, skipped);
            reader.next = resumed;
        }

        // A complete half: its acquired `filled` word makes every stamp of it visible, so a slot
        // without the epoch's tag (or torn by a later epoch's overwrite) was lost.
        loop {
            let epoch = reader.next >> SHIFT;
            if self.filled(epoch & 1) != epoch + 1 {
                break;
            }
            while reader.next >> SHIFT == epoch {
                match self.slot(reader.next).and_then(|words| stamp(words, epoch)) {
                    Some(stamp) => taken.push(Read::Stamp(stamp)),
                    None => lose(&mut taken, 1),
                }
                reader.next += 1;
            }
        }

        // The half being filled: its stamps up to the first the device has not written yet.
        // Retry once if a slot transitioned from empty to written mid-read.
        let epoch = reader.next >> SHIFT;
        while reader.next >> SHIFT == epoch {
            let words = self.slot(reader.next).or_else(|| self.slot(reader.next));
            match words.and_then(|words| stamp(words, epoch)) {
                Some(stamp) => taken.push(Read::Stamp(stamp)),
                None => break,
            }
            reader.next += 1;
        }
        taken
    }

    /// One calibration sample: launches the clock kernel (`hlse_clock`) on `self.control`,
    /// brackets it with host `CLOCK_REALTIME` before the launch and right after a blocking-sync
    /// CUDA event signals completion, and reads `%globaltimer` from pinned host memory. Never
    /// installs a stream host callback (`cuLaunchHostFunc`).
    fn sample(&self, done: &CudaEvent) -> Result<Clock> {
        let mut arguments = Arguments::new("range_marker");
        arguments.pointer("out", &self.views.clock_out);
        let before = realtime();
        self.kernels
            .clock
            .launch(LaunchGrid::linear(1)?, &mut arguments, &self.control)?;
        done.record(&self.control)?;
        done.synchronize()?;
        let after = realtime();
        let gpu = Self::word(&self.clock_out, 0).load(Ordering::Acquire);

        let span = after.saturating_sub(before);
        Ok(Clock {
            gpu,
            realtime: before + span / 2,
            uncertainty: span / 2,
        })
    }
}

/// The host's `CLOCK_REALTIME`, nanoseconds.
pub(crate) fn realtime() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |elapsed| elapsed.as_nanos() as u64)
}

/// The epoch tag of a stamp's packed word.
fn tag(packed: u64) -> u64 {
    (packed >> 20) & TAG_MASK
}

/// The stamp of the slot words `(time, packed)` if it carries `epoch`'s tag.
fn stamp((time, packed): (u64, u64), epoch: u64) -> Option<Stamp> {
    (tag(packed) == epoch & TAG_MASK).then_some(Stamp {
        time,
        marker: (packed & 0xf_ffff) as u32,
        step: (packed >> 32) as u32,
    })
}

#[cfg(test)]
mod tests;
