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
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, PoisonError, RwLock};

use hlse::probe::Function;
use ops::{Arguments, Image, LaunchGrid, Operand};
use platform::private::{self, PrivateAllocation};
use platform::{DeviceId, DeviceRange, Lender, PinnedBuffer, Stream};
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
struct DeviceMarkers {
    kernels: Kernels,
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
    /// The views the stamp and clock kernels are launched over, each leased from `lender`.
    views: Views,
    /// What the views are leased from. The markers live as long as the process (`MARKERS`), so
    /// no release of their memory ever waits for it.
    _lender: Lender,
    /// The stream calibrations go on, of the device's greatest priority so that none queues
    /// behind the device's computation.
    control: Stream,
    /// The step cell of each stream that carried a marker, by the stream's handle.
    stream_cells: Mutex<HashMap<usize, usize>>,
    reader: Mutex<Reader>,
    /// The steps whose begin marker was launched and whose end was not read, in launch order.
    launched: Mutex<VecDeque<Launched>>,
    /// The calibration the spans' times are converted through, and when it was taken.
    clock: Mutex<Option<(Clock, std::time::Instant)>>,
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

/// The range markers of this process's devices and the points each generation places.
pub(crate) struct Markers {
    /// Per-device marker resources, retained for the process lifetime so co-resident and
    /// successor epoch slots reuse existing buffers without duplicating GPU allocations while
    /// newly added devices (such as layout expansions) install incrementally.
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
    sink: Sink,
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
    let markers = MARKERS.get()?;
    let capturing = stream
        .capture_status()
        .is_ok_and(|status| status != platform::CaptureStatus::None);
    let points = markers.points(generation);
    if !capturing || points.is_empty() {
        return None;
    }

    Some(Arc::new(Capture {
        markers: Arc::clone(markers),
        replay: replay.raw(),
        points,
    }))
}

/// The function a module instance of the model library's class `class` is entered as: its
/// `forward`, the class's path joined by `::` (`models.qwen3.transformer.TransformerLayer` is
/// `models::qwen3::transformer::TransformerLayer::forward`). A probed module's function reports
/// its own name, which is kept.
fn function_of(class: &str) -> String {
    match class.contains("::") {
        true => class.to_owned(),
        false => format!("{}::forward", class.replace('.', "::")),
    }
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
        class: &str,
        path: &str,
        stream: &Stream,
    ) -> std::result::Result<Option<u32>, Box<dyn StdError + Send + Sync>> {
        let function = function_of(class);
        if !self.points.contains(&function) {
            return Ok(None);
        }
        let instance = self.markers.register(&function, path)?;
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
        let markers = Arc::clone(MARKERS.get_or_init(|| {
            Arc::new(Self {
                devices: RwLock::new(BTreeMap::new()),
                install_gate: Mutex::new(()),
                points: Mutex::new(BTreeMap::new()),
                instances: Mutex::default(),
                recording: AtomicBool::new(false),
                sink,
            })
        }));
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

    /// Places the device functions `points` in generation `generation`'s graphs: what every
    /// capture of it follows.
    pub(crate) fn place(&self, generation: u64, points: Arc<BTreeSet<String>>) {
        let mut placed = lock(&self.points);
        placed.insert(generation, points);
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
        for closed in self.spans(&markers, &read) {
            (self.sink)(closed);
        }
    }

    /// The spans of the steps whose end stamp `read` holds, by the rules of the module
    /// documentation's **Reading** and **Spans**.
    fn spans(&self, device: &DeviceMarkers, read: &[Read]) -> Vec<Closed> {
        let measured = device.drain_ended(read);
        if measured.is_empty() {
            return Vec::new();
        }
        let Some(clock) = device.clock() else {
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

/// The next free step cell of a device whose streams hold `cells`, or the shared cell 0 once
/// every other is taken.
fn next_cell(cells: &HashMap<usize, usize>) -> usize {
    let next = cells.values().copied().max().unwrap_or(0) + 1;
    if next < CELLS { next } else { 0 }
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
        let control = Stream::with_greatest_priority(device)?;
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

        Ok(Self {
            kernels,
            _switches: switches,
            _counters: counters,
            _cells: cells,
            stamps,
            filled,
            clock_out,
            views,
            _lender: lender,
            control,
            stream_cells: Mutex::new(HashMap::new()),
            reader: Mutex::new(Reader::default()),
            launched: Mutex::new(VecDeque::new()),
            clock: Mutex::new(None),
        })
    }

    /// The step cell of the stream of handle `stream`: the one it was first given, or the next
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

    /// Runs `run` between step `step`'s begin and end markers on `stream`, recording the launched
    /// step so its stamps pair with its batch id.
    fn bracket<T>(&self, stream: &Stream, step: u64, run: impl FnOnce() -> T) -> Result<T> {
        let cell = self.cell(stream.raw());

        // A stamp carries the low 32 bits of the batch id.
        self.launch(stream, STEP_BEGIN, cell, Some(step as u32))?;
        lock(&self.launched).push_back(Launched {
            stream: stream.raw(),
            step: step as u32,
            batch: step,
        });
        let ran = run();
        self.launch(stream, STEP_END, cell, Some(step as u32))?;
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

    /// The calibration this device's spans are converted through: its latest, taken again once it
    /// is [`CALIBRATION`] old; `None` while the device has none.
    fn clock(&self) -> Option<Clock> {
        let held = *lock(&self.clock);
        if let Some((clock, taken)) = held
            && taken.elapsed() < CALIBRATION
        {
            return Some(clock);
        }
        // The least uncertain of a few samples: one queued behind other work is wide.
        let sample = (0..3)
            .filter_map(|_| self.sample().ok())
            .min_by_key(|sample| sample.uncertainty);
        match sample {
            Some(sample) => {
                *lock(&self.clock) = Some((sample, std::time::Instant::now()));
                Some(sample)
            }
            None => held.map(|(clock, _)| clock),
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

    /// The two words of sequence number `sequence`'s slot, `(time, packed)`: the tagged word is
    /// acquired first, so a tag of the epoch read comes with that stamp's time.
    fn slot(&self, sequence: u64) -> (u64, u64) {
        let index = (((sequence >> SHIFT) & 1) * HALF + (sequence & (HALF - 1))) as usize;
        let packed = Self::word(&self.stamps, 2 * index + 1).load(Ordering::Acquire);
        let time = Self::word(&self.stamps, 2 * index).load(Ordering::Relaxed);
        (time, packed)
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
        // without the epoch's tag was overwritten by a later epoch.
        loop {
            let epoch = reader.next >> SHIFT;
            if self.filled(epoch & 1) != epoch + 1 {
                break;
            }
            while reader.next >> SHIFT == epoch {
                match stamp(self.slot(reader.next), epoch) {
                    Some(stamp) => taken.push(Read::Stamp(stamp)),
                    None => lose(&mut taken, 1),
                }
                reader.next += 1;
            }
        }

        // The half being filled: its stamps up to the first the device has not written yet.
        let epoch = reader.next >> SHIFT;
        while reader.next >> SHIFT == epoch {
            match stamp(self.slot(reader.next), epoch) {
                Some(stamp) => taken.push(Read::Stamp(stamp)),
                None => break,
            }
            reader.next += 1;
        }
        taken
    }

    /// One calibration sample: the clock kernel's `%globaltimer` against the host's clock before
    /// its launch and in a host function the stream runs once the kernel completed.
    ///
    /// The sample's uncertainty is half the host's window from before the launch to the host
    /// function: a kernel that queued behind the device's work gives a wide sample, which
    /// [`DeviceMarkers::clock`] passes over for a narrower one.
    fn sample(&self) -> Result<Clock> {
        let mut arguments = Arguments::new("range_marker");
        arguments.pointer("out", &self.views.clock_out);
        let before = (realtime(), 0);
        self.kernels
            .clock
            .launch(LaunchGrid::linear(1)?, &mut arguments, &self.control)?;

        let (sender, completed) = crossbeam_channel::bounded(1);
        let word = self.clock_out.as_ptr().cast::<u64>().expose_provenance();
        self.control.launch_host_fn(move || {
            let after = (realtime(), 0);
            // SAFETY: the word is aligned pinned host storage of the markers, which outlive the
            // calibration, and the calibration waits for this function; the kernel before it
            // stored the word.
            let gpu = unsafe { AtomicU64::from_ptr(std::ptr::with_exposed_provenance_mut(word)) }
                .load(Ordering::Acquire);
            let _ = sender.send((gpu, after));
        })?;
        // The stream completes with the host function, which holds the sample.
        self.control.synchronize()?;
        let (gpu, after) = completed
            .try_recv()
            .map_err(|_| Error::State("the calibration's host function did not run"))?;

        let sample = Clock {
            gpu,
            realtime: before.0 / 2 + after.0 / 2,
            uncertainty: after.0.saturating_sub(before.0) / 2,
        };
        Ok(sample)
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
