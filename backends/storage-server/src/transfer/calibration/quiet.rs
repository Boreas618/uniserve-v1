//! Whether the host's copy paths are quiet around a measurement of the host's own record, and
//! whether the measurement's storage fits beside what the GPUs hold: what lets the calibration
//! step write the record ([`record`]).
//!
//! A path's timing is disturbed by work that shares what the path copies through, not by a
//! process that merely holds a context. So the step judges activity, read from NVML ([`Monitor`])
//! over a [`WINDOW`] just before its first copy and another just after its last, its own CUDA
//! contexts released by then so that NVML counts only other processes' work:
//!
//! - every GPU it times must run no kernel (its utilization samples in the window are all zero),
//!   since a kernel shares the GPU's memory and copy engines with every path of the GPU;
//! - every GPU it times must move little over PCIe and NVLink, the links of its paths to host
//!   storage and to its peers.
//!
//! "Little" is below [`QUIET_SHARE`] of the bytes the step moves on one path in its first timing,
//! `(samples + 1) × sample`, the least any path moves: other traffic of that size biases a path's
//! rate by at most about that share.
//!
//! The step reads only the GPUs it times, the ones the server was given: asking NVML about any
//! other GPU would open that GPU's device file, which another deployment or measurement may own.
//! So traffic the step cannot see is not judged: the copies of the host's other GPUs, which share
//! host memory and the PCIe root complex with the timed GPUs' host paths, and traffic that crosses
//! no GPU, such as the CPU's copies within host memory and network adapters' transfers into it.
//! A host whose other GPUs or CPUs saturate its memory while a server records can still bias the
//! record's host paths.
//!
//! NVML samples a GPU's kernel utilization over periods of 1/6 s to 1 s, each ending at its
//! sample, and the first sample taken in a window covers a period that began before the window
//! opened. Before the measurement that period holds no work of the step, which has not opened a
//! context yet, so the window before counts it. After the measurement it holds the step's own
//! last copies and the release of its contexts, which are no other process's work: the window
//! after counts only the samples whose period began in it, every sample after its first.
//!
//! The before window decides whether the step measures at all: when it shows activity, the step
//! measures nothing ([`Verdict::Busy`]). The after window catches work that started while the
//! step measured, such as a request a serving engine took up: the record is not written, and the
//! measurement the step made is kept for the server that asked ([`Verdict::Disturbed`]), so
//! discarding it costs no further copies. The windows name the first counter that kept the record
//! from being written ([`Blocker`]).

use std::time::{Duration, Instant, SystemTime};

use platform::{DeviceUuid, Traffic, UtilizationSample};
use serde::{Deserialize, Serialize};

use super::Calibration;
use crate::Error;

/// The length of each window around a measurement.
pub const WINDOW: Duration = Duration::from_millis(200);

/// The longest NVML takes between two utilization samples of a GPU (between 1/6 s and 1 s by
/// product, `nvmlDeviceGetSamples`): a window lasts until each GPU timed has a sample it counts,
/// at most this long for each sample it waits for (one before the measurement, two after it).
pub const SAMPLE_PERIOD_LIMIT: Duration = Duration::from_secs(1);

/// The share of the bytes the step moves on one path that other traffic over a counter may reach
/// in a window, as a divisor: 1/100.
pub const QUIET_SHARE: u64 = 100;

/// How often a window asks NVML again for a GPU's first utilization sample in it.
const SAMPLE_POLL: Duration = Duration::from_millis(20);

/// What the step reads of the host's GPUs through NVML, an external dependency the step's
/// callers state: production reads [`platform::Nvml`].
///
/// The step asks it only about the GPUs it times.
pub trait Monitor {
    /// The GPU's cumulative PCIe and NVLink traffic counters.
    ///
    /// # Errors
    ///
    /// Fails when NVML cannot read them.
    fn traffic(&self, gpu: DeviceUuid) -> Result<Traffic, Error>;

    /// The kernel utilization samples NVML took of the GPU after `since`, oldest first; the first
    /// one's period began at the GPU's previous sample, at or before `since`.
    ///
    /// # Errors
    ///
    /// Fails when NVML cannot read the samples.
    fn utilization_samples(
        &self,
        gpu: DeviceUuid,
        since: SystemTime,
    ) -> Result<Vec<UtilizationSample>, Error>;

    /// The device storage free on the GPU, in bytes.
    ///
    /// # Errors
    ///
    /// Fails when NVML cannot read it.
    fn free(&self, gpu: DeviceUuid) -> Result<u64, Error>;
}

impl Monitor for platform::Nvml {
    fn traffic(&self, gpu: DeviceUuid) -> Result<Traffic, Error> {
        Ok(platform::Nvml::traffic(self, gpu)?)
    }

    fn utilization_samples(
        &self,
        gpu: DeviceUuid,
        since: SystemTime,
    ) -> Result<Vec<UtilizationSample>, Error> {
        Ok(platform::Nvml::utilization_samples(self, gpu, since)?)
    }

    fn free(&self, gpu: DeviceUuid) -> Result<u64, Error> {
        Ok(self.storage_of(gpu)?.free)
    }
}

/// A counter a window reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Counter {
    /// Kernel utilization, in percent.
    Utilization,
    PcieTx,
    PcieRx,
    NvlinkTx,
    NvlinkRx,
}

/// Which window a reading belongs to.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Side {
    Before,
    After,
}

/// The first counter a window found above its limit: what kept the record from being written.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Blocker {
    /// The GPU, by NVML's identifier.
    pub gpu: String,
    pub counter: Counter,
    pub side: Side,
    /// The reading: percent for utilization, bytes in the window for traffic; `None` when NVML
    /// took no utilization sample of the GPU within [`SAMPLE_PERIOD_LIMIT`].
    pub reading: Option<u64>,
    /// The largest reading the window allows.
    pub limit: u64,
}

impl std::fmt::Display for Blocker {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let side = match self.side {
            Side::Before => "before",
            Side::After => "after",
        };
        match (self.counter, self.reading) {
            (Counter::Utilization, None) => write!(
                formatter,
                "{} took no utilization sample in the window {side} the measurement",
                self.gpu
            ),
            (Counter::Utilization, Some(percent)) => write!(
                formatter,
                "{} ran kernels {percent}% of a sample in the window {side} the measurement",
                self.gpu
            ),
            (counter, reading) => write!(
                formatter,
                "{} moved {} bytes ({counter:?}) in the window {side} the measurement, over its \
                 limit of {}",
                self.gpu,
                reading.unwrap_or_default(),
                self.limit
            ),
        }
    }
}

/// A GPU on which the measurement's storage does not fit beside what it holds.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct InsufficientStorageError {
    /// The GPU, by NVML's identifier.
    pub gpu: String,
    /// The device storage the measurement would create there, in bytes.
    pub needed: u64,
    /// The device storage free there, in bytes.
    pub free: u64,
}

impl std::fmt::Display for InsufficientStorageError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            formatter,
            "the measurement's {} bytes of device storage do not fit in the {} bytes free on {}",
            self.needed, self.free, self.gpu
        )
    }
}

/// What a recording of the host's own record came to, as the step writes it for the server that
/// started it (`calibrate --when-quiet --verdict PATH`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "verdict", rename_all = "snake_case")]
pub enum Verdict {
    /// The paths were quiet around the measurement: the record is written.
    Recorded {
        /// How long the measurement's copies took, in milliseconds.
        copy_ms: u64,
    },
    /// The window before showed activity: nothing was measured.
    Busy { blocker: Blocker },
    /// The window after showed activity: the record is not written, and the measurement made is
    /// the server's alone (boxed: a record is many times the size of every other verdict).
    Disturbed {
        blocker: Blocker,
        copy_ms: u64,
        calibration: Box<Calibration>,
    },
    /// The measurement's storage does not fit on a GPU: nothing was measured past the pass that
    /// found it.
    Refused { refusal: InsufficientStorageError },
    /// The measurement's copies passed their bound ([`bound`]) and were stopped: nothing is kept.
    Overran { copy_ms: u64, bound_ms: u64 },
    /// The step was given no GPU, so nothing judges its paths quiet: nothing was measured, and
    /// the host's paths are host storage's alone.
    NoGpu,
}

/// Why a measurement stopped short of a calibration.
#[derive(Debug)]
pub enum Stop {
    /// Its storage does not fit on a GPU.
    Refused(InsufficientStorageError),
    /// Its copies passed their bound ([`bound`]): they had taken `copies` against `bound`.
    Overran { copies: Duration, bound: Duration },
    /// It failed.
    Failed(Error),
}

/// Every error a measurement's calls return is a failure of it.
impl<E: Into<Error>> From<E> for Stop {
    fn from(error: E) -> Self {
        Self::Failed(error.into())
    }
}

/// A measurement's calibration and how long its copies took.
#[derive(Debug)]
pub struct Measured {
    pub calibration: Calibration,
    pub copies: Duration,
}

/// The check that a measurement's storage fits: each GPU's free device storage, as NVML reads it,
/// against what a pass creates there.
pub struct Room<'a> {
    monitor: &'a dyn Monitor,
}

impl<'a> Room<'a> {
    pub fn new(monitor: &'a dyn Monitor) -> Self {
        Self { monitor }
    }

    /// Whether `needs`, the device storage a pass creates on each GPU, fits in what is free there
    /// now; the first GPU it does not fit on is refused, before the pass creates anything.
    ///
    /// # Errors
    ///
    /// [`Stop::Refused`] naming that GPU, or [`Stop::Failed`] when NVML cannot read a GPU.
    pub fn fits(&self, needs: &[(DeviceUuid, u64)]) -> Result<(), Stop> {
        for &(gpu, needed) in needs {
            let free = self.monitor.free(gpu)?;
            if needed > free {
                return Err(Stop::Refused(InsufficientStorageError {
                    gpu: gpu.to_string(),
                    needed,
                    free,
                }));
            }
        }
        Ok(())
    }
}

/// The longest the measurement's copies may take on `gpus` GPUs timing `extra` copies beside the
/// links and ends (the paths from other hosts), at `samples` timed copies and chunks of `chunk`:
/// twice the serial wire time of its chunk timings. Each link within the host is timed with
/// `samples + 1` copies of its chunk, each lasting `chunk` at the link's rate; each end's egress,
/// ingress and duplex time `samples + 1` rounds of every copy of the end's links, at most as
/// long as those copies one after another. The first timing, of samples no longer than a chunk
/// on links of at least `sample / chunk`, and the per-copy costs' page copies fit in the other
/// half. Past this bound the copies ran slower than their own rates allow, so a busy host, and
/// the step stops them.
pub fn bound(gpus: usize, samples: u32, chunk: Duration, extra: usize) -> Duration {
    let gpus = gpus as u64;
    // Host storage to itself, and for each GPU its own storage, host storage into it, it into host
    // storage, and every other GPU into it.
    let links = 1 + gpus * (gpus + 2);
    // Host storage's egress (one copy per GPU), ingress (one per GPU) and duplex (both), and each
    // GPU's the same over its other GPUs.
    let ends = 4 * gpus + 4 * gpus * gpus.saturating_sub(1);
    let copies = (links + ends + extra as u64) * (u64::from(samples) + 1);
    chunk.saturating_mul(u32::try_from(2 * copies).unwrap_or(u32::MAX))
}

/// The activity the window read on each GPU timed: each counter's bytes in it, and the highest
/// utilization of the samples it counts (`None`: no such sample within the limit).
struct Window {
    side: Side,
    traffic: Vec<(DeviceUuid, Traffic)>,
    utilization: Vec<(DeviceUuid, Option<u32>)>,
}

impl Window {
    /// Reads a window of [`WINDOW`] over `timed` on `side` of the measurement, lasting until each
    /// GPU has a utilization sample the window counts, at most [`SAMPLE_PERIOD_LIMIT`] for each
    /// sample it waits for. The window before counts every sample taken in it; the window after
    /// skips the first, whose period began before the window opened, while the step's own copies
    /// and contexts may still have run on the GPU.
    fn read(monitor: &dyn Monitor, timed: &[DeviceUuid], side: Side) -> Result<Self, Error> {
        let skipped = match side {
            Side::Before => 0,
            Side::After => 1,
        };
        let limit = SAMPLE_PERIOD_LIMIT * (skipped + 1);
        let started = SystemTime::now();
        let opened = Instant::now();
        let before = timed
            .iter()
            .map(|&gpu| monitor.traffic(gpu))
            .collect::<Result<Vec<_>, _>>()?;
        std::thread::sleep(WINDOW);

        let mut utilization: Vec<(DeviceUuid, Option<u32>)> =
            timed.iter().map(|&gpu| (gpu, None)).collect();
        loop {
            for (gpu, sampled) in utilization
                .iter_mut()
                .filter(|(_, sampled)| sampled.is_none())
            {
                *sampled = monitor
                    .utilization_samples(*gpu, started)?
                    .iter()
                    .skip(skipped as usize)
                    .map(|sample| sample.percent)
                    .max();
            }
            let sampled = utilization.iter().all(|(_, sampled)| sampled.is_some());
            if sampled || opened.elapsed() >= limit {
                break;
            }
            std::thread::sleep(SAMPLE_POLL);
        }

        let traffic = timed
            .iter()
            .zip(before)
            .map(|(&gpu, before)| {
                let after = monitor.traffic(gpu)?;
                let moved = |before: Option<u64>, after: Option<u64>| {
                    before
                        .zip(after)
                        .map(|(before, after)| counter_delta(before, after))
                };
                Ok((
                    gpu,
                    Traffic {
                        pcie_tx: moved(before.pcie_tx, after.pcie_tx),
                        pcie_rx: moved(before.pcie_rx, after.pcie_rx),
                        nvlink_tx: moved(before.nvlink_tx, after.nvlink_tx),
                        nvlink_rx: moved(before.nvlink_rx, after.nvlink_rx),
                    },
                ))
            })
            .collect::<Result<Vec<_>, Error>>()?;
        Ok(Self {
            side,
            traffic,
            utilization,
        })
    }

    /// The first counter over its limit: utilization above zero or unsampled, or PCIe or NVLink
    /// traffic at or above `limit` bytes.
    fn blocker(&self, limit: u64) -> Option<Blocker> {
        let side = self.side;
        let blocker = |gpu: DeviceUuid, counter, reading: Option<u64>, limit| Blocker {
            gpu: gpu.to_string(),
            counter,
            side,
            reading,
            limit,
        };
        for &(gpu, sampled) in &self.utilization {
            if sampled != Some(0) {
                return Some(blocker(
                    gpu,
                    Counter::Utilization,
                    sampled.map(u64::from),
                    0,
                ));
            }
        }
        for (gpu, moved) in &self.traffic {
            let counters = [
                (Counter::PcieTx, moved.pcie_tx),
                (Counter::PcieRx, moved.pcie_rx),
                (Counter::NvlinkTx, moved.nvlink_tx),
                (Counter::NvlinkRx, moved.nvlink_rx),
            ];
            // A counter the GPU does not have reads nothing.
            for (counter, bytes) in counters {
                if let Some(bytes) = bytes.filter(|&bytes| bytes >= limit) {
                    return Some(blocker(*gpu, counter, Some(bytes), limit));
                }
            }
        }
        None
    }
}

/// Records the host's own record at `output` when the paths of `timed`, the GPUs the step times,
/// are quiet around `measure`, the measurement of every path, which checks its storage with the
/// room it is given and releases every CUDA context of the step before it returns. `per_path` is
/// the bytes the measurement moves on one path in its first timing, which the windows' limits are
/// a share of ([`QUIET_SHARE`]). The record is written atomically and only when both windows
/// were quiet.
///
/// # Errors
///
/// Fails when NVML cannot be read, the measurement fails, or the record cannot be written.
pub fn record(
    monitor: &dyn Monitor,
    timed: &[DeviceUuid],
    per_path: u64,
    output: &std::path::Path,
    measure: impl FnOnce(&Room<'_>) -> Result<Measured, Stop>,
) -> Result<Verdict, Error> {
    let limit = per_path / QUIET_SHARE;
    if let Some(blocker) = Window::read(monitor, timed, Side::Before)?.blocker(limit) {
        return Ok(Verdict::Busy { blocker });
    }
    let measured = match measure(&Room::new(monitor)) {
        Ok(measured) => measured,
        Err(Stop::Refused(refusal)) => return Ok(Verdict::Refused { refusal }),
        Err(Stop::Overran { copies, bound }) => {
            return Ok(Verdict::Overran {
                copy_ms: millis(copies),
                bound_ms: millis(bound),
            });
        }
        Err(Stop::Failed(error)) => return Err(error),
    };
    let copy_ms = millis(measured.copies);
    if let Some(blocker) = Window::read(monitor, timed, Side::After)?.blocker(limit) {
        return Ok(Verdict::Disturbed {
            blocker,
            copy_ms,
            calibration: Box::new(measured.calibration),
        });
    }
    measured.calibration.write(output)?;
    Ok(Verdict::Recorded { copy_ms })
}

/// Byte delta between two consecutive NVML traffic counter readings.
///
/// NVML exposes `NVML_FI_DEV_PCIE_COUNT_{TX,RX}_BYTES` as a 32-bit unsigned hardware counter
/// zero-extended into `u64`, whereas NVLink throughput counters are 64-bit. A naive 64-bit
/// `after.wrapping_sub(before)` turns a 32-bit rollover (e.g. `0xFFFF_FE00 -> 0x0006_05A8`) into
/// `0xFFFF_FFFF_0006_07A8` (~18.4 EB).
///
/// - When `after >= before`, returns the exact difference `after - before`.
/// - When `after < before` and both readings fit in `u32`, computes the 32-bit modular difference
///   `wrapped = after32.wrapping_sub(before32)`; if `wrapped <= u32::MAX / 2` (half-modulus
///   wraparound disambiguation), returns `wrapped` as the true rollover delta, otherwise saturates
///   to `0` (counter reset or non-monotonic backwards jitter).
/// - When `after < before` and either reading exceeds `u32::MAX`, saturates to `0` via
///   `saturating_sub`.
fn counter_delta(before: u64, after: u64) -> u64 {
    if after >= before {
        return after - before;
    }
    if let (Ok(before32), Ok(after32)) = (u32::try_from(before), u32::try_from(after)) {
        let wrapped = after32.wrapping_sub(before32);
        if wrapped <= u32::MAX / 2 {
            return u64::from(wrapped);
        }
    }
    after.saturating_sub(before)
}

fn millis(duration: Duration) -> u64 {
    u64::try_from(duration.as_millis()).unwrap_or(u64::MAX)
}

#[cfg(test)]
mod tests {
    use std::cell::{Cell, RefCell};
    use std::collections::HashMap;

    use super::*;

    /// The method's bytes on one path of a test's measurements: 8 timed copies and one untimed
    /// of 64 MiB, so a window allows each counter under 1/100 of them.
    const PER_PATH: u64 = 9 * (64 << 20);
    const LIMIT: u64 = PER_PATH / QUIET_SHARE;

    /// The GPU the step times, and another GPU of the host, which the server was not given.
    const TIMED: DeviceUuid = DeviceUuid([7; 16]);
    const OTHER: DeviceUuid = DeviceUuid([9; 16]);

    /// What a GPU does while a window reads it: the bytes each traffic counter grows by between
    /// two readings, and the utilization NVML samples.
    #[derive(Clone, Copy, Default)]
    struct Activity {
        traffic: Traffic,
        utilization: u32,
    }

    /// NVML as the step reads it, the external dependency the tests state: each GPU's activity
    /// before the measurement and from its start on, and its free device storage.
    ///
    /// NVML samples each GPU's utilization once a period. A window before the measurement finds
    /// one sample of the GPU's activity before it; a window after finds first the sample whose
    /// period spans the measurement's end (`tail`, by default the activity after the
    /// measurement), then one of the activity after it.
    struct Host {
        before: HashMap<DeviceUuid, Activity>,
        after: HashMap<DeviceUuid, Activity>,
        tail: HashMap<DeviceUuid, u32>,
        free: u64,
        /// Whether the measurement started: from then on the GPUs do what `after` states.
        measuring: Cell<bool>,
        counters: RefCell<HashMap<DeviceUuid, Traffic>>,
        /// Every GPU NVML was asked about.
        asked: RefCell<Vec<DeviceUuid>>,
    }

    impl Host {
        fn quiet() -> Self {
            Self {
                before: HashMap::new(),
                after: HashMap::new(),
                tail: HashMap::new(),
                free: 80 << 30,
                measuring: Cell::new(false),
                counters: RefCell::new(HashMap::new()),
                asked: RefCell::new(Vec::new()),
            }
        }

        fn activity(&self, gpu: DeviceUuid) -> Activity {
            self.asked.borrow_mut().push(gpu);
            let phase = if self.measuring.get() {
                &self.after
            } else {
                &self.before
            };
            phase.get(&gpu).copied().unwrap_or_default()
        }
    }

    impl Monitor for Host {
        /// Each reading advances every counter the GPU has by its activity, so a window's two
        /// readings differ by one step of it.
        fn traffic(&self, gpu: DeviceUuid) -> Result<Traffic, Error> {
            let step = self.activity(gpu).traffic;
            let mut counters = self.counters.borrow_mut();
            let counter = counters.entry(gpu).or_insert(Traffic {
                pcie_tx: Some(1 << 40),
                pcie_rx: Some(1 << 40),
                nvlink_tx: Some(1 << 40),
                nvlink_rx: Some(1 << 40),
            });
            let grow = |counter: &mut Option<u64>, by: Option<u64>| {
                *counter = counter.map(|value| value + by.unwrap_or(0));
            };
            grow(&mut counter.pcie_tx, step.pcie_tx);
            grow(&mut counter.pcie_rx, step.pcie_rx);
            grow(&mut counter.nvlink_tx, step.nvlink_tx);
            grow(&mut counter.nvlink_rx, step.nvlink_rx);
            Ok(*counter)
        }

        fn utilization_samples(
            &self,
            gpu: DeviceUuid,
            since: SystemTime,
        ) -> Result<Vec<UtilizationSample>, Error> {
            let percent = self.activity(gpu).utilization;
            let sample = |after_ms: u64, percent: u32| UtilizationSample {
                taken: since + Duration::from_millis(after_ms),
                percent,
            };
            Ok(if self.measuring.get() {
                let tail = self.tail.get(&gpu).copied().unwrap_or(percent);
                vec![sample(100, tail), sample(267, percent)]
            } else {
                vec![sample(100, percent)]
            })
        }

        fn free(&self, gpu: DeviceUuid) -> Result<u64, Error> {
            self.asked.borrow_mut().push(gpu);
            Ok(self.free)
        }
    }

    /// The step's measurement as the CUDA driver would run it, the other external dependency: it
    /// checks that `needed` bytes fit on the timed GPU, then measures the test's calibration.
    fn measurement(
        host: &Host,
        needed: u64,
    ) -> impl FnOnce(&Room<'_>) -> Result<Measured, Stop> + '_ {
        move |room| {
            host.measuring.set(true);
            room.fits(&[(TIMED, needed)])?;
            Ok(Measured {
                calibration: super::super::tests::calibration(),
                copies: Duration::from_millis(900),
            })
        }
    }

    fn pcie(bytes: u64) -> Traffic {
        Traffic {
            pcie_rx: Some(bytes),
            ..Traffic::default()
        }
    }

    fn nvlink(bytes: u64) -> Traffic {
        Traffic {
            nvlink_tx: Some(bytes),
            ..Traffic::default()
        }
    }

    fn record_on(host: &Host, needed: u64) -> (Verdict, Option<Calibration>) {
        let directory = tempfile::tempdir().unwrap();
        let output = directory.path().join("transfer-calibration.json");
        let verdict = record(host, &[TIMED], PER_PATH, &output, measurement(host, needed)).unwrap();
        let written = output.exists().then(|| Calibration::read(&output).unwrap());
        (verdict, written)
    }

    /// Paths quiet before and after the measurement: the record is written with what the step
    /// measured. An idle GPU's traffic below the limit keeps nothing from being written, and a
    /// GPU the server was not given is never asked about, whatever it runs.
    #[test]
    fn a_measurement_on_quiet_paths_is_written() {
        let mut host = Host::quiet();
        let idle = Activity {
            traffic: pcie(LIMIT - 1),
            utilization: 0,
        };
        let switched = Activity {
            traffic: nvlink(1 << 30),
            utilization: 70,
        };
        host.before = HashMap::from([(TIMED, idle), (OTHER, switched)]);
        host.after = host.before.clone();
        let (verdict, written) = record_on(&host, 8 << 30);
        assert_eq!(verdict, Verdict::Recorded { copy_ms: 900 });
        assert_eq!(written, Some(super::super::tests::calibration()));
        assert!(!host.asked.borrow().contains(&OTHER));
    }

    /// Kernels on a timed GPU before the measurement, or its PCIe traffic at the limit: the step
    /// measures nothing, writes nothing, and names the counter.
    #[test]
    fn activity_before_the_measurement_measures_nothing() {
        let busy = [
            (
                TIMED,
                Activity {
                    utilization: 12,
                    ..Activity::default()
                },
                Counter::Utilization,
            ),
            (
                TIMED,
                Activity {
                    traffic: pcie(LIMIT),
                    utilization: 0,
                },
                Counter::PcieRx,
            ),
        ];
        for (gpu, activity, counter) in busy {
            let mut host = Host::quiet();
            host.before = HashMap::from([(gpu, activity)]);
            let (verdict, written) = record_on(&host, 8 << 30);
            let Verdict::Busy { blocker } = verdict else {
                panic!("a busy host was measured: {verdict:?}");
            };
            assert_eq!(
                (blocker.gpu, blocker.counter, blocker.side),
                (gpu.to_string(), counter, Side::Before)
            );
            assert!(!host.measuring.get(), "the step measured a busy host");
            assert_eq!(written, None);
        }
    }

    /// Work that started during the measurement shows in the window after it: the record is not
    /// written, and the measurement made is returned for the server alone.
    #[test]
    fn activity_after_the_measurement_discards_the_record() {
        let mut host = Host::quiet();
        host.after = HashMap::from([(
            TIMED,
            Activity {
                traffic: nvlink(LIMIT),
                utilization: 0,
            },
        )]);
        let (verdict, written) = record_on(&host, 8 << 30);
        let Verdict::Disturbed {
            blocker,
            copy_ms,
            calibration,
        } = verdict
        else {
            panic!("a disturbed measurement was not discarded: {verdict:?}");
        };
        assert_eq!(
            (blocker.counter, blocker.side, blocker.reading),
            (Counter::NvlinkTx, Side::After, Some(LIMIT))
        );
        assert_eq!(copy_ms, 900);
        assert_eq!(*calibration, super::super::tests::calibration());
        assert_eq!(written, None);
    }

    /// Kernels that a GPU went on running after the measurement show in the window after it: the
    /// record is not written. The step's own copies, which ran on every GPU it times until its
    /// contexts were released, show only in the first sample the window takes, whose period began
    /// before it opened: they are not another process's work, and the record is written.
    #[test]
    fn only_kernels_after_the_measurement_discard_the_record() {
        let mut host = Host::quiet();
        host.after = HashMap::from([(
            TIMED,
            Activity {
                utilization: 27,
                ..Activity::default()
            },
        )]);
        let (verdict, written) = record_on(&host, 8 << 30);
        let Verdict::Disturbed { blocker, .. } = verdict else {
            panic!("kernels after the measurement did not discard the record: {verdict:?}");
        };
        assert_eq!(
            (blocker.counter, blocker.side, blocker.reading),
            (Counter::Utilization, Side::After, Some(27))
        );
        assert_eq!(written, None);

        let mut host = Host::quiet();
        host.tail = HashMap::from([(TIMED, 27)]);
        let (verdict, written) = record_on(&host, 8 << 30);
        assert_eq!(verdict, Verdict::Recorded { copy_ms: 900 });
        assert_eq!(written, Some(super::super::tests::calibration()));
    }

    /// The measurement's storage does not fit in what is free on the GPU: nothing is recorded,
    /// and the refusal names the GPU with both sizes.
    #[test]
    fn storage_that_does_not_fit_records_nothing() {
        let host = Host::quiet();
        let (verdict, written) = record_on(&host, host.free + 1);
        assert_eq!(
            verdict,
            Verdict::Refused {
                refusal: InsufficientStorageError {
                    gpu: TIMED.to_string(),
                    needed: host.free + 1,
                    free: host.free,
                }
            }
        );
        assert_eq!(written, None);
    }

    /// The bound of a measurement's copies is twice the serial wire time of its chunk timings:
    /// 1.6 s for four GPUs and about 6 s for eight at 8 timed copies of 1 ms chunks.
    #[test]
    fn the_copies_are_bounded_by_twice_their_serial_wire_time() {
        let chunk = Duration::from_millis(1);
        assert_eq!(
            bound(4, 8, chunk, 0),
            Duration::from_millis(2 * 9 * (25 + 64))
        );
        assert_eq!(
            bound(8, 8, chunk, 0),
            Duration::from_millis(2 * 9 * (81 + 256))
        );
        assert!(bound(4, 8, chunk, 5) > bound(4, 8, chunk, 0));
    }

    #[test]
    fn counter_delta_handles_32bit_pcie_wraparound_and_resets() {
        // Normal monotonic increases (both 32-bit and 64-bit).
        assert_eq!(counter_delta(100, 350), 250);
        assert_eq!(counter_delta(1 << 40, (1 << 40) + LIMIT), LIMIT);

        // 32-bit NVML PCIe counter rollover (`0xFFFF_FE00 -> 0x0006_05A8`), where naive
        // 64-bit `wrapping_sub` yielded `18_446_744_069_414_979_496`.
        let before = 0xFFFF_FE00_u64;
        let after = 0x0006_05A8_u64;
        assert_eq!(after.wrapping_sub(before), 18_446_744_069_414_979_496_u64);
        assert_eq!(counter_delta(before, after), 395_176_u64);

        // Busy traffic crossing the 32-bit boundary still reports the true rolled-over delta.
        assert_eq!(counter_delta(0xFFFF_0000, 0x0100_0000), 0x0101_0000);

        // Small backwards jitter or mid-range reset saturates cleanly to 0 instead of ~4 GiB.
        assert_eq!(counter_delta(100_000_000, 99_999_000), 0);
        assert_eq!(counter_delta(100_000_000, 0), 0);

        // 64-bit counter reset or non-monotonic drop saturates cleanly to 0 instead of ~18.4 EB.
        assert_eq!(counter_delta(1 << 40, 0), 0);
        assert_eq!(counter_delta((1 << 40) + 512, 1 << 40), 0);
    }

    /// A 32-bit NVML PCIe counter rolling past `u32::MAX` with quiet traffic (`< LIMIT`) must
    /// record the calibration cleanly instead of underflowing to ~18.4 EB, while busy traffic
    /// crossing the same 32-bit rollover still blocks the recording.
    #[test]
    fn a_32bit_pcie_rollover_during_quiet_window_records_calibration() {
        struct RolloverHost {
            readings: RefCell<VecDeque<Traffic>>,
            measuring: Cell<bool>,
        }

        impl Monitor for RolloverHost {
            fn traffic(&self, _gpu: DeviceUuid) -> Result<Traffic, Error> {
                Ok(self.readings.borrow_mut().pop_front().unwrap_or_default())
            }

            fn utilization_samples(
                &self,
                _gpu: DeviceUuid,
                since: SystemTime,
            ) -> Result<Vec<UtilizationSample>, Error> {
                let sample = |after_ms: u64| UtilizationSample {
                    taken: since + Duration::from_millis(after_ms),
                    percent: 0,
                };
                Ok(if self.measuring.get() {
                    vec![sample(100), sample(267)]
                } else {
                    vec![sample(100)]
                })
            }

            fn free(&self, _gpu: DeviceUuid) -> Result<u64, Error> {
                Ok(80 << 30)
            }
        }

        use std::collections::VecDeque;

        // Quiet 32-bit rollover in the after window (`395_176 B < LIMIT`): calibration recorded.
        let quiet_host = RolloverHost {
            readings: RefCell::new(VecDeque::from([
                Traffic {
                    pcie_rx: Some(0xFFFF_0000),
                    ..Traffic::default()
                },
                Traffic {
                    pcie_rx: Some(0xFFFF_1000),
                    ..Traffic::default()
                },
                Traffic {
                    pcie_rx: Some(0xFFFF_FE00),
                    ..Traffic::default()
                },
                Traffic {
                    pcie_rx: Some(0x0006_05A8),
                    ..Traffic::default()
                },
            ])),
            measuring: Cell::new(false),
        };
        let directory = tempfile::tempdir().unwrap();
        let output = directory.path().join("transfer-calibration.json");
        let verdict = record(&quiet_host, &[TIMED], PER_PATH, &output, |_room| {
            quiet_host.measuring.set(true);
            Ok(Measured {
                calibration: super::super::tests::calibration(),
                copies: Duration::from_millis(500),
            })
        })
        .unwrap();
        assert_eq!(verdict, Verdict::Recorded { copy_ms: 500 });
        assert!(output.exists());

        // Busy 32-bit rollover in the before window (`0x0101_0000 >= LIMIT`): rejected as `Busy`.
        let busy_host = RolloverHost {
            readings: RefCell::new(VecDeque::from([
                Traffic {
                    pcie_rx: Some(0xFFFF_0000),
                    ..Traffic::default()
                },
                Traffic {
                    pcie_rx: Some(0x0100_0000),
                    ..Traffic::default()
                },
            ])),
            measuring: Cell::new(false),
        };
        let busy_output = directory.path().join("busy.json");
        let busy_verdict = record(&busy_host, &[TIMED], PER_PATH, &busy_output, |_room| {
            panic!("busy rollover host must not be measured")
        })
        .unwrap();
        let Verdict::Busy { blocker } = busy_verdict else {
            panic!("expected Busy on busy 32-bit rollover, got {busy_verdict:?}");
        };
        assert_eq!(
            (blocker.counter, blocker.side, blocker.reading),
            (Counter::PcieRx, Side::Before, Some(0x0101_0000))
        );
        assert!(!busy_output.exists());
    }
}
