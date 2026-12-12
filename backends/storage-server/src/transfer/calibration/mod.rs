//! The host's transfer calibration: what the calibration step (`storage-server calibrate`,
//! [`measure`]) measured of the host's copy paths, which the Transfer Server copies by.
//!
//! The record states, as JSON:
//!
//! - how the step timed each path ([`Method`]: the bytes of each timed copy and the timed copies);
//! - the GPUs it calibrated, which are the GPUs the Transfer Server copies on, each with the
//!   device storage the Transfer Server's CUDA context takes there, as NVML attributes it;
//! - each link within the host ([`LinkCost`]): each GPU's own storage, each pair of GPUs whose
//!   copy engines address each other, each GPU to and from host storage on its NUMA node, and host
//!   storage to itself;
//! - what each end of the host sustains over all of its links at once ([`EndBandwidth`]): a GPU's
//!   egress while it copies into every other GPU that reaches it and its ingress while every such
//!   GPU copies into it, and host storage's egress into every GPU and ingress from every GPU at
//!   once. The links of a GPU on a switched fabric share its ports, so these are what bounds a
//!   GPU's copies to or from several peers at once, which no link measured alone states;
//! - the rate of copies from another host into each end here ([`RemoteCost`]): over the NVLink
//!   fabric into a GPU, and NIXL READs through the host's RDMA ports, when the step was asked to
//!   time them;
//! - the platform `storage::hardware` derives from the host's GPU inventory, and the rate of
//!   each host-link pool whose links share one rate across ends ([`PoolBandwidth`]), timed with
//!   every link of the pool copying at once: each host-node interconnect shared by its GPUs'
//!   copies to and from host storage (`PoolKind::HostNode`), and each GPU's own host port
//!   (`PoolKind::HostPort`);
//! - the rate pitched copies reach on each class of links ([`RowBandwidth`]), at the row widths
//!   `storage::hardware::row_widths` derives from alignment, timed on one link of each class: a
//!   copy engine moves each row as a descriptor of its own, so rows shorter than the link's bound
//!   move at a share of its rate.
//!
//! Each path's [`Cost`] is its bandwidth and the fixed cost of one copy over it as the host
//! observes it. The Transfer Server cuts a link's copies into chunks of the configured chunk time
//! at its bandwidth, and of at least its fixed cost, and keeps as many chunks in flight as that
//! fixed cost lasts chunks, plus the one copying (`Sizing`); its byte budget is a share of the
//! bandwidth. Every cost is measured: a copy over a path the record does not state fails, naming
//! the path, and the Transfer Server never measures a path itself nor assumes a cost for one.
//!
//! The record states the version of its format ([`FORMAT`]). The Storage Server reads the record
//! its settings name (`storage_config.transfer_calibration`) when it starts: a record of another
//! format, or of none (records written before the format was versioned), was measured by an
//! earlier calibration step and lacks what this one measures, so the server measures the host
//! again with the paths the stale record timed and replaces it ([`Calibration::current`]). A
//! server whose settings name no record uses the host's own, in its user's state directory, one
//! per set of visible GPUs, which every deployment of the user on the host that sees those GPUs
//! shares ([`Calibration::host_record`]): absent or stale, the server records the host into it
//! when it starts, its first start or one after the daemon's exec, while the paths the step
//! times are quiet ([`quiet`]: no kernel on the GPUs it times, and little PCIe and NVLink
//! traffic around the measurement), so the record states uncontended paths. A start that cannot
//! write the record copies by the previous image's calibration when it has one, which costs no
//! measurement, else by the measurement the step made when the paths turned busy during it, else
//! by a measurement of every path with bounded copies ([`BOUNDED_SAMPLE_MIB`],
//! [`BOUNDED_SAMPLES`]), which needs no quiet GPU; none of these is written, and the next start
//! records the host again ([`Calibration::host`]). A server of a deployment over several hosts
//! (`peer_hosts`) reads the others' storage with NIXL READs, so its calibration, named, the
//! host's own or bounded, times that path into every end here ([`Calibration::required`]); a
//! record that does not is measured again with it. A server that cannot measure a path its
//! deployment copies over fails to start, naming the record and the step's status. The server
//! refuses a current record that does not hold together ([`Calibration::check`]), and gives the
//! calibration to its Transfer Server, which reports the measured READ rates for copy manifests
//! (`ReadBandwidth`); the Transfer Server refuses to start when the driver shows no GPU of the
//! record's.

pub mod measure;
pub mod quiet;

use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use ::storage::protocol::{
    ContextBytes, EndBandwidth, Link, LinkBandwidth, LinkEnd, Platform, PoolBandwidth, RowBandwidth,
};
use serde::{Deserialize, Serialize};

/// The version of the record's format, which grows whenever the calibration step measures
/// something earlier steps did not. Version 2 states each end's egress, ingress and duplex
/// ([`Calibration::ends`]); version 3 times each link within the host with copies of the chunks
/// the Transfer Server cuts (`Method::chunk_us`); version 4 states the platform, the pools of
/// links that share one rate and the rates of pitched copies by row width
/// ([`Calibration::pools`], [`Calibration::rows`]); records before version 2 state no version.
pub const FORMAT: u32 = 4;

/// What the calibration step measured of one host's copy paths.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Calibration {
    /// The version of the record's format ([`FORMAT`]).
    pub format: u32,
    /// How the step timed each path.
    pub method: Method,
    /// The GPUs calibrated, which the Transfer Server copies on, each with the device storage its
    /// CUDA context takes there; none for a host calibrated without its GPUs.
    pub gpus: Vec<ContextBytes>,
    /// Each link within the host.
    pub links: Vec<LinkCost>,
    /// What each end of the host sustains over all of its links at once: host storage's, and
    /// that of each GPU another GPU of the host reaches.
    pub ends: Vec<EndBandwidth>,
    /// The rate of copies from another host into each end of this host the step timed.
    pub remote: Vec<RemoteCost>,
    /// The platform `storage::hardware::platform` derives from the host's GPU inventory; `None`
    /// for a host calibrated without GPUs.
    ///
    /// This and the next two default to none: the calibration a previous image's Transfer Server
    /// copied by crosses the daemon's exec in the server's state (`crate::server::exec`), and one
    /// of an earlier format states none of them. A record is usable only if its entire contents
    /// decode and pass [`Calibration::check`], even if the format number still matches.
    #[serde(default)]
    pub platform: Option<Platform>,
    /// The rate of each host-link pool (`storage::hardware::host_link_pools`), every link of the
    /// pool copying at once.
    #[serde(default)]
    pub pools: Vec<PoolBandwidth>,
    /// The rate of pitched copies on one link of each class, at `storage::hardware::row_widths`.
    #[serde(default)]
    pub rows: Vec<RowBandwidth>,
}

/// How the calibration step timed each path: one untimed copy of `sample_bytes`, then `samples`
/// timed ones; a path's fixed cost is the least time of `samples` copies of one page.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Method {
    /// The wire time of a chunk the links' copies were timed in, in microseconds: each link
    /// within the host was timed with copies of the chunk the Transfer Server cuts its copies
    /// over the link into at this chunk time; the paths from other hosts with the sample.
    pub chunk_us: u64,
    pub sample_bytes: u64,
    pub samples: u32,
}

/// A path's cost.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Cost {
    /// The rate of copies long enough that their fixed cost does not count, in bytes per second.
    pub bytes_per_second: u64,
    /// The fixed cost of one copy, from its submission to the host's observation of its
    /// completion, in nanoseconds.
    pub overhead_ns: u64,
}

/// A link within the host and its cost.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LinkCost {
    pub link: Link,
    pub cost: Cost,
}

pub use super::transport::{RemoteHardware, RemotePath};

/// The cost of copies from another host into `destination`, this host's storage or one of its
/// GPUs, along `path`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RemoteCost {
    pub path: RemotePath,
    pub destination: LinkEnd,
    pub cost: Cost,
}

/// The bytes of each timed copy, in MiB, of a measurement on a busy host
/// ([`Calibration::host`]): small enough that the step's storage on each GPU (two allocations
/// of it, beside its CUDA context) and in host storage fits beside a deployment's, and that each
/// copy holds a link a fraction of a millisecond (16 MiB over a 200 GB/s link take 84 us).
pub const BOUNDED_SAMPLE_MIB: u64 = 16;

/// The timed copies of each path, after one untimed copy, of a measurement on a busy host: the
/// step holds each path for these copies and as many copies of one page, a few milliseconds a
/// path in all.
pub const BOUNDED_SAMPLES: u32 = 4;

impl Calibration {
    /// The calibration the JSON document at `path` states, checked ([`Calibration::check`]).
    ///
    /// # Errors
    ///
    /// Fails when the document cannot be read, is no calibration, or does not hold together.
    pub fn read(path: &Path) -> Result<Self, crate::Error> {
        let document = std::fs::read(path).map_err(|error| {
            crate::Error::Calibration(format!("{} cannot be read: {error}", path.display()))
        })?;
        let calibration: Self = serde_json::from_slice(&document).map_err(|error| {
            crate::Error::Calibration(format!("{} is no calibration: {error}", path.display()))
        })?;
        calibration.check().map_err(|reason| {
            crate::Error::Calibration(format!(
                "{} does not hold together: {reason}",
                path.display()
            ))
        })?;
        Ok(calibration)
    }

    /// The calibration of the record at `path`, which the server's settings name, measured
    /// again first when the record is of another format than [`FORMAT`]: `program`'s
    /// calibration step (`storage-server calibrate`) times the same paths the stale record
    /// states (host storage alone when it states no GPU, READs, Transfer Engine READs and
    /// fabric copies when it states their rates) with its sample and copies, in chunks of the
    /// server's `chunk` time, and replaces the record (`Calibration::measure`); so is a record
    /// that times none of the paths from other hosts in `required` (the paths the server's
    /// deployment copies over, [`Calibration::required`]), with those paths added. The step
    /// needs the host's GPUs idle to time them faithfully; a named record is measured however
    /// busy they are, as its operator asked.
    ///
    /// # Errors
    ///
    /// Returns an error if the file cannot be read, its sampling parameters cannot be recovered or measurement fails.
    pub fn current(
        path: &Path,
        program: &crate::Program,
        chunk: Duration,
        required: &[RemotePath],
    ) -> Result<Self, crate::Error> {
        match Self::state(path, required)? {
            Record::Current(calibration) => Ok(calibration),
            Record::Invalid(error) => Err(error),
            Record::Absent => Err(crate::Error::Calibration(format!(
                "{} cannot be read: it does not exist",
                path.display()
            ))),
            Record::Stale(_) => Self::remeasure(path, program, chunk, required),
        }
    }

    /// The paths from other hosts a server serving with `settings` on `hardware` copies over,
    /// which its calibration record must time: derived from the exact same settings and hardware
    /// rules that runtime copy path selection uses (`transport::required_remote_paths`).
    pub fn required(
        settings: &::storage::ServerSettings,
        hardware: RemoteHardware,
    ) -> Vec<RemotePath> {
        super::transport::required_remote_paths(settings, hardware)
    }

    /// The host's own calibration, for a server whose settings name no record: the record at
    /// `path` (its user's state directory's for the GPUs it sees, [`Calibration::host_record`],
    /// which every deployment of the user on the host that sees them shares), recorded first when
    /// it is absent, of another format or does not time the paths from other hosts in `required`
    /// (then with them). The step records it only while the paths it times are quiet around its
    /// measurement ([`quiet`]), so that the record every later start reads states the host's
    /// paths uncontended. A start that cannot write the record copies by, in turn: the
    /// measurement the step made when the paths turned busy during it; or a measurement of every
    /// path with bounded copies ([`BOUNDED_SAMPLE_MIB`], [`BOUNDED_SAMPLES`]), which needs no
    /// quiet GPU, only a small buffer beside the deployments' storage. Neither is written, and
    /// the next start records the host again. Without `path` (no state directory) the server
    /// keeps no record and measures the host with bounded copies at every start. A server given
    /// no GPU (`gpus` false: its `CUDA_VISIBLE_DEVICES` names none) has nothing to judge its paths
    /// quiet by and neither reads nor writes the record: it measures host storage alone with
    /// bounded copies, so that no step it starts loads the driver or NVML, which would open the
    /// host's device files.
    ///
    /// Only a start chooses so: a server that goes on after the daemon's exec copies by the
    /// calibration its previous image copied by, or a current record ([`Calibration::resumed`]).
    ///
    /// # Errors
    ///
    /// Returns an error on a filesystem failure or when no valid measurement can be obtained.
    /// The server measures again if the automatic cache cannot be decoded.
    pub fn host(
        path: Option<&Path>,
        program: &crate::Program,
        chunk: Duration,
        required: &[RemotePath],
        gpus: bool,
    ) -> Result<Self, crate::Error> {
        if !gpus {
            tracing::info!(
                "the server is given no GPU: the host's own record is not recorded, and the \
                 Transfer Server copies host storage alone"
            );
        }
        let Some(path) = path.filter(|_| gpus) else {
            let output = std::env::temp_dir().join(format!(
                "hlse-transfer-calibration-{}.json",
                std::process::id()
            ));
            let flags = Self::flags(!gpus, None, required);
            return Self::bounded(&output, program, chunk, &flags);
        };
        if let Record::Current(calibration) = Self::state(path, required)? {
            tracing::info!(
                path = %path.display(),
                "the Transfer Server copies by the host's own transfer calibration"
            );
            return Ok(calibration);
        }

        // Servers starting together record the host once and never time each other's copies:
        // one that waited for the lock finds the record the other wrote.
        let _lock = Self::lock(path)?;
        let stale = match Self::state(path, required)? {
            Record::Current(calibration) => return Ok(calibration),
            Record::Stale(stale) => Some(stale),
            Record::Invalid(error) => {
                tracing::warn!(%error, "the host's cached calibration has no usable measurement settings");
                None
            }
            Record::Absent => None,
        };
        tracing::warn!(
            path = %path.display(),
            format = ?stale.as_ref().map(|stale| stale.format),
            current = FORMAT,
            "the transfer calibration is absent, of another format or lacks a path from \
             another host: recording the host while its paths are quiet"
        );
        // GPU host recording (`--when-quiet`) always measures GPUs (`host_only = false`) even if
        // `stale` was previously recorded host-only: `--host-only` conflicts with `--when-quiet`
        // and `--fabric`, and a GPU server upgrades the host's record to include GPUs.
        let mut flags = Self::flags(false, stale.as_ref(), required);
        let reason = match Self::record(path, program, chunk, stale.as_ref(), &flags)? {
            quiet::Verdict::Recorded { copy_ms } => {
                tracing::info!(
                    path = %path.display(),
                    copy_ms,
                    "the Transfer Server copies by the host's own transfer calibration, recorded \
                     now"
                );
                return Self::read(path);
            }
            quiet::Verdict::Disturbed {
                blocker,
                copy_ms,
                calibration,
            } => {
                // The measurement made is kept, so discarding the record costs no further copies.
                calibration.check().map_err(|reason| {
                    crate::Error::Calibration(format!(
                        "the step measured for {} does not hold together: {reason}",
                        path.display()
                    ))
                })?;
                tracing::warn!(
                    path = %path.display(),
                    %blocker,
                    copy_ms,
                    "the host's paths turned busy during its measurement: the record is not \
                     written, and the Transfer Server copies by that measurement"
                );
                return Ok(*calibration);
            }
            quiet::Verdict::Busy { blocker } => blocker.to_string(),
            quiet::Verdict::Refused { refusal } => refusal.to_string(),
            quiet::Verdict::Overran { copy_ms, bound_ms } => format!(
                "the measurement's copies took {copy_ms} ms, past their bound of {bound_ms} ms"
            ),
            // The driver shows the step no GPU although the server's devices name some: the host's
            // paths are host storage's alone.
            quiet::Verdict::NoGpu => {
                flags = Self::flags(true, stale.as_ref(), required);
                "the calibration step is shown no GPU".to_owned()
            }
        };
        tracing::warn!(
            path = %path.display(),
            reason,
            "the host's own record is not written: the Transfer Server copies by a bounded \
             measurement of its paths, and the next start records the host"
        );
        let mut bounded = path.as_os_str().to_owned();
        bounded.push(format!(".bounded-{}", std::process::id()));
        Self::bounded(Path::new(&bounded), program, chunk, &flags)
    }

    /// The calibration of a server that goes on after the daemon's exec, whose previous image's
    /// Transfer Server copied by `running`: the record at `record` (the one the settings name,
    /// else the host's own) when it is of the current format, else `running`. An exec is no
    /// start: the deployments serve on the host's GPUs throughout, so it neither judges the
    /// paths quiet nor records nor measures the host; a stale record is measured at the next
    /// start. The one path it times is a path from other hosts in `required` (the paths the
    /// deployment now copies over, [`Calibration::required`]) that the chosen calibration does not
    /// time, as a deployment that grows onto another host first copies over it: `program`'s
    /// step times that path alone, with bounded copies, into every end here
    /// (`Calibration::probe`), and the calibration copies by that rate.
    ///
    /// # Errors
    ///
    /// Returns an error on a filesystem failure or when measuring additional transfer paths fails.
    /// On an incompatible record, a live successor keeps its predecessor's measured calibration.
    pub fn resumed(
        record: Option<&Path>,
        program: &crate::Program,
        chunk: Duration,
        required: &[RemotePath],
        running: Self,
        gpus: bool,
    ) -> Result<Self, crate::Error> {
        let current = record.map(|path| Self::state(path, &[])).transpose()?;
        let mut chosen = match current {
            Some(Record::Current(calibration)) => {
                tracing::info!(
                    "after the exec, the Transfer Server copies by the current transfer \
                     calibration record"
                );
                calibration
            }
            _ => {
                tracing::info!(
                    "after the exec, the Transfer Server copies by the calibration its previous \
                     image copied by; a stale or absent record is measured at the next start"
                );
                running
            }
        };

        let missing: Vec<RemotePath> = required
            .iter()
            .copied()
            .filter(|path| !chosen.times(&[*path]))
            .collect();
        if !missing.is_empty() {
            let started = std::time::Instant::now();
            let output = std::env::temp_dir()
                .join(format!("hlse-transfer-probe-{}.json", std::process::id()));
            let probed = Self::probe(&output, program, chunk, &missing, gpus)?;
            tracing::info!(
                paths = ?missing,
                probe_ms = started.elapsed().as_millis(),
                "after the exec, the paths from other hosts the deployment now copies over were \
                 timed with bounded copies"
            );
            chosen.remote.extend(probed);
            chosen.check().map_err(|reason| {
                crate::Error::Calibration(format!(
                    "the calibration with the probed paths does not hold together: {reason}"
                ))
            })?;
        }
        Ok(chosen)
    }

    /// The rate of copies from other hosts along each of `paths` into each end here, timed by
    /// `program`'s calibration step alone with bounded copies ([`BOUNDED_SAMPLE_MIB`],
    /// [`BOUNDED_SAMPLES`]) in chunks of `chunk` time (`calibrate --remote-only`), and into host
    /// storage alone without `gpus`: the step writes the rates to `output`, which is read and
    /// removed. No path within the host is timed.
    ///
    /// # Errors
    ///
    /// Fails when the step fails or writes no rates.
    fn probe(
        output: &Path,
        program: &crate::Program,
        chunk: Duration,
        paths: &[RemotePath],
        gpus: bool,
    ) -> Result<Vec<RemoteCost>, crate::Error> {
        let failed = |reason: String| {
            crate::Error::Calibration(format!(
                "timing the paths {paths:?} from other hosts into {} failed: {reason}",
                output.display()
            ))
        };
        if !gpus && paths.contains(&RemotePath::Fabric) {
            return Err(failed(
                "cannot probe fabric copies without visible GPUs".into(),
            ));
        }
        let flags = Self::flags(!gpus, None, paths);
        let entry = Self::probe_args(output, chunk, &flags);
        let status = Self::step(program, &entry).map_err(failed)?;
        if !status.success() {
            return Err(failed(format!("the step ended with {status}")));
        }
        let document = std::fs::read(output).map_err(|error| failed(error.to_string()))?;
        let _ = std::fs::remove_file(output);
        let probed: Vec<RemoteCost> =
            serde_json::from_slice(&document).map_err(|error| failed(error.to_string()))?;
        if let Some(untimed) = paths
            .iter()
            .find(|path| !probed.iter().any(|remote| remote.path == **path))
        {
            return Err(failed(format!("the step timed no {untimed:?}")));
        }
        Ok(probed)
    }

    /// Whether the calibration times each path from other hosts of `required` into some end
    /// here, as a record its server's deployment copies over must ([`Calibration::required`]).
    pub fn times(&self, required: &[RemotePath]) -> bool {
        required
            .iter()
            .all(|path| self.remote.iter().any(|remote| remote.path == *path))
    }

    /// The rate of NIXL READs from another host into each end here the calibration timed, as
    /// the Transfer Server reports them to its server for copy manifests.
    pub fn reads(&self) -> Vec<::storage::protocol::ReadBandwidth> {
        self.remote
            .iter()
            .filter(|remote| remote.path == RemotePath::Read)
            .map(|remote| ::storage::protocol::ReadBandwidth {
                destination: remote.destination.clone(),
                bytes_per_second: remote.cost.bytes_per_second,
            })
            .collect()
    }

    /// Where the host's own record lies for this process's user and the GPUs it sees: in
    /// `$XDG_STATE_HOME`, else in `~/.local/state`, `hlse/transfer-calibration.json` when
    /// `CUDA_VISIBLE_DEVICES` is unset, else `hlse/transfer-calibration-<devices>.json`;
    /// `None` when neither state variable names a directory ([`Calibration::host_record_in`]).
    pub fn host_record() -> Option<std::path::PathBuf> {
        Self::host_record_in(
            std::env::var_os("XDG_STATE_HOME"),
            std::env::var_os("HOME"),
            std::env::var_os("CUDA_VISIBLE_DEVICES"),
        )
    }

    /// The host's own record for the state directory `state` (else `<home>/.local/state`) and
    /// the GPUs `visible` (`CUDA_VISIBLE_DEVICES`) names. A record states the GPUs it timed, and
    /// a Transfer Server serves exactly those, refusing to start when the driver shows one of
    /// them not; so each set of visible GPUs has a record of its own, and a server that sees
    /// other GPUs than another of the user's never reads a record of theirs. The set is named by
    /// the variable's value, each character other than an ASCII letter, digit or `-` written as
    /// `_` (`0,1,2,3` is `transfer-calibration-0_1_2_3.json`).
    pub fn host_record_in(
        state: Option<std::ffi::OsString>,
        home: Option<std::ffi::OsString>,
        visible: Option<std::ffi::OsString>,
    ) -> Option<std::path::PathBuf> {
        let base = match state.filter(|value| !value.is_empty()) {
            Some(state) => std::path::PathBuf::from(state),
            None => std::path::PathBuf::from(home.filter(|value| !value.is_empty())?)
                .join(".local/state"),
        };
        let name = match visible {
            Some(visible) => {
                let devices: String = visible
                    .to_string_lossy()
                    .chars()
                    .map(|c| {
                        if c.is_ascii_alphanumeric() || c == '-' {
                            c
                        } else {
                            '_'
                        }
                    })
                    .collect();
                format!("transfer-calibration-{devices}.json")
            }
            None => "transfer-calibration.json".to_owned(),
        };
        Some(base.join("hlse").join(name))
    }

    /// The exclusive lock of `<path>.lock`, held while the record at `path` is measured.
    fn lock(path: &Path) -> Result<std::fs::File, crate::Error> {
        let failed = |reason: String| {
            crate::Error::Calibration(format!("measuring {} failed: {reason}", path.display()))
        };
        if let Some(directory) = path.parent().filter(|dir| !dir.as_os_str().is_empty()) {
            std::fs::create_dir_all(directory).map_err(|error| failed(error.to_string()))?;
        }
        let lock = std::fs::OpenOptions::new()
            .create(true)
            .truncate(false)
            .write(true)
            .open({
                let mut lock = path.as_os_str().to_owned();
                lock.push(".lock");
                lock
            })
            .map_err(|error| failed(format!("locking: {error}")))?;
        rustix::fs::flock(&lock, rustix::fs::FlockOperation::LockExclusive)
            .map_err(|error| failed(format!("locking: {error}")))?;
        Ok(lock)
    }

    /// Records the host into the record at `path` with `program`'s calibration step while its
    /// paths are quiet (`calibrate --when-quiet`, [`quiet`]), the caller holding the record's
    /// lock: the step times the method a stale record states, or the step's defaults for an
    /// absent one, and the paths `flags` name, in chunks of `chunk` time, and writes the record
    /// only when the paths were quiet around its measurement. Returns the step's verdict.
    fn record(
        path: &Path,
        program: &crate::Program,
        chunk: Duration,
        stale: Option<&Stale>,
        flags: &[&str],
    ) -> Result<quiet::Verdict, crate::Error> {
        let failed = |reason: String| {
            crate::Error::Calibration(format!("measuring {} failed: {reason}", path.display()))
        };
        // Beside the record, so that it lies on the user's own storage; this process's alone,
        // and removed once read.
        let mut verdict = path.as_os_str().to_owned();
        verdict.push(format!(".verdict-{}", std::process::id()));
        let verdict = PathBuf::from(verdict);
        let entry = Self::record_args(path, chunk, &verdict, stale, flags);
        let status = Self::step(program, &entry).map_err(failed)?;
        let document = std::fs::read(&verdict);
        let _ = std::fs::remove_file(&verdict);
        if !status.success() {
            return Err(failed(format!("the calibration step ended {status}")));
        }
        let document = document
            .map_err(|error| failed(format!("the calibration step wrote no verdict: {error}")))?;
        serde_json::from_slice(&document)
            .map_err(|error| failed(format!("the calibration step's verdict: {error}")))
    }

    /// Measures the stale record at `path`, which the server's settings name, again into it with
    /// `program`'s calibration step, however busy the host is, as its operator asked: the step
    /// times the method and paths the record states and the paths from other hosts in `required`,
    /// in chunks of `chunk` time.
    fn remeasure(
        path: &Path,
        program: &crate::Program,
        chunk: Duration,
        required: &[RemotePath],
    ) -> Result<Self, crate::Error> {
        let failed = |reason: String| {
            crate::Error::Calibration(format!("measuring {} failed: {reason}", path.display()))
        };
        let _lock = Self::lock(path)?;
        // Another server may have measured the host while this one waited for the lock.
        let stale = match Self::state(path, required)? {
            Record::Current(calibration) => return Ok(calibration),
            Record::Invalid(error) => return Err(error),
            Record::Stale(stale) => stale,
            Record::Absent => return Err(failed("it does not exist".into())),
        };
        let host_only = stale.gpus.is_empty();
        if host_only && required.contains(&RemotePath::Fabric) {
            return Err(failed(
                "a host-only calibration record cannot measure fabric copies; recalibrate with \
                 GPUs or point transfer_calibration to a GPU record"
                    .into(),
            ));
        }
        tracing::warn!(
            path = %path.display(),
            format = ?stale.format,
            current = FORMAT,
            "the transfer calibration is of another format or lacks a path from another host: \
             measuring the host"
        );
        let flags = Self::flags(host_only, Some(&stale), required);
        let entry = Self::remeasure_args(path, chunk, &stale, &flags);
        let status = Self::step(program, &entry).map_err(failed)?;
        if !status.success() {
            return Err(failed(format!("the calibration step ended {status}")));
        }
        Self::read(path)
    }

    /// Runs `program`'s calibration step with `entry` and waits for it to end.
    fn step(
        program: &crate::Program,
        entry: &[std::ffi::OsString],
    ) -> Result<std::process::ExitStatus, String> {
        let child = program
            .spawn(entry, &[])
            .map_err(|error| error.to_string())?;
        child.wait().map_err(|error| error.to_string())
    }

    /// The flags of the calibration step that time the paths a stale record timed beside the
    /// links within the host (host storage alone, READs, Transfer Engine READs, fabric copies)
    /// and the paths from other hosts in `required`.
    ///
    /// Enforces `calibrate`'s CLI mutual-exclusion invariants in one place:
    /// - When `host_only` is `true`, emits `--host-only` and never emits `--fabric` (which
    ///   conflicts with `--host-only` in [`measure::Arguments`]).
    /// - When `host_only` is `false`, never emits `--host-only` (even when `stale` was recorded
    ///   host-only), so GPU recordings (`--when-quiet`) and GPU fabric measurements never pass
    ///   conflicting flags.
    fn flags(host_only: bool, stale: Option<&Stale>, required: &[RemotePath]) -> Vec<&'static str> {
        let mut flags = Vec::new();
        let candidates: &[RemotePath] = if host_only {
            flags.push("--host-only");
            &[RemotePath::Read, RemotePath::Mooncake]
        } else {
            &[RemotePath::Read, RemotePath::Mooncake, RemotePath::Fabric]
        };
        for &path in candidates {
            if required.contains(&path) || stale.is_some_and(|stale| stale.paths.contains(&path)) {
                flags.push(path.calibrate_flag());
            }
        }
        flags
    }

    /// Builds the `storage-server calibrate` argument list for `--remote-only` probing.
    fn probe_args(output: &Path, chunk: Duration, flags: &[&str]) -> Vec<std::ffi::OsString> {
        let mut entry: Vec<std::ffi::OsString> = vec![
            "calibrate".into(),
            "--remote-only".into(),
            "--output".into(),
            output.as_os_str().to_owned(),
            "--chunk-us".into(),
            chunk.as_micros().max(1).to_string().into(),
            "--sample-mib".into(),
            BOUNDED_SAMPLE_MIB.to_string().into(),
            "--samples".into(),
            BOUNDED_SAMPLES.to_string().into(),
        ];
        entry.extend(flags.iter().map(|flag| (*flag).into()));
        entry
    }

    /// Builds the `storage-server calibrate` argument list for `--when-quiet` host recording.
    fn record_args(
        path: &Path,
        chunk: Duration,
        verdict: &Path,
        stale: Option<&Stale>,
        flags: &[&str],
    ) -> Vec<std::ffi::OsString> {
        let mut entry: Vec<std::ffi::OsString> = vec![
            "calibrate".into(),
            "--output".into(),
            path.as_os_str().to_owned(),
            "--chunk-us".into(),
            chunk.as_micros().max(1).to_string().into(),
            "--when-quiet".into(),
            "--verdict".into(),
            verdict.as_os_str().to_owned(),
        ];
        if let Some(stale) = stale {
            entry.extend([
                "--sample-mib".into(),
                (stale.method.sample_bytes >> 20).max(1).to_string().into(),
                "--samples".into(),
                stale.method.samples.max(1).to_string().into(),
            ]);
        }
        entry.extend(flags.iter().map(|flag| (*flag).into()));
        entry
    }

    /// Builds the `storage-server calibrate` argument list for remeasuring a named stale record.
    fn remeasure_args(
        path: &Path,
        chunk: Duration,
        stale: &Stale,
        flags: &[&str],
    ) -> Vec<std::ffi::OsString> {
        let mut entry: Vec<std::ffi::OsString> = vec![
            "calibrate".into(),
            "--output".into(),
            path.as_os_str().to_owned(),
            "--chunk-us".into(),
            chunk.as_micros().max(1).to_string().into(),
            "--sample-mib".into(),
            (stale.method.sample_bytes >> 20).max(1).to_string().into(),
            "--samples".into(),
            stale.method.samples.max(1).to_string().into(),
        ];
        entry.extend(flags.iter().map(|flag| (*flag).into()));
        entry
    }

    /// Builds the `storage-server calibrate` argument list for bounded fallback calibration.
    fn bounded_args(output: &Path, chunk: Duration, flags: &[&str]) -> Vec<std::ffi::OsString> {
        let mut entry: Vec<std::ffi::OsString> = vec![
            "calibrate".into(),
            "--output".into(),
            output.as_os_str().to_owned(),
            "--chunk-us".into(),
            chunk.as_micros().max(1).to_string().into(),
            "--sample-mib".into(),
            BOUNDED_SAMPLE_MIB.to_string().into(),
            "--samples".into(),
            BOUNDED_SAMPLES.to_string().into(),
        ];
        entry.extend(flags.iter().map(|flag| (*flag).into()));
        entry
    }

    /// The host measured by `program`'s calibration step with bounded copies
    /// ([`BOUNDED_SAMPLE_MIB`], [`BOUNDED_SAMPLES`]) whatever processes hold its GPUs, timing
    /// the paths `flags` name beside the links within the host, in chunks of `chunk` time: the
    /// step writes the calibration to `output`, which is read and removed.
    ///
    /// # Errors
    ///
    /// Fails when the step fails or its calibration does not hold together, naming `output`.
    fn bounded(
        output: &Path,
        program: &crate::Program,
        chunk: Duration,
        flags: &[&str],
    ) -> Result<Self, crate::Error> {
        let failed = |reason: String| {
            crate::Error::Calibration(format!(
                "measuring the host with bounded copies into {} failed: {reason}",
                output.display()
            ))
        };
        let entry = Self::bounded_args(output, chunk, flags);
        let status = Self::step(program, &entry).map_err(failed)?;
        if !status.success() {
            return Err(failed(format!("the calibration step ended {status}")));
        }
        let calibration = Self::read(output);
        let _ = std::fs::remove_file(output);
        calibration
    }

    /// Endpoint types can change within a format version. Use a record only after validating
    /// the full calibration and checking that it covers every required remote path.
    fn state(path: &Path, required: &[RemotePath]) -> Result<Record, crate::Error> {
        let document = match std::fs::read(path) {
            Ok(document) => document,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                return Ok(Record::Absent);
            }
            Err(error) => {
                return Err(crate::Error::Calibration(format!(
                    "{} cannot be read: {error}",
                    path.display()
                )));
            }
        };
        if let Ok(calibration) = serde_json::from_slice::<Self>(&document)
            && calibration.check().is_ok()
            && required
                .iter()
                .all(|path| calibration.remote.iter().any(|cost| cost.path == *path))
        {
            return Ok(Record::Current(calibration));
        }

        // Sampling parameters can survive a change in the endpoint or bandwidth representation.
        match serde_json::from_slice::<Stale>(&document) {
            Ok(stale) if stale.method.sample_bytes > 0 && stale.method.samples > 0 => {
                Ok(Record::Stale(stale))
            }
            result => {
                let reason = match result {
                    Ok(_) => "the method times no copy".to_owned(),
                    Err(error) => error.to_string(),
                };
                Ok(Record::Invalid(crate::Error::Calibration(format!(
                    "{} has no usable measurement settings: {reason}",
                    path.display()
                ))))
            }
        }
    }

    /// Writes this calibration atomically as JSON to `path` after verifying it holds together
    /// ([`Calibration::check`]). Writes into a unique temporary file in the same directory,
    /// syncs it, and renames it over `path` so readers never observe a partial document.
    ///
    /// # Errors
    ///
    /// Fails when the calibration is invalid or cannot be written or renamed.
    pub fn write(&self, path: &Path) -> Result<(), crate::Error> {
        self.check().map_err(|reason| {
            crate::Error::Calibration(format!(
                "{} does not hold together: {reason}",
                path.display()
            ))
        })?;
        let document = serde_json::to_vec_pretty(self).map_err(|error| {
            crate::Error::Calibration(format!("serializing {}: {error}", path.display()))
        })?;

        let parent = path
            .parent()
            .filter(|dir| !dir.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        let file_name = path
            .file_name()
            .and_then(|name| name.to_str())
            .unwrap_or("calibration");

        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let pid = std::process::id();
        let (temp_path, mut temp_file) = loop {
            let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
            let candidate: PathBuf = parent.join(format!(".{file_name}.tmp.{pid}.{seq}"));
            match std::fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&candidate)
            {
                Ok(file) => break (candidate, file),
                Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(error) => {
                    return Err(crate::Error::Calibration(format!(
                        "creating temporary file for {}: {error}",
                        path.display()
                    )));
                }
            }
        };

        let result = (|| -> std::io::Result<()> {
            temp_file.write_all(&document)?;
            temp_file.sync_all()?;
            drop(temp_file);
            std::fs::rename(&temp_path, path)?;
            Ok(())
        })();
        if let Err(error) = result {
            let _ = std::fs::remove_file(&temp_path);
            return Err(crate::Error::Calibration(format!(
                "writing {}: {error}",
                path.display()
            )));
        }
        Ok(())
    }

    /// Whether the record holds together: the method times something, every path has a
    /// nonzero bandwidth and is stated once, every GPU its links or remote paths name is a
    /// calibrated GPU, and every calibrated GPU has its own link and its links to and from host
    /// storage, beside the link of host storage to itself; the record is of the current format
    /// ([`FORMAT`]); every end's egress, ingress and duplex are
    /// nonzero and stated once, for host storage when a GPU is calibrated and for every GPU
    /// another GPU of the host reaches, and for no other end.
    ///
    /// # Errors
    ///
    /// The first reason it does not.
    pub fn check(&self) -> Result<(), String> {
        if self.format != FORMAT {
            return Err(format!(
                "the record is of format {}, not {FORMAT}",
                self.format
            ));
        }
        if self.method.sample_bytes == 0 || self.method.samples == 0 {
            return Err("the method times no copy".into());
        }
        let calibrated = |end: &LinkEnd| match end {
            LinkEnd::Host => true,
            LinkEnd::Device { gpu } => self.gpus.iter().any(|context| context.gpu == *gpu),
            LinkEnd::Remote { .. } => false,
        };
        for (index, measured) in self.links.iter().enumerate() {
            let link = &measured.link;
            if !calibrated(&link.source) || !calibrated(&link.destination) {
                return Err(format!(
                    "{link:?} names an end that is neither host storage nor a calibrated GPU"
                ));
            }
            if measured.cost.bytes_per_second == 0 {
                return Err(format!("{link:?} has no bandwidth"));
            }
            if self.links[..index]
                .iter()
                .any(|earlier| earlier.link == *link)
            {
                return Err(format!("{link:?} is stated twice"));
            }
        }
        for (index, remote) in self.remote.iter().enumerate() {
            let fabric_into_host =
                remote.path == RemotePath::Fabric && remote.destination == LinkEnd::Host;
            if !calibrated(&remote.destination) || fabric_into_host {
                return Err(format!(
                    "copies {:?} into {:?} name no calibrated GPU of the fabric or end of the host",
                    remote.path, remote.destination
                ));
            }
            if remote.cost.bytes_per_second == 0 {
                return Err(format!(
                    "copies {:?} into {:?} have no bandwidth",
                    remote.path, remote.destination
                ));
            }
            let stated = self.remote[..index].iter().any(|earlier| {
                earlier.path == remote.path && earlier.destination == remote.destination
            });
            if stated {
                return Err(format!(
                    "copies {:?} into {:?} are stated twice",
                    remote.path, remote.destination
                ));
            }
        }
        for (index, measured) in self.ends.iter().enumerate() {
            if !calibrated(&measured.end) {
                return Err(format!(
                    "{:?} is neither host storage nor a calibrated GPU",
                    measured.end
                ));
            }
            if measured.egress == 0 || measured.ingress == 0 || measured.duplex == 0 {
                return Err(format!(
                    "{:?} has no egress, ingress or duplex",
                    measured.end
                ));
            }
            if self.ends[..index]
                .iter()
                .any(|earlier| earlier.end == measured.end)
            {
                return Err(format!("{:?} is stated twice", measured.end));
            }
        }
        // The ends with links between them: host storage once a GPU is calibrated, and each GPU
        // a peer link reaches or leaves.
        let mut joined: Vec<LinkEnd> = Vec::new();
        if !self.gpus.is_empty() {
            joined.push(LinkEnd::Host);
        }
        for measured in &self.links {
            let link = &measured.link;
            if link.source != link.destination
                && link.source != LinkEnd::Host
                && link.destination != LinkEnd::Host
            {
                for end in [&link.source, &link.destination] {
                    if !joined.contains(end) {
                        joined.push(end.clone());
                    }
                }
            }
        }
        for end in &joined {
            if !self.ends.iter().any(|measured| measured.end == *end) {
                return Err(format!(
                    "the egress and ingress of {end:?} are not calibrated"
                ));
            }
        }
        if let Some(stray) = self
            .ends
            .iter()
            .find(|measured| !joined.contains(&measured.end))
        {
            return Err(format!(
                "{:?} has no link to another end, so no egress or ingress",
                stray.end
            ));
        }
        for (index, measured) in self.pools.iter().enumerate() {
            let pool = &measured.pool;
            if pool.links.is_empty() || measured.bytes_per_second == 0 {
                return Err(format!("the pool {:?} has no links or no rate", pool.kind));
            }
            if let Some(unstated) = pool.links.iter().find(|link| self.link(link).is_none()) {
                return Err(format!(
                    "the pool {:?} shares {unstated:?}, which is not calibrated",
                    pool.kind
                ));
            }
            if self.pools[..index]
                .iter()
                .any(|earlier| earlier.pool.kind == pool.kind)
            {
                return Err(format!("the pool {:?} is stated twice", pool.kind));
            }
        }
        for (index, measured) in self.rows.iter().enumerate() {
            let increasing = measured.rows.windows(2).all(|pair| pair[0].0 < pair[1].0);
            let timed = measured
                .rows
                .iter()
                .all(|&(width, rate)| width > 0 && rate > 0);
            if measured.contiguous == 0 || measured.rows.is_empty() || !increasing || !timed {
                return Err(format!(
                    "the row rates of {:?} name no rate, or widths that do not increase",
                    measured.class
                ));
            }
            if self.rows[..index]
                .iter()
                .any(|earlier| earlier.class == measured.class)
            {
                return Err(format!(
                    "the row rates of {:?} are stated twice",
                    measured.class
                ));
            }
        }
        let host = LinkEnd::Host;
        let mut required = vec![(host.clone(), host.clone())];
        for context in &self.gpus {
            let gpu = LinkEnd::Device { gpu: context.gpu };
            required.push((gpu.clone(), gpu.clone()));
            required.push((host.clone(), gpu.clone()));
            required.push((gpu, host.clone()));
        }
        for (source, destination) in required {
            let link = Link {
                source,
                destination,
            };
            if self.link(&link).is_none() {
                return Err(format!("{link:?} is not calibrated"));
            }
        }
        Ok(())
    }

    /// The cost of `link`, a link within the host.
    pub fn link(&self, link: &Link) -> Option<Cost> {
        self.links
            .iter()
            .find(|measured| measured.link == *link)
            .map(|measured| measured.cost)
    }

    /// The cost of copies from another host into `destination` along `path`.
    pub fn remote(&self, path: RemotePath, destination: &LinkEnd) -> Option<Cost> {
        self.remote
            .iter()
            .find(|remote| remote.path == path && remote.destination == *destination)
            .map(|remote| remote.cost)
    }

    /// Each link within the host and its bandwidth, as the listing states them.
    pub fn bandwidths(&self) -> Vec<LinkBandwidth> {
        self.links
            .iter()
            .map(|measured| LinkBandwidth {
                link: measured.link.clone(),
                bytes_per_second: measured.cost.bytes_per_second,
            })
            .collect()
    }
}

/// A record at a path, as the server finds it when it starts.
enum Record {
    Current(Calibration),
    Stale(Stale),
    Invalid(crate::Error),
    Absent,
}

/// What a record of any format states of how it was measured: its format, method, GPUs and the
/// paths from other hosts it timed.
#[derive(Deserialize)]
struct Stale {
    format: Option<u32>,
    method: StaleMethod,
    gpus: Vec<serde_json::Value>,
    #[serde(default, rename = "remote", deserialize_with = "remote_paths")]
    paths: Vec<RemotePath>,
}

/// The sample and copies of a record of any format's method.
#[derive(Deserialize)]
struct StaleMethod {
    sample_bytes: u64,
    samples: u32,
}

/// The paths of a record's `remote` entries.
fn remote_paths<'de, D: serde::Deserializer<'de>>(
    deserializer: D,
) -> Result<Vec<RemotePath>, D::Error> {
    #[derive(Deserialize)]
    struct Entry {
        path: RemotePath,
    }
    let entries: Vec<Entry> = Deserialize::deserialize(deserializer)?;
    Ok(entries.into_iter().map(|entry| entry.path).collect())
}

/// Maximum number of chunks an asynchronous copy thread keeps in flight so high-latency
/// links hide overhead without queuing unbounded buffer/descriptor state.
const MAX_PIPELINE_DEPTH: usize = 64;

/// How a copy thread cuts and pipelines the chunks of its link, from the link's [`Cost`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Sizing {
    /// The bytes of one chunk: whole pages of the host's page size, at least one.
    pub(crate) bytes: u64,
    /// The chunks kept in flight.
    pub(crate) depth: usize,
    /// The link's bandwidth, in bytes per second, which its byte budget is a share of.
    pub(crate) bandwidth: f64,
}

impl Sizing {
    /// The sizing of a link of `cost` whose chunks target `chunk` wire time, cut at the host's
    /// `page` size.
    ///
    /// Chunk size tracks the configured `chunk` duration (rounded to whole pages, at least one)
    /// so copy-engine preemption latency stays bounded by `chunk` rather than growing with link
    /// round-trip overhead. An `asynchronous` runner (copy engines, RDMA READs/WRITEs) keeps one
    /// active chunk plus `ceil(overhead_ns / chunk_transfer_ns)` chunks in flight (capped at
    /// [`MAX_PIPELINE_DEPTH`]) so submission/completion latency is hidden by pipelining; a
    /// synchronous runner (the CPU) copies one chunk at a time.
    pub(crate) fn of(cost: Cost, chunk: Duration, page: u64, asynchronous: bool) -> Self {
        let page = page.max(1);
        let target = chunk.max(Duration::from_nanos(1));
        let bandwidth = cost.bytes_per_second as f64;
        let bytes = ((bandwidth * target.as_secs_f64()) as u64 / page * page).max(page);
        let depth = if asynchronous {
            let transfer_ns = (u128::from(bytes).saturating_mul(1_000_000_000)
                / u128::from(cost.bytes_per_second.max(1)))
            .max(1);
            let in_flight = usize::try_from(u128::from(cost.overhead_ns).div_ceil(transfer_ns))
                .unwrap_or(MAX_PIPELINE_DEPTH);
            1usize.saturating_add(in_flight).min(MAX_PIPELINE_DEPTH)
        } else {
            1
        };
        Self {
            bytes,
            depth,
            bandwidth,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The host's own record lies in the user's state directory, one per set of visible GPUs:
    /// servers that see other GPUs never share a record, and one that sees every GPU has the
    /// record named without devices.
    #[test]
    fn each_set_of_visible_gpus_has_a_host_record_of_its_own() {
        let record = |state: Option<&str>, home: Option<&str>, visible: Option<&str>| {
            Calibration::host_record_in(
                state.map(Into::into),
                home.map(Into::into),
                visible.map(Into::into),
            )
        };
        assert_eq!(
            record(Some("/state"), Some("/home/user"), None),
            Some("/state/hlse/transfer-calibration.json".into())
        );
        assert_eq!(
            record(Some(""), Some("/home/user"), Some("0,1,2,3")),
            Some("/home/user/.local/state/hlse/transfer-calibration-0_1_2_3.json".into())
        );
        assert_ne!(
            record(None, Some("/home/user"), Some("0,1,2,3")),
            record(None, Some("/home/user"), Some("4,5,6,7"))
        );
        assert_eq!(
            record(None, Some("/h"), Some("GPU-5e2f a/b")),
            Some("/h/.local/state/hlse/transfer-calibration-GPU-5e2f_a_b.json".into())
        );
        assert_eq!(record(None, None, Some("0")), None);
    }

    const GPU: [u8; 16] = [7; 16];

    fn cost(bytes_per_second: u64) -> Cost {
        Cost {
            bytes_per_second,
            overhead_ns: 10_000,
        }
    }

    fn link(source: LinkEnd, destination: LinkEnd, bytes_per_second: u64) -> LinkCost {
        LinkCost {
            link: Link {
                source,
                destination,
            },
            cost: cost(bytes_per_second),
        }
    }

    fn end(end: LinkEnd, egress: u64, ingress: u64) -> EndBandwidth {
        EndBandwidth {
            end,
            egress,
            ingress,
            duplex: egress + ingress,
        }
    }

    /// A calibration of host storage and one GPU, with READs into the GPU, its host-link pools
    /// (`PoolKind::HostPort` and `PoolKind::HostNode`) and the rates of pitched copies into host
    /// storage.
    pub(super) fn calibration() -> Calibration {
        let gpu = LinkEnd::Device { gpu: GPU };
        Calibration {
            format: FORMAT,
            method: Method {
                chunk_us: 1000,
                sample_bytes: 64 << 20,
                samples: 8,
            },
            gpus: vec![ContextBytes {
                gpu: GPU,
                bytes: 500 << 20,
            }],
            links: vec![
                link(LinkEnd::Host, LinkEnd::Host, 20e9 as u64),
                link(gpu.clone(), gpu.clone(), 2e12 as u64),
                link(LinkEnd::Host, gpu.clone(), 200e9 as u64),
                link(gpu.clone(), LinkEnd::Host, 200e9 as u64),
            ],
            ends: vec![end(LinkEnd::Host, 300e9 as u64, 300e9 as u64)],
            remote: vec![RemoteCost {
                path: RemotePath::Read,
                destination: gpu.clone(),
                cost: cost(50e9 as u64),
            }],
            platform: Some(Platform {
                name: "Accelerator X".into(),
                validated: true,
            }),
            pools: [
                ::storage::protocol::PoolKind::HostPort { gpu: GPU },
                ::storage::protocol::PoolKind::HostNode { numa_node: 0 },
            ]
            .into_iter()
            .map(|kind| PoolBandwidth {
                pool: ::storage::protocol::Pool {
                    kind,
                    links: vec![
                        Link {
                            source: LinkEnd::Host,
                            destination: gpu.clone(),
                        },
                        Link {
                            source: gpu.clone(),
                            destination: LinkEnd::Host,
                        },
                    ],
                },
                bytes_per_second: 330e9 as u64,
            })
            .collect(),
            rows: vec![RowBandwidth {
                class: ::storage::protocol::LinkClass::DeviceToHost,
                contiguous: 200e9 as u64,
                rows: vec![
                    (256, 4e9 as u64),
                    (64 << 10, 110e9 as u64),
                    (4 << 20, 190e9 as u64),
                ],
            }],
        }
    }

    /// A calibration reads back from the document it writes atomically, and states each path's cost.
    #[test]
    fn a_calibration_reads_back_and_states_each_paths_cost() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("transfer.json");
        let written = calibration();
        written.write(&path).unwrap();
        let read = Calibration::read(&path).unwrap();
        assert_eq!(read, written);

        // Overwriting an existing calibration replaces it atomically without leaving temp files.
        let mut updated = written.clone();
        updated.method.samples = 16;
        updated.write(&path).unwrap();
        assert_eq!(Calibration::read(&path).unwrap(), updated);
        let entries: Vec<_> = std::fs::read_dir(directory.path())
            .unwrap()
            .map(|entry| entry.unwrap().file_name())
            .collect();
        assert_eq!(entries, vec![std::ffi::OsString::from("transfer.json")]);

        let gpu = LinkEnd::Device { gpu: GPU };
        let into_gpu = Link {
            source: LinkEnd::Host,
            destination: gpu.clone(),
        };
        assert_eq!(read.link(&into_gpu), Some(cost(200e9 as u64)));
        assert_eq!(read.remote(RemotePath::Read, &gpu), Some(cost(50e9 as u64)));
        assert_eq!(read.remote(RemotePath::Fabric, &gpu), None);
        assert_eq!(read.bandwidths().len(), 4);
    }

    /// A calibration that timed a GPU's link to itself states its measured cost for it, once.
    #[test]
    fn a_timed_link_within_a_gpu_states_its_measured_cost_once() {
        let gpu = LinkEnd::Device { gpu: GPU };
        let within = Link {
            source: gpu.clone(),
            destination: gpu,
        };
        let timed = calibration();
        assert_eq!(timed.link(&within), Some(cost(2e12 as u64)));
        assert_eq!(timed.bandwidths().len(), 4);
    }

    /// Writing an invalid calibration fails without creating or clobbering the destination file.
    #[test]
    fn writing_an_invalid_calibration_leaves_existing_file_intact() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("transfer.json");
        let valid = calibration();
        valid.write(&path).unwrap();

        let mut invalid = valid.clone();
        invalid.method.samples = 0;
        assert!(invalid.write(&path).is_err());
        assert_eq!(Calibration::read(&path).unwrap(), valid);
    }

    /// A record that leaves out a GPU's link to host storage, names a GPU it did not calibrate,
    /// states a path twice or without bandwidth, or times nothing is refused.
    #[test]
    fn a_calibration_that_does_not_hold_together_is_refused() {
        let gpu = LinkEnd::Device { gpu: GPU };
        let other = LinkEnd::Device { gpu: [9; 16] };
        let mut missing = calibration();
        missing.links.retain(|measured| {
            measured.link.destination != LinkEnd::Host || measured.link.source == LinkEnd::Host
        });
        let mut stranger = calibration();
        stranger.links.push(link(other.clone(), gpu.clone(), 1));
        let mut twice = calibration();
        twice.links.push(link(LinkEnd::Host, LinkEnd::Host, 1));
        let mut idle = calibration();
        idle.links[0].cost.bytes_per_second = 0;
        let mut untimed = calibration();
        untimed.method.samples = 0;
        let mut fabric_into_host = calibration();
        fabric_into_host.remote.push(RemoteCost {
            path: RemotePath::Fabric,
            destination: LinkEnd::Host,
            cost: cost(1),
        });
        // A pool that shares a link the record does not calibrate or has no rate; pitched rates at
        // widths that do not increase, or stated twice. Heterogeneous hosts (`platform: None`) with
        // OS NUMA-derived pools remain valid.
        let mut pool_of_stranger = calibration();
        pool_of_stranger.pools[0].pool.links.push(Link {
            source: other.clone(),
            destination: LinkEnd::Host,
        });
        let mut idle_pool = calibration();
        idle_pool.pools[1].bytes_per_second = 0;
        let mut heterogeneous_pools = calibration();
        heterogeneous_pools.platform = None;
        assert!(heterogeneous_pools.check().is_ok());
        let mut unordered_rows = calibration();
        unordered_rows.rows[0].rows.reverse();
        let mut rows_twice = calibration();
        rows_twice.rows.push(rows_twice.rows[0].clone());
        for refused in [
            missing,
            stranger,
            twice,
            idle,
            untimed,
            fabric_into_host,
            pool_of_stranger,
            idle_pool,
            unordered_rows,
            rows_twice,
        ] {
            assert!(refused.check().is_err(), "{refused:?} was not refused");
        }
    }

    /// The calibration a previous image of the earlier format copied by, which crosses the
    /// daemon's exec in the server's state, is read by this image: it states no platform, pool or
    /// row rate, and holds together.
    #[test]
    fn a_running_calibration_of_the_earlier_format_crosses_the_exec() {
        let mut earlier = serde_json::to_value(calibration()).unwrap();
        let fields = earlier.as_object_mut().unwrap();
        for added in ["platform", "pools", "rows"] {
            fields.remove(added);
        }
        fields.insert("format".into(), 3.into());
        let running: Calibration = serde_json::from_value(earlier).unwrap();
        assert_eq!(
            (running.platform, running.pools, running.rows),
            (None, vec![], vec![])
        );
        assert_eq!(running.links, calibration().links);
    }

    /// A calibration that timed NIXL READs into an end states their rates for copy manifests
    /// and times the READs a deployment over several hosts copies over; one that timed none
    /// states no rate and times only what a deployment of one host needs.
    #[test]
    fn a_calibration_states_the_reads_it_timed() {
        let gpu = LinkEnd::Device { gpu: GPU };
        let mut one_host = calibration();
        one_host.remote.clear();
        one_host.check().unwrap();
        assert!(one_host.reads().is_empty());
        assert!(one_host.times(&[]));
        assert!(!one_host.times(&[RemotePath::Read]));

        let spanning = calibration();
        assert!(spanning.times(&[RemotePath::Read]));
        assert_eq!(
            spanning.reads(),
            [::storage::protocol::ReadBandwidth {
                destination: gpu,
                bytes_per_second: 50e9 as u64,
            }]
        );
    }

    /// A calibration of host storage and two GPUs that reach each other: both GPUs and host
    /// storage state their egress and ingress.
    fn peers() -> Calibration {
        let (one, two) = (
            LinkEnd::Device { gpu: GPU },
            LinkEnd::Device { gpu: [9; 16] },
        );
        let mut calibration = calibration();
        calibration.gpus.push(ContextBytes {
            gpu: [9; 16],
            bytes: 500 << 20,
        });
        calibration.links.extend([
            link(two.clone(), two.clone(), 2e12 as u64),
            link(LinkEnd::Host, two.clone(), 200e9 as u64),
            link(two.clone(), LinkEnd::Host, 200e9 as u64),
            link(one.clone(), two.clone(), 700e9 as u64),
            link(two.clone(), one.clone(), 700e9 as u64),
        ]);
        calibration.ends.extend([
            end(one, 650e9 as u64, 640e9 as u64),
            end(two, 650e9 as u64, 640e9 as u64),
        ]);
        calibration
    }

    /// The egress and ingress of each end with links to other ends read back as written; a
    /// record that leaves out a GPU's, states one twice or without a rate, states one for an end
    /// with no link to another end, or leaves out host storage's is refused.
    #[test]
    fn every_end_with_links_states_its_egress_and_ingress() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("transfer.json");
        let written = peers();
        written.write(&path).unwrap();
        assert_eq!(Calibration::read(&path).unwrap().ends, written.ends);

        let mut missing = peers();
        missing.ends.pop();
        let mut twice = peers();
        twice.ends.push(twice.ends[1].clone());
        let mut idle = peers();
        idle.ends[1].ingress = 0;
        let mut stray = calibration();
        stray.ends.push(end(
            LinkEnd::Device { gpu: GPU },
            650e9 as u64,
            640e9 as u64,
        ));
        let mut hostless = calibration();
        hostless.ends.clear();
        for refused in [missing, twice, idle, stray, hostless] {
            assert!(
                refused.check().is_err(),
                "{:?} was not refused",
                refused.ends
            );
        }
    }

    /// A calibration of bounded copies, as a busy host's measurement states it.
    fn bounded() -> Calibration {
        let mut bounded = calibration();
        bounded.method.sample_bytes = BOUNDED_SAMPLE_MIB << 20;
        bounded.method.samples = BOUNDED_SAMPLES;
        bounded
    }

    /// The previous image's calibration, measured by a start that could not write the record.
    fn previous() -> Calibration {
        let mut previous = calibration();
        previous.links[0].cost.bytes_per_second = 7;
        previous
    }

    /// A stand-in for the calibration step, the external process the server runs: a recording
    /// (`--when-quiet`) writes `verdict` and, when it is a recording, the record; any other run
    /// writes the bounded calibration. Every run appends its arguments to `runs`.
    struct Step {
        directory: tempfile::TempDir,
        program: crate::Program,
    }

    impl Step {
        fn new(verdict: &quiet::Verdict) -> Self {
            let directory = tempfile::tempdir().unwrap();
            let file = |name: &str, document: Vec<u8>| {
                let path = directory.path().join(name);
                std::fs::write(&path, document).unwrap();
                path.display().to_string()
            };
            let recorded = file("recorded.json", serde_json::to_vec(&calibration()).unwrap());
            let bounded = file("bounded.json", serde_json::to_vec(&bounded()).unwrap());
            let stated = file("verdict.json", serde_json::to_vec(verdict).unwrap());
            let probed = file("probed.json", serde_json::to_vec(&probed()).unwrap());
            let record = if matches!(verdict, quiet::Verdict::Recorded { .. }) {
                format!("cp '{recorded}' \"$out\"")
            } else {
                ":".to_owned()
            };
            let runs = directory.path().join("runs").display().to_string();
            let script = format!(
                "echo \"$*\" >> '{runs}'\n\
                 out=; verdict=; probe=\n\
                 case \" $* \" in *' --remote-only '*) probe=1;; esac\n\
                 while [ $# -gt 0 ]; do\n\
                   case \"$1\" in --output) out=$2; shift;; --verdict) verdict=$2; shift;; esac\n\
                   shift\n\
                 done\n\
                 if [ -n \"$probe\" ]; then cp '{probed}' \"$out\"\n\
                 elif [ -n \"$verdict\" ]; then {record}; cp '{stated}' \"$verdict\"\n\
                 else cp '{bounded}' \"$out\"; fi\n"
            );
            crate::child::tests::shell();
            let program =
                crate::Program::open(Path::new("/bin/sh"), vec!["-c".into(), script, "sh".into()])
                    .unwrap();
            Self { directory, program }
        }

        /// The arguments of each run, in order.
        fn runs(&self) -> Vec<String> {
            std::fs::read_to_string(self.directory.path().join("runs"))
                .map(|runs| runs.lines().map(str::to_owned).collect())
                .unwrap_or_default()
        }

        /// The host's own calibration as a server given GPUs finds it at its start, its record
        /// at `record`.
        fn host(&self, record: &Path) -> Calibration {
            self.host_given(record, true)
        }

        /// [`Step::host`] of a server given GPUs when `gpus`, else none.
        fn host_given(&self, record: &Path, gpus: bool) -> Calibration {
            Calibration::host(
                Some(record),
                &self.program,
                Duration::from_millis(1),
                &[],
                gpus,
            )
            .unwrap()
        }

        /// The calibration a server given GPUs when `gpus` goes on with after the daemon's exec,
        /// its record at `record`, its previous image having copied by `running`, its deployment
        /// copying over the paths from other hosts of `required`.
        fn resumed(
            &self,
            record: &Path,
            running: Calibration,
            required: &[RemotePath],
            gpus: bool,
        ) -> Calibration {
            Calibration::resumed(
                Some(record),
                &self.program,
                Duration::from_millis(1),
                required,
                running,
                gpus,
            )
            .unwrap()
        }
    }

    fn blocker() -> quiet::Blocker {
        quiet::Blocker {
            gpu: "GPU-07070707-0707-0707-0707-070707070707".into(),
            counter: quiet::Counter::Utilization,
            side: quiet::Side::Before,
            reading: Some(40),
            limit: 0,
        }
    }

    /// What the calibration step times of a path from another host alone (`--remote-only`).
    fn probed() -> Vec<RemoteCost> {
        vec![RemoteCost {
            path: RemotePath::Read,
            destination: LinkEnd::Host,
            cost: cost(30e9 as u64),
        }]
    }

    /// A server that goes on after the daemon's exec onto a current record, the host's own or one
    /// its settings name, which another server wrote meanwhile, reads it and measures nothing.
    #[test]
    fn an_exec_onto_a_current_record_reads_it_and_measures_nothing() {
        let step = Step::new(&quiet::Verdict::Recorded { copy_ms: 1 });
        let record = step.directory.path().join("hlse/transfer-calibration.json");
        std::fs::create_dir_all(record.parent().unwrap()).unwrap();
        calibration().write(&record).unwrap();
        assert_eq!(step.resumed(&record, previous(), &[], true), calibration());
        assert!(step.runs().is_empty(), "an exec ran the calibration step");
    }

    /// An exec onto an absent record, or onto a record of an earlier format, copies by the
    /// previous image's calibration: it neither judges the paths quiet nor measures, and leaves
    /// the record for the next start to measure.
    #[test]
    fn an_exec_onto_a_stale_or_absent_record_copies_by_the_running_calibration() {
        let step = Step::new(&quiet::Verdict::Recorded { copy_ms: 1 });
        let record = step.directory.path().join("hlse/transfer-calibration.json");
        assert_eq!(step.resumed(&record, previous(), &[], true), previous());
        assert!(!record.exists(), "an exec wrote the record");

        let mut earlier = serde_json::to_value(calibration()).unwrap();
        earlier
            .as_object_mut()
            .unwrap()
            .insert("format".into(), 3.into());
        std::fs::create_dir_all(record.parent().unwrap()).unwrap();
        std::fs::write(&record, earlier.to_string()).unwrap();
        assert_eq!(step.resumed(&record, previous(), &[], true), previous());
        assert_eq!(
            std::fs::read_to_string(&record).unwrap(),
            earlier.to_string(),
            "an exec replaced the stale record"
        );
        assert!(step.runs().is_empty(), "an exec ran the calibration step");
    }

    #[test]
    fn an_unreadable_cache_keeps_live_rates_until_the_next_host_start() {
        let step = Step::new(&quiet::Verdict::Recorded { copy_ms: 1 });
        let record = step.directory.path().join("transfer-calibration.json");
        std::fs::write(&record, b"{").unwrap();

        assert_eq!(step.resumed(&record, previous(), &[], true), previous());
        assert_eq!(std::fs::read(&record).unwrap(), b"{");
        assert!(
            Calibration::current(&record, &step.program, Duration::from_millis(1), &[]).is_err()
        );
        assert_eq!(std::fs::read(&record).unwrap(), b"{");

        assert_eq!(step.host(&record), calibration());
        assert_eq!(Calibration::read(&record).unwrap(), calibration());
    }

    /// The bounded measurement a busy start copied by goes on across the exec: the exec records
    /// nothing in its stead.
    #[test]
    fn an_exec_keeps_the_bounded_measurement_its_previous_image_copied_by() {
        let step = Step::new(&quiet::Verdict::Recorded { copy_ms: 1 });
        let record = step.directory.path().join("hlse/transfer-calibration.json");
        assert_eq!(step.resumed(&record, bounded(), &[], true), bounded());
        assert!(!record.exists(), "an exec recorded the host");
        assert!(step.runs().is_empty(), "an exec ran the calibration step");
    }

    /// An exec whose deployment now copies over a path from another host its calibration does
    /// not time times that path alone, with bounded copies, and copies by its rate beside the rest
    /// of the previous image's calibration.
    #[test]
    fn an_exec_onto_a_new_path_from_another_host_times_that_path_alone() {
        let step = Step::new(&quiet::Verdict::Recorded { copy_ms: 1 });
        let record = step.directory.path().join("hlse/transfer-calibration.json");
        let mut running = previous();
        running.remote.clear();
        let resumed = step.resumed(&record, running.clone(), &[RemotePath::Read], true);
        assert_eq!(resumed.remote, probed());
        assert_eq!(resumed.links, running.links);
        assert!(!record.exists(), "an exec wrote the record");
        let runs = step.runs();
        assert_eq!(runs.len(), 1, "{runs:?}");
        assert!(
            runs[0].contains("--remote-only")
                && runs[0].contains("--sample-mib 16 --samples 4")
                && runs[0].contains("--reads")
                && !runs[0].contains("--when-quiet"),
            "{runs:?}"
        );
    }

    /// A first start on a busy host, or one whose measurement's storage does not fit on a GPU,
    /// has no measurement to keep: it copies by a bounded measurement and writes no record.
    #[test]
    fn a_first_start_that_records_nothing_copies_by_a_bounded_measurement() {
        let refusal = quiet::Refusal {
            gpu: "GPU-07070707-0707-0707-0707-070707070707".into(),
            needed: 9 << 30,
            free: 1 << 30,
        };
        for verdict in [
            quiet::Verdict::Busy { blocker: blocker() },
            quiet::Verdict::Refused { refusal },
        ] {
            let step = Step::new(&verdict);
            let record = step.directory.path().join("hlse/transfer-calibration.json");
            assert_eq!(step.host(&record), bounded());
            assert!(!record.exists(), "{verdict:?} wrote the record");
            let runs = step.runs();
            assert_eq!(runs.len(), 2, "{runs:?}");
            assert!(
                runs[1].contains("--sample-mib 16 --samples 4")
                    && !runs[1].contains("--when-quiet"),
                "{runs:?}"
            );
        }
    }

    /// A server given no GPU has nothing to judge its paths quiet by: it neither reads nor writes
    /// the record, runs no recording, and copies by a bounded measurement of host storage alone,
    /// or by the previous image's calibration after an exec.
    #[test]
    fn a_server_given_no_gpu_records_nothing_and_measures_host_storage_alone() {
        let step = Step::new(&quiet::Verdict::Recorded { copy_ms: 1 });
        let record = step.directory.path().join("hlse/transfer-calibration.json");
        assert_eq!(step.host_given(&record, false), bounded());
        assert!(!record.exists(), "a server given no GPU wrote the record");
        let runs = step.runs();
        assert_eq!(runs.len(), 1, "{runs:?}");
        assert!(
            runs[0].contains("--host-only") && !runs[0].contains("--when-quiet"),
            "{runs:?}"
        );

        assert_eq!(step.resumed(&record, previous(), &[], false), previous());
        assert_eq!(step.runs().len(), 1, "an exec given no GPU measured again");
    }

    /// A recording whose step the driver shows no GPU records nothing, and the server measures
    /// host storage alone with bounded copies.
    #[test]
    fn a_recording_shown_no_gpu_measures_host_storage_alone() {
        let step = Step::new(&quiet::Verdict::NoGpu);
        let record = step.directory.path().join("hlse/transfer-calibration.json");
        assert_eq!(step.host(&record), bounded());
        assert!(!record.exists(), "a step shown no GPU wrote the record");
        let runs = step.runs();
        assert_eq!(runs.len(), 2, "{runs:?}");
        assert!(runs[1].contains("--host-only"), "{runs:?}");
    }

    /// A first start whose paths turned busy during the measurement copies by that measurement,
    /// writes no record, and measures nothing more.
    #[test]
    fn a_disturbed_measurement_is_kept_unwritten_at_no_further_cost() {
        let mut disturbed = calibration();
        disturbed.links[0].cost.bytes_per_second = 11;
        let step = Step::new(&quiet::Verdict::Disturbed {
            blocker: blocker(),
            copy_ms: 900,
            calibration: Box::new(disturbed.clone()),
        });
        let record = step.directory.path().join("hlse/transfer-calibration.json");
        assert_eq!(step.host(&record), disturbed);
        assert!(!record.exists(), "a disturbed measurement was written");
        assert_eq!(
            step.runs().len(),
            1,
            "a disturbed measurement was followed by another"
        );
    }

    /// Chunks track the target chunk time in whole pages, and asynchronous links scale pipeline
    /// depth above 2 whenever per-copy overhead exceeds chunk wire time.
    #[test]
    fn sizing_pipelines_past_depth_two_when_overhead_exceeds_chunk_time() {
        let page = 65536;
        let fast = Sizing::of(cost(2e12 as u64), Duration::from_millis(1), page, true);
        assert_eq!(fast.bytes, 2e9 as u64 / page * page);
        assert_eq!(fast.depth, 2);

        // 5 ms fixed overhead over ~1 ms chunks requires 1 + ceil(5ms / 0.983ms) = 7 in flight.
        let high_latency = Cost {
            bytes_per_second: 1e9 as u64,
            overhead_ns: 5_000_000,
        };
        let sized = Sizing::of(high_latency, Duration::from_millis(1), page, true);
        assert_eq!(sized.bytes, 1e6 as u64 / page * page);
        assert!(
            sized.depth > 2,
            "expected pipeline depth > 2 when overhead exceeds chunk time, got {}",
            sized.depth
        );
        assert_eq!(sized.depth, 7);

        // Synchronous runners (CPU) never pipeline.
        assert_eq!(
            Sizing::of(high_latency, Duration::from_millis(1), page, false).depth,
            1
        );

        // Extreme latency caps cleanly at MAX_PIPELINE_DEPTH.
        let extreme = Cost {
            bytes_per_second: 10e9 as u64,
            overhead_ns: 200_000_000,
        };
        assert_eq!(
            Sizing::of(extreme, Duration::from_micros(100), page, true).depth,
            MAX_PIPELINE_DEPTH
        );

        // Slow links clamp chunk bytes up to one page.
        let crawling = Sizing::of(cost(1000), Duration::from_millis(1), page, true);
        assert_eq!(crawling.bytes, page);
        assert_eq!(crawling.depth, 2);
    }

    #[derive(Debug, clap::Parser)]
    struct CalibrateCli {
        #[command(flatten)]
        args: measure::Arguments,
    }

    fn parse_calibrate_args<I, T>(argv: I) -> measure::Arguments
    where
        I: IntoIterator<Item = T>,
        T: Into<std::ffi::OsString> + Clone,
    {
        use clap::Parser as _;
        CalibrateCli::try_parse_from(argv)
            .expect("generated calibrate CLI arguments must satisfy clap constraints")
            .args
    }

    #[test]
    fn required_and_flags_include_mooncake_and_fabric_from_settings_and_hardware() {
        let settings = ::storage::ServerSettings {
            peer_hosts: 1,
            handoff_transports: vec![hlse::kv::Transport::Nixl, hlse::kv::Transport::Mooncake],
            ..::storage::ServerSettings::default()
        };

        let no_fabric = RemoteHardware {
            has_gpus: true,
            fabric: false,
        };
        let req_no_fabric = Calibration::required(&settings, no_fabric);
        assert_eq!(req_no_fabric, vec![RemotePath::Read, RemotePath::Mooncake]);
        assert_eq!(
            Calibration::flags(false, None, &req_no_fabric),
            vec!["--reads", "--mooncake-reads"]
        );

        let with_fabric = RemoteHardware {
            has_gpus: true,
            fabric: true,
        };
        let req_with_fabric = Calibration::required(&settings, with_fabric);
        assert_eq!(
            req_with_fabric,
            vec![RemotePath::Read, RemotePath::Mooncake, RemotePath::Fabric]
        );
        assert_eq!(
            Calibration::flags(false, None, &req_with_fabric),
            vec!["--reads", "--mooncake-reads", "--fabric"]
        );
        assert_eq!(
            Calibration::flags(true, None, &req_with_fabric),
            vec!["--host-only", "--reads", "--mooncake-reads"]
        );

        // Explicit `Transports::Rdma` omits `RemotePath::Fabric` even on fabric-capable GPUs so
        // RDMA-only deployments and loopback tests never require or emit `--fabric`.
        let rdma_only = ::storage::ServerSettings {
            nixl_transports: ::storage::settings::Transports::Rdma,
            ..settings
        };
        let req_rdma_only = Calibration::required(&rdma_only, with_fabric);
        assert_eq!(req_rdma_only, vec![RemotePath::Read, RemotePath::Mooncake]);
        assert_eq!(
            Calibration::flags(false, None, &req_rdma_only),
            vec!["--reads", "--mooncake-reads"]
        );
    }

    /// Every `(host_only, stale, required)` combination across `--when-quiet`, bounded,
    /// `--remote-only`, and `remeasure` argument builders must parse cleanly through
    /// `measure::Arguments` without triggering clap mutual-exclusion conflicts (`--host-only` vs
    /// `--fabric` or `--when-quiet`).
    #[test]
    fn calibration_flag_combinations_satisfy_measure_cli_clap_constraints() {
        let output = Path::new("/tmp/calibration.json");
        let verdict = Path::new("/tmp/calibration.verdict");
        let chunk = Duration::from_millis(1);
        let stale_method = || StaleMethod {
            sample_bytes: 64 << 20,
            samples: 8,
        };

        let stales = [
            None,
            Some(Stale {
                format: Some(3),
                method: stale_method(),
                gpus: Vec::new(),
                paths: Vec::new(),
            }),
            Some(Stale {
                format: Some(3),
                method: stale_method(),
                gpus: Vec::new(),
                paths: vec![RemotePath::Read, RemotePath::Fabric],
            }),
            Some(Stale {
                format: Some(3),
                method: stale_method(),
                gpus: vec!["GPU-07070707-0707-0707-0707-070707070707".into()],
                paths: vec![RemotePath::Read, RemotePath::Mooncake, RemotePath::Fabric],
            }),
        ];
        let required_sets: [&[RemotePath]; 4] = [
            &[],
            &[RemotePath::Read],
            &[RemotePath::Read, RemotePath::Mooncake],
            &[RemotePath::Read, RemotePath::Mooncake, RemotePath::Fabric],
        ];

        for stale in &stales {
            for required in required_sets {
                // GPU `--when-quiet` recording (`host_only = false`) must never emit
                // `--host-only`, even when upgrading a stale host-only record.
                let gpu_flags = Calibration::flags(false, stale.as_ref(), required);
                let rec = parse_calibrate_args(Calibration::record_args(
                    output,
                    chunk,
                    verdict,
                    stale.as_ref(),
                    &gpu_flags,
                ));
                assert!(rec.when_quiet);
                assert!(!rec.host_only);
                assert_eq!(
                    rec.fabric,
                    required.contains(&RemotePath::Fabric)
                        || stale
                            .as_ref()
                            .is_some_and(|s| s.paths.contains(&RemotePath::Fabric))
                );

                // Bounded calibration in both GPU and host-only modes.
                let bounded_gpu =
                    parse_calibrate_args(Calibration::bounded_args(output, chunk, &gpu_flags));
                assert!(!bounded_gpu.when_quiet);
                assert!(!bounded_gpu.host_only);

                let host_flags = Calibration::flags(true, stale.as_ref(), required);
                let bounded_host =
                    parse_calibrate_args(Calibration::bounded_args(output, chunk, &host_flags));
                assert!(!bounded_host.when_quiet);
                assert!(bounded_host.host_only);
                assert!(!bounded_host.fabric);

                // `--remote-only` probing in both GPU and host-only modes.
                let probe_gpu_flags = Calibration::flags(false, None, required);
                let probe_gpu =
                    parse_calibrate_args(Calibration::probe_args(output, chunk, &probe_gpu_flags));
                assert!(probe_gpu.remote_only);
                assert!(!probe_gpu.host_only);
                assert_eq!(probe_gpu.fabric, required.contains(&RemotePath::Fabric));

                let probe_host_flags = Calibration::flags(true, None, required);
                let probe_host =
                    parse_calibrate_args(Calibration::probe_args(output, chunk, &probe_host_flags));
                assert!(probe_host.remote_only);
                assert!(probe_host.host_only);
                assert!(!probe_host.fabric);

                // Named-record remeasure for both GPU and host-only stale records.
                if let Some(stale) = stale {
                    let remeasure_flags =
                        Calibration::flags(stale.gpus.is_empty(), Some(stale), required);
                    let rem = parse_calibrate_args(Calibration::remeasure_args(
                        output,
                        chunk,
                        stale,
                        &remeasure_flags,
                    ));
                    assert!(!rem.when_quiet);
                    assert_eq!(rem.host_only, stale.gpus.is_empty());
                    if stale.gpus.is_empty() {
                        assert!(!rem.fabric);
                    }
                }
            }
        }
    }

    /// Upgrading a stale host-only record on a GPU server (`Calibration::host(..., gpus = true)`)
    /// never emits `--host-only` alongside `--when-quiet` or `--fabric`, and when the step reports
    /// `Verdict::NoGpu`, the bounded fallback drops `--fabric` and adds `--host-only` so both
    /// subprocess invocations parse cleanly under `measure::Arguments`.
    #[test]
    fn host_on_stale_host_only_record_emits_clap_valid_args_across_no_gpu_fallback() {
        let step = Step::new(&quiet::Verdict::NoGpu);
        let record = step.directory.path().join("hlse/transfer-calibration.json");
        std::fs::create_dir_all(record.parent().unwrap()).unwrap();
        let stale_host_only = serde_json::json!({
            "format": 3,
            "method": { "sample_bytes": 67108864u64, "samples": 8u32, "chunk_us": 1000u64 },
            "gpus": [],
            "links": [],
            "ends": [],
            "remote": []
        });
        std::fs::write(&record, stale_host_only.to_string()).unwrap();

        let required = [RemotePath::Read, RemotePath::Mooncake, RemotePath::Fabric];
        let result = Calibration::host(
            Some(&record),
            &step.program,
            Duration::from_millis(1),
            &required,
            true,
        )
        .unwrap();
        assert_eq!(result, bounded());

        let runs = step.runs();
        assert_eq!(runs.len(), 2, "{runs:?}");

        let quiet_args = parse_calibrate_args(runs[0].split_whitespace());
        assert!(quiet_args.when_quiet);
        assert!(!quiet_args.host_only);
        assert!(quiet_args.reads);
        assert!(quiet_args.mooncake_reads);
        assert!(quiet_args.fabric);

        let fallback_args = parse_calibrate_args(runs[1].split_whitespace());
        assert!(!fallback_args.when_quiet);
        assert!(fallback_args.host_only);
        assert!(fallback_args.reads);
        assert!(fallback_args.mooncake_reads);
        assert!(!fallback_args.fabric);
    }

    /// Remeasuring a named stale host-only record fails explicitly when `RemotePath::Fabric` is
    /// required (never emitting conflicting `--host-only --fabric`), and succeeds with clap-valid
    /// host-only flags when only non-fabric remote paths are required. Likewise, host-only remote
    /// probing fails fast if asked to probe `RemotePath::Fabric`.
    #[test]
    fn remeasure_and_probe_reject_fabric_when_host_only_and_accept_non_fabric() {
        let step = Step::new(&quiet::Verdict::Recorded { copy_ms: 1 });
        let record = step.directory.path().join("hlse/named-host-only.json");
        std::fs::create_dir_all(record.parent().unwrap()).unwrap();
        let stale_host_only = serde_json::json!({
            "format": 3,
            "method": { "sample_bytes": 67108864u64, "samples": 8u32, "chunk_us": 1000u64 },
            "gpus": [],
            "links": [],
            "ends": [],
            "remote": []
        });
        std::fs::write(&record, stale_host_only.to_string()).unwrap();

        // Named host-only record + Fabric required -> explicit error, zero subprocesses spawned.
        let err = Calibration::current(
            &record,
            &step.program,
            Duration::from_millis(1),
            &[RemotePath::Read, RemotePath::Fabric],
        )
        .unwrap_err()
        .to_string();
        assert!(
            err.contains("host-only") && err.contains("fabric"),
            "unexpected error: {err}"
        );
        assert!(step.runs().is_empty(), "{:?}", step.runs());

        // Host-only remote probe asked for Fabric -> explicit error, zero subprocesses spawned.
        let probe_err = Calibration::resumed(
            Some(&record),
            &step.program,
            Duration::from_millis(1),
            &[RemotePath::Fabric],
            previous(),
            false,
        )
        .unwrap_err()
        .to_string();
        assert!(
            probe_err.contains("fabric") && probe_err.contains("GPU"),
            "unexpected error: {probe_err}"
        );
        assert!(step.runs().is_empty(), "{:?}", step.runs());

        // Named host-only record + non-fabric paths -> spawns calibrate with valid host-only CLI.
        let remeasured = Calibration::current(
            &record,
            &step.program,
            Duration::from_millis(1),
            &[RemotePath::Read, RemotePath::Mooncake],
        )
        .unwrap();
        assert_eq!(remeasured, bounded());
        let runs = step.runs();
        assert_eq!(runs.len(), 1, "{runs:?}");
        let args = parse_calibrate_args(runs[0].split_whitespace());
        assert!(args.host_only);
        assert!(!args.when_quiet);
        assert!(!args.fabric);
        assert!(args.reads);
        assert!(args.mooncake_reads);
    }
}
