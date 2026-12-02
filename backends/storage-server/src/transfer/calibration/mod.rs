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
//!   time them.
//!
//! Each path's [`Cost`] is its bandwidth and the fixed cost of one copy over it as the host
//! observes it. The Transfer Server cuts a link's copies into chunks of the configured chunk time
//! at its bandwidth, and of at least its fixed cost, and keeps as many chunks in flight as that
//! fixed cost lasts chunks, plus the one copying ([`Sizing`]); its byte budget is a share of the
//! bandwidth. A copy over a path the record does not state fails, naming the path: the Transfer
//! Server never measures a path itself, and assumes only stated conservative costs until the
//! host is measured: while no record timed on idle GPUs exists, it copies within each GPU, between
//! GPUs whose copy engines reach each other and between each GPU and host storage at the costs
//! [`WITHIN_GPU`], [`PEER`] and [`HOST`] state ([`Calibration::untimed`]), each below what such a
//! path measures, and over no other path. A stated cost shapes a plan and the pace of its copies,
//! never what they copy.
//!
//! The record states the version of its format ([`FORMAT`]). The Storage Server reads the record
//! its settings name (`storage_config.transfer_calibration`) when it starts: a record of another
//! format, or of none (records written before the format was versioned), was measured by an
//! earlier calibration step and lacks what this one measures, so the server measures the host
//! again with the paths the stale record timed and replaces it ([`Calibration::current`]). A
//! server whose settings name no record uses the host's own, in its user's state directory, one
//! per set of visible GPUs, which every deployment of the user on the host that sees those GPUs
//! shares ([`Calibration::host_record`]): absent or
//! stale, the server measures the host into it when it starts, but only while NVML lists no
//! process on the GPUs the step would time, and otherwise copies at the stated costs until a
//! later start finds the GPUs idle ([`Calibration::host`]). The server refuses a current record
//! that does not hold together ([`Calibration::check`]), and gives the record to its Transfer
//! Server; the Transfer Server refuses to start when the driver shows no GPU of the record's.

pub mod measure;

use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use ::storage::protocol::{ContextBytes, EndBandwidth, Link, LinkBandwidth, LinkEnd};
use serde::{Deserialize, Serialize};

/// The version of the record's format, which grows whenever the calibration step measures
/// something earlier steps did not. Version 2 states each end's egress, ingress and duplex
/// ([`Calibration::ends`]); version 3 times each link within the host with copies of the chunks
/// the Transfer Server cuts (`Method::chunk_us`); records before version 2 state no version.
pub const FORMAT: u32 = 3;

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

/// The cost of a copy from a GPU to itself over a link its calibration did not time (a server
/// that runs by no calibration): such a copy runs on the GPU's own copy engine and needs no path
/// measured. The rate lies well below what GB200 calibrations measure, 2.74 to 2.83 TB/s with 16
/// to 20 us per copy, so a plan never prefers a copy within a GPU for a rate it does not reach;
/// a calibration that times the link states the measured cost instead.
pub const WITHIN_GPU: Cost = Cost {
    bytes_per_second: 1_000_000_000_000,
    overhead_ns: 25_000,
};

/// A link within the host and its cost.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LinkCost {
    pub link: Link,
    pub cost: Cost,
}

pub use super::transport::RemotePath;

/// The cost of copies from another host into `destination`, this host's storage or one of its
/// GPUs, along `path`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RemoteCost {
    pub path: RemotePath,
    pub destination: LinkEnd,
    pub cost: Cost,
}

/// The stated cost of a copy between two GPUs whose copy engines reach each other
/// (`cuDeviceCanAccessPeer`) over a link no calibration timed: well below what NVLink links
/// measure (776 to 824 GB/s on GB200), and of the order of a PCIe peer copy.
pub const PEER: Cost = Cost {
    bytes_per_second: 100_000_000_000,
    overhead_ns: 30_000,
};

/// The stated cost of a copy between a GPU and host storage over a link no calibration timed:
/// well below what GB200 calibrations measure (192 to 211 GB/s), and of the order of a PCIe
/// Gen4 x8 link.
pub const HOST: Cost = Cost {
    bytes_per_second: 10_000_000_000,
    overhead_ns: 30_000,
};

impl Calibration {
    /// The record a Transfer Server copies by while its host has no calibration timed on idle
    /// GPUs (`Calibration::current`): `gpus`, each with the device storage its context takes,
    /// and the stated costs of the paths every such host has: each GPU to itself
    /// ([`WITHIN_GPU`]), each pair `(source, destination)` of `peers`, whose destination's copy
    /// engines reach the source ([`PEER`]), and each GPU to and from host storage ([`HOST`]).
    /// Every other path (host storage to itself, another host's storage) states no cost, and a
    /// copy over it fails naming it. A stated cost lies below what the path measures, so it
    /// shapes a plan (a copy manifest prefers measured paths and divides blocks by these rates)
    /// and the pace of its copies, never what they copy. It is never written, and
    /// [`Calibration::check`] refuses it for timing nothing.
    pub fn untimed(gpus: Vec<ContextBytes>, peers: &[([u8; 16], [u8; 16])]) -> Self {
        let stated = |source: LinkEnd, destination: LinkEnd, cost: Cost| LinkCost {
            link: Link {
                source,
                destination,
            },
            cost,
        };
        let mut links = Vec::new();
        for context in &gpus {
            let gpu = LinkEnd::Device { gpu: context.gpu };
            links.push(stated(gpu.clone(), gpu.clone(), WITHIN_GPU));
            links.push(stated(LinkEnd::Host, gpu.clone(), HOST));
            links.push(stated(gpu, LinkEnd::Host, HOST));
        }
        for (source, destination) in peers {
            if source != destination {
                links.push(stated(
                    LinkEnd::Device { gpu: *source },
                    LinkEnd::Device { gpu: *destination },
                    PEER,
                ));
            }
        }
        Self {
            format: FORMAT,
            method: Method {
                chunk_us: 0,
                sample_bytes: 0,
                samples: 0,
            },
            gpus,
            links,
            ends: Vec::new(),
            remote: Vec::new(),
        }
    }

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
    /// server's `chunk` time, and replaces the record ([`Calibration::measure`]). The step
    /// needs the host's GPUs idle to time them faithfully; a named record is measured however
    /// busy they are, as its operator asked.
    ///
    /// # Errors
    ///
    /// Fails when the record cannot be read or is no JSON document, the step fails, or the
    /// record does not hold together ([`Calibration::read`]).
    pub fn current(
        path: &Path,
        program: &crate::Program,
        chunk: Duration,
    ) -> Result<Self, crate::Error> {
        match Self::state(path)? {
            Record::Current => Self::read(path),
            Record::Absent => Err(crate::Error::Calibration(format!(
                "{} cannot be read: it does not exist",
                path.display()
            ))),
            Record::Stale(_) => {
                Self::measure(path, program, chunk, false)?;
                Self::read(path)
            }
        }
    }

    /// The host's own record, for a server whose settings name none: the record at `path`
    /// (its user's state directory's for the GPUs it sees, [`Calibration::host_record`], which
    /// every deployment of the user on the host that sees them shares), measured first when it is absent or of another format, but
    /// only while no process holds a context on a GPU the step would time (NVML), so a busy
    /// host is never timed. `None` while the host is busy, or when the record cannot be
    /// measured or read: the Transfer Server then copies at the stated costs of
    /// [`Calibration::untimed`], and a later start measures the host once its GPUs are idle.
    pub fn host(path: &Path, program: &crate::Program, chunk: Duration) -> Option<Self> {
        let (measured, fresh) = match Self::state(path) {
            Ok(Record::Current) => (Ok(true), false),
            Ok(Record::Absent | Record::Stale(_)) => {
                (Self::measure(path, program, chunk, true), true)
            }
            Err(error) => (Err(error), false),
        };
        match measured.and_then(|measured| measured.then(|| Self::read(path)).transpose()) {
            Ok(Some(calibration)) => {
                tracing::info!(
                    path = %path.display(),
                    measured_now = fresh,
                    "the Transfer Server copies by the host's own transfer calibration"
                );
                Some(calibration)
            }
            Ok(None) => {
                tracing::warn!(
                    path = %path.display(),
                    "the host's GPUs are busy: its transfer paths stay untimed, at stated \
                     conservative costs, until a start finds them idle and measures them"
                );
                None
            }
            Err(error) => {
                tracing::warn!(
                    path = %path.display(),
                    %error,
                    "the host's transfer calibration cannot be measured or read: its transfer \
                     paths stay untimed, at stated conservative costs"
                );
                None
            }
        }
    }

    /// Where the host's own record lies for this process's user and the GPUs it sees: in
    /// `$XDG_STATE_HOME`, else in `~/.local/state`, `evoserve/transfer-calibration.json` when
    /// `CUDA_VISIBLE_DEVICES` is unset, else `evoserve/transfer-calibration-<devices>.json`;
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
        Some(base.join("evoserve").join(name))
    }

    /// Measure the host into the record at `path` with `program`'s calibration step, holding an
    /// exclusive lock of `<path>.lock`, so servers starting together on one host measure it once
    /// and never time each other's copies; one that waited finds the record the other wrote.
    /// The step times the paths and method a stale record states, or the step's defaults for
    /// an absent one, in chunks of `chunk` time. `when_idle` has the step time nothing while a
    /// process holds a context on a GPU it would time (`calibrate --when-idle`). Returns
    /// whether the record is now of the current format: `false` when the step found the host
    /// busy.
    fn measure(
        path: &Path,
        program: &crate::Program,
        chunk: Duration,
        when_idle: bool,
    ) -> Result<bool, crate::Error> {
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
        // Another server may have measured the host while this one waited for the lock.
        let stale = match Self::state(path)? {
            Record::Current => return Ok(true),
            Record::Stale(stale) => Some(stale),
            Record::Absent => None,
        };
        tracing::warn!(
            path = %path.display(),
            format = ?stale.as_ref().map(|stale| stale.format),
            current = FORMAT,
            "the transfer calibration is absent or of another format: measuring the host"
        );
        let mut entry: Vec<std::ffi::OsString> = vec![
            "calibrate".into(),
            "--output".into(),
            path.as_os_str().to_owned(),
            "--chunk-us".into(),
            chunk.as_micros().max(1).to_string().into(),
        ];
        if when_idle {
            entry.push("--when-idle".into());
        }
        if let Some(stale) = &stale {
            entry.extend([
                "--sample-mib".into(),
                (stale.method.sample_bytes >> 20).max(1).to_string().into(),
                "--samples".into(),
                stale.method.samples.max(1).to_string().into(),
            ]);
            let flags = [
                (stale.gpus.is_empty(), "--host-only"),
                (stale.paths.contains(&RemotePath::Read), "--reads"),
                (
                    stale.paths.contains(&RemotePath::Mooncake),
                    "--mooncake-reads",
                ),
                (stale.paths.contains(&RemotePath::Fabric), "--fabric"),
            ];
            entry.extend(
                flags
                    .into_iter()
                    .filter(|(stated, _)| *stated)
                    .map(|(_, flag)| flag.into()),
            );
        }
        let (mut child, _pidfd) = program
            .spawn(&entry, &[], std::process::Stdio::null())
            .map_err(|error| failed(error.to_string()))?;
        let status = child.wait().map_err(|error| failed(error.to_string()))?;
        if when_idle && status.code() == Some(measure::BUSY) {
            return Ok(false);
        }
        if !status.success() {
            return Err(failed(format!("the calibration step ended {status}")));
        }
        Ok(true)
    }

    /// Whether the record at `path` is current, stale (and what it states of how it was
    /// measured), or absent.
    fn state(path: &Path) -> Result<Record, crate::Error> {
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
        let stale: Stale = serde_json::from_slice(&document).map_err(|error| {
            crate::Error::Calibration(format!("{} is no calibration: {error}", path.display()))
        })?;
        Ok(if stale.format == Some(FORMAT) {
            Record::Current
        } else {
            Record::Stale(stale)
        })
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
            .or_else(|| self.within_gpu(link).then_some(WITHIN_GPU))
    }

    /// Whether `link` copies from a GPU the Transfer Server copies on to itself.
    fn within_gpu(&self, link: &Link) -> bool {
        match (&link.source, &link.destination) {
            (LinkEnd::Device { gpu }, LinkEnd::Device { gpu: other }) => {
                gpu == other && self.gpus.iter().any(|context| context.gpu == *gpu)
            }
            _ => false,
        }
    }

    /// The cost of copies from another host into `destination` along `path`.
    pub fn remote(&self, path: RemotePath, destination: &LinkEnd) -> Option<Cost> {
        self.remote
            .iter()
            .find(|remote| remote.path == path && remote.destination == *destination)
            .map(|remote| remote.cost)
    }

    /// Each link within the host and its bandwidth, as the listing states them: the links the
    /// calibration timed, and each GPU to itself at [`WITHIN_GPU`] where it timed none.
    pub fn bandwidths(&self) -> Vec<LinkBandwidth> {
        let measured = self.links.iter().map(|measured| LinkBandwidth {
            link: measured.link.clone(),
            bytes_per_second: measured.cost.bytes_per_second,
        });
        let within = self
            .gpus
            .iter()
            .map(|context| Link {
                source: LinkEnd::Device { gpu: context.gpu },
                destination: LinkEnd::Device { gpu: context.gpu },
            })
            .filter(|link| self.links.iter().all(|measured| measured.link != *link))
            .map(|link| LinkBandwidth {
                link,
                bytes_per_second: WITHIN_GPU.bytes_per_second,
            });
        measured.chain(within).collect()
    }
}

/// A record at a path, as the server finds it when it starts.
enum Record {
    Current,
    Stale(Stale),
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
            Some("/state/evoserve/transfer-calibration.json".into())
        );
        assert_eq!(
            record(Some(""), Some("/home/user"), Some("0,1,2,3")),
            Some("/home/user/.local/state/evoserve/transfer-calibration-0_1_2_3.json".into())
        );
        assert_ne!(
            record(None, Some("/home/user"), Some("0,1,2,3")),
            record(None, Some("/home/user"), Some("4,5,6,7"))
        );
        assert_eq!(
            record(None, Some("/h"), Some("GPU-5e2f a/b")),
            Some("/h/.local/state/evoserve/transfer-calibration-GPU-5e2f_a_b.json".into())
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

    /// A calibration of host storage and one GPU, with READs into the GPU.
    fn calibration() -> Calibration {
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
                destination: gpu,
                cost: cost(50e9 as u64),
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

    /// A calibration that timed a GPU's link to itself states its measured cost for it, once,
    /// rather than the stated cost of an untimed copy within a GPU.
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
        for refused in [missing, stranger, twice, idle, untimed, fabric_into_host] {
            assert!(refused.check().is_err(), "{refused:?} was not refused");
        }
    }

    /// With no record timed, each GPU copies to itself, to and from host storage and to each
    /// GPU whose copy engines reach it at the stated costs, which the listing states; host
    /// storage to itself and every other path state none, and the record is never one to write.
    #[test]
    fn an_untimed_record_states_conservative_costs_for_the_paths_every_host_has() {
        let (one, two, three) = (
            LinkEnd::Device { gpu: GPU },
            LinkEnd::Device { gpu: [8; 16] },
            LinkEnd::Device { gpu: [9; 16] },
        );
        let contexts = [GPU, [8; 16], [9; 16]]
            .map(|gpu| ContextBytes {
                gpu,
                bytes: 500 << 20,
            })
            .to_vec();
        // GPU 8's copy engines reach GPU 7's storage, and no other pair reaches.
        let untimed = Calibration::untimed(contexts, &[(GPU, [8; 16])]);
        let link = |source: &LinkEnd, destination: &LinkEnd| Link {
            source: source.clone(),
            destination: destination.clone(),
        };
        for gpu in [&one, &two, &three] {
            assert_eq!(untimed.link(&link(gpu, gpu)), Some(WITHIN_GPU));
            assert_eq!(untimed.link(&link(&LinkEnd::Host, gpu)), Some(HOST));
            assert_eq!(untimed.link(&link(gpu, &LinkEnd::Host)), Some(HOST));
        }
        assert_eq!(untimed.link(&link(&one, &two)), Some(PEER));
        for (source, destination) in [
            (&two, &one),
            (&one, &three),
            (&three, &two),
            (&LinkEnd::Host, &LinkEnd::Host),
        ] {
            assert_eq!(untimed.link(&link(source, destination)), None);
        }
        assert_eq!(untimed.bandwidths().len(), 3 * 3 + 1);
        assert!(untimed.ends.is_empty());
        assert!(untimed.check().is_err());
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
}
