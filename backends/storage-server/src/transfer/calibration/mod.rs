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
//! - the rate of copies from another host into each end here ([`RemoteCost`]): over the NVLink
//!   fabric into a GPU, and NIXL READs through the host's RDMA ports, when the step was asked to
//!   time them.
//!
//! Each path's [`Cost`] is its bandwidth and the fixed cost of one copy over it as the host
//! observes it. The Transfer Server cuts a link's copies into chunks of the configured chunk time
//! at its bandwidth, and of at least its fixed cost, and keeps as many chunks in flight as that
//! fixed cost lasts chunks, plus the one copying ([`Sizing`]); its byte budget is a share of the
//! bandwidth. A copy over a path the record does not state fails, naming the path: the Transfer
//! Server never measures a path itself, and never assumes a rate.
//!
//! The Storage Server reads the record its settings name (`storage_config.transfer_calibration`)
//! when it starts, refuses one that does not hold together ([`Calibration::check`]), and gives it
//! to its Transfer Server; the Transfer Server refuses to start when the driver shows no GPU of
//! the record's.

pub mod measure;

use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use ::storage::protocol::{ContextBytes, Link, LinkBandwidth, LinkEnd};
use serde::{Deserialize, Serialize};

/// What the calibration step measured of one host's copy paths.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Calibration {
    /// How the step timed each path.
    pub method: Method,
    /// The GPUs calibrated, which the Transfer Server copies on, each with the device storage its
    /// CUDA context takes there; none for a host calibrated without its GPUs.
    pub gpus: Vec<ContextBytes>,
    /// Each link within the host.
    pub links: Vec<LinkCost>,
    /// The rate of copies from another host into each end of this host the step timed.
    pub remote: Vec<RemoteCost>,
}

/// How the calibration step timed each path: one untimed copy of `sample_bytes`, then `samples`
/// timed ones; a path's fixed cost is the least time of `samples` copies of one page.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Method {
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

/// How a copy from another host's storage reaches this host.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RemotePath {
    /// Another host's device storage of the NVLink fabric, imported by its fabric handle and
    /// copied by the copy engines of the destination's GPU.
    Fabric,
    /// A NIXL READ this host's agent posts through the host's RDMA ports (and a NIXL WRITE the
    /// other way, at the same rate).
    Read,
    /// A READ the Transfer Engine of this host posts through the host's RDMA ports (and a WRITE
    /// the other way, at the same rate).
    Mooncake,
}

/// The cost of copies from another host into `destination`, this host's storage or one of its
/// GPUs, along `path`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RemoteCost {
    pub path: RemotePath,
    pub destination: LinkEnd,
    pub cost: Cost,
}

impl Calibration {
    /// The record a Transfer Server copies by when its server's settings name no calibration:
    /// `gpus`, each with the device storage its context takes, and no path timed, so a copy
    /// over any path fails naming it. It is never written, and [`Calibration::check`] refuses it
    /// for timing nothing.
    pub fn untimed(gpus: Vec<ContextBytes>) -> Self {
        Self {
            method: Method {
                sample_bytes: 0,
                samples: 0,
            },
            gpus,
            links: Vec::new(),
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
            crate::Error::Calibration(format!(
                "serializing {}: {error}",
                path.display()
            ))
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
    /// storage, beside the link of host storage to itself.
    ///
    /// # Errors
    ///
    /// The first reason it does not.
    pub fn check(&self) -> Result<(), String> {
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

    /// A calibration of host storage and one GPU, with READs into the GPU.
    fn calibration() -> Calibration {
        let gpu = LinkEnd::Device { gpu: GPU };
        Calibration {
            method: Method {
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

    /// A server that runs by no calibration still copies within each of its GPUs, at the stated
    /// cost, and states that link in its listing; it copies over no other path.
    #[test]
    fn an_untimed_calibration_copies_within_each_gpu_at_the_stated_cost() {
        let gpu = LinkEnd::Device { gpu: GPU };
        let other = LinkEnd::Device { gpu: [8; 16] };
        let untimed = Calibration::untimed(vec![ContextBytes {
            gpu: GPU,
            bytes: 500 << 20,
        }]);
        let within = Link {
            source: gpu.clone(),
            destination: gpu.clone(),
        };
        assert_eq!(untimed.link(&within), Some(WITHIN_GPU));
        for (source, destination) in [
            (gpu.clone(), other.clone()),
            (other.clone(), other.clone()),
            (LinkEnd::Host, gpu.clone()),
            (gpu.clone(), LinkEnd::Host),
        ] {
            let link = Link {
                source,
                destination,
            };
            assert_eq!(untimed.link(&link), None, "{link:?}");
        }
        assert_eq!(
            untimed.bandwidths(),
            vec![LinkBandwidth {
                link: within.clone(),
                bytes_per_second: WITHIN_GPU.bytes_per_second,
            }]
        );

        // A calibration that timed the link states its measured cost, once.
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
