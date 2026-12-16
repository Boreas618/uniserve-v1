//! The calibration step, `storage-server calibrate`: it times the host's copy paths on the
//! storage the Transfer Server copies and writes the record ([`Calibration`]) the Transfer Server
//! copies by.
//!
//! Each path is timed on the path its copies take, with storage of the kinds they copy: CUDA VMM
//! allocations that every GPU able to address them is granted access to, and memfds registered
//! with CUDA, bound to the GPU's closest host NUMA node as host regions' parts are. A path's
//! bandwidth is one untimed copy of the method's sample, then its timed copies back to back:
//! on the stream of the GPU whose copy engines run the path's copies (the destination's when it
//! is a GPU), timed by CUDA events; on the host around the CPU's copies between host buffers;
//! around each READ from its post to its completion. A path's fixed cost is the least time, as
//! the host observes it, of one copy of one page, over as many copies as the method times.
//!
//! Each link within the host is timed twice: first with the method's sample, which sizes the
//! chunk the Transfer Server cuts the link's copies into at its chunk time (`--chunk-us`,
//! `storage_config.transfer_chunk_us`), then with copies of that chunk, so that a link's rate is
//! the rate its chunks copy at, which the Transfer Server paces the link to.
//!
//! What each end sustains over all of its links at once is timed the same way, with every copy
//! of the end's links running together, each on the stream its copies take (the destination
//! GPU's): a GPU's egress copies its storage into every other GPU that reaches it at once, its
//! ingress has every such GPU copy into it at once (each on a stream and into storage of its own
//! on the GPU, as the Transfer Server keeps a copy thread per link), and host storage's egress
//! and ingress copy into and out of every GPU at once, each between the GPU and host storage on
//! its NUMA node. The copies are timed on the host from the first submission until every stream
//! drained, after one untimed round, and the rate is their bytes over that time. An end's duplex
//! runs its egress copies and its ingress copies together, and counts the bytes of both.
//!
//! `storage::hardware` derives the platform summary, host-link pools sharing one rate across ends
//! (`host_link_pools`), and the alignment-based pitched-copy row widths (`row_widths`) directly
//! from the visible GPU inventory. Each pool is timed as an end is, every link of it copying its
//! chunks at once, each on a stream of its own on the GPU whose copy engines run it
//! (`Timing::pool`). Pitched copies are timed on one link of each class (a GPU to itself, a peer
//! into a GPU, host storage into a GPU, a GPU into host storage) at each width: rows of the width,
//! each twice its width after the last, as many as last about one chunk at the rate two short
//! probe copies find, then the method's timed copies of them between two timing events
//! (`Timing::pitched`); the class's contiguous rate is its link's chunk rate. A host calibrated
//! without GPUs times neither and records no platform.
//!
//! The device storage the Transfer Server's context takes on each GPU is what NVML attributes to
//! this process once the measurement's storage is released: the contexts, their streams and the
//! copy paths the measurement brought up. The storage the Transfer Server maps later belongs to
//! its owners (NVML attributes an imported allocation to no importer).
//!
//! Each timing's storage on a GPU is created only when it fits in the device storage free there
//! (NVML), checked before the timing creates any ([`quiet::Room`]): a measurement never takes
//! storage a deployment serving on the GPU may grow into, and one that does not fit names the GPU.
//!
//! The Storage Server records the host's own record with `--when-quiet`: the step measures only
//! when the paths it times are quiet before its first copy, writes the record only when they are
//! still quiet after its last, and writes its verdict for the server ([`quiet`]). Its copies then
//! last at most twice the serial wire time of its chunk timings ([`quiet::bound`]), about 1.6 s on
//! four GPUs and 6 s on eight at the default method (8 timed copies of 1 ms chunks), plus about
//! 0.8 s for the pools and pitched copies of a four-GPU host: a serving
//! deployment's steps are disturbed for at most that long, and the step stops copies that run
//! past it. Preparing the copies (creating and registering their storage, exporting and
//! importing it, a transport's agents, registrations and connection, and the READ that sets the
//! connection up) copies over no timed path and is not counted toward the bound, however long the
//! driver or a transport's library takes.
//!
//! On request it also times copies from another host into each end here:
//!
//! - **Fabric** (`--fabric`): copies into each GPU from another GPU's allocation imported by its
//!   fabric handle, as the copy engines of a GPU copy another host's device storage of the
//!   NVLink fabric; from every other GPU of the host in turn (the GPU itself on a host of one),
//!   and the slowest of them is the path's cost.
//! - **READs** (`--reads`): NIXL READs into host storage from host storage and into each GPU from
//!   device storage (selecting a cross-NUMA or distinct peer GPU when present so the path exercises
//!   GPUDirect RDMA rather than host-DRAM loopback), with both agents limited to RDMA.
//! - **Transfer Engine READs** (`--mooncake-reads`): Mooncake Transfer Engine READs into host
//!   storage from host storage and into each GPU from device storage (same peer selection), over
//!   the RDMA transport each engine installs, as the Transfer Server's engine READs another host's
//!   storage.

use std::cell::Cell;
use std::collections::BTreeMap;
use std::os::fd::OwnedFd;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use ::storage::protocol::{
    ContextBytes, EndBandwidth, Link, LinkClass, LinkEnd, Pool, PoolBandwidth, RowBandwidth,
};
use anyhow::Context as _;
use platform::{
    Background, CudaEvent, DeviceAllocation, DeviceRange, Event, EventFlags, HostRegistration,
    Lease, Nvml, PeerMapping, Pitched, PitchedBatch, PrimaryContext, Protection, Recording,
    ShareableHandle, SmCopier, Stream,
};

use super::quiet::{self, Measured, Room, Stop, Verdict};
use super::{Calibration, Cost, LinkCost, Method, RemoteCost, RemotePath};
use crate::Error;
use crate::transfer::devices::{Gpu, Gpus};
use crate::transfer::storage::HostMap;
use crate::transfer::transport::{LoopbackPair, MemoryKind, Transport};
use crate::transfer::{mooncake, nixl, ports, tcp};

/// Upper bound on any single calibration RDMA transfer wait so a wedged link fails promptly.
const CALIBRATION_WAIT_TIMEOUT: Duration = Duration::from_secs(30);

/// The `storage-server calibrate` command's arguments.
#[derive(Debug, Clone, clap::Args)]
pub struct Arguments {
    /// Where to write the calibration (JSON), which `storage_config.transfer_calibration` names.
    #[arg(long, value_name = "PATH")]
    pub output: PathBuf,
    /// The MiB of each timed copy.
    #[arg(long, default_value_t = 64)]
    pub sample_mib: u64,
    /// The timed copies of each path, after one untimed copy.
    #[arg(long, default_value_t = 8)]
    pub samples: u32,
    /// The wire time of one chunk the Transfer Server cuts a link's copies into, in
    /// microseconds (`storage_config.transfer_chunk_us`): each link within the host is timed
    /// again with copies of the chunk its first timing sizes, as the Transfer Server copies.
    #[arg(long, default_value_t = ::storage::ServerSettings::default().transfer_chunk_us)]
    pub chunk_us: u64,
    /// Calibrate host storage alone, without loading the CUDA driver: the Transfer Server then
    /// copies on no GPU.
    #[arg(long)]
    pub host_only: bool,
    /// Also time copies into each GPU from another GPU's allocation imported by its fabric
    /// handle, as copies from another host of the NVLink fabric run; needs GPUs that export
    /// fabric handles (an IMEX channel).
    #[arg(long, conflicts_with = "host_only")]
    pub fabric: bool,
    /// Also time NIXL READs into host storage and each GPU through the host's RDMA ports, as
    /// READs from another host run; needs NIXL and a usable RDMA port.
    #[arg(long)]
    pub reads: bool,
    /// Also time Mooncake Transfer Engine READs into host storage and each GPU through the
    /// host's RDMA ports, as the Transfer Engine's READs from another host run; needs the
    /// Transfer Engine (`libtransfer_engine.so` of the Mooncake package) and a usable RDMA port.
    #[arg(long)]
    pub mooncake_reads: bool,
    /// Measure only while the paths the step times are quiet, and write the record only when they
    /// are still quiet after the measurement, as NVML reads the GPUs' activity ([`quiet`]); write
    /// what the measurement came to at `--verdict`. A step shown no GPU (`CUDA_VISIBLE_DEVICES`
    /// names none, or the driver shows none) has nothing to judge the paths by and records
    /// nothing. The Storage Server records the host's own record so
    /// (`Calibration::host`), so that the record states uncontended paths.
    #[arg(long, conflicts_with = "host_only", requires = "verdict")]
    pub when_quiet: bool,
    /// Time only the paths from other hosts the flags name (`--fabric`, `--reads`,
    /// `--mooncake-reads`), no path within the host, and write their rates alone (JSON, a list of
    /// `RemoteCost`) at `--output`: what a server that goes on after the daemon's exec times of a
    /// path its deployment now copies over (`Calibration::resumed`).
    #[arg(long, conflicts_with = "when_quiet")]
    pub remote_only: bool,
    /// Where `--when-quiet` writes its verdict (JSON, [`Verdict`]).
    #[arg(long, value_name = "PATH", requires = "when_quiet")]
    pub verdict: Option<PathBuf>,
}

/// Runs the step: calibrates the host as `arguments` state and writes the record to its output.
/// `background` is the capability of the step's thread, which creates, maps and registers the
/// storage the copies are timed over.
///
/// # Errors
///
/// Fails when a path cannot be timed or the record cannot be written.
pub fn run(background: &Background, arguments: &Arguments) -> anyhow::Result<()> {
    if arguments.remote_only {
        let remote = probe(background, arguments).map_err(|stop| match stop {
            Stop::Refused(refusal) => anyhow::anyhow!("{refusal}"),
            Stop::Overran { .. } => unreachable!("only a recording bounds its copies"),
            Stop::Failed(error) => error.into(),
        })?;
        let document = serde_json::to_vec(&remote).context("serializing the probed rates")?;
        std::fs::write(&arguments.output, document)
            .with_context(|| format!("writing {}", arguments.output.display()))?;
        for measured in &remote {
            tracing::info!(
                path = ?measured.path,
                destination = %crate::transfer::storage_name(&measured.destination),
                gigabytes_per_second = measured.cost.bytes_per_second as f64 / 1e9,
                "timed copies from another host"
            );
        }
        return Ok(());
    }
    let shown = discover_shown_gpus(arguments.host_only, Gpus::shown)?;
    // A recording judges the paths by the GPUs it times through NVML: shown zero GPUs it records
    // nothing and starts no NVML session, which would open the host's device files. Genuine CUDA
    // driver load/query failures propagate above instead of being masked as `Verdict::NoGpu`. Any
    // other measurement asked for GPUs fails without them ([`calibrate`]).
    if shown.is_none()
        && let (true, Some(verdict)) = (arguments.when_quiet, &arguments.verdict)
    {
        write_verdict(verdict, &Verdict::NoGpu)?;
        tracing::warn!("the step is shown no GPU: the host's own record is not written");
        return Ok(());
    }
    let nvml = shown.as_ref().map(|_| Nvml::init()).transpose()?;
    let room = nvml.as_ref().map(|nvml| Room::new(nvml));
    let calibration = match (&arguments.verdict, &nvml, &shown) {
        (Some(verdict), Some(nvml), Some(gpus)) => {
            let timed: Vec<platform::DeviceUuid> = gpus
                .iter()
                .map(|gpu| platform::DeviceUuid(gpu.uuid))
                .collect();
            let per_path = arguments
                .sample_mib
                .saturating_mul(1 << 20)
                .saturating_mul(u64::from(arguments.samples) + 1);
            let decided = quiet::record(nvml, &timed, per_path, &arguments.output, |room| {
                calibrate(background, arguments, Some(room), true)
            })?;
            write_verdict(verdict, &decided)?;
            match decided {
                Verdict::Recorded { .. } => Calibration::read(&arguments.output)?,
                other => {
                    tracing::warn!(verdict = ?other, "the host's own record is not written");
                    return Ok(());
                }
            }
        }
        _ => {
            let measured = calibrate(background, arguments, room.as_ref(), false).map_err(
                |stop| match stop {
                    Stop::Refused(refusal) => anyhow::anyhow!("{refusal}"),
                    Stop::Overran { .. } => unreachable!("only a recording bounds its copies"),
                    Stop::Failed(error) => error.into(),
                },
            )?;
            measured
                .calibration
                .write(&arguments.output)
                .with_context(|| format!("writing {}", arguments.output.display()))?;
            if let Some(verdict) = &arguments.verdict {
                let copy_ms = u64::try_from(measured.copies.as_millis()).unwrap_or(u64::MAX);
                write_verdict(verdict, &Verdict::Recorded { copy_ms })?;
            }
            measured.calibration
        }
    };
    for measured in &calibration.links {
        tracing::info!(
            source = %crate::transfer::storage_name(&measured.link.source),
            destination = %crate::transfer::storage_name(&measured.link.destination),
            gigabytes_per_second = measured.cost.bytes_per_second as f64 / 1e9,
            overhead_us = measured.cost.overhead_ns as f64 / 1e3,
            "calibrated a link"
        );
    }
    for measured in &calibration.ends {
        tracing::info!(
            end = %crate::transfer::storage_name(&measured.end),
            egress_gigabytes_per_second = measured.egress as f64 / 1e9,
            ingress_gigabytes_per_second = measured.ingress as f64 / 1e9,
            duplex_gigabytes_per_second = measured.duplex as f64 / 1e9,
            "calibrated an end over all of its links at once"
        );
    }
    if let Some(platform) = &calibration.platform {
        tracing::info!(
            platform = %platform.name,
            validated = platform.validated,
            "calibrated host platform topology"
        );
    }
    for measured in &calibration.pools {
        tracing::info!(
            pool = ?measured.pool.kind,
            links = measured.pool.links.len(),
            gigabytes_per_second = measured.bytes_per_second as f64 / 1e9,
            "calibrated a pool of links copying at once"
        );
    }
    for measured in &calibration.rows {
        for &(width, rate) in &measured.rows {
            tracing::info!(
                class = ?measured.class,
                row_bytes = width,
                gigabytes_per_second = rate as f64 / 1e9,
                contiguous_gigabytes_per_second = measured.contiguous as f64 / 1e9,
                "calibrated pitched copies"
            );
        }
    }
    for remote in &calibration.remote {
        tracing::info!(
            path = ?remote.path,
            destination = %crate::transfer::storage_name(&remote.destination),
            gigabytes_per_second = remote.cost.bytes_per_second as f64 / 1e9,
            overhead_us = remote.cost.overhead_ns as f64 / 1e3,
            "calibrated copies from another host"
        );
    }
    Ok(())
}

/// Resolves visible GPUs for calibration, distinguishing "zero GPUs visible" (`Ok(None)`) from a
/// CUDA driver load or query failure (`Err`).
fn discover_shown_gpus(
    host_only: bool,
    query: impl FnOnce() -> Result<Gpus, platform::Error>,
) -> Result<Option<Gpus>, platform::Error> {
    if host_only {
        return Ok(None);
    }
    let gpus = query()?;
    Ok((!gpus.is_empty()).then_some(gpus))
}

/// Writes `verdict` as JSON to `path` for the server that started the step.
fn write_verdict(path: &std::path::Path, verdict: &Verdict) -> anyhow::Result<()> {
    let document = serde_json::to_vec(verdict).context("serializing the verdict")?;
    std::fs::write(path, document).with_context(|| format!("writing {}", path.display()))
}

/// The calibration of this host as `arguments` state, checked, and how long its copies took; the
/// process holds no CUDA context when it returns. Each timing's device storage is created only
/// once `room` finds it fits on every GPU (none on a host-only measurement); `bounded` stops the
/// copies once they pass their bound ([`quiet::bound`]).
///
/// # Errors
///
/// [`Stop::Refused`] naming the GPU a timing's storage does not fit on, [`Stop::Overran`], or
/// [`Stop::Failed`] when the driver shows no GPU (without `--host-only`), a path cannot be timed,
/// or the record does not hold together.
pub fn calibrate(
    background: &Background,
    arguments: &Arguments,
    room: Option<&Room<'_>>,
    bounded: bool,
) -> Result<Measured, Stop> {
    let method = Method {
        chunk_us: arguments.chunk_us,
        sample_bytes: arguments.sample_mib << 20,
        samples: arguments.samples,
    };
    let chunk = Duration::from_micros(arguments.chunk_us);
    let gpus = if arguments.host_only {
        Gpus::of(&[])?
    } else {
        Gpus::shown()?
    };
    if !arguments.host_only && gpus.is_empty() {
        return Err(Error::Calibration(
            "step finds no GPU the driver shows: calibrate host storage alone with --host-only"
                .into(),
        )
        .into());
    }
    let fits = |needs: Vec<(platform::DeviceUuid, u64)>| match room {
        Some(room) => room.fits(&needs),
        None if gpus.is_empty() => Ok(()),
        None => Err(Stop::Failed(Error::Calibration(
            "step times GPUs without checking their free device storage".into(),
        ))),
    };

    // The contexts are held through the measurement and until their storage is measured,
    // whatever objects of the measurement live in them.
    let held = gpus
        .iter()
        .map(|gpu| PrimaryContext::retain(gpu.device))
        .collect::<Result<Vec<_>, _>>()?;

    // The paths from other hosts timed beside the links and ends: a fabric copy into each GPU
    // from each other GPU, and a READ into host storage and each GPU per transport.
    // Shared host-interconnect pools are derived directly from OS NUMA affinity, and pitched-copy
    // row widths span `[FIELD_ALIGNMENT, sample_bytes / 2]` so rows at twice their width fit the
    // scratch.
    let inventory = gpus.inventory();
    let platform = ::storage::hardware::platform(&inventory).map(|mut platform| {
        platform.validated = true;
        platform
    });
    let pools: Vec<Pool> = ::storage::hardware::host_link_pools(&inventory);
    let widths: Vec<u64> = if inventory.is_empty() {
        Vec::new()
    } else {
        ::storage::hardware::row_widths(
            ::storage::manifest::FIELD_ALIGNMENT,
            method.sample_bytes / 2,
        )
    };

    let count = gpus.iter().count();
    // Each pool's links copy at once, one chunk each a round; each pitched timing lasts about a
    // chunk a copy, as many as a link's timing, on each of the four classes of links.
    let mut extra = pools.iter().map(|pool| pool.links.len()).sum::<usize>() + 4 * widths.len();
    if arguments.fabric {
        extra += count * count.saturating_sub(1).max(1);
    }
    for timed in [arguments.reads, arguments.mooncake_reads] {
        if timed {
            extra += count + 1;
        }
    }
    let mut timing = Timing::of(method)?;
    if bounded {
        timing.bound = Some(quiet::bound(count, method.samples, chunk, extra));
    }

    // First each link with the method's sample, which sizes the chunks the Transfer Server cuts
    // its copies over the link into; then every path again with copies of those chunks, so a
    // link's rate is the rate its chunks copy at, which the Transfer Server paces the link to.
    fits(Scratch::needs(background, &gpus, &timing, false, false)?)?;
    timing.started = Some(Instant::now());
    let probe = {
        let scratch = timing.preparing(|| Scratch::of(background, &gpus, &timing))?;
        timing.links(&gpus, &scratch)?
    };
    let timing = timing.chunked(&probe, chunk);
    fits(Scratch::needs(
        background,
        &gpus,
        &timing,
        true,
        arguments.fabric,
    )?)?;
    let links;
    let ends;
    let mut pooled = Vec::with_capacity(pools.len());
    let rows;
    let mut remote = Vec::new();
    {
        let scratch = timing.preparing(|| Scratch::of(background, &gpus, &timing))?;
        links = timing.links(&gpus, &scratch)?;
        ends = timing.ends(background, &gpus, &scratch)?;
        for pool in pools {
            let bytes_per_second = timing.pool(&gpus, &scratch, &pool)?;
            pooled.push(PoolBandwidth {
                pool,
                bytes_per_second,
            });
        }
        rows = timing.rows(background, &gpus, &scratch, &links, &widths, chunk)?;
        let device = |gpu: &Gpu| LinkEnd::Device { gpu: gpu.uuid };
        if arguments.fabric {
            for (gpu, own) in gpus.iter().zip(&scratch) {
                remote.push(RemoteCost {
                    path: RemotePath::Fabric,
                    destination: device(gpu),
                    cost: timing.fabric(background, &gpus, gpu, own)?,
                });
            }
        }
        if arguments.reads {
            if ports::has_usable_fabric() {
                remote.extend(timing.remote_reads::<nixl::Agent>(&gpus, &scratch)?);
            } else {
                remote.extend(timing.remote_reads_tcp(background, &gpus, &scratch)?);
            }
        }
        if arguments.mooncake_reads {
            remote.extend(timing.remote_reads::<mooncake::Engine>(&gpus, &scratch)?);
        }
    }
    let copies = timing.copying();
    tracing::info!(
        copy_ms = copies.as_millis(),
        setup_ms = timing.setup.get().as_millis(),
        bound_ms = timing.bound.map(|bound| bound.as_millis()),
        "the measurement's copies, beside preparing their storage and connections"
    );
    // The measurement's storage is released before the contexts are measured.
    platform::reclaim::flush(background)?;
    let contexts = context_bytes(&gpus)?;
    drop(held);
    platform::reclaim::flush(background)?;

    let calibration = Calibration {
        format: super::FORMAT,
        method,
        gpus: contexts,
        links,
        ends,
        remote,
        platform,
        pools: pooled,
        rows,
    };
    calibration.check().map_err(Error::Calibration)?;
    Ok(Measured {
        calibration,
        copies,
    })
}

/// The rate of copies from other hosts into each end here along each path `arguments` name, and
/// nothing else (`--remote-only`): each timing's device storage is created only once NVML finds it
/// fits on every GPU; the process holds no CUDA context when it returns.
///
/// # Errors
///
/// [`Stop::Refused`] naming the GPU the storage does not fit on, or [`Stop::Failed`] when a path
/// cannot be timed.
fn probe(background: &Background, arguments: &Arguments) -> Result<Vec<RemoteCost>, Stop> {
    let method = Method {
        chunk_us: arguments.chunk_us,
        sample_bytes: arguments.sample_mib << 20,
        samples: arguments.samples,
    };
    let gpus = if arguments.host_only {
        Gpus::of(&[])?
    } else {
        Gpus::shown()?
    };
    let nvml = (!gpus.is_empty()).then(Nvml::init).transpose()?;
    let room = nvml.as_ref().map(|nvml| Room::new(nvml));
    let held = gpus
        .iter()
        .map(|gpu| PrimaryContext::retain(gpu.device))
        .collect::<Result<Vec<_>, _>>()?;

    // Without the links' first timing every copy is of the method's sample.
    let timing = Timing::of(method)?;
    if let Some(room) = &room {
        room.fits(&Scratch::needs(
            background,
            &gpus,
            &timing,
            false,
            arguments.fabric,
        )?)?;
    }
    let mut remote = Vec::new();
    {
        let scratch = Scratch::of(background, &gpus, &timing)?;
        if arguments.fabric {
            for (gpu, own) in gpus.iter().zip(&scratch) {
                remote.push(RemoteCost {
                    path: RemotePath::Fabric,
                    destination: LinkEnd::Device { gpu: gpu.uuid },
                    cost: timing.fabric(background, &gpus, gpu, own)?,
                });
            }
        }
        if arguments.reads {
            if ports::has_usable_fabric() {
                remote.extend(timing.remote_reads::<nixl::Agent>(&gpus, &scratch)?);
            } else {
                remote.extend(timing.remote_reads_tcp(background, &gpus, &scratch)?);
            }
        }
        if arguments.mooncake_reads {
            remote.extend(timing.remote_reads::<mooncake::Engine>(&gpus, &scratch)?);
        }
    }
    platform::reclaim::flush(background)?;
    drop(held);
    platform::reclaim::flush(background)?;
    Ok(remote)
}

/// The device storage NVML attributes to this process on each of `gpus`, whose contexts the
/// caller holds; none without a GPU, with NVML left unloaded.
fn context_bytes(gpus: &Gpus) -> Result<Vec<ContextBytes>, platform::Error> {
    if gpus.is_empty() {
        return Ok(Vec::new());
    }
    let nvml = Nvml::init()?;
    gpus.iter()
        .map(|gpu| {
            Ok(ContextBytes {
                gpu: gpu.uuid,
                bytes: nvml.process_storage(gpu.device)?,
            })
        })
        .collect()
}

/// The measurement's storage on one GPU: two device allocations, disjoint registered host source
/// and destination buffers on the GPU's NUMA node (so duplex H2D + D2H timings never create a
/// cross-stream WAR/WAW data race on one host buffer), and the stream the GPU's copies run on.
struct Scratch {
    stream: Stream,
    source: Arc<DeviceAllocation>,
    destination: Arc<DeviceAllocation>,
    host_source: Arc<Registered>,
    host_destination: Arc<Registered>,
}

/// A host buffer registered with a GPU's context; the registration keeps the buffer mapped until
/// it was undone.
struct Registered {
    registration: HostRegistration,
}

impl Registered {
    /// A lease of the whole buffer, page-locked while the registration lasts, which shares it.
    fn lease(self: &Arc<Self>) -> Lease {
        let range = DeviceRange::from(&self.registration);
        // SAFETY: the registration covers the buffer's bytes and is undone, and the buffer
        // unmapped, only when the last handle drops, which the lease defers.
        unsafe { Lease::page_locked(Arc::clone(self), range) }
    }
}

impl Scratch {
    /// Each of `gpus`' scratch, large enough for every copy `timing` makes of the GPU's storage
    /// and of host storage on its NUMA node.
    fn of(background: &Background, gpus: &Gpus, timing: &Timing) -> Result<Vec<Self>, Error> {
        gpus.iter()
            .map(|gpu| {
                let (bytes, host_source, host_destination) = Self::sizes(gpu, timing);
                Self::new(background, gpu, bytes, host_source, host_destination)
            })
            .collect()
    }

    /// The bytes of each of `gpu`'s two device allocations and of its disjoint host source (H2D)
    /// and host destination (D2H) buffers for every copy `timing` makes of the GPU's storage and
    /// of host storage on its NUMA node.
    fn sizes(gpu: &Gpu, timing: &Timing) -> (usize, usize, usize) {
        let device = LinkEnd::Device { gpu: gpu.uuid };
        let largest = |touches: &dyn Fn(&Link) -> bool| {
            timing
                .sizes
                .iter()
                .filter(|(link, _)| touches(link))
                .map(|(_, bytes)| *bytes)
                .max()
                .unwrap_or(0)
                .max(timing.sample)
        };
        let bytes = largest(&|link| link.source == device || link.destination == device);
        let host_source =
            largest(&|link| link.source == LinkEnd::Host && link.destination == device);
        let host_destination =
            largest(&|link| link.source == device && link.destination == LinkEnd::Host);
        (bytes, host_source, host_destination)
    }

    /// The device storage a timing of `timing` creates on each of `gpus` at most at once, each
    /// allocation rounded up to the GPU's granularity: its scratch's two allocations, and with
    /// `ends` a storage of its own for each GPU that copies into it ([`Timing::ends`]), and with
    /// `fabric` the allocation each GPU exports for the fabric copies ([`Timing::fabric`]).
    fn needs(
        background: &Background,
        gpus: &Gpus,
        timing: &Timing,
        ends: bool,
        fabric: bool,
    ) -> Result<Vec<(platform::DeviceUuid, u64)>, Error> {
        gpus.iter()
            .map(|gpu| {
                let granularity = DeviceAllocation::granularity(background, gpu.device)?.max(1);
                let rounded = |bytes: usize| bytes.next_multiple_of(granularity) as u64;
                let (bytes, _, _) = Self::sizes(gpu, timing);
                let mut needed = 2 * rounded(bytes);
                if ends {
                    let device = LinkEnd::Device { gpu: gpu.uuid };
                    for peer in gpus.iter() {
                        if peer.device != gpu.device && peer.readers.contains(&gpu.device) {
                            let peer = LinkEnd::Device { gpu: peer.uuid };
                            needed += rounded(timing.bytes(&peer, &device));
                        }
                    }
                }
                if fabric {
                    needed += rounded(timing.sample);
                }
                Ok((platform::DeviceUuid(gpu.uuid), needed))
            })
            .collect()
    }

    /// `gpu`'s scratch: two device allocations of `bytes` and disjoint registered host buffers
    /// of `host_source_bytes` (read by H2D) and `host_destination_bytes` (written by D2H).
    fn new(
        background: &Background,
        gpu: &Gpu,
        bytes: usize,
        host_source_bytes: usize,
        host_destination_bytes: usize,
    ) -> Result<Self, Error> {
        let stream = Stream::with_least_priority(gpu.device)?;
        let source = Arc::new(DeviceAllocation::exportable(
            background,
            gpu.device,
            bytes,
            &gpu.readers,
        )?);
        // Initialize every byte of the calibration source before any GPU or peer copy reads it
        // (`DeviceModel` Rule::Unwritten), observing completion so peer streams see the fill.
        platform::fill_u8(&source.lease(), 0, &stream)?.wait()?;
        let destination = Arc::new(DeviceAllocation::exportable(
            background,
            gpu.device,
            bytes,
            &gpu.readers,
        )?);
        let register_host = |host_bytes: usize,
                             read_only: bool|
         -> Result<Arc<Registered>, Error> {
            let map = HostMap::new(
                &host_buffer(gpu.numa_node, host_bytes)?,
                host_bytes,
                !read_only,
            )?;
            let pointer = map.address() as *mut u8;
            let registration = if read_only {
                // SAFETY: `map` maps `[pointer, pointer + host_bytes)` read-only and stays alive
                // inside `HostRegistration` until deferred unregistration completes.
                unsafe {
                    HostRegistration::read_only(background, gpu.device, map, pointer, host_bytes)
                }?
            } else {
                // SAFETY: `map` maps `[pointer, pointer + host_bytes)` writable and stays alive
                // inside `HostRegistration` until deferred unregistration completes.
                unsafe { HostRegistration::new(background, gpu.device, map, pointer, host_bytes) }?
            };
            Ok(Arc::new(Registered { registration }))
        };
        let host_source = register_host(host_source_bytes, gpu.read_only_registration)?;
        if !gpu.read_only_registration {
            // Without hardware read-only host registration, seed the writable host source from the
            // initialized device source so H2D copies never read an unwritten range.
            platform::copy(
                &host_source.lease(),
                &source.lease().slice(0, host_source_bytes as u64)?,
                &stream,
            )?
            .wait()?;
        }
        let host_destination = register_host(host_destination_bytes, false)?;
        Ok(Self {
            stream,
            source,
            destination,
            host_source,
            host_destination,
        })
    }
}

/// How each path is timed: the method's sample and copies, the host's page, the bytes of the
/// copies of each link within the host once its chunks are sized, and the bound of the copies.
struct Timing {
    method: Method,
    /// The bytes of one timed copy of a path no chunk size states.
    sample: usize,
    /// The bytes of the copy a fixed cost is timed by.
    page: usize,
    /// The bytes of one timed copy over each link within the host: the chunk the Transfer
    /// Server cuts the link's copies into; empty before the links' first timing.
    sizes: BTreeMap<Link, usize>,
    /// The longest the copies may take from their start ([`quiet::bound`]); unbounded when
    /// `None`.
    bound: Option<Duration>,
    /// When the first copy started.
    started: Option<Instant>,
    /// How long preparing the copies took since then ([`Self::preparing`]): creating and
    /// registering storage, exporting and importing it, and bringing up a transport's agents and
    /// connections. None of it copies over a path, so none of it is the copies' time.
    setup: Cell<Duration>,
}

impl Timing {
    fn of(method: Method) -> Result<Self, Error> {
        let sample = usize::try_from(method.sample_bytes).map_err(|_| {
            Error::Calibration(format!("sample of {} bytes overflows", method.sample_bytes))
        })?;
        let page = rustix::param::page_size();
        if sample < page || method.samples == 0 {
            return Err(Error::Calibration(format!(
                "method times {} copies of {sample} bytes: at least one copy of at least a page \
                 ({page} bytes)",
                method.samples
            )));
        }
        Ok(Self {
            method,
            sample,
            page,
            sizes: BTreeMap::new(),
            bound: None,
            started: None,
            setup: Cell::new(Duration::ZERO),
        })
    }

    /// Runs `prepare`, which creates what later copies need and copies nothing over a timed
    /// path, outside the copies' time ([`Self::copying`]).
    ///
    /// The bound ([`quiet::bound`]) is the copies' own wire time, so that copies slower than
    /// their paths' rates allow mark a busy host. Preparing takes as long as the driver, the
    /// host's memory and a transport's library take to set storage and connections up, which
    /// says nothing of how busy the paths are: counted as copies, it would stop measurements of
    /// quiet hosts, whose record then is never written.
    fn preparing<T, E>(&self, prepare: impl FnOnce() -> Result<T, E>) -> Result<T, E> {
        let began = Instant::now();
        let prepared = prepare();
        self.setup
            .set(self.setup.get().saturating_add(began.elapsed()));
        prepared
    }

    /// How long the copies took since the first started: the time since then less the time
    /// spent preparing them ([`Self::preparing`]).
    fn copying(&self) -> Duration {
        self.started.map_or(Duration::ZERO, |started| {
            started.elapsed().saturating_sub(self.setup.get())
        })
    }

    /// Stops the measurement once its copies passed their bound: checked before each timing, so
    /// the copies outlast the bound by one timing at most.
    fn due(&self) -> Result<(), Stop> {
        if let Some(bound) = self.bound {
            let copies = self.copying();
            if copies > bound {
                return Err(Stop::Overran { copies, bound });
            }
        }
        Ok(())
    }

    /// This timing with each link of `probe` timed by copies of the chunk the Transfer Server
    /// cuts its copies over the link into, at `chunk` wire time ([`super::Sizing`]).
    fn chunked(&self, probe: &[LinkCost], chunk: Duration) -> Self {
        let page = self.page as u64;
        let sizes = probe
            .iter()
            .map(|measured| {
                let asynchronous = measured.link.source != LinkEnd::Host
                    || measured.link.destination != LinkEnd::Host;
                let bytes = super::Sizing::of(measured.cost, chunk, page, asynchronous).bytes;
                (
                    measured.link.clone(),
                    usize::try_from(bytes).unwrap_or(usize::MAX),
                )
            })
            .collect();
        Self {
            method: self.method,
            sample: self.sample,
            page: self.page,
            sizes,
            bound: self.bound,
            started: self.started,
            setup: Cell::new(self.setup.get()),
        }
    }

    /// The bytes of one timed copy from `source` to `destination`.
    fn bytes(&self, source: &LinkEnd, destination: &LinkEnd) -> usize {
        let link = Link {
            source: source.clone(),
            destination: destination.clone(),
        };
        self.sizes.get(&link).copied().unwrap_or(self.sample)
    }

    /// Each link within the host and its cost: host storage to itself, and for each GPU its
    /// own storage, host storage into it, every GPU whose copy engines it reaches into it, and
    /// it into host storage.
    fn links(&self, gpus: &Gpus, scratch: &[Scratch]) -> Result<Vec<LinkCost>, Stop> {
        let mut links = vec![LinkCost {
            link: Link {
                source: LinkEnd::Host,
                destination: LinkEnd::Host,
            },
            cost: self.host_to_host(self.bytes(&LinkEnd::Host, &LinkEnd::Host))?,
        }];
        let device = |gpu: &Gpu| LinkEnd::Device { gpu: gpu.uuid };
        for (gpu, own) in gpus.iter().zip(scratch) {
            let mut timed = |source: LinkEnd, destination: LinkEnd, to: &Lease, from: &Lease| {
                let bytes = self.bytes(&source, &destination);
                let cost = self.copies(&own.stream, to, from, bytes)?;
                links.push(LinkCost {
                    link: Link {
                        source,
                        destination,
                    },
                    cost,
                });
                Ok::<(), Stop>(())
            };
            let into = own.destination.lease();
            timed(device(gpu), device(gpu), &into, &own.source.lease())?;
            timed(LinkEnd::Host, device(gpu), &into, &own.host_source.lease())?;
            // Peer links into this GPU, on its stream: the destination's copy engine reads the
            // source's storage over the GPUs' link.
            for (peer, theirs) in gpus.iter().zip(scratch) {
                if peer.device != gpu.device && peer.readers.contains(&gpu.device) {
                    timed(device(peer), device(gpu), &into, &theirs.source.lease())?;
                }
            }
            timed(
                device(gpu),
                LinkEnd::Host,
                &own.host_destination.lease(),
                &own.source.lease(),
            )?;
        }
        Ok(links)
    }

    /// The least of `samples` timings of `copy`, which returns how long it took.
    fn least(&self, mut copy: impl FnMut() -> Result<Duration, Stop>) -> Result<Duration, Stop> {
        let mut least = Duration::MAX;
        for _ in 0..self.method.samples {
            least = least.min(copy()?);
        }
        Ok(least)
    }

    /// The cost of copies of `bytes` from `source` to `destination` on `stream`: one copied
    /// once, then the method's timed copies between two timing events; and the least time of
    /// one page's copy, from its submission until a blocking event recorded after it completed.
    ///
    /// Both leases lend at least `bytes`. The copies' leases are gathered in one
    /// [`Event<Recording>`] and returned after the timings, so no point is recorded between the
    /// timing events.
    fn copies(
        &self,
        stream: &Stream,
        destination: &Lease,
        source: &Lease,
        bytes: usize,
    ) -> Result<Cost, Stop> {
        self.due()?;
        let timing = EventFlags {
            timing: true,
            ..EventFlags::default()
        };
        let (start, end) = (CudaEvent::new(timing), CudaEvent::new(timing));
        let sample = bytes as u64;
        let (to, from) = (destination.slice(0, sample)?, source.slice(0, sample)?);
        let mut issued = platform::copy(&to, &from, stream)?;
        start.record(stream)?;
        for _ in 0..self.method.samples {
            issued.join(platform::copy(&to, &from, stream)?)?;
        }
        end.record(stream)?;
        end.synchronize()?;
        let seconds = f64::from(start.elapsed_ms(&end)?) / 1e3;
        let bytes_per_second = self.rate(seconds, bytes)?;

        let completion = CudaEvent::new(EventFlags {
            blocking: true,
            ..EventFlags::default()
        });
        let page = self.page as u64;
        let (to, from) = (destination.slice(0, page)?, source.slice(0, page)?);
        let overhead = self.least(|| {
            let started = Instant::now();
            issued.join(platform::copy(&to, &from, stream)?)?;
            completion.record(stream)?;
            completion.synchronize()?;
            Ok(started.elapsed())
        })?;
        // Every timed copy completed: the stream passed the last completion.
        drop(issued);
        Ok(cost(bytes_per_second, overhead))
    }

    /// What each end of the host sustains over all of its links at once ([`EndBandwidth`]): host
    /// storage's egress into and ingress from every GPU of `gpus`, and each GPU's egress into
    /// every other GPU that reaches it and ingress from every GPU it reaches; and each end's
    /// duplex, both sets of copies at once; none without GPUs.
    fn ends(
        &self,
        background: &Background,
        gpus: &Gpus,
        scratch: &[Scratch],
    ) -> Result<Vec<EndBandwidth>, Stop> {
        let mut ends = Vec::new();
        if gpus.is_empty() {
            return Ok(ends);
        }
        // Host storage: each GPU's copies on its own stream, from and into the host buffer on
        // its NUMA node.
        let device = |gpu: &Gpu| LinkEnd::Device { gpu: gpu.uuid };
        let into: Vec<Concurrent<'_>> = gpus
            .iter()
            .zip(scratch)
            .map(|(gpu, own)| Concurrent {
                stream: &own.stream,
                destination: own.destination.lease(),
                source: own.host_source.lease(),
                bytes: self.bytes(&LinkEnd::Host, &device(gpu)),
            })
            .collect();
        // The copies out of each GPU run on a second stream of it, so that both directions
        // run at once in the duplex timing without aliasing the H2D host source buffer.
        let backs = gpus
            .iter()
            .map(|gpu| Stream::with_least_priority(gpu.device))
            .collect::<Result<Vec<_>, _>>()?;
        let out: Vec<Concurrent<'_>> = gpus
            .iter()
            .zip(scratch)
            .zip(&backs)
            .map(|((gpu, own), back)| Concurrent {
                stream: back,
                destination: own.host_destination.lease(),
                source: own.source.lease(),
                bytes: self.bytes(&device(gpu), &LinkEnd::Host),
            })
            .collect();
        let both: Vec<Concurrent<'_>> = into.iter().chain(&out).cloned().collect();
        ends.push(EndBandwidth {
            end: LinkEnd::Host,
            egress: self.concurrent(&into)?,
            ingress: self.concurrent(&out)?,
            duplex: self.concurrent(&both)?,
        });

        for (gpu, own) in gpus.iter().zip(scratch) {
            // The GPUs whose copy engines read this GPU's storage, and those whose storage
            // this GPU's copy engines read: the peer links leaving and entering it.
            let receivers: Vec<(&Gpu, &Scratch)> = gpus
                .iter()
                .zip(scratch)
                .filter(|(peer, _)| peer.device != gpu.device && gpu.readers.contains(&peer.device))
                .collect();
            let senders: Vec<(&Gpu, &Scratch)> = gpus
                .iter()
                .zip(scratch)
                .filter(|(peer, _)| peer.device != gpu.device && peer.readers.contains(&gpu.device))
                .collect();
            if receivers.is_empty() && senders.is_empty() {
                continue;
            }
            if receivers.is_empty() || senders.is_empty() {
                return Err(Error::Calibration(format!(
                    "{} reaches its peers in one direction only",
                    platform::DeviceUuid(gpu.uuid)
                ))
                .into());
            }
            let leaving: Vec<Concurrent<'_>> = receivers
                .iter()
                .map(|(peer, theirs)| Concurrent {
                    stream: &theirs.stream,
                    destination: theirs.destination.lease(),
                    source: own.source.lease(),
                    bytes: self.bytes(&device(gpu), &device(peer)),
                })
                .collect();
            // Each sender copies on a stream and into storage of its own on this GPU.
            let mut lanes = Vec::with_capacity(senders.len());
            for (peer, _) in &senders {
                let bytes = self.bytes(&device(peer), &device(gpu));
                lanes.push((
                    Stream::with_least_priority(gpu.device)?,
                    Arc::new(DeviceAllocation::exportable(
                        background,
                        gpu.device,
                        bytes,
                        &gpu.readers,
                    )?),
                    bytes,
                ));
            }
            let entering: Vec<Concurrent<'_>> = senders
                .iter()
                .zip(&lanes)
                .map(|((_, theirs), (stream, destination, bytes))| Concurrent {
                    stream,
                    destination: destination.lease(),
                    source: theirs.source.lease(),
                    bytes: *bytes,
                })
                .collect();
            let both: Vec<Concurrent<'_>> = leaving.iter().chain(&entering).cloned().collect();
            ends.push(EndBandwidth {
                end: LinkEnd::Device { gpu: gpu.uuid },
                egress: self.concurrent(&leaving)?,
                ingress: self.concurrent(&entering)?,
                duplex: self.concurrent(&both)?,
            });
        }
        Ok(ends)
    }

    /// The rate of `copies` run at once, each copying its bytes on its stream: one untimed
    /// round, then the method's timed copies of every stream submitted in turn, timed on the
    /// host until every stream drained, their bytes over that time.
    ///
    /// Each copy's leases are gathered per stream in one [`Event<Recording>`], which the drain
    /// waits for, so the timed stretch records no point between submissions.
    fn concurrent(&self, copies: &[Concurrent<'_>]) -> Result<u64, Stop> {
        self.due()?;
        let slices = copies
            .iter()
            .map(|copy| {
                let bytes = copy.bytes as u64;
                Ok((
                    copy.stream,
                    copy.destination.slice(0, bytes)?,
                    copy.source.slice(0, bytes)?,
                ))
            })
            .collect::<Result<Vec<_>, Error>>()?;
        // One round of every copy, each joined into its stream's issued work, and the drain of
        // every stream that work was issued on.
        let round = |rounds: u32| -> Result<(), Error> {
            let mut issued: Vec<Event<Recording>> = Vec::new();
            for _ in 0..rounds {
                for (stream, to, from) in &slices {
                    let copy = platform::copy(to, from, stream)?;
                    match issued
                        .iter_mut()
                        .find(|work| work.stream().raw() == stream.raw())
                    {
                        Some(work) => work.join(copy)?,
                        None => issued.push(copy),
                    }
                }
            }
            for work in issued {
                work.wait()?;
            }
            Ok(())
        };
        round(1)?;
        let started = Instant::now();
        round(self.method.samples)?;
        let seconds = started.elapsed().as_secs_f64();
        let bytes: usize = copies.iter().map(|copy| copy.bytes).sum();
        self.rate(seconds, bytes)
    }

    /// The rate of every link of `pool` copying at once, each its chunk on a stream of its own on
    /// the GPU whose copy engines run its copies (the destination's, a GPU's own into host
    /// storage), as [`Timing::concurrent`] times copies.
    ///
    /// # Errors
    ///
    /// Fails for a pool of a link the host's GPUs do not run (host storage to itself, a GPU not
    /// calibrated), or when a copy cannot be timed.
    fn pool(&self, gpus: &Gpus, scratch: &[Scratch], pool: &Pool) -> Result<u64, Stop> {
        let of = |end: &LinkEnd| match end {
            LinkEnd::Device { gpu } => gpus
                .iter()
                .zip(scratch)
                .find(|(calibrated, _)| calibrated.uuid == *gpu),
            _ => None,
        };

        // Each copy's stream, destination and source; the streams outlive the timing's copies.
        let mut lanes = Vec::with_capacity(pool.links.len());
        for link in &pool.links {
            let (engine, destination, source) = match (of(&link.source), of(&link.destination)) {
                (Some((_, from)), Some((into, to))) => {
                    (into.device, to.destination.lease(), from.source.lease())
                }
                (None, Some((into, to))) if link.source == LinkEnd::Host => {
                    (into.device, to.destination.lease(), to.host_source.lease())
                }
                (Some((from, own)), None) if link.destination == LinkEnd::Host => (
                    from.device,
                    own.host_destination.lease(),
                    own.source.lease(),
                ),
                _ => {
                    return Err(Error::Calibration(format!(
                        "the pool {:?} shares {link:?}, which no calibrated GPU copies",
                        pool.kind
                    ))
                    .into());
                }
            };
            lanes.push((
                Stream::with_least_priority(engine)?,
                destination,
                source,
                link,
            ));
        }

        let copies: Vec<Concurrent<'_>> = lanes
            .iter()
            .map(|(stream, destination, source, link)| Concurrent {
                stream,
                destination: destination.clone(),
                source: source.clone(),
                bytes: self.bytes(&link.source, &link.destination),
            })
            .collect();
        self.concurrent(&copies)
    }

    /// The rate of pitched copies on one link of each class of `gpus`' links, at each of
    /// `widths`, beside the contiguous rate `links` states of that link: the first GPU's own
    /// storage, host storage into it and it into host storage, and the first peer link timed
    /// into a GPU (none on a host whose GPUs reach no peer). None without GPUs or widths.
    fn rows(
        &self,
        background: &Background,
        gpus: &Gpus,
        scratch: &[Scratch],
        links: &[LinkCost],
        widths: &[u64],
        chunk: Duration,
    ) -> Result<Vec<RowBandwidth>, Stop> {
        let device = |gpu: &Gpu| LinkEnd::Device { gpu: gpu.uuid };
        let Some((first, own)) = gpus.iter().zip(scratch).next() else {
            return Ok(Vec::new());
        };
        if widths.is_empty() {
            return Ok(Vec::new());
        }

        // Protect `own.source` read-only for the duration of pitched row timings so per-row
        // sub-slices carved by `sm_copy_batch` inherit `RegionAccess::ReadOnly` cleanly, then
        // restore `ReadWrite` afterwards so subsequent RDMA registrations stay writable.
        self.preparing(|| -> Result<(), Error> {
            platform::reclaim::flush(background)?;
            let quiet = platform::quiesce(background, first.device)?;
            own.source
                .protect(background, &quiet, Protection::ReadOnly)?;
            Ok(())
        })?;
        let run = (|| -> Result<Vec<RowBandwidth>, Stop> {
            let mut rows = Vec::new();
            // Each class's timed link: its source and destination, the stream its copies take (the
            // destination GPU's, a GPU's own into host storage), and the leases they copy between.
            let mut timed: Vec<(LinkEnd, LinkEnd, &Stream, Lease, Lease)> = vec![
                (
                    device(first),
                    device(first),
                    &own.stream,
                    own.destination.lease(),
                    own.source.lease(),
                ),
                (
                    LinkEnd::Host,
                    device(first),
                    &own.stream,
                    own.destination.lease(),
                    own.host_source.lease(),
                ),
                (
                    device(first),
                    LinkEnd::Host,
                    &own.stream,
                    own.host_destination.lease(),
                    own.source.lease(),
                ),
            ];
            let peer = gpus.iter().zip(scratch).find_map(|(gpu, mine)| {
                gpus.iter()
                    .zip(scratch)
                    .find(|(other, _)| {
                        other.device != gpu.device && other.readers.contains(&gpu.device)
                    })
                    .map(|(other, theirs)| (other, gpu, mine, theirs))
            });
            if let Some((from, into, mine, theirs)) = peer {
                timed.push((
                    device(from),
                    device(into),
                    &mine.stream,
                    mine.destination.lease(),
                    theirs.source.lease(),
                ));
            }

            let mut same_device_sm = Some(
                self.preparing(|| SmCopier::new(background, first.device))
                    .map_err(Stop::from)?,
            );
            for (source, destination, stream, to, from) in timed {
                let class = LinkClass::of(&source, &destination).ok_or_else(|| {
                    Error::Calibration(format!(
                        "a link from {source:?} to {destination:?} has no class of pitched copies"
                    ))
                })?;
                let link = Link {
                    source,
                    destination,
                };
                let contiguous = links
                    .iter()
                    .find(|measured| measured.link == link)
                    .map(|measured| measured.cost.bytes_per_second)
                    .ok_or_else(|| Error::Calibration(format!("{link:?} was not timed")))?;
                let mut sm = if class == LinkClass::Within {
                    same_device_sm.take()
                } else {
                    None
                };
                let mut rates = Vec::with_capacity(widths.len());
                for &width in widths {
                    let row = usize::try_from(width).map_err(|_| {
                        Error::Calibration(format!("a row of {width} bytes overflows"))
                    })?;
                    rates.push((
                        width,
                        self.pitched(stream, &to, &from, row, chunk, sm.as_mut())?,
                    ));
                }
                rows.push(RowBandwidth {
                    class,
                    contiguous,
                    rows: rates,
                });
            }
            Ok(rows)
        })();
        let restored = self.preparing(|| -> Result<(), Error> {
            platform::reclaim::flush(background)?;
            let quiet = platform::quiesce(background, first.device)?;
            own.source
                .protect(background, &quiet, Protection::ReadWrite)?;
            Ok(())
        });
        let rows = run?;
        restored?;
        Ok(rows)
    }

    /// The rate of pitched copies of rows of `width` bytes on `stream`, each row twice its width
    /// after the last in both leases (one row of every two, as one head of two or one half of a
    /// row-split matrix lies); both leases lend at least twice `width`.
    ///
    /// A narrow row moves at a small share of the link's rate, which no earlier timing states,
    /// so two untimed probes size the timed copies: one of the rows that hold about 64 KiB, then
    /// one of as many rows as last a `chunk` at the first's rate. The method's timed copies, back
    /// to back between two timing events, are of as many rows as last a chunk at the second's.
    fn pitched(
        &self,
        stream: &Stream,
        destination: &Lease,
        source: &Lease,
        width: usize,
        chunk: Duration,
        mut sm: Option<&mut SmCopier>,
    ) -> Result<u64, Stop> {
        self.due()?;
        let pitch = 2 * width;

        // The most rows both leases hold at the pitch, the last row ending its operand's span; at
        // most 16384, and for batched SM copies bounded so all back-to-back sample launches fit
        // in the descriptor ring without stalling between timing events.
        let lent = usize::try_from(destination.bytes().min(source.bytes())).unwrap_or(usize::MAX);
        let ring_cap = sm.as_ref().map_or(usize::MAX, |copier| {
            (copier.max_descriptors_per_launch() / (self.method.samples as usize).max(1)).max(1)
        });
        let most = (lent.saturating_sub(width) / pitch + 1)
            .min(16384)
            .min(ring_cap);
        let flags = EventFlags {
            timing: true,
            ..EventFlags::default()
        };
        let (start, end) = (CudaEvent::new(flags), CudaEvent::new(flags));
        // The seconds `copies` copies of `rows` rows take back to back on the stream. Pre-build
        // the SM batch outside the timing events so the GPU clock does not include host slice
        // construction, and gather every copy's leases in one `Event<Recording>` so no point is
        // recorded between the events.
        let mut timed = |rows: usize, copies: u32| -> Result<f64, Stop> {
            let sm_batch = if sm.is_some() {
                Some(crate::transfer::threads::sm_copy_batch(
                    destination.clone(),
                    source.clone(),
                    rows as u64,
                    width as u64,
                    pitch as u64,
                    pitch as u64,
                )?)
            } else {
                None
            };
            let mut copy = || -> Result<Event<Recording>, Stop> {
                if let (Some(copier), Some(batch)) = (sm.as_deref_mut(), sm_batch.as_ref()) {
                    return Ok(copier.submit(batch, stream)?);
                }
                let mut batch = PitchedBatch::new();
                batch.push(Pitched {
                    destination: destination.clone(),
                    destination_pitch: pitch,
                    destination_layer: rows,
                    source: source.clone(),
                    source_pitch: pitch,
                    source_layer: rows,
                    width,
                    height: rows,
                    depth: 1,
                })?;
                Ok(batch.submit(stream)?)
            };
            start.record(stream)?;
            let mut issued = copy()?;
            for _ in 1..copies {
                issued.join(copy()?)?;
            }
            end.record(stream)?;
            end.synchronize()?;
            let seconds = f64::from(start.elapsed_ms(&end)?) / 1e3;
            // Every copy completed: the stream passed the end event.
            drop(issued);
            Ok(seconds)
        };
        // The rows that last a chunk at the rate `rows` rows copied in `seconds` show.
        let sized = |rows: usize, seconds: f64| {
            let rate = (rows * width) as f64 / seconds.max(1e-9);
            ((rate * chunk.as_secs_f64() / width as f64) as usize).clamp(1, most)
        };

        let probe = (65536 / width).clamp(1, most);
        let rows = sized(probe, timed(probe, 1)?);
        let rows = sized(rows, timed(rows, 1)?);
        let seconds = timed(rows, self.method.samples)?;
        self.rate(seconds, rows * width)
    }

    /// The cost of the CPU's copies of `bytes` between two host buffers.
    fn host_to_host(&self, bytes: usize) -> Result<Cost, Stop> {
        self.due()?;
        let sample = bytes.max(self.page);
        let source = HostMap::new(&host_buffer(None, sample)?, sample, true)?;
        let destination = HostMap::new(&host_buffer(None, sample)?, sample, true)?;
        let copy = |bytes: usize| {
            let started = Instant::now();
            // SAFETY: two distinct mappings of the sample's bytes this function holds.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    source.address() as *const u8,
                    destination.address() as *mut u8,
                    bytes,
                );
            }
            started.elapsed()
        };
        // The untimed copy faults both buffers' pages in.
        copy(sample);
        let started = Instant::now();
        for _ in 0..self.method.samples {
            copy(sample);
        }
        let bytes_per_second = self.rate(started.elapsed().as_secs_f64(), sample)?;
        let overhead = self.least(|| Ok(copy(self.page)))?;
        Ok(cost(bytes_per_second, overhead))
    }

    /// The cost of copies into `gpu`'s scratch (`own`) from an allocation of another GPU of
    /// `gpus` imported on `gpu` by its fabric handle: the slowest over every other GPU, or over
    /// `gpu` itself on a host of one GPU.
    fn fabric(
        &self,
        background: &Background,
        gpus: &Gpus,
        gpu: &Gpu,
        own: &Scratch,
    ) -> Result<Cost, Stop> {
        let mut exporters: Vec<&Gpu> = gpus
            .iter()
            .filter(|other| other.device != gpu.device)
            .collect();
        if exporters.is_empty() {
            exporters.push(gpu);
        }
        let mut slowest: Option<Cost> = None;
        for exporter in exporters {
            // The exporter's allocation and its import here are prepared, not copied: the import
            // maps the exporter's bytes while `exported` lives.
            let (_exported, imported) = self.preparing(|| -> Result<_, Stop> {
                let exported =
                    DeviceAllocation::retainable(background, exporter.device, self.sample, &[])?;
                let Some(ShareableHandle::Fabric(handle)) = exported.export(background)? else {
                    return Err(Error::Calibration(format!(
                        "step finds that {} exports no fabric handle: calibrate without --fabric",
                        platform::DeviceUuid(exporter.uuid)
                    ))
                    .into());
                };
                let import = Arc::new(PeerMapping::import(
                    background,
                    gpu.device,
                    &ShareableHandle::Fabric(handle),
                    exported.len(),
                )?);
                let range = DeviceRange::from(&*import);
                // SAFETY: the import maps its bytes until its last handle drops, which the lease
                // shares.
                let imported = unsafe { Lease::new(Arc::clone(&import), range) };
                platform::fill_u8(&imported, 0, &own.stream)?.wait()?;
                Ok((exported, imported))
            })?;
            let cost = self.copies(
                &own.stream,
                &own.destination.lease(),
                &imported,
                self.sample,
            )?;
            slowest = Some(match slowest {
                Some(slowest) => Cost {
                    bytes_per_second: slowest.bytes_per_second.min(cost.bytes_per_second),
                    overhead_ns: slowest.overhead_ns.max(cost.overhead_ns),
                },
                None => cost,
            });
        }
        slowest.ok_or_else(|| Error::Calibration("step timed no fabric copy".into()).into())
    }

    /// Measures cross-host READ bandwidth over the built-in TCP data plane on hosts without
    /// usable RDMA ports: host-to-host directly via [`LoopbackPair<tcp::Engine>`], and host-to-GPU
    /// via TCP READ into host bounce followed by H2D copy into each GPU's scratch.
    fn remote_reads_tcp(
        &self,
        background: &Background,
        gpus: &Gpus,
        scratch: &[Scratch],
    ) -> Result<Vec<RemoteCost>, Stop> {
        let (host_source, host_destination) = self.preparing(|| -> Result<_, Stop> {
            Ok((
                HostMap::new(&host_buffer(None, self.sample)?, self.sample, true)?,
                HostMap::new(&host_buffer(None, self.sample)?, self.sample, true)?,
            ))
        })?;
        let mut pair = self.preparing(LoopbackPair::<tcp::Engine>::new)?;
        let source_endpoints = self.preparing(|| -> Result<Vec<tcp::TcpEndpoint>, Stop> {
            // SAFETY: `host_source` stays mapped until after `pair` drops.
            let src = unsafe {
                pair.register_source(MemoryKind::Host, host_source.address(), self.sample)
            }?;
            Ok(pair.connect(&[src])?)
        })?;
        // SAFETY: `host_destination` stays mapped writable until after `registration` drops.
        let registration = self.preparing(|| unsafe {
            pair.register_reader(MemoryKind::Host, host_destination.address(), self.sample)
        })?;
        let destination_region = tcp::Engine::region(&registration);
        let source_endpoint = &source_endpoints[0];

        let read_host = |len: usize| -> Result<Duration, Stop> {
            self.due()?;
            let started = Instant::now();
            let mut transfer = pair.read(source_endpoint, destination_region, len)?;
            tcp::Engine::wait(&mut transfer, started, CALIBRATION_WAIT_TIMEOUT)?;
            Ok(started.elapsed())
        };
        self.preparing(|| read_host(self.sample))?;
        let mut host_elapsed = Duration::ZERO;
        for _ in 0..self.method.samples {
            host_elapsed += read_host(self.sample)?;
        }
        let host_bytes_per_second = self.rate(host_elapsed.as_secs_f64(), self.sample)?;
        let host_overhead = self.least(|| read_host(self.page))?;
        let mut costs = Vec::with_capacity(1 + scratch.len());
        costs.push(RemoteCost {
            path: RemotePath::Read,
            destination: LinkEnd::Host,
            cost: cost(host_bytes_per_second, host_overhead),
        });

        for (gpu, own) in gpus.iter().zip(scratch) {
            let stream = self.preparing(|| Stream::transient(gpu.device))?;
            let read_gpu = |len: usize| -> Result<Duration, Stop> {
                self.due()?;
                let started = Instant::now();
                let mut transfer = pair.read(source_endpoint, destination_region, len)?;
                tcp::Engine::wait(&mut transfer, started, CALIBRATION_WAIT_TIMEOUT)?;
                // SAFETY: `host_destination` is mapped readable for `[0, len)` and no concurrent
                // write runs after `tcp::Engine::wait` returned.
                let host_slice = unsafe {
                    std::slice::from_raw_parts(host_destination.address() as *const u8, len)
                };
                let dst_lease = own.destination.lease().slice(0, len as u64)?;
                platform::copy_from_host(background, &dst_lease, host_slice, &stream)?
                    .record()?
                    .wait()?;
                Ok(started.elapsed())
            };
            self.preparing(|| read_gpu(self.sample))?;
            let mut elapsed = Duration::ZERO;
            for _ in 0..self.method.samples {
                elapsed += read_gpu(self.sample)?;
            }
            let bytes_per_second = self.rate(elapsed.as_secs_f64(), self.sample)?;
            let overhead = self.least(|| read_gpu(self.page))?;
            costs.push(RemoteCost {
                path: RemotePath::Read,
                destination: LinkEnd::Device { gpu: gpu.uuid },
                cost: cost(bytes_per_second, overhead),
            });
        }
        Ok(costs)
    }

    /// The cost of RDMA READs over transport `T` (NIXL or Mooncake Transfer Engine, statically
    /// monomorphized) into host storage (from host storage) and into each GPU's scratch (from a
    /// peer GPU's VRAM so GPUDirect RDMA is timed rather than host-DRAM loopback).
    fn remote_reads<T: Transport>(
        &self,
        gpus: &Gpus,
        scratch: &[Scratch],
    ) -> Result<Vec<RemoteCost>, Stop> {
        // The buffers, the transport's agents, the registrations and the connection are prepared,
        // not copied ([`Self::preparing`]). Backing host buffers are declared before `pair` so
        // `pair`'s source registrations deregister before the host mappings unmap.
        let (host_source, host_destination) = self.preparing(|| -> Result<_, Stop> {
            Ok((
                HostMap::new(&host_buffer(None, self.sample)?, self.sample, true)?,
                HostMap::new(&host_buffer(None, self.sample)?, self.sample, true)?,
            ))
        })?;
        let mut pair = self.preparing(LoopbackPair::<T>::new)?;

        let source_endpoints = self.preparing(|| -> Result<Vec<T::Endpoint>, Stop> {
            let mut source_regions = Vec::with_capacity(1 + scratch.len());
            // SAFETY: `host_source` and every `scratch[i].source` stay mapped writable until
            // after `pair` drops, and nothing in Rust references their bytes.
            source_regions.push(unsafe {
                pair.register_source(MemoryKind::Host, host_source.address(), self.sample)
            }?);
            for own in scratch {
                // SAFETY: `own.source` stays mapped writable until after `pair` drops.
                source_regions.push(unsafe {
                    pair.register_source(MemoryKind::Device, own.source.address(), self.sample)
                }?);
            }
            // Connect after registering all sources so the remote peer metadata / segment
            // description includes every host and device range.
            Ok(pair.connect(&source_regions)?)
        })?;

        let numa_nodes: Vec<Option<u32>> = gpus.iter().map(|gpu| gpu.numa_node).collect();
        let mut destinations = vec![(
            LinkEnd::Host,
            MemoryKind::Host,
            host_destination.address(),
            &source_endpoints[0],
        )];
        for (index, (gpu, own)) in gpus.iter().zip(scratch).enumerate() {
            let source_index = source_gpu_index(&numa_nodes, index);
            destinations.push((
                LinkEnd::Device { gpu: gpu.uuid },
                MemoryKind::Device,
                own.destination.address(),
                &source_endpoints[1 + source_index],
            ));
        }

        let path = T::REMOTE_PATH;
        let mut costs = Vec::with_capacity(destinations.len());
        for (destination, kind, address, source_endpoint) in destinations {
            // SAFETY: `host_destination` or the GPU's scratch maps the range writable until after
            // `registration` drops, and nothing in Rust references its bytes.
            let registration =
                self.preparing(|| unsafe { pair.register_reader(kind, address, self.sample) })?;
            let destination_region = T::region(&registration);
            let read = |len: usize| -> Result<Duration, Stop> {
                self.due()?;
                let started = Instant::now();
                let mut transfer = pair.read(source_endpoint, destination_region, len)?;
                T::wait(&mut transfer, started, CALIBRATION_WAIT_TIMEOUT)?;
                Ok(started.elapsed())
            };
            // The first READ over the connection also sets it up, so it is prepared, not timed.
            self.preparing(|| read(self.sample))?;
            let mut elapsed = Duration::ZERO;
            for _ in 0..self.method.samples {
                elapsed += read(self.sample)?;
            }
            let bytes_per_second = self.rate(elapsed.as_secs_f64(), self.sample)?;
            let overhead = self.least(|| read(self.page))?;
            costs.push(RemoteCost {
                path,
                destination,
                cost: cost(bytes_per_second, overhead),
            });
        }
        Ok(costs)
    }

    /// The rate of the method's timed copies of `bytes` each, which took `seconds`.
    fn rate(&self, seconds: f64, bytes: usize) -> Result<u64, Stop> {
        if seconds <= 0.0 {
            return Err(Error::Calibration(
                "step timed copies that took no measurable time: time larger samples".into(),
            )
            .into());
        }
        let bytes = bytes as f64 * f64::from(self.method.samples);
        Ok((bytes / seconds) as u64)
    }
}

/// One copy of a concurrent timing: the stream it runs on, the leases of its destination and
/// source, each lending at least its bytes, and its bytes.
#[derive(Clone)]
struct Concurrent<'a> {
    stream: &'a Stream,
    destination: Lease,
    source: Lease,
    bytes: usize,
}

/// A cost of `bytes_per_second` and a fixed cost of `overhead`.
fn cost(bytes_per_second: u64, overhead: Duration) -> Cost {
    Cost {
        bytes_per_second,
        overhead_ns: u64::try_from(overhead.as_nanos()).unwrap_or(u64::MAX),
    }
}

/// Selects the source GPU index for GPU-to-GPU RDMA calibration into `destination_index`.
/// Prefers a peer GPU on a different NUMA node (matching cross-host PCIe/NIC traversal), then
/// any distinct GPU on the host, falling back to `destination_index` on single-GPU hosts.
fn source_gpu_index(numa_nodes: &[Option<u32>], destination_index: usize) -> usize {
    let dest_numa = numa_nodes.get(destination_index).copied().flatten();
    if let Some(node) = dest_numa
        && let Some(peer) = numa_nodes
            .iter()
            .enumerate()
            .find(|&(idx, other)| idx != destination_index && other.is_some_and(|n| n != node))
            .map(|(idx, _)| idx)
    {
        return peer;
    }
    if numa_nodes.len() > 1 {
        (destination_index + 1) % numa_nodes.len()
    } else {
        destination_index
    }
}

/// A memfd of `bytes`, its pages preferring `numa_node`.
fn host_buffer(numa_node: Option<u32>, bytes: usize) -> Result<OwnedFd, Error> {
    let descriptor = rustix::fs::memfd_create(
        c"hlse-transfer-calibration",
        rustix::fs::MemfdFlags::CLOEXEC,
    )
    .map_err(std::io::Error::from)?;
    rustix::fs::ftruncate(&descriptor, bytes as u64).map_err(std::io::Error::from)?;
    if let Some(node) = numa_node {
        crate::memory::prefer_node(&descriptor, bytes as u64, node)?;
    }
    Ok(descriptor)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn source_gpu_index_prefers_cross_numa_peer_then_distinct_peer() {
        // Single GPU falls back to itself.
        assert_eq!(source_gpu_index(&[Some(0)], 0), 0);

        // Two GPUs on the same NUMA node pick each other.
        assert_eq!(source_gpu_index(&[Some(0), Some(0)], 0), 1);
        assert_eq!(source_gpu_index(&[Some(0), Some(0)], 1), 0);

        // Multi-NUMA host picks a peer on a different NUMA node first.
        let nodes = [Some(0), Some(0), Some(1), Some(1)];
        assert_eq!(source_gpu_index(&nodes, 0), 2);
        assert_eq!(source_gpu_index(&nodes, 1), 2);
        assert_eq!(source_gpu_index(&nodes, 2), 0);
        assert_eq!(source_gpu_index(&nodes, 3), 0);

        // Unknown NUMA nodes still pick a distinct peer when available.
        assert_eq!(source_gpu_index(&[None, None], 0), 1);
    }

    /// A bounded measurement stops once its copies pass the bound, and the time it spends
    /// preparing storage and connections does not count toward it: a quiet host whose
    /// preparation alone outlasts the bound is still recorded.
    #[test]
    fn preparing_does_not_count_toward_the_copies_bound() {
        let mut timing = Timing::of(Method {
            chunk_us: 1000,
            sample_bytes: 1 << 20,
            samples: 8,
        })
        .unwrap();
        let bound = Duration::from_millis(200);
        timing.bound = Some(bound);
        timing.started = Some(Instant::now());

        timing
            .preparing(|| {
                std::thread::sleep(2 * bound);
                Ok::<_, Stop>(())
            })
            .unwrap();
        assert!(timing.due().is_ok(), "preparing counted as copies");

        // Time outside preparing is the copies' own, and past the bound it stops them.
        std::thread::sleep(bound + Duration::from_millis(50));
        match timing.due() {
            Err(Stop::Overran {
                copies,
                bound: stated,
            }) => {
                assert_eq!(stated, bound);
                assert!(copies > bound && copies < 2 * bound, "{copies:?}");
            }
            other => panic!("copies past the bound were not stopped: {other:?}"),
        }
    }

    #[test]
    fn scratch_sizes_tracks_disjoint_host_source_and_destination_buffers() {
        let uuid = [7u8; 16];
        let device = LinkEnd::Device { gpu: uuid };
        let gpu = Gpu {
            device: platform::DeviceId(0),
            uuid,
            product: "test-gpu".to_owned(),
            numa_node: Some(0),
            readers: Vec::new(),
            read_only_registration: false,
            fabric_supported: false,
        };
        let mut timing = Timing::of(Method {
            chunk_us: 1000,
            sample_bytes: 1 << 20,
            samples: 4,
        })
        .unwrap();
        timing.sizes.insert(
            Link {
                source: device.clone(),
                destination: device.clone(),
            },
            16 << 20,
        );
        timing.sizes.insert(
            Link {
                source: LinkEnd::Host,
                destination: device.clone(),
            },
            4 << 20,
        );
        timing.sizes.insert(
            Link {
                source: device,
                destination: LinkEnd::Host,
            },
            8 << 20,
        );

        let (device_bytes, host_source_bytes, host_destination_bytes) =
            Scratch::sizes(&gpu, &timing);
        assert_eq!(device_bytes, 16 << 20);
        assert_eq!(host_source_bytes, 4 << 20);
        assert_eq!(host_destination_bytes, 8 << 20);
    }

    #[test]
    fn discover_shown_gpus_distinguishes_zero_gpus_from_driver_errors() {
        // `--host-only` never queries the driver.
        let skipped = discover_shown_gpus(true, || {
            panic!("host_only must not query CUDA devices");
        })
        .unwrap();
        assert!(skipped.is_none());

        // Driver reporting 0 visible GPUs yields `Ok(None)` (maps to `Verdict::NoGpu`).
        let zero = discover_shown_gpus(false, || Ok(Gpus::of(&[]).unwrap())).unwrap();
        assert!(zero.is_none());

        // A genuine CUDA driver query failure MUST propagate as `Err`, never as `Ok(None)`.
        let failed = discover_shown_gpus(false, || {
            Err(platform::Error::Driver {
                call: "cuDeviceGetCount",
                code: 803,
                name: "CUDA_ERROR_SYSTEM_DRIVER_MISMATCH",
                message: "system has unsupported display driver / cuda driver combination",
            })
        });
        assert!(matches!(
            failed,
            Err(platform::Error::Driver {
                call: "cuDeviceGetCount",
                code: 803,
                ..
            })
        ));
    }
}
