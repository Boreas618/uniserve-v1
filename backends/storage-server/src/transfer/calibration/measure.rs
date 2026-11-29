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
//! The device storage the Transfer Server's context takes on each GPU is what NVML attributes to
//! this process once the measurement's storage is released: the contexts, their streams and the
//! copy paths the measurement brought up. The storage the Transfer Server maps later belongs to
//! its owners (NVML attributes an imported allocation to no importer).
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

use std::os::fd::OwnedFd;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use ::storage::protocol::{ContextBytes, Link, LinkEnd};
use anyhow::Context as _;
use evoserve::kv::Transport;
use platform::{
    DeviceAllocation, DevicePtr, DeviceRange, Event, EventFlags, HostRegistration, Lease, Nvml,
    PeerMapping, PrimaryContext, ShareableHandle, Stream,
};

use super::{Calibration, Cost, LinkCost, Method, RemoteCost, RemotePath};
use crate::Error;
use crate::transfer::devices::{Gpu, Gpus};
use crate::transfer::storage::HostMap;
use crate::transfer::transport::{LoopbackPair, MemoryKind, remote_path};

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
    /// Transfer Engine (`docs/mooncake.md`) and a usable RDMA port.
    #[arg(long)]
    pub mooncake_reads: bool,
}

/// Runs the step: calibrates the host as `arguments` state and writes the record to its output.
///
/// # Errors
///
/// Fails when a path cannot be timed or the record cannot be written.
pub fn run(arguments: &Arguments) -> anyhow::Result<()> {
    let calibration = calibrate(arguments)?;
    calibration
        .write(&arguments.output)
        .with_context(|| format!("writing {}", arguments.output.display()))?;
    for measured in &calibration.links {
        tracing::info!(
            source = %crate::transfer::storage_name(&measured.link.source),
            destination = %crate::transfer::storage_name(&measured.link.destination),
            gigabytes_per_second = measured.cost.bytes_per_second as f64 / 1e9,
            overhead_us = measured.cost.overhead_ns as f64 / 1e3,
            "calibrated a link"
        );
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

/// The calibration of this host as `arguments` state, checked; the process holds no CUDA
/// context when it returns.
///
/// # Errors
///
/// Fails when the driver shows no GPU (without `--host-only`), a path cannot be timed, or the
/// record does not hold together.
pub fn calibrate(arguments: &Arguments) -> Result<Calibration, Error> {
    let method = Method {
        sample_bytes: arguments.sample_mib << 20,
        samples: arguments.samples,
    };
    let timing = Timing::of(method)?;
    let gpus = if arguments.host_only {
        Gpus::of(&[])?
    } else {
        Gpus::shown()?
    };
    if !arguments.host_only && gpus.is_empty() {
        return Err(Error::Calibration(
            "step finds no GPU the driver shows: calibrate host storage alone with --host-only"
                .into(),
        ));
    }

    // The contexts are held through the measurement and until their storage is measured,
    // whatever objects of the measurement live in them.
    let held = gpus
        .iter()
        .map(|gpu| PrimaryContext::retain(gpu.device))
        .collect::<Result<Vec<_>, _>>()?;
    let mut links = vec![LinkCost {
        link: Link {
            source: LinkEnd::Host,
            destination: LinkEnd::Host,
        },
        cost: timing.host_to_host()?,
    }];
    let mut remote = Vec::new();
    {
        let scratch: Vec<Scratch> = gpus
            .iter()
            .map(|gpu| Scratch::new(gpu, timing.sample))
            .collect::<Result<_, _>>()?;
        let device = |gpu: &Gpu| LinkEnd::Device { gpu: gpu.uuid };
        for (gpu, own) in gpus.iter().zip(&scratch) {
            let mut timed = |source: LinkEnd, destination: LinkEnd, from: &Lease| {
                let cost = timing.copies(&own.stream, &own.destination.lease(), from)?;
                links.push(LinkCost {
                    link: Link {
                        source,
                        destination,
                    },
                    cost,
                });
                Ok::<(), Error>(())
            };
            timed(device(gpu), device(gpu), &own.source.lease())?;
            timed(LinkEnd::Host, device(gpu), &own.host.lease())?;
            // Peer links into this GPU, on its stream: the destination's copy engine reads the
            // source's storage over the GPUs' link.
            for (peer, theirs) in gpus.iter().zip(&scratch) {
                if peer.device != gpu.device && peer.readers.contains(&gpu.device) {
                    timed(device(peer), device(gpu), &theirs.source.lease())?;
                }
            }
            let outward = timing.copies(&own.stream, &own.host.lease(), &own.source.lease())?;
            links.push(LinkCost {
                link: Link {
                    source: device(gpu),
                    destination: LinkEnd::Host,
                },
                cost: outward,
            });
        }
        if arguments.fabric {
            for (gpu, own) in gpus.iter().zip(&scratch) {
                remote.push(RemoteCost {
                    path: RemotePath::Fabric,
                    destination: device(gpu),
                    cost: timing.fabric(&gpus, gpu, own)?,
                });
            }
        }
        if arguments.reads {
            remote.extend(timing.remote_reads(Transport::Nixl, &gpus, &scratch)?);
        }
        if arguments.mooncake_reads {
            remote.extend(timing.remote_reads(Transport::Mooncake, &gpus, &scratch)?);
        }
    }
    // The measurement's storage is released before the contexts are measured.
    platform::reclaim::flush()?;
    let contexts = context_bytes(&gpus)?;
    drop(held);
    platform::reclaim::flush()?;

    let calibration = Calibration {
        method,
        gpus: contexts,
        links,
        remote,
    };
    calibration.check().map_err(Error::Calibration)?;
    Ok(calibration)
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

/// The device storage a bare CUDA context takes on each GPU the driver shows, for a Transfer
/// Server whose server's settings name no calibration: each GPU's primary context is retained,
/// what NVML attributes to this process there measured, and the contexts released again. That
/// Transfer Server only allocates in a GPU's context and copies nothing, so a bare context is
/// what it holds. None when the driver cannot be loaded or shows no GPU: the Transfer Server
/// then serves host storage alone.
///
/// # Errors
///
/// Fails when a shown GPU's context cannot be retained or measured.
pub(crate) fn contexts() -> Result<Vec<ContextBytes>, Error> {
    let gpus = match Gpus::shown() {
        Ok(gpus) => gpus,
        Err(error) => {
            tracing::warn!(%error, "the driver shows no GPU: the Transfer Server serves host storage alone");
            return Ok(Vec::new());
        }
    };
    let held = gpus
        .iter()
        .map(|gpu| PrimaryContext::retain(gpu.device))
        .collect::<Result<Vec<_>, _>>()?;
    let contexts = context_bytes(&gpus)?;
    drop(held);
    platform::reclaim::flush()?;
    for context in &contexts {
        tracing::info!(
            gpu = %platform::DeviceUuid(context.gpu),
            bytes = context.bytes,
            "measured the device storage of the Transfer Server's CUDA context"
        );
    }
    Ok(contexts)
}

/// The measurement's storage on one GPU: two device allocations, a host buffer on the GPU's
/// NUMA node, and the stream the GPU's copies run on.
struct Scratch {
    stream: Stream,
    source: Arc<DeviceAllocation>,
    destination: Arc<DeviceAllocation>,
    host: Arc<Registered>,
}

/// A host buffer registered with a GPU's context. Fields drop in order: the registration is
/// undone before the buffer is unmapped.
struct Registered {
    registration: HostRegistration,
    _map: HostMap,
    bytes: usize,
}

impl Registered {
    /// A lease of the whole buffer, page-locked while the registration lasts, which shares it.
    fn lease(self: &Arc<Self>) -> Lease {
        #[expect(
            clippy::disallowed_methods,
            reason = "an owner states the range of its own memory to mint its lease"
        )]
        let range = DeviceRange::new(
            DevicePtr::from_address(self.registration.address()),
            self.bytes,
        );
        // SAFETY: the registration covers the buffer's bytes and is undone, and the buffer
        // unmapped, only when the last handle drops, which the lease defers.
        unsafe { Lease::page_locked(Arc::clone(self), range) }
    }
}

impl Scratch {
    fn new(gpu: &Gpu, bytes: usize) -> Result<Self, Error> {
        let stream = Stream::new(gpu.device)?;
        let source = Arc::new(DeviceAllocation::exportable(
            gpu.device,
            bytes,
            &gpu.readers,
        )?);
        let destination = Arc::new(DeviceAllocation::exportable(
            gpu.device,
            bytes,
            &gpu.readers,
        )?);
        let map = HostMap::new(&host_buffer(gpu.numa_node, bytes)?, bytes, true)?;
        // SAFETY: `map` maps the range until after the registration drops.
        let registration =
            unsafe { HostRegistration::new(gpu.device, map.address() as *mut u8, bytes) }?;
        Ok(Self {
            stream,
            source,
            destination,
            host: Arc::new(Registered {
                registration,
                _map: map,
                bytes,
            }),
        })
    }
}

/// How each path is timed: the method's sample and copies, and the host's page.
struct Timing {
    method: Method,
    /// The bytes of one timed copy.
    sample: usize,
    /// The bytes of the copy a fixed cost is timed by.
    page: usize,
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
        })
    }

    /// The least of `samples` timings of `copy`, which returns how long it took.
    fn least(&self, mut copy: impl FnMut() -> Result<Duration, Error>) -> Result<Duration, Error> {
        let mut least = Duration::MAX;
        for _ in 0..self.method.samples {
            least = least.min(copy()?);
        }
        Ok(least)
    }

    /// The cost of copies from `source` to `destination` on `stream`: the sample copied once,
    /// then its timed copies between two timing events; and the least time of one page's copy,
    /// from its submission until a blocking event recorded after it completed.
    ///
    /// Both leases lend at least the sample's bytes. The copies' leases are gathered in one
    /// [`Issued`] and returned after the timings, so no point is recorded between the timing
    /// events.
    fn copies(&self, stream: &Stream, destination: &Lease, source: &Lease) -> Result<Cost, Error> {
        let timing = EventFlags {
            timing: true,
            ..EventFlags::default()
        };
        let (start, end) = (Event::new(timing), Event::new(timing));
        let sample = self.sample as u64;
        let (to, from) = (destination.slice(0, sample)?, source.slice(0, sample)?);
        let mut issued = platform::copy(&to, &from, stream)?;
        start.record(stream)?;
        for _ in 0..self.method.samples {
            issued.join(platform::copy(&to, &from, stream)?)?;
        }
        end.record(stream)?;
        end.synchronize()?;
        let seconds = f64::from(start.elapsed_ms(&end)?) / 1e3;
        let bytes_per_second = self.rate(seconds)?;

        let completion = Event::new(EventFlags {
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

    /// The cost of the CPU's copies between two host buffers.
    fn host_to_host(&self) -> Result<Cost, Error> {
        let source = HostMap::new(&host_buffer(None, self.sample)?, self.sample, true)?;
        let destination = HostMap::new(&host_buffer(None, self.sample)?, self.sample, true)?;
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
        copy(self.sample);
        let started = Instant::now();
        for _ in 0..self.method.samples {
            copy(self.sample);
        }
        let bytes_per_second = self.rate(started.elapsed().as_secs_f64())?;
        let overhead = self.least(|| Ok(copy(self.page)))?;
        Ok(cost(bytes_per_second, overhead))
    }

    /// The cost of copies into `gpu`'s scratch (`own`) from an allocation of another GPU of
    /// `gpus` imported on `gpu` by its fabric handle: the slowest over every other GPU, or over
    /// `gpu` itself on a host of one GPU.
    fn fabric(&self, gpus: &Gpus, gpu: &Gpu, own: &Scratch) -> Result<Cost, Error> {
        let mut exporters: Vec<&Gpu> = gpus
            .iter()
            .filter(|other| other.device != gpu.device)
            .collect();
        if exporters.is_empty() {
            exporters.push(gpu);
        }
        let mut slowest: Option<Cost> = None;
        for exporter in exporters {
            let exported = DeviceAllocation::retainable(exporter.device, self.sample, &[])?;
            let Some(ShareableHandle::Fabric(handle)) = exported.export()? else {
                return Err(Error::Calibration(format!(
                    "step finds that {} exports no fabric handle: calibrate without --fabric",
                    platform::DeviceUuid(exporter.uuid)
                )));
            };
            let import =
                PeerMapping::import(gpu.device, &ShareableHandle::Fabric(handle), exported.len())?;
            let import = Arc::new(import);
            #[expect(
                clippy::disallowed_methods,
                reason = "an owner states the range of its own memory to mint its lease"
            )]
            let range = DeviceRange::new(DevicePtr::from_address(import.address()), import.len());
            // SAFETY: the import maps its bytes until its last handle drops, which the lease
            // shares.
            let imported = unsafe { Lease::new(Arc::clone(&import), range) };
            let cost = self.copies(&own.stream, &own.destination.lease(), &imported)?;
            slowest = Some(match slowest {
                Some(slowest) => Cost {
                    bytes_per_second: slowest.bytes_per_second.min(cost.bytes_per_second),
                    overhead_ns: slowest.overhead_ns.max(cost.overhead_ns),
                },
                None => cost,
            });
        }
        slowest.ok_or_else(|| Error::Calibration("step timed no fabric copy".into()))
    }

    /// The cost of RDMA READs over `transport` (NIXL or Mooncake Transfer Engine) into host
    /// storage (from host storage) and into each GPU's scratch (from a peer GPU's VRAM so
    /// GPUDirect RDMA is timed rather than host-DRAM loopback).
    fn remote_reads(
        &self,
        transport: Transport,
        gpus: &Gpus,
        scratch: &[Scratch],
    ) -> Result<Vec<RemoteCost>, Error> {
        // Backing host buffers are declared before `pair` so `pair`'s source registrations
        // deregister before the host mappings unmap.
        let host_source = HostMap::new(&host_buffer(None, self.sample)?, self.sample, true)?;
        let host_destination = HostMap::new(&host_buffer(None, self.sample)?, self.sample, true)?;
        let mut pair = LoopbackPair::new(transport)?;

        // SAFETY: `host_source` and every `scratch[i].source` stay mapped writable until after
        // `pair` drops, and nothing in Rust references their bytes.
        let host_source_region =
            unsafe { pair.register_source(MemoryKind::Host, host_source.address(), self.sample) }?;
        let mut device_source_regions = Vec::with_capacity(scratch.len());
        for own in scratch {
            // SAFETY: `own.source` stays mapped writable until after `pair` drops.
            let region = unsafe {
                pair.register_source(MemoryKind::Device, own.source.address(), self.sample)
            }?;
            device_source_regions.push(region);
        }
        // Connect after registering all sources so the remote peer metadata / segment description
        // includes every host and device range.
        let peer = pair.connect()?;

        let numa_nodes: Vec<Option<u32>> = gpus.iter().map(|gpu| gpu.numa_node).collect();
        let mut destinations = vec![(
            LinkEnd::Host,
            MemoryKind::Host,
            host_destination.address(),
            host_source_region,
        )];
        for (index, (gpu, own)) in gpus.iter().zip(scratch).enumerate() {
            let source_index = source_gpu_index(&numa_nodes, index);
            destinations.push((
                LinkEnd::Device { gpu: gpu.uuid },
                MemoryKind::Device,
                own.destination.address(),
                device_source_regions[source_index],
            ));
        }

        let path = remote_path(transport);
        let mut costs = Vec::with_capacity(destinations.len());
        for (destination, kind, address, source_region) in destinations {
            // SAFETY: `host_destination` or the GPU's scratch maps the range writable until after
            // `registration` drops, and nothing in Rust references its bytes.
            let registration = unsafe { pair.register_reader(kind, address, self.sample) }?;
            let destination_region = registration.region();
            let read = |len: usize| -> Result<Duration, Error> {
                let started = Instant::now();
                pair.read(&peer, source_region, destination_region, len)?
                    .wait(started, CALIBRATION_WAIT_TIMEOUT)?;
                Ok(started.elapsed())
            };
            // The first READ over the connection also sets it up.
            read(self.sample)?;
            let mut elapsed = Duration::ZERO;
            for _ in 0..self.method.samples {
                elapsed += read(self.sample)?;
            }
            let bytes_per_second = self.rate(elapsed.as_secs_f64())?;
            let overhead = self.least(|| read(self.page))?;
            costs.push(RemoteCost {
                path,
                destination,
                cost: cost(bytes_per_second, overhead),
            });
        }
        Ok(costs)
    }

    fn rate(&self, seconds: f64) -> Result<u64, Error> {
        if seconds <= 0.0 {
            return Err(Error::Calibration(
                "step timed copies that took no measurable time: time larger samples".into(),
            ));
        }
        let bytes = self.method.sample_bytes as f64 * f64::from(self.method.samples);
        Ok((bytes / seconds) as u64)
    }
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
        c"evoserve-transfer-calibration",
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
}
