//! The graph pool of a device: one region per runner at a fixed address, and the resident pool
//! beside it.
//!
//! A captured graph holds the addresses of the tensors its forward allocated, so the memory behind
//! a runner's graphs stays at its address for as long as the graphs exist. A [`GraphPool`] maps one
//! region per runner from the device's graph pool when it opens, at the bytes the runner's profile
//! run stated ([`Graphs::peak`](crate::runner::graphs::Graphs::peak)), and lends each to
//! [`Graphs::new`](crate::runner::graphs::Graphs::new) as a `platform::Lease`. The runner's
//! `ops::Context` places every forward's tensors inside its region, and every tensor of it and
//! every graph captured over them holds the lease.
//!
//! A region given back (a generation's commit, rollback or discard) is released once no lease of
//! it is held: at once when nothing addresses it, and otherwise from the retiring list, once the
//! last graph over it was dropped and the device passed its last replay ([`GraphPool::reap`]).
//! Until then the region stays mapped, counted in the quota, and out of the allocator's reach, so
//! its addresses are given to no other region while a use of them may remain.
//!
//! The resident pool holds a media rank's buffers, which their owner maps through the pool's
//! allocator ([`GraphPool::allocator`]).
//!
//! ## The quota
//!
//! Every pool maps through one `platform::Allocator`, which states each pool's mapped bytes to
//! its `platform::Budget` before it maps. The budget here reserves the sum with the Storage
//! Server as the rank's [`StorageTag::GraphPool`] in the GPU's quota, so a mapping the quota cannot
//! hold is refused before any storage is created, and the epochs that share the GPU see what
//! the rank maps.
//!
//! ## Sleep and wake
//!
//! [`GraphPool::suspend`] gives the pools' storage back to the device, keeping its contents on the
//! host and its addresses reserved, and the reservation in the quota drops with it.
//! [`GraphPool::restore`] maps storage at the same addresses again. Each graph's executable is then
//! instantiated again before its next replay (`Executable::refresh` in `runner::graphs`).

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use platform::{
    Allocator, Background, Budget, Buffer, DeviceId, DeviceRange, Lease, Lender, PoolKind, Quiet,
};
use proto::request::wire::{DeviceMemory, PoolMemory};
use storage::StorageTag;

use crate::error::{Error, Result};
use crate::runner::RunnerId;
use crate::storage::client::{StorageClient, quota_limit};
use service::lock;

/// What a device's pools map, as the pools' reservation last reserved it: published at every
/// reservation that succeeded, so a reader (the process's metrics) states the pools' usage without
/// taking the pool, which its owners hold across captures, suspensions and restores.
pub(crate) struct Usage {
    /// The device's CUDA ordinal.
    device: u32,
    /// The epoch's limit of the GPU, which the report states and every reservation restates; lowered
    /// in place when the deployment's share of the GPU is ([`GraphPool::set_limit`]).
    limit: AtomicU64,
    /// The bytes each pool maps, at its `PoolKind::index`.
    mapped: [AtomicU64; PoolKind::ALL.len()],
}

impl Usage {
    /// The device's report: the limit its mappings are reserved against and the bytes each pool
    /// maps.
    pub(crate) fn report(&self) -> DeviceMemory {
        DeviceMemory {
            device: self.device,
            budget: self.limit.load(Ordering::Acquire),
            pools: PoolKind::ALL
                .into_iter()
                .zip(&self.mapped)
                .map(|(pool, mapped)| PoolMemory {
                    pool: pool.name().to_owned(),
                    // A gauge: each value is read alone, and none orders other memory.
                    mapped: mapped.load(Ordering::Relaxed),
                })
                .collect(),
        }
    }
}

/// The reservation of a device's pools in its GPU's quota at the Storage Server.
///
/// The allocator states one pool's mapped bytes at a time; the quota holds one item for the
/// rank's pools. This keeps each pool's last stated bytes and reserves their sum, so the item
/// is what the allocator maps whenever a mapping succeeded, and publishes them as the pools'
/// [`Usage`].
struct Reservation {
    client: Arc<StorageClient>,
    /// The GPU's total bytes, which every reservation restates with the limit its usage states.
    total: u64,
    /// The bytes each pool last stated, at its `PoolKind::index`.
    mapped: Mutex<[u64; PoolKind::ALL.len()]>,
    /// Where the bytes of a reservation that succeeded are published.
    usage: Arc<Usage>,
}

impl Budget for Reservation {
    fn reserve(&self, device: DeviceId, pool: PoolKind, bytes: u64) -> platform::Result<()> {
        let index = pool.index();
        let rank_shutting_down = || {
            self.client.is_aborted()
                || self
                    .client
                    .cancel()
                    .is_some_and(|cancel| cancel.is_cancelled())
        };
        // Hold `self.mapped` across the outbound reservation RPC so concurrent pool updates
        // reach Storage Server in strict linearizable order and an earlier total can never
        // overwrite a newer one.
        let mut mapped = lock(&self.mapped);
        // When `VirtualPool::drop` runs on `cuda-reclaim` after its epoch was cancelled or its
        // rank client transport was aborted, every CUDA `cuMemUnmap`/`cuMemRelease` has already
        // succeeded and Storage Server clears all reservations of this rank on `DisconnectProc`.
        // Reporting an expected transport-abort error here would poison process-wide
        // `platform::reclaim::FAILURES` and cause failed-start teardown (`Startup::run`) to skip
        // `head.close()`.
        if bytes == 0 && rank_shutting_down() {
            mapped[index] = 0;
            self.usage.mapped[index].store(0, Ordering::Relaxed);
            return Ok(());
        }

        let prev = mapped[index];
        mapped[index] = bytes;
        let sum: u64 = mapped.iter().sum();

        let limit = self.usage.limit.load(Ordering::Acquire);
        if let Err(error) = self.client.reserve(
            device,
            self.total,
            limit,
            vec![(StorageTag::GraphPool, sum)],
        ) {
            if bytes == 0 && rank_shutting_down() {
                self.usage.mapped[index].store(0, Ordering::Relaxed);
                return Ok(());
            }
            mapped[index] = prev;
            return Err(platform::Error::Refused {
                operation: "reserve",
                rule: error.to_string(),
            });
        }

        self.usage.mapped[index].store(bytes, Ordering::Relaxed);
        Ok(())
    }
}

/// One region of the pool: its mapping and what its leases are lent from.
struct Region {
    buffer: Buffer,
    /// Every lease of the region shares it and retains the pool's [`Allocator`] until the last
    /// lease drops, so neither reuse ([`GraphPool::give_back`]) nor pool teardown can unmap the
    /// region while any lease remains live.
    lender: Lender,
}

impl Region {
    fn new(buffer: Buffer, allocator: &Arc<Mutex<Allocator>>) -> Result<Self> {
        let lender = buffer.lender_keeping(Arc::clone(allocator))?;
        Ok(Self { buffer, lender })
    }

    /// A lease of the whole region.
    fn lease(&self) -> Lease {
        // SAFETY: the pool gives a region's buffer back to its allocator only once the lender
        // states no lease of it is held ([`GraphPool::give_back`]), and the lender retains
        // `Arc<Mutex<Allocator>>` so the backing pool cannot unmap while any lease lives.
        unsafe { self.lender.lease(DeviceRange::from(&self.buffer)) }
    }
}

/// The regions of a device's runners and its resident pool; see the module documentation.
pub struct GraphPool {
    /// Shared with every region's [`Lender`] via [`Lender::keeping`]: dropped with the pool when
    /// no leases remain, or automatically when the final surviving lease drops.
    allocator: Arc<Mutex<Allocator>>,
    /// What the pools map, as their reservation publishes it.
    usage: Arc<Usage>,
    /// Each runner's region, mapped for the life of the pool or until a kernel generation that
    /// replaced it committed.
    regions: BTreeMap<RunnerId, Region>,
    /// The regions kernel generations mapped for shapes of their runners beside the runners'
    /// own ([`GraphPool::open_region`]), keyed by `(runner, generation)`.
    spare: BTreeMap<(RunnerId, u64), Region>,
    /// The regions given back while a lease of them was still held: a graph captured over the
    /// region, or a tensor over it, still exists. Each stays mapped, at its addresses and out of
    /// the allocator's reach, until its last lease returned ([`GraphPool::reap`]).
    retiring: Vec<Region>,
}

impl GraphPool {
    /// The limit of the GPU's quota every reservation of the pools restates from now on: the epoch's
    /// lowered share of the GPU, which the rank reserves under once its cache gave back what the
    /// lower limit leaves no room for. The pools' address ranges, reserved under the limit they
    /// opened with, hold any lower one.
    pub(crate) fn set_limit(&self, limit: u64) {
        self.usage.limit.store(limit, Ordering::Release);
    }

    /// Maps one region per runner on `device` and reserves the addresses of its resident pool.
    ///
    /// `regions` are each runner's bytes, the peak of its profile run. `resident` is the bytes of
    /// the rank's resident buffers (a media rank's buffers), and zero reserves no resident pool.
    /// `fraction` is the deployment's `mem_fraction_static`, whose limit the pools' reservation
    /// restates. Every block the pools map is addressed by `device` and each of `peers`, the
    /// other devices of the process that read it (`Storage::peers`).
    ///
    /// # Errors
    ///
    /// [`Error::Invalid`] when a runner is named twice; the driver's error when a region
    /// cannot be mapped, which carries the quota's refusal, naming every reservation, when the
    /// regions do not fit the GPU's quota. Nothing stays mapped after an error.
    pub fn open(
        background: &Background,
        client: Arc<StorageClient>,
        (device, peers): (DeviceId, &[DeviceId]),
        fraction: f64,
        regions: &[(RunnerId, u64)],
        resident: u64,
    ) -> Result<Self> {
        let total = device.memory_info()?.total;
        let limit = quota_limit(total, fraction);

        let usage = Arc::new(Usage {
            device: u32::try_from(device.0)
                .map_err(|_| Error::Invalid("a CUDA ordinal past u32".into()))?,
            limit: AtomicU64::new(limit),
            mapped: Default::default(),
        });
        let reservation = Reservation {
            client,
            total,
            mapped: Mutex::new([0; PoolKind::ALL.len()]),
            usage: Arc::clone(&usage),
        };
        let device_handle = platform::Device::new(device)?;
        let mut allocator = Allocator::new(&device_handle, peers, Arc::new(reservation))?;

        // Addresses cost nothing, so each pool reserves as many as the quota could ever let
        // it map: whatever multiple of the allocation granularity the driver rounds a region up to, its address range holds
        // it, and the quota is what refuses a mapping.
        let addresses = usize::try_from(limit.max(1))
            .map_err(|_| Error::Resource("the GPU's quota is larger than the address space"))?;
        allocator.reserve(background, PoolKind::Graph, addresses)?;
        if resident > 0 {
            allocator.reserve(background, PoolKind::Resident, addresses)?;
        }

        let allocator = Arc::new(Mutex::new(allocator));
        let mut mapped: BTreeMap<RunnerId, Region> = BTreeMap::new();
        for &(runner, bytes) in regions {
            if mapped.contains_key(&runner) {
                return Err(Error::Invalid(format!(
                    "runner {} is given two regions of the graph pool",
                    runner.0
                )));
            }

            let bytes = usize::try_from(bytes).map_err(|_| {
                Error::Resource("a runner's region is larger than the address space")
            })?;
            let buffer = lock(&allocator).allocate(background, PoolKind::Graph, bytes)?;
            mapped.insert(runner, Region::new(buffer, &allocator)?);
        }

        Ok(Self {
            allocator,
            usage,
            regions: mapped,
            spare: BTreeMap::new(),
            retiring: Vec::new(),
        })
    }

    /// The runner whose serving region starts at device address `address`, when the pool holds
    /// one.
    pub(crate) fn runner_of(&self, address: u64) -> Option<RunnerId> {
        if address == 0 {
            return None;
        }
        self.regions
            .iter()
            .find(|(_, region)| DeviceRange::from(&region.buffer).ptr().address() == address)
            .map(|(runner, _)| *runner)
    }

    /// Allocates `bytes` from the pool's resident pool.
    pub fn allocate_resident(&mut self, background: &Background, bytes: usize) -> Result<Buffer> {
        Ok(lock(&self.allocator).allocate(background, PoolKind::Resident, bytes)?)
    }

    /// Maps a region of `bytes` for `runner`'s shape under kernel generation `generation` beside
    /// the runner's own, whose peak the shape's forwards exceed (`Graphs::over`): it stays at its
    /// address until the generation commits, when it becomes the runner's region and the one it
    /// replaces is given back ([`GraphPool::commit_regions`]), or is given back itself
    /// ([`GraphPool::release_regions`]).
    ///
    /// # Errors
    ///
    /// [`Error::Invalid`] for a runner the pool holds no region for or that holds a region of
    /// the generation already; the driver's error when the region cannot be mapped, which
    /// carries the quota's refusal.
    pub fn open_region(
        &mut self,
        background: &Background,
        runner: RunnerId,
        generation: u64,
        bytes: u64,
    ) -> Result<Lease> {
        self.region(runner)?;
        if self.spare.contains_key(&(runner, generation)) {
            return Err(Error::Invalid(format!(
                "runner {} holds a region of generation {generation} already",
                runner.0
            )));
        }

        // A region given back whose last lease returned since gives its bytes back first.
        self.reap(background)?;
        let bytes = usize::try_from(bytes)
            .map_err(|_| Error::Resource("a runner's region is larger than the address space"))?;
        let buffer = lock(&self.allocator).allocate(background, PoolKind::Graph, bytes)?;
        let region = Region::new(buffer, &self.allocator)?;
        let lease = region.lease();
        self.spare.insert((runner, generation), region);
        Ok(lease)
    }

    /// Generation `generation` committed: each region it mapped becomes its runner's, and the
    /// region it replaces is given back to the device once no lease of it is held: once every
    /// graph of the generation's kept shapes was released and its last replay ended
    /// ([`GraphPool::give_back`]).
    ///
    /// # Errors
    ///
    /// The driver's refusal to unmap a region; the rest are given back all the same.
    pub fn commit_regions(&mut self, background: &Background, generation: u64) -> Result<()> {
        let mut kept = BTreeMap::new();
        let mut taken = Vec::new();
        for ((runner, number), region) in std::mem::take(&mut self.spare) {
            if number == generation {
                taken.push((runner, region));
            } else {
                kept.insert((runner, number), region);
            }
        }
        self.spare = kept;

        let mut replaced = Vec::with_capacity(taken.len());
        for (runner, region) in taken {
            let Some(held) = self.regions.get_mut(&runner) else {
                continue;
            };
            replaced.push(std::mem::replace(held, region));
        }
        self.give_back(background, replaced)
    }

    /// Gives back every region generation `generation` mapped, which it never served from or
    /// rolled back from, once no lease of it is held ([`GraphPool::give_back`]).
    ///
    /// # Errors
    ///
    /// The driver's refusal to unmap a region; the rest are given back all the same.
    pub fn release_regions(&mut self, background: &Background, generation: u64) -> Result<()> {
        self.release_where(background, |number| number == generation)
    }

    /// Gives back every region a kernel generation before `generation` mapped, whose update
    /// ended: one a peer's process kept past its rollback while its ranks still addressed it.
    ///
    /// # Errors
    ///
    /// As [`GraphPool::release_regions`].
    pub fn release_regions_before(
        &mut self,
        background: &Background,
        generation: u64,
    ) -> Result<()> {
        self.release_where(background, |number| number < generation)
    }

    /// Gives back every region of a generation `given` names.
    fn release_where(
        &mut self,
        background: &Background,
        given: impl Fn(u64) -> bool,
    ) -> Result<()> {
        let mut kept = BTreeMap::new();
        let mut taken = Vec::new();
        for ((runner, number), region) in std::mem::take(&mut self.spare) {
            if given(number) {
                taken.push(region);
            } else {
                kept.insert((runner, number), region);
            }
        }
        self.spare = kept;
        self.give_back(background, taken)
    }

    /// Gives `regions` back to the device: each is retired in the region permission map at once,
    /// and unmapped once its leases all returned: at once, or, still leased (a graph captured
    /// over it, or a tensor over it, exists, or a dropped graph's last replay has not ended), once
    /// its last lease returns, at a later operation of the pool ([`GraphPool::reap`]). A retiring
    /// region stays mapped at its addresses and counted in the quota, and the allocator hands out
    /// none of its addresses, so no use of a leased range can meet another region's memory there.
    ///
    /// # Errors
    ///
    /// The permission map's refusal to retire a region (one retired already), the reclaimer's
    /// failure, or a refusal to unmap a region; the rest are given back all the same, and a
    /// region whose retirement was refused stays mapped.
    fn give_back(&mut self, background: &Background, regions: Vec<Region>) -> Result<()> {
        let mut retired = Ok(());
        for region in regions {
            let result = lock(&self.allocator).retire(&region.buffer);
            if retired.is_ok() {
                retired = result.map_err(Error::from);
            }
            self.retiring.push(region);
        }
        let reaped = self.reap(background);
        retired.and(reaped)
    }

    /// Gives back every retiring region of which no lease is held, once the leases dropped so far
    /// were returned: its lender states it drained (`platform::Lender::drained`), which the
    /// region permission map takes before it grants the unmap; the others stay retiring.
    ///
    /// # Errors
    ///
    /// The reclaimer's failure, or the permission map's or the driver's refusal to unmap a
    /// region; the rest are given back all the same.
    pub fn reap(&mut self, background: &Background) -> Result<()> {
        if self.retiring.is_empty() {
            return Ok(());
        }
        let mut released = Ok(());
        for region in std::mem::take(&mut self.retiring) {
            match region.lender.drained(background) {
                Ok(Some(drained)) => {
                    let result = lock(&self.allocator).release(background, region.buffer, drained);
                    if released.is_ok() {
                        released = result.map_err(Error::from);
                    }
                }
                Ok(None) => {
                    tracing::info!(
                        leases = region.lender.leases(),
                        bytes = region.buffer.len(),
                        "a graph region given back stays mapped until its leases return"
                    );
                    self.retiring.push(region);
                }
                Err(error) => {
                    self.retiring.push(region);
                    if released.is_ok() {
                        released = Err(Error::from(error));
                    }
                }
            }
        }
        released
    }

    /// The regions given back whose leases have not all returned yet ([`GraphPool::reap`]).
    pub fn retiring(&self) -> usize {
        self.retiring.len()
    }

    /// The lease of the region of `runner`: what [`Graphs::new`](crate::runner::graphs::Graphs::new)
    /// takes. The region is at least the bytes the runner was opened with, and stays at its
    /// address while a lease of it is held.
    ///
    /// The graphs made over the region replay nothing between [`GraphPool::suspend`] and
    /// [`GraphPool::restore`], which keep its addresses and move its bytes.
    ///
    /// # Errors
    ///
    /// [`Error::Invalid`] for a runner the pool was not opened with.
    pub fn region(&self, runner: RunnerId) -> Result<Lease> {
        self.regions.get(&runner).map(Region::lease).ok_or_else(|| {
            Error::Invalid(format!(
                "the graph pool holds no region for runner {}",
                runner.0
            ))
        })
    }

    /// The bytes the pools map now: what the rank's process holds through them, which a
    /// measurement of the process leaves out
    /// ([`CapacityPlanner::process_bytes`](super::capacity::CapacityPlanner::process_bytes)).
    pub fn mapped(&self) -> u64 {
        let allocator = lock(&self.allocator);
        PoolKind::ALL
            .into_iter()
            .map(|pool| allocator.mapped_bytes(pool) as u64)
            .sum()
    }

    /// What the rank reports of the device's allocator: the limit its mappings are reserved
    /// against and the bytes each pool maps, as the pools' reservation last reserved them.
    pub fn usage(&self) -> DeviceMemory {
        self.usage.report()
    }

    /// The pools' usage as their reservation publishes it at every reservation, which a reader
    /// reports without taking the pool ([`Usage::report`]).
    pub(crate) fn gauge(&self) -> Arc<Usage> {
        Arc::clone(&self.usage)
    }

    /// The device the pools map on.
    pub fn device(&self) -> DeviceId {
        lock(&self.allocator).device()
    }

    /// Gives the pools' storage back to the device for a sleeping rank: every region's bytes
    /// are kept in page-locked host memory, its addresses stay reserved, and the pools'
    /// reservation in the quota drops to what the regions still retiring map.
    ///
    /// `quiet` states that the device ran every use it was given (`platform::quiesce`), which
    /// the region permission map requires before it grants each block's suspension; nothing
    /// reads or writes the pools until [`GraphPool::restore`] returned.
    ///
    /// # Errors
    ///
    /// When a copy, the permission map or an unmapping refuses; what was suspended before the
    /// failure stays suspended and [`GraphPool::restore`] brings it back.
    pub fn suspend(&mut self, background: &Background, quiet: &Quiet) -> Result<()> {
        Ok(lock(&self.allocator).suspend(background, quiet)?)
    }

    /// Maps storage at every region's address again, with the bytes it held, and reserves the
    /// pools in the quota again. Restoring pools that are not suspended does nothing.
    ///
    /// A replay needs its executable instantiated again once its region was mapped again: each
    /// graph's is, before its next replay (`Executable::refresh` in `runner::graphs`).
    ///
    /// # Errors
    ///
    /// When the driver or the quota refuses a mapping: every pool then stays suspended, and
    /// the restore may be tried again. A pool restored before the refusal is suspended again
    /// under `quiet`, the device's observation taken before this call.
    pub fn restore(&mut self, background: &Background, quiet: &Quiet) -> Result<()> {
        Ok(lock(&self.allocator).restore(background, quiet)?)
    }
}

impl Drop for GraphPool {
    /// Logs if any region still has live leases when the pool drops; each surviving lease retains
    /// `Arc<Mutex<Allocator>>` through [`Lender::keeping`], so the underlying allocator stays
    /// mapped until the final lease returns and is then reclaimed automatically.
    fn drop(&mut self) {
        // The leases held now, without waiting for those the release thread is returning: a drop
        // has no capability to wait for that thread.
        let leased: usize = self
            .regions
            .values()
            .chain(self.spare.values())
            .chain(&self.retiring)
            .map(|region| region.lender.leases())
            .sum();
        if leased > 0 {
            tracing::warn!(
                leases = leased,
                "the graph pool dropped with leased regions (the count includes leases the \
                 release thread is still returning); its allocator stays mapped until the final \
                 lease returns"
            );
        }
    }
}

#[cfg(test)]
pub(crate) fn test_reservation_budget(
    client: Arc<StorageClient>,
    device: u32,
    total: u64,
    limit: u64,
    mapped_graphs: u64,
) -> Arc<dyn Budget> {
    let usage = Arc::new(Usage {
        device,
        limit: AtomicU64::new(limit),
        mapped: std::array::from_fn(|index| {
            AtomicU64::new(if index == PoolKind::Graph.index() {
                mapped_graphs
            } else {
                0
            })
        }),
    });
    let mut initial = [0_u64; PoolKind::ALL.len()];
    initial[PoolKind::Graph.index()] = mapped_graphs;
    Arc::new(Reservation {
        client,
        total,
        mapped: Mutex::new(initial),
        usage,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::process::control::host::CancelSignal;
    use crate::storage::client::{StorageContext, StorageLaunch};
    use storage::{ClaimClient, Claimant, Scope};
    use testkit::serving::{DEPLOYMENT, StorageServer};

    /// Releasing a dropped pool's budget (`bytes == 0`) on a rank client whose epoch was
    /// cancelled/aborted must succeed (so `VirtualPool::drop` on `cuda-reclaim` does not poison
    /// `platform::reclaim::FAILURES`), while raises (`bytes > 0`) on the aborted rank must still
    /// fail.
    #[test]
    fn cancelled_rank_budget_release_succeeds_while_raises_still_fail() {
        let server = StorageServer::start();
        let mut daemon = ClaimClient::connect(&server.socket, DEPLOYMENT).unwrap();
        let scope = Scope {
            deployment: DEPLOYMENT.into(),
            group: "text".into(),
            rank: 0,
        };
        let claim = daemon
            .claim(Claimant::Head, 1, vec![scope], Vec::new())
            .unwrap();
        let launch = StorageLaunch {
            socket: server.socket.to_string_lossy().into_owned(),
            deployment: DEPLOYMENT.into(),
            claim: claim.0,
            tcp: None,
            peers: Vec::new(),
            epoch: 1,
            standby: false,
            standby_storage: Default::default(),
        };
        let cancel = Arc::new(CancelSignal::new().unwrap());
        let client = StorageClient::connect_rank(
            &launch,
            "text",
            0,
            1,
            StorageContext::new(None, None, Some(Arc::clone(&cancel))),
        )
        .unwrap();

        let usage = Arc::new(Usage {
            device: 0,
            limit: AtomicU64::new(4096),
            mapped: std::array::from_fn(|index| {
                AtomicU64::new(if index == PoolKind::Graph.index() {
                    4096
                } else {
                    0
                })
            }),
        });
        let mut initial = [0_u64; PoolKind::ALL.len()];
        initial[PoolKind::Graph.index()] = 4096;
        let reservation = Reservation {
            client,
            total: 8192,
            mapped: Mutex::new(initial),
            usage: Arc::clone(&usage),
        };

        // Trigger epoch cancellation, which aborts the rank client's transport via `on_cancel`.
        cancel.trigger();
        assert!(reservation.client.is_aborted());

        reservation
            .reserve(DeviceId(0), PoolKind::Graph, 0)
            .expect("zeroing a cancelled rank's graph-pool budget on drop must not fail");
        assert_eq!(
            usage.mapped[PoolKind::Graph.index()].load(Ordering::Relaxed),
            0
        );

        let raise_err = reservation
            .reserve(DeviceId(0), PoolKind::Graph, 4096)
            .expect_err("raising a cancelled rank's graph-pool budget must still fail");
        assert!(
            matches!(raise_err, platform::Error::Refused { .. }),
            "unexpected raise error: {raise_err:?}"
        );
    }
}
