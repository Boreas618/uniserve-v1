//! The graph pool of a device: one region per runner at a fixed address, and the resident pool
//! beside it.
//!
//! A captured graph holds the addresses of the tensors its forward allocated, so the memory behind
//! a runner's graphs stays at its address for as long as the graphs exist. A [`GraphPool`] maps one
//! region per runner from the device's graph pool when it opens, at the bytes the runner's profile
//! run stated ([`Graphs::peak`](crate::runner::graphs::Graphs::peak)), and lends each to
//! [`Graphs::new`](crate::runner::graphs::Graphs::new) as a `platform::DeviceRange`. The runner's
//! `ops::Context` places every forward's tensors inside its region; the pool keeps no account of
//! them.
//!
//! The resident pool holds a media rank's buffers, which their owner maps through the pool's
//! allocator ([`GraphPool::allocator`]).
//!
//! ## The quota
//!
//! Every pool maps through one `platform::Allocator`, which states each pool's mapped bytes to
//! its `platform::Budget` before it maps. The budget here reserves the sum with the Storage
//! Server as the rank's [`Item::GraphPool`] in the GPU's quota, so a mapping the quota cannot
//! hold is refused before any storage is created, and the epochs that share the GPU see what
//! the rank maps.
//!
//! ## Sleep and wake
//!
//! [`GraphPool::suspend`] gives the pools' storage back to the device, keeping its contents on the
//! host and its addresses reserved, and the reservation in the quota drops with it.
//! [`GraphPool::restore`] maps storage at the same addresses again. Each graph's executable is then
//! instantiated again before its next replay (`Executable::refresh` in `runner::graphs`).

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use platform::{Allocator, Budget, Buffer, DeviceId, DeviceRange, PoolKind};
use proto::request::wire::{DeviceMemory, PoolMemory};
use storage::Item;

use crate::error::{Error, Result};
use crate::memory::client::{StorageClient, quota_limit};
use crate::runner::RunnerId;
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
        let mut mapped = lock(&self.mapped);

        let mut stated = *mapped;
        stated[pool.index()] = bytes;

        // A refused reservation leaves the quota and the kept bytes as they were: the
        // allocator then maps nothing.
        let sum = stated.iter().sum();
        let limit = self.usage.limit.load(Ordering::Acquire);
        self.client
            .reserve(device, self.total, limit, vec![(Item::GraphPool, sum)])
            .map_err(|error| platform::Error::InvalidArgument(error.to_string()))?;

        for (published, bytes) in self.usage.mapped.iter().zip(stated) {
            published.store(bytes, Ordering::Relaxed);
        }
        *mapped = stated;
        Ok(())
    }
}

/// The regions of a device's runners and its resident pool; see the module documentation.
pub struct GraphPool {
    allocator: Allocator,
    /// What the pools map, as their reservation publishes it.
    usage: Arc<Usage>,
    /// Each runner's region, mapped for the life of the pool or until a kernel generation that
    /// replaced it committed.
    regions: Vec<(RunnerId, Buffer)>,
    /// The regions kernel generations mapped for shapes of their runners beside the runners'
    /// own ([`GraphPool::open_region`]), each with the generation's number.
    spare: Vec<(RunnerId, u64, Buffer)>,
    /// The regions a generation's commit replaced on a peer's process, each with the
    /// generation's number ([`GraphPool::adopt_regions`]): the peer's ranks may address them
    /// until the scheduler node's commit reaches them, so they are given back with the regions
    /// of the generations before a later one ([`GraphPool::release_regions_before`]).
    replaced: Vec<(u64, Buffer)>,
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
        allocator.reserve(PoolKind::Graph, addresses)?;
        if resident > 0 {
            allocator.reserve(PoolKind::Resident, addresses)?;
        }

        let mut mapped: Vec<(RunnerId, Buffer)> = Vec::with_capacity(regions.len());
        for &(runner, bytes) in regions {
            if mapped.iter().any(|(held, _)| *held == runner) {
                return Err(Error::Invalid(format!(
                    "runner {} is given two regions of the graph pool",
                    runner.0
                )));
            }

            let bytes = usize::try_from(bytes).map_err(|_| {
                Error::Resource("a runner's region is larger than the address space")
            })?;
            mapped.push((runner, allocator.allocate(PoolKind::Graph, bytes)?));
        }

        Ok(Self {
            allocator,
            usage,
            regions: mapped,
            spare: Vec::new(),
            replaced: Vec::new(),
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
            .find(|(_, buffer)| DeviceRange::from(buffer).ptr().address() == address)
            .map(|(runner, _)| *runner)
    }

    /// Allocates `bytes` from the pool's resident pool.
    pub fn allocate_resident(&mut self, bytes: usize) -> Result<Buffer> {
        Ok(self.allocator.allocate(PoolKind::Resident, bytes)?)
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
        runner: RunnerId,
        generation: u64,
        bytes: u64,
    ) -> Result<DeviceRange> {
        self.region(runner)?;
        if self
            .spare
            .iter()
            .any(|(held, number, _)| *held == runner && *number == generation)
        {
            return Err(Error::Invalid(format!(
                "runner {} holds a region of generation {generation} already",
                runner.0
            )));
        }

        let bytes = usize::try_from(bytes)
            .map_err(|_| Error::Resource("a runner's region is larger than the address space"))?;
        let buffer = self.allocator.allocate(PoolKind::Graph, bytes)?;
        let range = DeviceRange::from(&buffer);
        self.spare.push((runner, generation, buffer));
        Ok(range)
    }

    /// Generation `generation` committed: each region it mapped becomes its runner's, and the
    /// region it replaces, which no graph addresses once the generation's kept shapes were
    /// released, is given back to the device.
    ///
    /// # Errors
    ///
    /// The driver's refusal to unmap a region; the rest are given back all the same.
    pub fn commit_regions(&mut self, generation: u64) -> Result<()> {
        let mut released = Ok(());
        for replaced in self.take_over(generation) {
            let result = self.allocator.release(replaced);
            if released.is_ok() {
                released = result;
            }
        }
        Ok(released?)
    }

    /// Generation `generation` committed on a peer's process: each region it mapped becomes its
    /// runner's, as [`GraphPool::commit_regions`] makes it, and the region it replaces stays
    /// mapped. The peer's ranks replay the kept generation's graphs until the scheduler node's
    /// commit reaches them, which nothing orders before this, so the replaced regions are given
    /// back with those of the generations before a later one, at its preparation
    /// ([`GraphPool::release_regions_before`]).
    pub fn adopt_regions(&mut self, generation: u64) {
        for replaced in self.take_over(generation) {
            self.replaced.push((generation, replaced));
        }
    }

    /// Makes each region generation `generation` mapped its runner's region and returns the
    /// regions they replace.
    fn take_over(&mut self, generation: u64) -> Vec<Buffer> {
        let (taken, kept): (Vec<_>, Vec<_>) = std::mem::take(&mut self.spare)
            .into_iter()
            .partition(|(_, number, _)| *number == generation);
        self.spare = kept;

        let mut replaced = Vec::with_capacity(taken.len());
        for (runner, _, buffer) in taken {
            let Some(held) = self.regions.iter_mut().find(|(held, _)| *held == runner) else {
                continue;
            };
            replaced.push(std::mem::replace(&mut held.1, buffer));
        }
        replaced
    }

    /// Gives back every region generation `generation` mapped, which it never served from or
    /// rolled back from: no graph addresses them once the generation's shapes were released.
    ///
    /// # Errors
    ///
    /// The driver's refusal to unmap a region; the rest are given back all the same.
    pub fn release_regions(&mut self, generation: u64) -> Result<()> {
        self.release_where(|number| number == generation)
    }

    /// Gives back every region a kernel generation before `generation` mapped or replaced, whose
    /// update ended: one a peer's process kept past the generation's rollback or commit while its
    /// ranks still addressed it ([`GraphPool::adopt_regions`]).
    ///
    /// # Errors
    ///
    /// As [`GraphPool::release_regions`].
    pub fn release_regions_before(&mut self, generation: u64) -> Result<()> {
        self.release_where(|number| number < generation)
    }

    /// Gives back every region a generation `given` names mapped or replaced.
    fn release_where(&mut self, given: impl Fn(u64) -> bool) -> Result<()> {
        let (taken, kept): (Vec<_>, Vec<_>) = std::mem::take(&mut self.spare)
            .into_iter()
            .partition(|(_, number, _)| given(*number));
        self.spare = kept;
        let (replaced, kept): (Vec<_>, Vec<_>) = std::mem::take(&mut self.replaced)
            .into_iter()
            .partition(|(number, _)| given(*number));
        self.replaced = kept;

        let buffers = taken
            .into_iter()
            .map(|(_, _, buffer)| buffer)
            .chain(replaced.into_iter().map(|(_, buffer)| buffer));
        let mut released = Ok(());
        for buffer in buffers {
            let result = self.allocator.release(buffer);
            if released.is_ok() {
                released = result;
            }
        }
        Ok(released?)
    }

    /// The generations whose regions the pool holds beside the runners': mapped for their
    /// shapes ([`GraphPool::open_region`]) or replaced by their commit on a peer's process
    /// ([`GraphPool::adopt_regions`]).
    pub fn generations(&self) -> std::collections::BTreeSet<u64> {
        self.spare
            .iter()
            .map(|(_, number, _)| *number)
            .chain(self.replaced.iter().map(|(number, _)| *number))
            .collect()
    }

    /// The region of `runner`: what [`Graphs::new`](crate::runner::graphs::Graphs::new) takes. It
    /// is at least the bytes the runner was opened with, and stays at its address until the pool
    /// drops.
    ///
    /// The graphs made over the region are dropped before the pool is, and replay nothing
    /// between [`GraphPool::suspend`] and [`GraphPool::restore`].
    ///
    /// # Errors
    ///
    /// [`Error::Invalid`] for a runner the pool was not opened with.
    pub fn region(&self, runner: RunnerId) -> Result<DeviceRange> {
        self.regions
            .iter()
            .find(|(held, _)| *held == runner)
            .map(|(_, buffer)| DeviceRange::from(buffer))
            .ok_or_else(|| {
                Error::Invalid(format!(
                    "the graph pool holds no region for runner {}",
                    runner.0
                ))
            })
    }

    /// The bytes the pools map now: what the rank's process holds through them, which a
    /// measurement of the process leaves out
    /// ([`process_bytes`](super::division::process_bytes)).
    pub fn mapped(&self) -> u64 {
        PoolKind::ALL
            .into_iter()
            .map(|pool| self.allocator.mapped_bytes(pool) as u64)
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

    /// Gives the pools' storage back to the device for a sleeping rank: every region's bytes
    /// are kept in page-locked host memory, its addresses stay reserved, and the pools'
    /// reservation in the quota drops to nothing.
    ///
    /// The caller has waited for every stream that addresses the pools, and nothing reads or
    /// writes them until [`GraphPool::restore`] returned.
    ///
    /// # Errors
    ///
    /// When a copy or an unmapping fails; what was suspended before the failure stays
    /// suspended and [`GraphPool::restore`] brings it back.
    pub fn suspend(&mut self) -> Result<()> {
        Ok(self.allocator.suspend()?)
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
    /// the restore may be tried again.
    pub fn restore(&mut self) -> Result<()> {
        Ok(self.allocator.restore()?)
    }
}
