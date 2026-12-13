//! Per-device NVML process reservations, live memory gauges, and unaccounted-memory ledger
//! owned by [`super::WeightBinding`].

use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use platform::{DeviceId, Nvml};
use proto::request::wire::{DeviceMemory, PoolMemory, WeightLoad};
use service::lock;
use storage::StorageTag;

use crate::runner::Runner;
use crate::storage::capacity::CapacityPlanner;
use crate::storage::client::{StorageClient, quota_limit};
use crate::storage::graph_pool::Usage;
use crate::storage::weights::WeightStore;
use crate::worker::Result;

use super::{BoundRank, FencedWork, KV_POOL, Rank};
use platform::Background;

/// What one rank's process holds in its GPU's quota beside its pools, private allocations, and the
/// Storage Server's storages, as `Item::Process`. The process's first rank on a device holds the
/// device's figures and its other ranks there none, since NVML states the process whole.
#[derive(Clone, Copy)]
struct Reservation {
    /// The process as measured when the rank started to serve: the budget within which the
    /// process keeps unreferenced module images for a re-attach.
    warm: u64,
    /// What `Item::Process` reserves for the process now: exact measured bytes with no standing
    /// reserve.
    process: u64,
}

/// What one rank's device maps, published by the owners of that memory at each change, so the
/// process's metrics read it without taking the rank.
struct Gauge {
    /// The device's pools, which their reservation publishes at every reservation.
    pools: Arc<Usage>,
    /// The bytes the rank's KV cache maps on the device, on a rank that keeps one.
    kv: Option<Arc<AtomicU64>>,
    /// The rank's number and device, and the weights it serves from.
    rank: (u32, DeviceId),
    weights: Arc<WeightStore>,
}

/// Quota reservations, live memory/weight gauges, and unaccounted-memory baseline tracking.
pub(super) struct QuotaLedger {
    /// What each rank's process reserves, in rank order, once the ranks serve.
    reserved: Mutex<Vec<Reservation>>,
    /// What each rank's device maps, in rank order, as its owners publish it.
    gauges: Vec<Gauge>,
    /// The bytes the driver stated in use on each device beyond what the GPU's ledger counted,
    /// at the end of the last update.
    unaccounted: Mutex<BTreeMap<DeviceId, i64>>,
}

/// The bytes this process holds on `device` beside its VMM pools (`platform::created_bytes`), its
/// private VMM allocations, and the Storage Server's storages.
pub(crate) fn measure(nvml: &Nvml, device: DeviceId) -> Result<u64> {
    CapacityPlanner::process_bytes(nvml, device)
}

/// Computes the signed `used - ledger` difference, true unaccounted device memory
/// (`max(0, used - ledger)`), and growth in unaccounted memory since `previous_unaccounted`.
///
/// Negative differences (`ledger > used`) mean zero unaccounted device memory, so narrowing a
/// transient over-count toward zero is never reported as unaccounted growth.
pub(super) fn ledger_unaccounted_step(
    used: u64,
    ledger: u64,
    previous_unaccounted: Option<i64>,
) -> (i64, i64, Option<i64>) {
    let difference = used as i64 - ledger as i64;
    let unaccounted = difference.max(0);
    let grown = previous_unaccounted.map(|before| unaccounted - before);
    (difference, unaccounted, grown)
}

impl QuotaLedger {
    pub(super) fn new(ranks: &[Rank]) -> Self {
        let gauges = ranks
            .iter()
            .map(|rank| Gauge {
                pools: lock(&rank.graphs).gauge(),
                kv: rank
                    .cache
                    .as_ref()
                    .map(|cache| Arc::new(AtomicU64::new(lock(cache).mapped_bytes()))),
                rank: (rank.rank, rank.device),
                weights: Arc::clone(&rank.weights),
            })
            .collect();
        Self {
            reserved: Mutex::new(Vec::new()),
            gauges,
            unaccounted: Mutex::new(BTreeMap::new()),
        }
    }

    pub(super) fn kv_gauge(&self, index: usize) -> Option<Arc<AtomicU64>> {
        self.gauges.get(index).and_then(|gauge| gauge.kv.clone())
    }

    /// Where each rank's loads took its weights from since the rank started.
    pub(super) fn weights(&self) -> Vec<WeightLoad> {
        self.gauges
            .iter()
            .map(|gauge| {
                let (rank, device) = gauge.rank;
                WeightLoad {
                    rank,
                    device: u32::try_from(device.0).unwrap_or(u32::MAX),
                    checkpoint_bytes: gauge.weights.checkpoint_bytes(),
                    derived_bytes: gauge.weights.derived_bytes(),
                    published: gauge.weights.published() as u64,
                }
            })
            .collect()
    }

    /// What the ranks' devices map now, one entry per device in the order of its first rank,
    /// combining allocator pool gauges with the KV cache gauge without locking any rank or cache.
    pub(super) fn memory(&self) -> Vec<DeviceMemory> {
        let mut devices: Vec<DeviceMemory> = Vec::new();
        for gauge in &self.gauges {
            let mut stated = gauge.pools.report();
            if let Some(kv) = &gauge.kv {
                stated.pools.push(PoolMemory {
                    pool: KV_POOL.to_owned(),
                    mapped: kv.load(Ordering::Relaxed),
                });
            }

            match devices
                .iter_mut()
                .find(|device| device.device == stated.device)
            {
                Some(device) => {
                    for pool in stated.pools {
                        match device.pools.iter_mut().find(|held| held.pool == pool.pool) {
                            Some(held) => held.mapped += pool.mapped,
                            None => device.pools.push(pool),
                        }
                    }
                }
                None => devices.push(stated),
            }
        }
        devices
    }

    pub(super) fn warm_processes(&self, ranks: &[BoundRank]) -> Vec<(DeviceId, u64)> {
        let reserved = lock(&self.reserved);
        ranks
            .iter()
            .zip(reserved.iter())
            .map(|(rank, reservation)| (rank.device, reservation.warm))
            .collect()
    }

    fn first_ranks(ranks: &[BoundRank]) -> BTreeMap<DeviceId, usize> {
        let mut first = BTreeMap::new();
        for (index, rank) in ranks.iter().enumerate() {
            first.entry(rank.device).or_insert(index);
        }
        first
    }

    /// Reserves what this process holds on each rank's device beside its pools, private
    /// allocations, and Storage Server storages. Returns `true` when new reservations were
    /// established (false if already reserved or rankless).
    pub(super) fn reserve_here(
        &self,
        background: &Background,
        ranks: &[BoundRank],
        each: impl FnOnce(
            &str,
            &dyn Fn(usize, &BoundRank) -> FencedWork<platform::Event<platform::Pending>>,
        ) -> Result<Vec<platform::Event<platform::Pending>>>,
    ) -> Result<bool> {
        let mut reserved = lock(&self.reserved);
        if !reserved.is_empty() || ranks.is_empty() {
            return Ok(false);
        }

        // Phase 1 (non-blocking on each worker): record a GPU fence behind all prior warm-up work
        // without calling `cuEventSynchronize`, `reclaim::flush`, or NVML on the worker thread.
        let fences = each(
            "fencing worker streams before measuring device storage",
            &|_, _: &BoundRank| Box::new(move |fence, _: &mut [Box<dyn Runner>]| Ok(fence)),
        )?;

        // Phase 2 (off-worker): await every rank's recorded fence, flush deferred frees, and read
        // NVML process usage.
        for fence in fences {
            fence.wait()?;
        }
        let _ = platform::reclaim::flush(background);
        let nvml = Nvml::init()?;
        let mut measured = Vec::with_capacity(ranks.len());
        for rank in ranks {
            measured.push(measure(&nvml, rank.device)?);
        }

        let mut counted = BTreeSet::new();
        let reservations: Vec<Reservation> = ranks
            .iter()
            .zip(measured)
            .map(|(rank, process)| {
                let device = rank.device;
                if !counted.insert(device) {
                    return Reservation {
                        warm: 0,
                        process: 0,
                    };
                }
                Reservation {
                    warm: process,
                    process,
                }
            })
            .collect();
        for (rank, reservation) in ranks.iter().zip(&reservations) {
            tracing::info!(
                device = rank.device.0,
                process = reservation.process,
                private = platform::private::reserved_bytes(rank.device),
                "the serving rank settles its process's exact device storage"
            );
            if reservation.process > 0 || !platform::private::is_registered(rank.device) {
                Self::reserve_device_process(background, rank, reservation.process)?;
            }
        }

        *reserved = reservations;
        Ok(true)
    }

    fn measure_reserved(&self, ranks: &[BoundRank]) -> Result<Vec<(DeviceId, Reservation, u64)>> {
        let reserved: Vec<(DeviceId, Reservation)> = {
            let reservations = lock(&self.reserved);
            Self::first_ranks(ranks)
                .into_iter()
                .filter_map(|(device, index)| Some((device, *reservations.get(index)?)))
                .collect()
        };
        if reserved.is_empty() {
            return Ok(Vec::new());
        }

        let nvml = Nvml::init()?;
        reserved
            .into_iter()
            .map(|(device, reservation)| {
                let process = measure(&nvml, device)?;
                Ok((device, reservation, process))
            })
            .collect()
    }

    pub(super) fn exceeding_reservation(
        &self,
        ranks: &[BoundRank],
    ) -> Result<Vec<(DeviceId, u64, u64)>> {
        Ok(self
            .measure_reserved(ranks)?
            .into_iter()
            .filter(|(_, reservation, process)| *process > reservation.warm)
            .map(|(device, reservation, process)| (device, process, reservation.warm))
            .collect())
    }

    pub(super) fn settle_process(
        &self,
        background: &Background,
        ranks: &[BoundRank],
    ) -> Result<()> {
        let mut reserved = lock(&self.reserved);
        if reserved.is_empty() {
            return Ok(());
        }
        let _ = platform::reclaim::flush(background);
        let nvml = Nvml::init()?;
        for (device, index) in Self::first_ranks(ranks) {
            let Some(reservation) = reserved.get_mut(index) else {
                continue;
            };
            if platform::private::is_registered(device) {
                let prior = platform::private::process_bytes(device);
                let window = platform::private::MeasuredWindow::enter(
                    background,
                    device,
                    platform::private::StorageTag::Process,
                    prior,
                )?;
                let measured = measure(&nvml, device)?;
                window.settle_total(measured)?;
                if measured != reservation.process {
                    tracing::info!(
                        device = device.0,
                        before = reservation.process,
                        after = measured,
                        "settled exact process device storage"
                    );
                }
                reservation.process = measured;
                reservation.warm = reservation.warm.min(measured);
            } else {
                let measured = measure(&nvml, device)?;
                if measured < reservation.process {
                    Self::reserve_device_process(background, &ranks[index], measured)?;
                    reservation.process = measured;
                    reservation.warm = reservation.warm.min(measured);
                }
            }
        }
        Ok(())
    }

    pub(super) fn record_ledger(&self, ranks: &[BoundRank], ended: &str, warn_on_growth: bool) {
        let mut devices: BTreeMap<DeviceId, Arc<StorageClient>> = BTreeMap::new();
        for rank in ranks {
            devices
                .entry(rank.device)
                .or_insert_with(|| Arc::clone(&rank.client));
        }

        let mut unaccounted = lock(&self.unaccounted);
        for (device, client) in devices {
            let measured = client.gpu_ledger(device).and_then(|ledger| {
                let info = device.memory_info()?;
                Ok((ledger, info.total.saturating_sub(info.free)))
            });
            let (ledger, used) = match measured {
                Ok(measured) => measured,
                Err(error) => {
                    tracing::warn!(
                        device = device.0,
                        ended,
                        %error,
                        "the GPU's ledger and the driver's use were not read at an update's end"
                    );
                    continue;
                }
            };
            let previous = unaccounted.get(&device).copied();
            let (difference, unaccounted_now, grown) =
                ledger_unaccounted_step(used, ledger, previous);
            unaccounted.insert(device, unaccounted_now);
            tracing::info!(
                device = device.0,
                ended,
                ledger,
                used,
                difference,
                unaccounted = unaccounted_now,
                grown,
                "the GPU's ledger beside the driver's use at an update's end"
            );
            if warn_on_growth && let Some(grown) = grown.filter(|grown| *grown > 0) {
                tracing::warn!(
                    device = device.0,
                    ended,
                    grown,
                    difference,
                    unaccounted = unaccounted_now,
                    "the device memory the GPU's ledger does not count grew over this update"
                );
            }
        }
    }

    fn reserve_device_process(
        background: &Background,
        rank: &BoundRank,
        process: u64,
    ) -> Result<()> {
        if platform::private::is_registered(rank.device) {
            let prior = platform::private::process_bytes(rank.device);
            let window = platform::private::MeasuredWindow::enter(
                background,
                rank.device,
                platform::private::StorageTag::Process,
                prior,
            )?;
            window.settle_total(process)?;
            return Ok(());
        }

        let total = rank.device.memory_info()?.total;
        rank.client.reserve(
            rank.device,
            total,
            quota_limit(total, rank.fraction()),
            vec![(StorageTag::Process, process)],
        )?;
        Ok(())
    }
}
