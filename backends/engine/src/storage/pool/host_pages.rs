//! A rank's mapping of its part of one host region of its host's Storage Server.
//!
//! The host regions of the buffer pool are the Storage Server's memory: one memfd per region and
//! rank index, which holds the rank's part of every unit at the same index, unit `u` at byte
//! `u × bytes` (`storage::protocol::Request::HostPart`). Ranks of one index share the part, in
//! every epoch that names the region. The KV cache maps its part of each context class's host
//! region, one block a unit (the block's pages on the rank, back to back), here, writable and
//! registered for device copies, and addresses its units
//! through it. The buffer pool decides which units hold what; the rank copies.
//!
//! A process maps each part it copies with once, whatever number of its ranks copy with it
//! ([`HostParts`]): ranks of one index in several worker groups of one process (each one-rank
//! group of a data-parallel deployment, which all copy with part 0) share one mapping and one
//! registration. The registration is portable (`platform::HostRegistration`), page-locked for
//! every device's context of the process, so a rank copies through a mapping another rank of
//! its process registered.
//!
//! The mapping is writable over every unit, the units of published blocks among them: the rank
//! stores into the units the pool hands it through the same registration it loads published
//! blocks through, and a device's copies write a registered range whatever the mapping allows.
//! The pool's accounting, not memory protection, keeps a published unit unwritten
//! (`storage-server`'s `server::sessions`, which states what read-only units would take).

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex, Weak};

use platform::runtime::DeviceRuntime;
use platform::{Background, DeviceAllocation, DeviceAttribute, DeviceId};

use crate::error::{Error, Result};
use crate::storage::allocation::Storage;
use crate::storage::client::StorageClient;

/// The host NUMA node closest to `device`, on which a part the device copies to and from lies,
/// so the copies cross no link between nodes; `None` when the device does not state one.
pub(crate) fn numa_node(device: DeviceId) -> Option<u32> {
    device
        .attribute(DeviceAttribute::HostNumaId)
        .ok()
        .and_then(|node| u32::try_from(node).ok())
}

/// The host OS page size in bytes (`sysconf(_SC_PAGESIZE)`).
pub(crate) fn os_page_size() -> u64 {
    // SAFETY: `sysconf(_SC_PAGESIZE)` is thread-safe and has no preconditions.
    let size = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
    u64::try_from(size).ok().filter(|&n| n > 0).unwrap_or(4096)
}

/// Resolves the hardware/runtime physical segment target in bytes for incremental host-part
/// registration (`cuMemHostRegister_v2` / `cuMemHostUnregister`) on `device` from existing
/// declared granularities (zero magic constants):
/// 1. The resident [`platform::runtime::SlabPool::slab_bytes`] of `device` when `runtime` is
///    present (coarse ~256–512 MiB segments so each switch-time host region triggers only a
///    handful of `cuMemHostUnregister` calls instead of hundreds of fixed ~22 ms Linux/CUDA
///    MMU/TLB shootdowns);
/// 2. Otherwise the CUDA driver's [`DeviceAllocation::granularity`] on `device`;
/// 3. Otherwise the host OS page size [`os_page_size`].
fn host_registration_segment_target(
    background: &Background,
    device: DeviceId,
    runtime: Option<&dyn DeviceRuntime>,
) -> u64 {
    if let Some(runtime) = runtime
        && let Ok(slab_bytes) = runtime.slab_pool().slab_bytes(background, device)
        && slab_bytes > 0
    {
        return slab_bytes as u64;
    }
    if let Ok(granularity) = DeviceAllocation::granularity(background, device)
        && granularity > 0
    {
        return granularity as u64;
    }
    os_page_size()
}

/// The rank's part of one host region, mapped into the rank and registered with its device.
pub(crate) struct HostPart {
    /// The region's name in the session's layout, which errors name.
    region: String,
    storage: Arc<Storage>,
    /// How many units the part holds (`limit_units`).
    units: u32,
    /// The bytes of one unit of the part.
    bytes: u64,
}

impl HostPart {
    /// Maps the sparse `memfd` backing part `part` of host region `region` without registering any
    /// segments yet (`active_units = 0`), allowing [`HostPartCache::get_or_map`] to publish the
    /// shared [`Arc<HostPart>`] and drop the slot mutex before running `cuMemHostRegister_v2`.
    fn map_unregistered(
        background: &Background,
        client: &StorageClient,
        device: DeviceId,
        (region, part): (&str, u32),
        bytes: u64,
        numa_node: Option<u32>,
    ) -> Result<Self> {
        let (units, descriptor) = client.host_part(region, part, bytes, numa_node)?;
        if units == 0 {
            return Err(Error::Resource(
                "the rank's part of a host region holds no unit",
            ));
        }

        let segment_target = host_registration_segment_target(
            background,
            device,
            client.runtime().map(|r| r.as_ref()),
        );
        let storage = Storage::map_host_units(
            background,
            descriptor,
            (units, 0, bytes),
            segment_target,
            device,
            true,
        )?;
        Ok(Self {
            region: region.to_owned(),
            storage,
            units,
            bytes,
        })
    }

    /// Incrementally registers any host segments covering `0..active_units` not yet registered
    /// with CUDA (O(1) no-op when already covered), yielding every `cuMemHostRegister_v2` call to
    /// concurrent online decode steps via [`Background::with_step_slack`].
    pub(crate) fn ensure_registered_units(
        &self,
        background: &Background,
        active_units: u32,
    ) -> Result<()> {
        let clamped = active_units.min(self.units);
        background.with_step_slack(|slack_bg| self.storage.ensure_host_units(slack_bg, clamped))
    }

    /// The base host address of this part's mapping, used to qualify host-tier pages in traces.
    pub(crate) fn base(&self) -> u64 {
        self.storage.address()
    }

    /// The host address of the `bytes` from byte `offset` of the part, which a device copy reads
    /// or writes. It resolves against the registrations made already and registers nothing: the
    /// segments of every unit a scheduler can be handed were registered before the server made
    /// the unit active ([`HostParts::register_ahead`], [`Self::map`]).
    ///
    /// # Errors
    ///
    /// When the range lies outside the part or straddles two segment registrations; a range in
    /// a segment that was not registered is an [`Error::Invariant`].
    pub(crate) fn range(&self, offset: u64, bytes: u64) -> Result<platform::Lease> {
        let length = u64::from(self.units) * self.bytes;
        if offset.checked_add(bytes).is_none_or(|end| end > length) {
            return Err(Error::Invalid(format!(
                "{bytes} bytes from byte {offset} lie outside the rank's part of host region {} \
                 of {length} bytes",
                self.region
            )));
        }
        self.storage.host_lease(offset, bytes)
    }
}

/// A mapped host part whose units' segments are registered with the device on demand.
trait RegisteredUnits {
    /// Registers the segments covering units `0..units` that are not registered yet.
    fn register_units(&self, background: &Background, units: u32) -> Result<()>;
}

impl RegisteredUnits for HostPart {
    fn register_units(&self, background: &Background, units: u32) -> Result<()> {
        self.ensure_registered_units(background, units)
    }
}

/// Canonical process-wide lookup key for a host part: `(deployment, region, part)`.
/// Scoping by deployment prevents distinct deployments hosted inside one resident engine process
/// from ever aliasing the same region name.
type PartKey = (Option<String>, String, u32);

/// One part's weak slot in [`HostPartCache`]: retains no strong reference of its own so the last
/// rank/epoch dropping its [`Arc`] unregisters (`cuMemHostUnregister`) and unmaps (`munmap`) the
/// part cleanly, while every co-resident epoch shares the same portable registration while live.
type WeakSlot<T> = Arc<Mutex<Weak<T>>>;

/// Generic weak-refcounted shared cache backing [`HostParts`] (also exercised directly by pure-CPU
/// unit tests without a CUDA driver or Storage Server).
struct HostPartCache<T> {
    parts: Mutex<BTreeMap<PartKey, WeakSlot<T>>>,
}

impl<T> Default for HostPartCache<T> {
    fn default() -> Self {
        Self {
            parts: Mutex::new(BTreeMap::new()),
        }
    }
}

impl<T> HostPartCache<T> {
    fn get_or_map(
        &self,
        key: PartKey,
        on_hit: impl FnOnce(&Arc<T>) -> Result<()>,
        on_miss: impl FnOnce() -> Result<T>,
    ) -> Result<Arc<T>> {
        let slot = {
            let mut parts = service::lock(&self.parts);
            Arc::clone(parts.entry(key).or_default())
        };

        // Hold the per-slot mutex strictly across the weak upgrade / lightweight `mmap` publication
        // and drop it BEFORE running `on_hit` or caller-side CUDA segment registration so sibling
        // ranks and `register_region` never contend behind `cuMemHostRegister_v2`.
        let lookup = {
            let mut guard = service::lock(&slot);
            if let Some(held) = guard.upgrade() {
                Ok(held)
            } else {
                let held = Arc::new(on_miss()?);
                *guard = Arc::downgrade(&held);
                Err(held)
            }
        };
        match lookup {
            Ok(held) => {
                on_hit(&held)?;
                Ok(held)
            }
            Err(held) => Ok(held),
        }
    }

    /// Removes `key` from the map only if the map holds the sole [`Arc`] handle to the slot
    /// (`Arc::strong_count(slot) == 1`, guaranteeing zero in-flight `get_or_map` callers hold a
    /// clone about to lock it) and its weak reference has no live strong owners
    /// (`weak.strong_count() == 0`).
    fn prune_key(&self, key: &PartKey) {
        let mut parts = service::lock(&self.parts);
        let dead = parts.get(key).is_some_and(|slot| {
            Arc::strong_count(slot) == 1
                && slot.try_lock().is_ok_and(|weak| weak.strong_count() == 0)
        });
        if dead {
            parts.remove(key);
        }
    }

    /// Registers units `0..units` of every live part of `(deployment, region)`, the parts of
    /// the region this process maps now, and returns how many there are.
    fn register_region(
        &self,
        background: &Background,
        (deployment, region): (Option<&str>, &str),
        units: u32,
    ) -> Result<usize>
    where
        T: RegisteredUnits,
    {
        let slots: Vec<WeakSlot<T>> = service::lock(&self.parts)
            .iter()
            .filter(|((dep, name, _), _)| dep.as_deref() == deployment && name == region)
            .map(|(_, slot)| Arc::clone(slot))
            .collect();
        let parts: Vec<Arc<T>> = slots
            .iter()
            .filter_map(|slot| service::lock(slot).upgrade())
            .collect();
        for part in &parts {
            part.register_units(background, units)?;
        }
        Ok(parts.len())
    }

    /// Removes every dead unshared slot belonging to `(deployment, region)` across all parts.
    fn prune_region(&self, deployment: Option<&str>, region: &str) {
        let mut parts = service::lock(&self.parts);
        parts.retain(|(dep, name, _), slot| {
            if dep.as_deref() != deployment || name != region {
                return true;
            }
            !(Arc::strong_count(slot) == 1
                && slot.try_lock().is_ok_and(|weak| weak.strong_count() == 0))
        });
    }
}

/// The parts of host regions one process maps, keyed by `(deployment, region, part)`, each mapped
/// and portably registered once across all co-resident epochs and ranks (module documentation).
///
/// Ownership is explicit (held by [`crate::process::control::host::Process`], never a
/// process-global static or TLS lookup). Slots store [`Weak<HostPart>`] so co-resident epochs
/// share one mapping/registration while live, non-last epoch detaches leave sibling epochs
/// untouched, and the last epoch dropping its [`Arc<HostPart>`] immediately unregisters and unmaps
/// the region cleanly.
#[derive(Default)]
pub(crate) struct HostParts {
    cache: HostPartCache<HostPart>,
}

impl HostParts {
    /// The process's mapping of part `part` of host region `region`, `bytes` of every unit,
    /// mapped through `client` and registered with `device` by [`HostPart::map`] when no live
    /// rank or epoch of this process currently maps it. When already live, ensures segments up to
    /// `active_units` are registered without re-mapping or re-registering existing segments.
    ///
    /// # Errors
    ///
    /// A part the process mapped with other bytes of a unit, or [`HostPart::map`]'s errors.
    pub(crate) fn map(
        &self,
        background: &Background,
        client: &StorageClient,
        device: DeviceId,
        (region, part): (&str, u32),
        (bytes, active_units): (u64, Option<u32>),
        numa_node: Option<u32>,
    ) -> Result<Arc<HostPart>> {
        let key = (
            Some(client.deployment().to_owned()),
            region.to_owned(),
            part,
        );
        let mut mapped_fresh = false;
        let held = self.cache.get_or_map(
            key,
            |held| {
                if held.bytes != bytes {
                    return Err(Error::Invalid(format!(
                        "part {part} of host region {region} is mapped with {} bytes of a unit, \
                         and asked for with {bytes}",
                        held.bytes
                    )));
                }
                Ok(())
            },
            || {
                mapped_fresh = true;
                HostPart::map_unregistered(
                    background,
                    client,
                    device,
                    (region, part),
                    bytes,
                    numa_node,
                )
            },
        )?;
        let initial_active = active_units.unwrap_or(held.units).min(held.units);
        held.ensure_registered_units(background, initial_active)?;
        if mapped_fresh {
            tracing::info!(
                region,
                active_units = initial_active,
                limit_units = held.units,
                bytes,
                numa_node,
                "mapped the rank's part of a host region"
            );
        }
        Ok(held)
    }

    /// Registers the segments covering units `0..units` of every part of host region `region` of
    /// `deployment` this process maps, and returns how many parts it holds.
    ///
    /// The process calls this before it asks the Storage Server to make `units` units of the
    /// region active ([`crate::storage::client::StorageClient::attach_host_with_limit`]): the
    /// server's buffer pool hands an active unit to a scheduler at once, and a copy that then
    /// addresses the unit beside online steps resolves its host range against the registrations
    /// made already, never registering one itself ([`HostPart::range`]). A part the region does
    /// not map in this process yet is mapped and registered once the region is attached
    /// ([`Self::map`]), before its classes reach the scheduler.
    ///
    /// # Errors
    ///
    /// The driver's refusal of a registration; the parts registered before it keep theirs.
    pub(crate) fn register_ahead(
        &self,
        background: &Background,
        deployment: Option<&str>,
        region: &str,
        units: u32,
    ) -> Result<usize> {
        self.cache
            .register_region(background, (deployment, region), units)
    }

    /// Prunes the cached slot for `(deployment, region, part)` once no rank or sibling epoch still
    /// holds an [`Arc<HostPart>`] for it.
    pub(crate) fn prune(&self, deployment: Option<&str>, region: &str, part: u32) {
        let key = (deployment.map(str::to_owned), region.to_owned(), part);
        self.cache.prune_key(&key);
    }

    /// Prunes every dead cached slot belonging to temporary host `region` in `deployment` without
    /// disturbing any sibling epoch that still holds a live [`Arc<HostPart>`].
    pub(crate) fn prune_region(&self, deployment: Option<&str>, region: &str) {
        self.cache.prune_region(deployment, region);
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};

    use super::*;

    struct FakePart {
        bytes: u64,
        registered_units: AtomicU32,
        drops: Arc<AtomicUsize>,
    }

    impl Drop for FakePart {
        fn drop(&mut self) {
            self.drops.fetch_add(1, Ordering::AcqRel);
        }
    }

    impl RegisteredUnits for FakePart {
        fn register_units(&self, _background: &Background, units: u32) -> Result<()> {
            self.registered_units.fetch_max(units, Ordering::AcqRel);
            Ok(())
        }
    }

    /// A process grows a host region by registering every part of it that it maps before the
    /// server makes the new units active: once the region grows, every unit a scheduler can be
    /// handed lies in a registered segment of each of those parts, and the parts of other
    /// regions and deployments keep their registrations.
    #[test]
    fn a_region_grows_only_over_units_every_mapped_part_registered() {
        platform::background::run(platform::Admission::Immediate, |background| {
            let cache = HostPartCache::<FakePart>::default();
            let drops = Arc::new(AtomicUsize::new(0));
            let map = |deployment: &str, region: &str, part: u32, registered: u32| {
                cache
                    .get_or_map(
                        (Some(deployment.to_owned()), region.to_owned(), part),
                        |_| panic!("each part is mapped once"),
                        || {
                            Ok(FakePart {
                                bytes: 4096,
                                registered_units: AtomicU32::new(registered),
                                drops: Arc::clone(&drops),
                            })
                        },
                    )
                    .unwrap()
            };
            let grown = [
                map("dep", "host kv 0", 0, 608),
                map("dep", "host kv 0", 1, 608),
            ];
            let other_region = map("dep", "host kv 1", 0, 608);
            let other_deployment = map("other", "host kv 0", 0, 608);

            // The server's region holds 608 active units; the process asks it for 1392 only
            // after registering them, and the server then makes them active.
            let registered = cache
                .register_region(background, (Some("dep"), "host kv 0"), 1392)
                .unwrap();
            assert_eq!(registered, 2);
            let active = 1392;

            for unit in 0..active {
                for part in &grown {
                    assert!(
                        unit < part.registered_units.load(Ordering::Acquire),
                        "unit {unit} is active in a segment the part has not registered"
                    );
                }
            }
            assert_eq!(other_region.registered_units.load(Ordering::Acquire), 608);
            assert_eq!(
                other_deployment.registered_units.load(Ordering::Acquire),
                608
            );

            // A region this process maps no part of grows without registering anything here:
            // its parts are mapped, and registered, once the region is attached.
            assert_eq!(
                cache
                    .register_region(background, (Some("dep"), "host kv 2"), 64)
                    .unwrap(),
                0
            );
        });
    }

    #[test]
    fn shared_host_part_cache_maps_once_across_epochs_grows_and_drops_on_last_detach() {
        let cache = HostPartCache::<FakePart>::default();
        let map_calls = AtomicUsize::new(0);
        let drops = Arc::new(AtomicUsize::new(0));
        let key = (Some("dep-a".to_owned()), "host kv 0 abc".to_owned(), 0);

        // Epoch 1 maps the region with `active_units = 608`.
        let epoch1 = cache
            .get_or_map(
                key.clone(),
                |_| panic!("first epoch must miss cache"),
                || {
                    map_calls.fetch_add(1, Ordering::AcqRel);
                    Ok(FakePart {
                        bytes: 1_310_720,
                        registered_units: AtomicU32::new(608),
                        drops: Arc::clone(&drops),
                    })
                },
            )
            .expect("epoch 1 maps");
        assert_eq!(map_calls.load(Ordering::Acquire), 1);

        // Co-resident Epoch 2 reuses the exact same `Arc` with ZERO duplicate map/register and
        // grows its registered prefix from 608 -> 1392.
        let epoch2 = cache
            .get_or_map(
                key.clone(),
                |held| {
                    assert_eq!(held.bytes, 1_310_720);
                    held.registered_units.fetch_max(1_392, Ordering::AcqRel);
                    Ok(())
                },
                || panic!("co-resident epoch must reuse live portable mapping"),
            )
            .expect("epoch 2 reuses");
        assert!(Arc::ptr_eq(&epoch1, &epoch2));
        assert_eq!(map_calls.load(Ordering::Acquire), 1);
        assert_eq!(epoch1.registered_units.load(Ordering::Acquire), 1_392);

        // Epoch 1 detaches and prunes while Epoch 2 is still live: part must NOT drop and the
        // shared slot stays live so Epoch 3 still reuses it with zero re-registration.
        drop(epoch1);
        cache.prune_key(&key);
        cache.prune_region(Some("dep-a"), "host kv 0 abc");
        assert_eq!(drops.load(Ordering::Acquire), 0);

        let epoch3 = cache
            .get_or_map(
                key.clone(),
                |_| Ok(()),
                || panic!("epoch 3 must still reuse while epoch 2 holds part"),
            )
            .expect("epoch 3 reuses");
        assert!(Arc::ptr_eq(&epoch2, &epoch3));
        assert_eq!(map_calls.load(Ordering::Acquire), 1);

        // Different deployment with the same region name stays isolated.
        let other_dep_key = (Some("dep-b".to_owned()), "host kv 0 abc".to_owned(), 0);
        let other_dep = cache
            .get_or_map(
                other_dep_key.clone(),
                |_| panic!("distinct deployment must not alias"),
                || {
                    map_calls.fetch_add(1, Ordering::AcqRel);
                    Ok(FakePart {
                        bytes: 1_310_720,
                        registered_units: AtomicU32::new(64),
                        drops: Arc::clone(&drops),
                    })
                },
            )
            .expect("dep-b maps independently");
        assert!(!Arc::ptr_eq(&epoch2, &other_dep));
        assert_eq!(map_calls.load(Ordering::Acquire), 2);

        // Last epochs of `dep-a` detach -> `FakePart` drops immediately and slot prunes cleanly.
        drop(epoch2);
        drop(epoch3);
        assert_eq!(drops.load(Ordering::Acquire), 1);
        cache.prune_region(Some("dep-a"), "host kv 0 abc");
        assert_eq!(service::lock(&cache.parts).len(), 1);

        drop(other_dep);
        assert_eq!(drops.load(Ordering::Acquire), 2);
        cache.prune_key(&other_dep_key);
        assert!(service::lock(&cache.parts).is_empty());
    }

    #[test]
    fn epoch_context_shares_one_host_parts_registry_across_co_resident_epochs() {
        use crate::process::control::host::EpochContext;

        let shared = Arc::new(HostParts::default());
        let mut epoch_a = EpochContext::default();
        epoch_a.host_parts = Some(Arc::clone(&shared));
        epoch_a.epoch_key = Some(("dep".to_owned(), 1, 10));

        let mut epoch_b = EpochContext::default();
        epoch_b.host_parts = Some(Arc::clone(&shared));
        epoch_b.epoch_key = Some(("dep".to_owned(), 1, 11));

        let got_a = {
            let _guard = epoch_a.enter();
            EpochContext::current().shared_host_parts()
        };
        let got_b = {
            let _guard = epoch_b.enter();
            EpochContext::current().shared_host_parts()
        };
        assert!(Arc::ptr_eq(&shared, &got_a));
        assert!(Arc::ptr_eq(&got_a, &got_b));

        // Outside any hosted `Process`, `shared_host_parts()` allocates a standalone registry.
        let standalone_1 = EpochContext::default().shared_host_parts();
        let standalone_2 = EpochContext::default().shared_host_parts();
        assert!(!Arc::ptr_eq(&standalone_1, &standalone_2));
    }

    /// Regression for `#2311` P1: `prune_key` and `prune_region` must never evict a slot while an
    /// in-flight `get_or_map` caller already holds a cloned `Arc<Mutex<Weak<T>>>` before acquiring
    /// the slot mutex (`Arc::strong_count(slot) > 1`), preventing detached orphan slots and
    /// duplicate concurrent host mappings across sibling DP ranks or co-resident epochs.
    #[test]
    fn host_part_cache_prune_never_detaches_in_flight_slot_under_concurrent_get_or_map() {
        let cache = Arc::new(HostPartCache::<FakePart>::default());
        let drops = Arc::new(AtomicUsize::new(0));
        let key = (Some("dep-race".to_owned()), "host kv 1 race".to_owned(), 0);

        // 1. Deterministic TOCTOU window: old epoch drops its last `Arc<FakePart>` leaving an
        //    unlocked dead slot (`weak.strong_count() == 0`), a new caller clones the slot `Arc`
        //    from `self.parts` before locking it (`Arc::strong_count == 2`), and the old epoch
        //    invokes `prune_key` + `prune_region`.
        let initial = cache
            .get_or_map(
                key.clone(),
                |_| panic!("first call must miss"),
                || {
                    Ok(FakePart {
                        bytes: 4096,
                        registered_units: AtomicU32::new(8),
                        drops: Arc::clone(&drops),
                    })
                },
            )
            .expect("initial map");
        drop(initial);
        assert_eq!(drops.load(Ordering::Acquire), 1);

        let in_flight_slot = Arc::clone(
            service::lock(&cache.parts)
                .get(&key)
                .expect("slot present before prune"),
        );
        assert_eq!(Arc::strong_count(&in_flight_slot), 2);
        cache.prune_key(&key);
        cache.prune_region(Some("dep-race"), "host kv 1 race");
        let retained_slot = Arc::clone(
            service::lock(&cache.parts)
                .get(&key)
                .expect("prune must not detach slot held by an in-flight get_or_map caller"),
        );
        assert!(Arc::ptr_eq(&in_flight_slot, &retained_slot));
        drop(retained_slot);

        // Completing the in-flight caller's miss inside `in_flight_slot` publishes into the live
        // table entry so a sibling rank hits the exact same `Arc<FakePart>`.
        let remapped = {
            let mut guard = service::lock(&in_flight_slot);
            assert!(guard.upgrade().is_none());
            let fresh = Arc::new(FakePart {
                bytes: 4096,
                registered_units: AtomicU32::new(16),
                drops: Arc::clone(&drops),
            });
            *guard = Arc::downgrade(&fresh);
            fresh
        };
        drop(in_flight_slot);

        let sibling = cache
            .get_or_map(
                key.clone(),
                |held| {
                    assert_eq!(held.registered_units.load(Ordering::Acquire), 16);
                    Ok(())
                },
                || panic!("sibling rank must reuse non-detached slot without duplicate map"),
            )
            .expect("sibling reuses remapped part");
        assert!(Arc::ptr_eq(&remapped, &sibling));

        // Dropping both strong handles and pruning now removes the unshared dead slot cleanly.
        drop(remapped);
        drop(sibling);
        assert_eq!(drops.load(Ordering::Acquire), 2);
        cache.prune_region(Some("dep-race"), "host kv 1 race");
        assert!(service::lock(&cache.parts).is_empty());

        // 2. Multi-threaded contention: 4 sibling mapper threads race against 2 pruner threads
        //    across 100 rounds; every mapper in a round must observe the exact same live `Arc`
        //    instance (single active mapping per key at all times).
        let live_instances = Arc::new(AtomicUsize::new(0));
        let max_concurrent_live = Arc::new(AtomicUsize::new(0));
        struct TrackedPart {
            live: Arc<AtomicUsize>,
        }
        impl Drop for TrackedPart {
            fn drop(&mut self) {
                self.live.fetch_sub(1, Ordering::AcqRel);
            }
        }
        let race_cache = Arc::new(HostPartCache::<TrackedPart>::default());
        for _ in 0..100 {
            let barrier = Arc::new(std::sync::Barrier::new(6));
            let results: Vec<Arc<TrackedPart>> = std::thread::scope(|scope| {
                let mut mappers = Vec::new();
                for _ in 0..4 {
                    let cache = Arc::clone(&race_cache);
                    let key = key.clone();
                    let barrier = Arc::clone(&barrier);
                    let live = Arc::clone(&live_instances);
                    let max_live = Arc::clone(&max_concurrent_live);
                    mappers.push(scope.spawn(move || {
                        barrier.wait();
                        cache
                            .get_or_map(
                                key,
                                |_| Ok(()),
                                || {
                                    let now = live.fetch_add(1, Ordering::AcqRel) + 1;
                                    max_live.fetch_max(now, Ordering::AcqRel);
                                    Ok(TrackedPart { live })
                                },
                            )
                            .expect("concurrent get_or_map succeeds")
                    }));
                }
                let mut pruners = Vec::new();
                for idx in 0..2 {
                    let cache = Arc::clone(&race_cache);
                    let key = key.clone();
                    let barrier = Arc::clone(&barrier);
                    pruners.push(scope.spawn(move || {
                        barrier.wait();
                        if idx == 0 {
                            cache.prune_key(&key);
                        } else {
                            cache.prune_region(Some("dep-race"), "host kv 1 race");
                        }
                    }));
                }
                for handle in pruners {
                    handle.join().expect("pruner thread succeeds");
                }
                mappers
                    .into_iter()
                    .map(|handle| handle.join().expect("mapper thread succeeds"))
                    .collect()
            });
            for other in &results[1..] {
                assert!(
                    Arc::ptr_eq(&results[0], other),
                    "all concurrent sibling mappers must share one live mapping instance"
                );
            }
            drop(results);
            race_cache.prune_key(&key);
        }
        assert_eq!(live_instances.load(Ordering::Acquire), 0);
        assert_eq!(
            max_concurrent_live.load(Ordering::Acquire),
            1,
            "at most one live mapping may ever coexist per key"
        );
        assert!(service::lock(&race_cache.parts).is_empty());
    }

    /// `host_registration_segment_target` uses the explicit runtime's coarse `slab_bytes` (so
    /// switch-time host teardown never multiplies fixed-cost `cuMemHostUnregister` MMU shootdowns
    /// across hundreds of tiny 2 MiB segments) and ignores ambient thread-local `EpochContext`
    /// runtimes when `runtime` is `None`.
    #[test]
    fn host_registration_segment_target_uses_explicit_runtime_slab_bytes_and_ignores_tls() {
        platform::background::run(platform::Admission::Immediate, |background| {
            use platform::runtime::{DeviceKind, DeviceRuntime, MockRuntime, RuntimeConfig};

            use crate::process::control::host::EpochContext;

            let explicit_rt: Arc<dyn DeviceRuntime> = Arc::new(
                MockRuntime::open_with_capacity(
                    background,
                    DeviceKind::Cpu,
                    &RuntimeConfig {
                        devices: vec![DeviceId(0)],
                        slab_bytes: Some(256 << 20),
                        preallocate_bytes: Vec::new(),
                    },
                    1 << 30,
                    2 << 20,
                )
                .expect("open mock runtime"),
            );
            let mut tls_ctx = EpochContext::default();
            tls_ctx.runtime = Some(Arc::clone(&explicit_rt));

            let _guard = tls_ctx.enter();
            assert_eq!(
                host_registration_segment_target(background, DeviceId(0), Some(&*explicit_rt)),
                256 << 20,
                "explicit runtime must supply coarse slab_bytes to bound cuMemHostUnregister count"
            );
            let without_runtime = host_registration_segment_target(background, DeviceId(0), None);
            assert!(without_runtime >= os_page_size());
            assert_ne!(
                without_runtime,
                256 << 20,
                "absent explicit runtime must not read thread-local EpochContext"
            );
        });
    }

    /// `HostPartCache::get_or_map` drops its per-slot mutex before invoking `on_hit`, so slow
    /// CUDA segment registration never stalls concurrent `register_region` or sibling `get_or_map`
    /// lookups on the same key.
    #[test]
    fn get_or_map_runs_on_hit_outside_slot_mutex_so_register_region_never_blocks() {
        use std::sync::Barrier;

        platform::background::run(platform::Admission::Immediate, |background| {
            let cache = Arc::new(HostPartCache::<FakePart>::default());
            let drops = Arc::new(AtomicUsize::new(0));
            let key = (Some("dep".to_owned()), "host kv 0".to_owned(), 0);
            let initial = cache
                .get_or_map(
                    key.clone(),
                    |_| panic!("initial insert must miss"),
                    || {
                        Ok(FakePart {
                            bytes: 4096,
                            registered_units: AtomicU32::new(16),
                            drops: Arc::clone(&drops),
                        })
                    },
                )
                .expect("initial map");

            let entered_hit = Arc::new(Barrier::new(2));
            let release_hit = Arc::new(Barrier::new(2));

            let cache_hit = Arc::clone(&cache);
            let key_hit = key.clone();
            let entered_clone = Arc::clone(&entered_hit);
            let release_clone = Arc::clone(&release_hit);
            let hit_thread = std::thread::spawn(move || {
                cache_hit
                    .get_or_map(
                        key_hit,
                        |_| {
                            entered_clone.wait();
                            release_clone.wait();
                            Ok(())
                        },
                        || panic!("live key must hit"),
                    )
                    .expect("hit succeeds")
            });

            // Wait until `hit_thread` is inside `on_hit`, then verify `register_region` acquires
            // the slot mutex and completes without deadlocking behind `on_hit`.
            entered_hit.wait();
            let registered = cache
                .register_region(background, (Some("dep"), "host kv 0"), 128)
                .expect("register_region must not block behind on_hit");
            assert_eq!(registered, 1);
            assert_eq!(initial.registered_units.load(Ordering::Acquire), 128);

            release_hit.wait();
            let hit_part = hit_thread.join().expect("hit thread finishes");
            assert!(Arc::ptr_eq(&initial, &hit_part));
        });
    }
}
