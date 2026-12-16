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
use std::os::fd::{AsRawFd as _, OwnedFd};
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

/// OS file identity `(st_dev, st_ino)` of a host region `memfd` returned by the Storage Server.
///
/// Verified via `fstat` before reusing any retained [`HostPart`] across epoch boundaries so a
/// retired, replaced, or recreated host shared-memory segment is never aliased with a stale
/// pinned mapping.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct FileIdentity {
    dev: libc::dev_t,
    ino: libc::ino_t,
}

/// Reads the OS `(st_dev, st_ino)` identity of an open file descriptor via `fstat(2)`.
fn file_identity(fd: &OwnedFd) -> Result<FileIdentity> {
    let mut stat = std::mem::MaybeUninit::<libc::stat>::zeroed();
    // SAFETY: `fd.as_raw_fd()` is a live descriptor owned by `fd`, and `stat` is valid writable
    // storage for `libc::fstat`.
    let rc = unsafe { libc::fstat(fd.as_raw_fd(), stat.as_mut_ptr()) };
    if rc != 0 {
        return Err(Error::transport_source(
            "reading OS file identity of a host region descriptor",
            std::io::Error::last_os_error(),
        ));
    }
    // SAFETY: `libc::fstat` returned 0 and initialized `stat`.
    let stat = unsafe { stat.assume_init() };
    Ok(FileIdentity {
        dev: stat.st_dev,
        ino: stat.st_ino,
    })
}

/// Balances host registration segment size between two hardware bounds (zero magic constants):
/// - Lower bound `granularity`: CUDA VMM [`DeviceAllocation::granularity`] (2 MiB on
///   Hopper/Blackwell), or [`os_page_size`] without a CUDA device. Using `granularity` alone
///   multiplies fixed-cost `cuMemHostUnregister` MMU shootdowns across hundreds of segments.
/// - Upper bound `slab_bytes`: resident [`platform::runtime::SlabPool::slab_bytes`] (~256 MiB on
///   GB200). Using `slab_bytes` alone holds `driver_gate` across a single `cuMemHostRegister_v2`
///   call for 40–125 ms and stalls concurrent `collective_submit`.
///
/// Their geometric mean `sqrt(granularity * slab_bytes)` rounded up to a power-of-two multiple of
/// `granularity` (clamped to `[granularity, slab_bytes]`) minimizes the product of per-call
/// `driver_gate` registration latency (`O(C)`) and teardown shootdown count (`O(1/C)`): on GB200
/// (`2 MiB` / `256 MiB`) it yields `32 MiB` (8× shorter `driver_gate` hold than 256 MiB and 16×
/// fewer unregisters than 2 MiB).
fn balanced_host_segment_target(granularity: u64, slab_bytes: u64) -> u64 {
    let gran = granularity.max(1);
    if slab_bytes <= gran {
        return gran;
    }
    let ratio = slab_bytes / gran;
    let root = ratio.isqrt();
    let ceil_root = if root.saturating_mul(root) < ratio {
        root.saturating_add(1)
    } else {
        root.max(1)
    };
    let multiple = ceil_root.checked_next_power_of_two().unwrap_or(1).max(1);
    gran.saturating_mul(multiple).min(slab_bytes)
}

/// Resolves the hardware-derived physical segment target in bytes for incremental host-part
/// registration (`cuMemHostRegister_v2` / `cuMemHostUnregister`) on `device`:
/// 1. When `runtime` supplies [`platform::runtime::SlabPool::slab_bytes`], returns
///    [`balanced_host_segment_target`] between hardware granularity
///    ([`DeviceAllocation::granularity`] or [`os_page_size`]) and `slab_bytes`;
/// 2. Otherwise returns [`DeviceAllocation::granularity`] on `device` (or [`os_page_size`]).
fn host_registration_segment_target(
    background: &Background,
    device: DeviceId,
    runtime: Option<&dyn DeviceRuntime>,
) -> u64 {
    let granularity = DeviceAllocation::granularity(background, device)
        .ok()
        .filter(|&g| g > 0)
        .map_or_else(os_page_size, |g| g as u64);
    if let Some(runtime) = runtime
        && let Ok(slab_bytes) = runtime.slab_pool().slab_bytes(background, device)
        && slab_bytes > 0
    {
        return balanced_host_segment_target(granularity, slab_bytes as u64);
    }
    granularity
}

/// The rank's part of one host region, mapped into the rank and registered with its device.
pub(crate) struct HostPart {
    /// The region's name in the session's layout, which errors name.
    region: String,
    storage: Arc<Storage>,
    /// OS `(st_dev, st_ino)` identity of the mapped `memfd` backing `storage`.
    identity: FileIdentity,
    /// How many units the part holds (`limit_units`).
    units: u32,
    /// The bytes of one unit of the part.
    bytes: u64,
}

impl HostPart {
    /// Whether this mapped part backs the exact same OS `memfd` inode, unit capacity, and unit
    /// byte length.
    fn matches_backing(&self, identity: FileIdentity, units: u32, bytes: u64) -> bool {
        self.identity == identity && self.units == units && self.bytes == bytes
    }

    /// Maps an already-fetched sparse `memfd` descriptor backing part `part` of host region
    /// `region` without registering any segments yet (`active_units = 0`), allowing
    /// [`HostPartCache::get_or_map`] to publish the shared [`Arc<HostPart>`] and drop the slot
    /// mutex before running `cuMemHostRegister_v2`.
    fn map_unregistered_from_fd(
        background: &Background,
        runtime: Option<&dyn DeviceRuntime>,
        device: DeviceId,
        region: &str,
        (units, bytes, descriptor, identity): (u32, u64, OwnedFd, FileIdentity),
    ) -> Result<Self> {
        if units == 0 {
            return Err(Error::Resource(
                "the rank's part of a host region holds no unit",
            ));
        }

        let segment_target = host_registration_segment_target(background, device, runtime);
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
            identity,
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
        self.ensure_registered_units_guarded(background, active_units, 0, &|| false)
    }

    /// Incrementally registers host segments covering `0..active_units` while enforcing a
    /// per-segment host memory reserve floor (`min_available_bytes`) and aborting immediately if
    /// `should_abort()` becomes true, yielding every `cuMemHostRegister_v2` call via
    /// [`Background::with_step_slack`].
    pub(crate) fn ensure_registered_units_guarded(
        &self,
        background: &Background,
        active_units: u32,
        min_available_bytes: u64,
        should_abort: &dyn Fn() -> bool,
    ) -> Result<()> {
        let clamped = active_units.min(self.units);
        background.with_step_slack(|slack_bg| {
            self.storage.ensure_host_units_guarded(
                slack_bg,
                clamped,
                min_available_bytes,
                should_abort,
            )
        })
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

/// Outcome of resolving a cache miss or idle retained slot in [`HostPartCache`].
enum ResolveOutcome<T> {
    /// Verified that the previously retained [`Arc<T>`] still backs the exact same OS `memfd`
    /// inode and layout: reuse it directly with zero `mmap` or `cuMemHostRegister_v2`.
    Reuse(Arc<T>),
    /// Mapped a fresh backing part (the previous retained entry, if any, is dropped immediately
    /// outside the slot mutex).
    Fresh(T),
}

/// One part's slot in [`HostPartCache`]: tracks both the live [`Weak`] handle for active ranks
/// and an optional strong [`Arc`] retained across epoch boundaries while the Storage Server keeps
/// the backing `memfd` alive.
///
/// Co-resident live ranks hit the fast path (`has_external_owner() == true`) with zero IPC. When
/// no external rank holds the part (`has_external_owner() == false`), the next caller verifies
/// the Storage Server's current `memfd` `(st_dev, st_ino)` against `retained` before reusing it,
/// immediately dropping and unregistering any replaced mapping. Calling `evict_region` (when the
/// Storage Server retires a region) or `evict_deployment` (when a deployment's last epoch exits)
/// clears `retained` immediately.
struct SlotState<T> {
    live: Weak<T>,
    retained: Option<Arc<T>>,
}

impl<T> Default for SlotState<T> {
    fn default() -> Self {
        Self {
            live: Weak::new(),
            retained: None,
        }
    }
}

impl<T> SlotState<T> {
    /// Upgrades `live` ONLY when at least one external caller (rank/epoch) currently holds an
    /// [`Arc<T>`] beyond `self.retained`.
    fn upgrade_external(&self) -> Option<Arc<T>> {
        let held = self.live.upgrade()?;
        let retained_refs = usize::from(
            self.retained
                .as_ref()
                .is_some_and(|retained| Arc::ptr_eq(retained, &held)),
        );
        // `held` adds +1 to `strong_count`; an external owner exists iff count > retained_refs + 1.
        (Arc::strong_count(&held) > retained_refs + 1).then_some(held)
    }

    fn is_dead(&self) -> bool {
        self.retained.is_none() && self.live.strong_count() == 0
    }
}

type CacheSlot<T> = Arc<Mutex<SlotState<T>>>;

/// Generic shared cache backing [`HostParts`] (also exercised directly by pure-CPU unit tests
/// without a CUDA driver or Storage Server).
struct HostPartCache<T> {
    parts: Mutex<BTreeMap<PartKey, CacheSlot<T>>>,
}

impl<T> Default for HostPartCache<T> {
    fn default() -> Self {
        Self {
            parts: Mutex::new(BTreeMap::new()),
        }
    }
}

impl<T> HostPartCache<T> {
    /// Looks up `key`, returning a co-resident live mapping immediately (running `on_hit` strictly
    /// outside the slot mutex) or resolving an idle retained / unmapped slot via `resolve`.
    ///
    /// When `retain` is `true`, newly mapped parts are retained strongly in `slot.retained` until
    /// replaced by a mismatched OS inode or explicitly evicted by [`Self::evict_region`] /
    /// [`Self::evict_deployment`]. Any replaced stale [`Arc<T>`] is dropped strictly outside all
    /// cache mutexes.
    fn get_or_resolve(
        &self,
        key: PartKey,
        retain: bool,
        on_hit: impl FnOnce(&Arc<T>) -> Result<()>,
        resolve: impl FnOnce(Option<&Arc<T>>) -> Result<ResolveOutcome<T>>,
    ) -> Result<Arc<T>> {
        let slot = {
            let mut parts = service::lock(&self.parts);
            Arc::clone(parts.entry(key).or_default())
        };

        // Hold the per-slot mutex strictly across weak upgrade / inode verification / lightweight
        // `mmap` publication and drop it BEFORE running `on_hit`, stale drop, or caller-side CUDA
        // segment registration so sibling ranks and `register_region` never contend behind
        // `cuMemHostRegister_v2`.
        let mut stale_to_drop: Option<Arc<T>> = None;
        let lookup = {
            let mut guard = service::lock(&slot);
            if let Some(held) = guard.upgrade_external() {
                Ok(held)
            } else {
                match resolve(guard.retained.as_ref())? {
                    ResolveOutcome::Reuse(held) => {
                        guard.live = Arc::downgrade(&held);
                        if retain {
                            guard.retained = Some(Arc::clone(&held));
                        }
                        Ok(held)
                    }
                    ResolveOutcome::Fresh(fresh) => {
                        let held = Arc::new(fresh);
                        guard.live = Arc::downgrade(&held);
                        stale_to_drop = if retain {
                            guard.retained.replace(Arc::clone(&held))
                        } else {
                            guard.retained.take()
                        };
                        Err(held)
                    }
                }
            }
        };
        drop(stale_to_drop);
        match lookup {
            Ok(held) => {
                on_hit(&held)?;
                Ok(held)
            }
            Err(held) => Ok(held),
        }
    }

    #[cfg(test)]
    fn get_or_map(
        &self,
        key: PartKey,
        on_hit: impl FnOnce(&Arc<T>) -> Result<()>,
        on_miss: impl FnOnce() -> Result<T>,
    ) -> Result<Arc<T>> {
        self.get_or_resolve(key, false, on_hit, |_| {
            Ok(ResolveOutcome::Fresh(on_miss()?))
        })
    }

    /// Promotes `held` into `slot.retained` if `key`'s slot still points to `held` (no concurrent
    /// replacement occurred while registering). Used by two-phase callers after all sibling parts
    /// have been admitted and registered so failed/aborted bindings never leak strong retained
    /// registrations into the resident engine process.
    fn retain_part(&self, key: &PartKey, held: &Arc<T>) {
        let slot = {
            let parts = service::lock(&self.parts);
            parts.get(key).cloned()
        };
        let Some(slot) = slot else {
            return;
        };
        let stale = {
            let mut guard = service::lock(&slot);
            if guard
                .live
                .upgrade()
                .is_some_and(|live| Arc::ptr_eq(&live, held))
            {
                guard.retained.replace(Arc::clone(held))
            } else {
                None
            }
        };
        drop(stale);
    }

    /// Removes `key` from the map only if the map holds the sole [`Arc`] handle to the slot
    /// (`Arc::strong_count(slot) == 1`, guaranteeing zero in-flight `get_or_resolve` callers hold
    /// a clone about to lock it) and its slot has neither a retained strong owner nor any live
    /// external owners.
    fn prune_key(&self, key: &PartKey) {
        let mut parts = service::lock(&self.parts);
        let dead = parts.get(key).is_some_and(|slot| {
            Arc::strong_count(slot) == 1 && slot.try_lock().is_ok_and(|state| state.is_dead())
        });
        if dead {
            parts.remove(key);
        }
    }

    /// Registers units `0..units` of every actively mapped live part of `(deployment, region)`
    /// (parts held by at least one live rank/epoch in this process) and returns how many there
    /// are. Idle retained parts are intentionally skipped so registration never touches a region
    /// whose backing `memfd` has not been re-verified against `fstat`.
    fn register_region(
        &self,
        background: &Background,
        (deployment, region): (Option<&str>, &str),
        units: u32,
    ) -> Result<usize>
    where
        T: RegisteredUnits,
    {
        let slots: Vec<CacheSlot<T>> = service::lock(&self.parts)
            .iter()
            .filter(|((dep, name, _), _)| dep.as_deref() == deployment && name == region)
            .map(|(_, slot)| Arc::clone(slot))
            .collect();
        let parts: Vec<Arc<T>> = slots
            .iter()
            .filter_map(|slot| service::lock(slot).upgrade_external())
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
            !(Arc::strong_count(slot) == 1 && slot.try_lock().is_ok_and(|state| state.is_dead()))
        });
    }

    /// Drops any strong retained handles matching `predicate` outside all mutexes and prunes
    /// slots that now have zero live owners, without disturbing any active external holder.
    fn evict_matching(&self, predicate: impl Fn(&PartKey) -> bool) {
        let slots: Vec<CacheSlot<T>> = service::lock(&self.parts)
            .iter()
            .filter(|(key, _)| predicate(key))
            .map(|(_, slot)| Arc::clone(slot))
            .collect();
        let mut dropped = Vec::with_capacity(slots.len());
        for slot in &slots {
            if let Some(held) = service::lock(slot).retained.take() {
                dropped.push(held);
            }
        }
        drop(slots);
        drop(dropped);
        let mut parts = service::lock(&self.parts);
        parts.retain(|key, slot| {
            if !predicate(key) {
                return true;
            }
            !(Arc::strong_count(slot) == 1 && slot.try_lock().is_ok_and(|state| state.is_dead()))
        });
    }

    /// Evicts retained parts for `(deployment, region)` (called when the Storage Server retires
    /// the host region).
    fn evict_region(&self, deployment: Option<&str>, region: &str) {
        self.evict_matching(|(dep, name, _)| dep.as_deref() == deployment && name == region);
    }

    /// Evicts every retained part of `deployment` (called when the deployment's last epoch in
    /// this process exits).
    fn evict_deployment(&self, deployment: &str) {
        self.evict_matching(|(dep, _, _)| dep.as_deref() == Some(deployment));
    }
}

/// The parts of host regions one process maps, keyed by `(deployment, region, part)`, each mapped
/// and portably registered once across all co-resident epochs and ranks (module documentation).
///
/// Ownership is explicit (held by [`crate::process::control::host::Process`], never a
/// process-global static or TLS lookup). Co-resident epochs share live mappings with zero IPC,
/// and cross-epoch reuse verifies the Storage Server `memfd`'s OS `(st_dev, st_ino)` identity
/// before reusing a retained [`HostPart`], immediately dropping and unregistering replaced,
/// retired, or deployment-exited mappings.
#[derive(Default)]
pub(crate) struct HostParts {
    cache: HostPartCache<HostPart>,
}

impl HostParts {
    /// Phase 1 of two-phase host-part binding: acquires the part's sparse `memfd` from the
    /// Storage Server (checking server-side host admission), verifies OS `(st_dev, st_ino)`
    /// against any live or retained mapping, and maps the sparse address range with
    /// `active_units = 0` (**zero pages faulted, zero `cuMemHostRegister_v2` calls**).
    ///
    /// Does NOT insert a freshly mapped part into `slot.retained`; callers MUST invoke
    /// [`Self::retain`] only after all sibling ranks' Phase 1 admissions and Phase 2
    /// registrations succeed, so a failed or cancelled epoch leaks zero retained pinned mappings
    /// into the resident process.
    pub(crate) fn map_unregistered(
        &self,
        background: &Background,
        client: &StorageClient,
        device: DeviceId,
        (region, part): (&str, u32),
        bytes: u64,
        numa_node: Option<u32>,
    ) -> Result<Arc<HostPart>> {
        let key = (
            Some(client.deployment().to_owned()),
            region.to_owned(),
            part,
        );
        let mut mapped_fresh = false;
        let mut reused_retained = false;
        let held = self.cache.get_or_resolve(
            key,
            false,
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
            |retained| {
                let (units, descriptor) = client.host_part(region, part, bytes, numa_node)?;
                let identity = file_identity(&descriptor)?;
                if let Some(cached) = retained
                    && cached.matches_backing(identity, units, bytes)
                {
                    reused_retained = true;
                    return Ok(ResolveOutcome::Reuse(Arc::clone(cached)));
                }
                mapped_fresh = true;
                let fresh = HostPart::map_unregistered_from_fd(
                    background,
                    client.runtime().map(|r| r.as_ref()),
                    device,
                    region,
                    (units, bytes, descriptor, identity),
                )?;
                Ok(ResolveOutcome::Fresh(fresh))
            },
        )?;
        if mapped_fresh {
            tracing::info!(
                region,
                limit_units = held.units,
                bytes,
                numa_node,
                "mapped the rank's part of a host region (unregistered)"
            );
        } else if reused_retained {
            tracing::info!(
                region,
                limit_units = held.units,
                bytes,
                "reused retained host region part after verifying OS memfd identity"
            );
        }
        Ok(held)
    }

    /// Commits `held` into strong cross-epoch retention once admission and CUDA registration
    /// succeed for all local parts of the binding.
    pub(crate) fn retain(
        &self,
        deployment: Option<&str>,
        region: &str,
        part: u32,
        held: &Arc<HostPart>,
    ) {
        let key = (deployment.map(str::to_owned), region.to_owned(), part);
        self.cache.retain_part(&key, held);
    }

    /// The process's mapping of part `part` of host region `region`, `bytes` of every unit,
    /// mapped through `client` and registered with `device` when no live or verified same-inode
    /// retained mapping exists. When already live or same-inode retained, ensures segments up to
    /// `active_units` are registered without re-mapping or re-registering existing segments.
    ///
    /// Retains a freshly mapped part only after registration succeeds, pruning dead slots on
    /// error so failed registrations never leak pinned host memory in the resident process.
    ///
    /// # Errors
    ///
    /// A part the process mapped with other bytes of a unit, or mapping/registration errors.
    pub(crate) fn map(
        &self,
        background: &Background,
        client: &StorageClient,
        device: DeviceId,
        (region, part): (&str, u32),
        (bytes, active_units): (u64, Option<u32>),
        numa_node: Option<u32>,
    ) -> Result<Arc<HostPart>> {
        let held =
            self.map_unregistered(background, client, device, (region, part), bytes, numa_node)?;
        let initial_active = active_units.unwrap_or(held.units).min(held.units);
        let reserve = client.host_storage().map(|host| host.reserve).unwrap_or(0);
        if let Err(err) =
            held.ensure_registered_units_guarded(background, initial_active, reserve, &|| false)
        {
            drop(held);
            self.prune(Some(client.deployment()), region, part);
            return Err(err);
        }
        self.retain(Some(client.deployment()), region, part, &held);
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

    /// Prunes the cached slot for `(deployment, region, part)` once no rank or retained entry
    /// holds an [`Arc<HostPart>`] for it.
    pub(crate) fn prune(&self, deployment: Option<&str>, region: &str, part: u32) {
        let key = (deployment.map(str::to_owned), region.to_owned(), part);
        self.cache.prune_key(&key);
    }

    /// Prunes every dead cached slot belonging to temporary host `region` in `deployment` without
    /// disturbing any sibling epoch or retained entry that still holds an [`Arc<HostPart>`].
    pub(crate) fn prune_region(&self, deployment: Option<&str>, region: &str) {
        self.cache.prune_region(deployment, region);
    }

    /// Evicts any retained host part for `(deployment, region)` once the Storage Server has
    /// retired the region so retired `memfd` mappings are unregistered and unmapped immediately.
    pub(crate) fn evict_region(&self, deployment: Option<&str>, region: &str) {
        self.cache.evict_region(deployment, region);
    }

    /// Evicts every retained host part of `deployment` once its last epoch in this process exits.
    pub(crate) fn evict_deployment(&self, deployment: &str) {
        self.cache.evict_deployment(deployment);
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
            assert!(guard.live.upgrade().is_none());
            let fresh = Arc::new(FakePart {
                bytes: 4096,
                registered_units: AtomicU32::new(16),
                drops: Arc::clone(&drops),
            });
            guard.live = Arc::downgrade(&fresh);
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

    /// `host_registration_segment_target` derives a balanced geometric-mean target between the
    /// hardware granularity lower bound (`DeviceAllocation::granularity` or `os_page_size`) and
    /// the explicit runtime's `slab_bytes` upper bound—minimizing both per-call `driver_gate`
    /// hold during `cuMemHostRegister_v2` and shootdown count during `cuMemHostUnregister`—while
    /// ignoring ambient thread-local `EpochContext` runtimes when `runtime` is `None`.
    #[test]
    fn host_registration_segment_target_balances_granularity_and_slab_bytes_and_ignores_tls() {
        // Pure hardware-bound geometric mean verification (zero magic constants):
        // GB200 (2 MiB / 256 MiB) -> 32 MiB; H100 (2 MiB / 128 MiB) -> 16 MiB;
        // 512 MiB slab (2 MiB / 512 MiB) -> 32 MiB; degenerate slab <= gran -> gran.
        assert_eq!(balanced_host_segment_target(2 << 20, 256 << 20), 32 << 20);
        assert_eq!(balanced_host_segment_target(2 << 20, 128 << 20), 16 << 20);
        assert_eq!(balanced_host_segment_target(2 << 20, 512 << 20), 32 << 20);
        assert_eq!(balanced_host_segment_target(2 << 20, 2 << 20), 2 << 20);
        assert_eq!(balanced_host_segment_target(2 << 20, 1 << 20), 2 << 20);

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
            let without_runtime = host_registration_segment_target(background, DeviceId(0), None);
            assert!(without_runtime >= os_page_size());
            let with_runtime =
                host_registration_segment_target(background, DeviceId(0), Some(&*explicit_rt));
            assert_eq!(
                with_runtime,
                balanced_host_segment_target(without_runtime, 256 << 20),
                "explicit runtime must balance hardware granularity against slab_bytes"
            );
            assert!(with_runtime > without_runtime && with_runtime < (256 << 20));
        });
    }

    /// Verifies the `#1543` memory-lifecycle hard invariant on [`HostPartCache`]:
    /// 1. Retained parts reuse across sequential epochs when OS `(st_dev, st_ino)` matches.
    /// 2. When the Storage Server replaces the backing `memfd` (new `(st_dev, st_ino)`), the stale
    ///    retained part drops immediately (`cuMemHostUnregister`) and is replaced cleanly.
    /// 3. `evict_region` (on `detach_host -> retired == true`) and `evict_deployment` (on last
    ///    epoch exit) drop retained mappings immediately without disturbing active live holders
    ///    or other deployments, and `register_region` skips unverified idle retained parts.
    #[test]
    fn retained_host_part_verifies_os_inode_and_evicts_on_replace_retire_or_deployment_exit() {
        struct InodePart {
            identity: FileIdentity,
            registered_units: AtomicU32,
            drops: Arc<AtomicUsize>,
        }
        impl Drop for InodePart {
            fn drop(&mut self) {
                self.drops.fetch_add(1, Ordering::AcqRel);
            }
        }
        impl RegisteredUnits for InodePart {
            fn register_units(&self, _background: &Background, units: u32) -> Result<()> {
                self.registered_units.fetch_max(units, Ordering::AcqRel);
                Ok(())
            }
        }

        platform::background::run(platform::Admission::Immediate, |background| {
            let cache = HostPartCache::<InodePart>::default();
            let drops = Arc::new(AtomicUsize::new(0));
            let key = (Some("dep-a".to_owned()), "host kv 0".to_owned(), 0);
            let id1 = FileIdentity { dev: 7, ino: 1001 };
            let id2 = FileIdentity { dev: 7, ino: 1002 };

            // Epoch 1 maps `id1` and retains it after Epoch 1 detaches.
            let epoch1 = cache
                .get_or_resolve(
                    key.clone(),
                    true,
                    |_| panic!("first epoch misses"),
                    |retained| {
                        assert!(retained.is_none());
                        Ok(ResolveOutcome::Fresh(InodePart {
                            identity: id1,
                            registered_units: AtomicU32::new(32),
                            drops: Arc::clone(&drops),
                        }))
                    },
                )
                .expect("epoch 1 maps");
            let epoch1_ptr = Arc::as_ptr(&epoch1);
            drop(epoch1);
            assert_eq!(
                drops.load(Ordering::Acquire),
                0,
                "retained part survives epoch boundary until evicted or replaced"
            );

            // Idle retained part must NOT be registered by `register_region` before inode check.
            assert_eq!(
                cache
                    .register_region(background, (Some("dep-a"), "host kv 0"), 128)
                    .unwrap(),
                0
            );

            // Epoch 2 observes the exact same OS inode `id1`: reuses retained `Arc` with 0 drops.
            let epoch2 = cache
                .get_or_resolve(
                    key.clone(),
                    true,
                    |_| Ok(()),
                    |retained| {
                        let cached = retained.expect("retained part present");
                        assert_eq!(cached.identity, id1);
                        Ok(ResolveOutcome::Reuse(Arc::clone(cached)))
                    },
                )
                .expect("epoch 2 reuses same inode");
            assert_eq!(Arc::as_ptr(&epoch2), epoch1_ptr);
            assert_eq!(drops.load(Ordering::Acquire), 0);
            drop(epoch2);

            // Epoch 3 receives a replaced Storage Server memfd (`id2 != id1`): stale `id1` must
            // drop immediately and be replaced by `id2`.
            let epoch3 = cache
                .get_or_resolve(
                    key.clone(),
                    true,
                    |_| panic!("fresh replacement does not invoke on_hit"),
                    |retained| {
                        let cached = retained.expect("previous retained present");
                        assert_ne!(cached.identity, id2);
                        Ok(ResolveOutcome::Fresh(InodePart {
                            identity: id2,
                            registered_units: AtomicU32::new(64),
                            drops: Arc::clone(&drops),
                        }))
                    },
                )
                .expect("epoch 3 replaces stale inode");
            assert_eq!(
                drops.load(Ordering::Acquire),
                1,
                "stale retained part must drop immediately upon inode mismatch"
            );

            // `evict_region` while `epoch3` is still live clears retention without dropping the
            // live holder; dropping `epoch3` then drops `id2` immediately.
            cache.evict_region(Some("dep-a"), "host kv 0");
            assert_eq!(drops.load(Ordering::Acquire), 1);
            drop(epoch3);
            assert_eq!(drops.load(Ordering::Acquire), 2);
            cache.prune_key(&key);
            assert!(service::lock(&cache.parts).is_empty());

            // Deployment isolation + `evict_deployment` on last epoch exit.
            let key_b = (Some("dep-b".to_owned()), "host kv 0".to_owned(), 0);
            let p_a = cache
                .get_or_resolve(
                    key.clone(),
                    true,
                    |_| Ok(()),
                    |_| {
                        Ok(ResolveOutcome::Fresh(InodePart {
                            identity: id1,
                            registered_units: AtomicU32::new(8),
                            drops: Arc::clone(&drops),
                        }))
                    },
                )
                .unwrap();
            let p_b = cache
                .get_or_resolve(
                    key_b.clone(),
                    true,
                    |_| Ok(()),
                    |_| {
                        Ok(ResolveOutcome::Fresh(InodePart {
                            identity: id2,
                            registered_units: AtomicU32::new(8),
                            drops: Arc::clone(&drops),
                        }))
                    },
                )
                .unwrap();
            drop(p_a);
            drop(p_b);
            assert_eq!(drops.load(Ordering::Acquire), 2);

            cache.evict_deployment("dep-a");
            assert_eq!(
                drops.load(Ordering::Acquire),
                3,
                "exiting dep-a must drop all retained parts of dep-a immediately"
            );
            assert_eq!(service::lock(&cache.parts).len(), 1);
            cache.evict_deployment("dep-b");
            assert_eq!(drops.load(Ordering::Acquire), 4);
            assert!(service::lock(&cache.parts).is_empty());
        });
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn file_identity_distinguishes_distinct_memfds_and_matches_dups() {
        use std::os::fd::FromRawFd as _;

        let make_memfd = || {
            let name = std::ffi::CString::new("hlse-test-id").unwrap();
            // SAFETY: valid NUL-terminated name and flags.
            let raw = unsafe { libc::memfd_create(name.as_ptr(), libc::MFD_CLOEXEC) };
            assert!(raw >= 0, "memfd_create failed");
            // SAFETY: `raw` is a newly created owned fd.
            unsafe { OwnedFd::from_raw_fd(raw) }
        };
        let fd_a = make_memfd();
        let fd_a_dup = fd_a.try_clone().expect("dup fd_a");
        let fd_b = make_memfd();

        let id_a = file_identity(&fd_a).expect("fstat fd_a");
        let id_a_dup = file_identity(&fd_a_dup).expect("fstat dup");
        let id_b = file_identity(&fd_b).expect("fstat fd_b");
        assert_eq!(id_a, id_a_dup);
        assert_ne!(id_a, id_b);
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

    /// Two-phase host-part binding: an uncommitted part (`retain = false`) that fails before
    /// `retain_part` drops immediately with zero leaked retained entry, while a committed part
    /// (`retain_part`) stays retained for subsequent same-inode reuse; reusing a previously
    /// retained part with `retain = false` does NOT drop the pre-existing retention if the new
    /// caller later aborts.
    #[test]
    fn two_phase_uncommitted_part_drops_cleanly_while_committed_part_retains() {
        let cache = HostPartCache::<FakePart>::default();
        let drops = Arc::new(AtomicUsize::new(0));
        let key = (Some("dep".to_owned()), "host kv 0".to_owned(), 0);

        // Phase 1 miss with `retain = false`, followed by simulated Phase 1/2 failure -> must drop
        // immediately and leave zero retained entry.
        let aborted = cache
            .get_or_resolve(
                key.clone(),
                false,
                |_| panic!("must miss"),
                |_| {
                    Ok(ResolveOutcome::Fresh(FakePart {
                        bytes: 4096,
                        registered_units: AtomicU32::new(0),
                        drops: Arc::clone(&drops),
                    }))
                },
            )
            .expect("phase 1 map");
        drop(aborted);
        cache.prune_key(&key);
        assert_eq!(drops.load(Ordering::Acquire), 1);
        assert!(service::lock(&cache.parts).is_empty());

        // Phase 1 + Phase 2 succeed -> `retain_part` promotes it into strong cross-epoch retention.
        let committed = cache
            .get_or_resolve(
                key.clone(),
                false,
                |_| panic!("must miss after prune"),
                |_| {
                    Ok(ResolveOutcome::Fresh(FakePart {
                        bytes: 4096,
                        registered_units: AtomicU32::new(16),
                        drops: Arc::clone(&drops),
                    }))
                },
            )
            .expect("committed map");
        cache.retain_part(&key, &committed);
        drop(committed);
        assert_eq!(
            drops.load(Ordering::Acquire),
            1,
            "committed part stays retained"
        );

        // Next epoch reuses the retained part in Phase 1 (`retain = false`) and then aborts:
        // pre-existing retention MUST survive.
        let reused = cache
            .get_or_resolve(
                key.clone(),
                false,
                |_| Ok(()),
                |retained| {
                    Ok(ResolveOutcome::Reuse(Arc::clone(
                        retained.expect("retained"),
                    )))
                },
            )
            .expect("reuse retained");
        drop(reused);
        cache.prune_key(&key);
        assert_eq!(
            drops.load(Ordering::Acquire),
            1,
            "aborting a reusing epoch must not evict pre-existing retention"
        );

        cache.evict_region(Some("dep"), "host kv 0");
        assert_eq!(drops.load(Ordering::Acquire), 2);
    }
}
