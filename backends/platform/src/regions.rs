//! The process's region permissions: every directly addressed region an owner of this process
//! maps (a block of a graph pool, a mapping of a retained weight) is asked of the verified
//! [`PermissionMap`] of its device before the driver maps, unmaps or remaps it.
//!
//! The map grants a mapping only over addresses no held region covers, an unmap only once the
//! owner retired the region and drained it (no lease of it is held, [`Drained`]), and a
//! replacement of the backing at unchanged addresses only while the device is quiet (every use
//! the device ran was observed, [`Quiet`]). An owner calls the driver only after a grant; a
//! refused operation leaves the region as it is, mapped, so a refusal leaks memory and never
//! releases it early. Each refusal is counted and its first ones kept: the process reports them
//! as the `permission_map` checker of its device interface ([`conformance`]), and a live gate
//! fails on any.
//!
//! The map is always on: it takes one step per mapping, retirement, unmap and remap, and none per
//! launch.

use std::fmt;
use std::sync::{Arc, Mutex, MutexGuard};

use hlse_core::machine::Machine;
pub(crate) use hlse_core::regions::RegionAccess;
use hlse_core::regions::{PermissionMap, RegionInput, RegionOutput, RegionState};

use crate::trace::{RefusalLog, Refused};
use crate::{DeviceId, Drained, Error, Protection, Quiet, Result, lock};

/// Converts a platform VMM [`Protection`] to its core [`RegionAccess`] representation.
pub(crate) const fn region_access(protection: Protection) -> RegionAccess {
    match protection {
        Protection::ReadWrite => RegionAccess::ReadWrite,
        Protection::ReadOnly => RegionAccess::ReadOnly,
    }
}

/// One device's permission map and refusal accounting, owned by [`crate::context::DeviceState`].
pub(crate) struct DeviceRegions {
    device: DeviceId,
    state: Mutex<DeviceRegionsState>,
}

#[derive(Default)]
struct DeviceRegionsState {
    map: PermissionMap,
    /// Operations taken and refused on this device since creation or last reset.
    inputs: u64,
    refusals: RefusalLog,
}

impl DeviceRegions {
    pub(crate) fn new(device: DeviceId) -> Self {
        Self {
            device,
            state: Mutex::new(DeviceRegionsState::default()),
        }
    }

    fn take(&self, input: RegionInput) -> Result<u64> {
        lock(&self.state).take(input)
    }

    pub(crate) fn find_address(&self, address: u64) -> Option<(u64, u64, RegionAccess)> {
        let state = lock(&self.state);
        state
            .map
            .find_address(address)
            .map(|region| (region.start, region.end - region.start, region.access))
    }

    pub(crate) fn merge_stats_into(&self, inputs: &mut u64, refusals: &mut RefusalLog) {
        let state = lock(&self.state);
        *inputs = inputs.saturating_add(state.inputs);
        refusals.merge(&state.refusals);
    }

    /// Drops this device's tracked regions on primary-context reset and returns its accumulated
    /// conformance stats so the owning [`crate::context::DeviceTable`] keeps process-wide
    /// conformance counts monotone.
    pub(crate) fn take_stats_and_clear(&self) -> (u64, RefusalLog) {
        let mut state = lock(&self.state);
        state.map = PermissionMap::default();
        let inputs = std::mem::take(&mut state.inputs);
        let refusals = std::mem::take(&mut state.refusals);
        (inputs, refusals)
    }
}

impl DeviceRegionsState {
    /// Counts a refused operation, keeps it while fewer than [`crate::trace::KEPT`] are, and
    /// returns the error the owner gets.
    fn refuse(&mut self, operation: &'static str, rule: String, input: String) -> Error {
        self.refusals.record(operation, rule.clone(), input);
        Error::Refused { operation, rule }
    }

    /// Takes `input` on this device's map while the caller already holds its lock.
    fn take(&mut self, input: RegionInput) -> Result<u64> {
        self.map.take(input);
        let output = self.map.next();
        self.inputs += 1;
        let rule = match output {
            Some(RegionOutput::Granted { region }) => return Ok(region),
            Some(RegionOutput::Refused { rule }) => format!("{rule:?}"),
            // Every input is answered once; an unanswered one is refused all the same.
            None => "Unanswered".to_owned(),
        };
        Err(self.refuse(describe(input), rule, format!("{input:?}")))
    }

    /// Refuses, as rule `Device`, a quiet observed on another device than `region`'s.
    fn check_quiet(&mut self, region: &Region, quiet: &Quiet) -> Result<()> {
        if quiet.device() == region.owner.device {
            return Ok(());
        }
        self.inputs += 1;
        let input = format!(
            "Quiesce {{ region: {}, quiet of: {} }}",
            region.id,
            quiet.device()
        );
        Err(self.refuse("quiesce", "Device".to_owned(), input))
    }
}

/// Locks every distinct [`DeviceRegions`] owner referenced by `regions` in deterministic ascending
/// `(device, pointer)` order so multi-device operations are strictly acyclic while single-device
/// operations contend only on that device's own map.
fn lock_owners<'a>(
    regions: &'a [&Region],
) -> Vec<(&'a Arc<DeviceRegions>, MutexGuard<'a, DeviceRegionsState>)> {
    let mut owners: Vec<&'a Arc<DeviceRegions>> = regions.iter().map(|r| &r.owner).collect();
    owners.sort_unstable_by_key(|owner| (owner.device.0, Arc::as_ptr(owner) as usize));
    owners.dedup_by(|a, b| Arc::ptr_eq(a, b));
    owners
        .into_iter()
        .map(|owner| (owner, lock(&owner.state)))
        .collect()
}

fn owner_state_mut<'a, 'b>(
    guards: &'b mut [(&'a Arc<DeviceRegions>, MutexGuard<'a, DeviceRegionsState>)],
    owner: &Arc<DeviceRegions>,
) -> Option<&'b mut DeviceRegionsState> {
    guards
        .iter_mut()
        .find(|(entry, _)| Arc::ptr_eq(entry, owner))
        .map(|(_, guard)| &mut **guard)
}

/// Looks up the active region covering `address` across all devices' [`PermissionMap`]s in the
/// active device table, returning `(start, bytes, access)`.
pub(crate) fn lookup(address: u64) -> Option<(u64, u64, RegionAccess)> {
    for state in crate::context::active_table().all_devices() {
        if let Some(found) = state.regions().find_address(address) {
            return Some(found);
        }
    }
    None
}

#[cfg(test)]
fn lookup_on(device: DeviceId, address: u64) -> Option<(u64, u64, RegionAccess)> {
    crate::context::device_state(device)
        .regions()
        .find_address(address)
}

/// The operation's name, as reports state it.
fn describe(input: RegionInput) -> &'static str {
    match input {
        RegionInput::Map { .. } => "map",
        RegionInput::Quiesce { .. } => "quiesce",
        RegionInput::Resume { .. } => "resume",
        RegionInput::Suspend { .. } => "suspend",
        RegionInput::Restore { .. } => "restore",
        RegionInput::Rebind { .. } => "rebind",
        RegionInput::Retire { .. } => "retire",
        RegionInput::Drain { .. } => "drain",
        RegionInput::Unmap { .. } => "unmap",
    }
}

/// Sentinel `Region::id` marking a region disarmed after `unmap`, `release_owned`, `leak`, or
/// `Drop`. Keeping `Region` to `(Arc<DeviceRegions>, u64)` preserves `Option<Region>` at 16 bytes
/// via `Arc`'s `NonNull` niche.
const DISARMED_ID: u64 = u64::MAX;

/// One region of the process's device, as the permission map numbers it. The owner that mapped
/// it holds it, and asks through it for every later operation.
///
/// Dropping an active `Region` without calling [`Region::unmap`] or [`Region::release_owned`]
/// (for example on an early error unwind before the driver mapped the range) automatically
/// retires, drains, and unmaps the entry so its VA range is never stranded in its device's
/// [`DeviceRegions`].
pub(crate) struct Region {
    owner: Arc<DeviceRegions>,
    id: u64,
}

impl fmt::Debug for Region {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("Region")
            .field("device", &self.owner.device)
            .field("id", &self.id)
            .field("active", &(self.id != DISARMED_ID))
            .finish()
    }
}

impl Drop for Region {
    fn drop(&mut self) {
        if self.id == DISARMED_ID || crate::reclaim::discarding() {
            return;
        }
        let id = std::mem::replace(&mut self.id, DISARMED_ID);
        let removed = {
            let mut state = lock(&self.owner.state);
            let Some(region) = state.map.region(id) else {
                return;
            };
            match region.state {
                RegionState::Mapped => {
                    let _ = state.take(RegionInput::Retire { region: id });
                }
                RegionState::Quiet => {
                    let _ = state.take(RegionInput::Resume { region: id });
                    let _ = state.take(RegionInput::Retire { region: id });
                }
                RegionState::Suspended => {
                    let _ = state.take(RegionInput::Restore { region: id });
                    let _ = state.take(RegionInput::Resume { region: id });
                    let _ = state.take(RegionInput::Retire { region: id });
                }
                RegionState::Retiring => {}
                RegionState::Drained => {
                    let _ = state.take(RegionInput::Unmap { region: id });
                    return;
                }
            }
            let _ = state.take(RegionInput::Drain { region: id });
            let ok = state.take(RegionInput::Unmap { region: id }).is_ok();
            ok.then_some((region.start, region.end - region.start, region.access))
        };
        if let Some((start, bytes, access)) = removed {
            crate::trace::on_region_unmap(start, bytes, access);
        }
    }
}

impl Region {
    /// Disarms automatic [`Drop`] cleanup so a region whose unmap was refused stays permanently
    /// marked occupied in its [`DeviceRegions`], preventing VA reuse over live device memory.
    pub(crate) fn leak(mut self) {
        self.id = DISARMED_ID;
    }

    #[cfg(test)]
    pub(crate) fn unknown_for_test(device: DeviceId) -> Self {
        Self {
            owner: crate::context::device_state(device).regions(),
            id: u64::MAX - 1,
        }
    }

    /// Verifies that every region in `regions` can be retired and unmapped via
    /// [`Self::release_owned`] without mutating any state. When any region is not eligible (for
    /// example `Quiet`, `Suspended`, or unknown), records the refusal and returns
    /// [`Error::Refused`] before any driver unmap runs.
    pub(crate) fn check_releasable(regions: &[&Self]) -> Result<()> {
        let mut guards = lock_owners(regions);
        for &region in regions {
            let Some(state) = owner_state_mut(&mut guards, &region.owner) else {
                return Err(Error::invalid("region owner lock missing"));
            };
            let current = state.map.region(region.id).map(|r| r.state);
            if !matches!(
                current,
                Some(
                    RegionState::Mapped
                        | RegionState::Quiet
                        | RegionState::Suspended
                        | RegionState::Retiring
                )
            ) {
                state.take(RegionInput::Retire { region: region.id })?;
            }
        }
        Ok(())
    }

    /// Asks to map `bytes` at `start` on `device` with `access`, before the driver maps it.
    ///
    /// # Errors
    ///
    /// [`Error::Refused`] when a held region covers any of the addresses, or the range is empty.
    pub(crate) fn map(
        device: DeviceId,
        start: u64,
        bytes: usize,
        access: RegionAccess,
    ) -> Result<Self> {
        let bytes = u64::try_from(bytes).map_err(|_| Error::invalid("a region past u64 bytes"))?;
        let owner = crate::context::device_state(device).regions();
        let id = owner.take(RegionInput::Map {
            start,
            bytes,
            access,
        })?;
        if access == RegionAccess::Guard {
            crate::trace::declare_guard(start, bytes);
        }
        debug_assert_ne!(id, DISARMED_ID);
        Ok(Self { owner, id })
    }

    /// The owner gives the region up: it lends no further lease of it, and unmaps it once it
    /// drained ([`Region::unmap`]).
    ///
    /// # Errors
    ///
    /// [`Error::Refused`] for a region retired already.
    pub(crate) fn retire(&self) -> Result<()> {
        self.owner
            .take(RegionInput::Retire { region: self.id })
            .map(drop)
    }

    /// Asks to unmap the retired region, of which `drained` states no lease is held, before the
    /// driver unmaps it. A refused region stays held, and its owner keeps it mapped.
    ///
    /// # Errors
    ///
    /// [`Error::Refused`] for a region not retired; the region is returned with the error.
    pub(crate) fn unmap(mut self, drained: Drained) -> std::result::Result<(), (Self, Error)> {
        let _ = drained;
        let granted = {
            let mut state = lock(&self.owner.state);
            let span = state
                .map
                .region(self.id)
                .map(|region| (region.start, region.end - region.start, region.access));
            state
                .take(RegionInput::Drain { region: self.id })
                .and_then(|_| state.take(RegionInput::Unmap { region: self.id }))
                .map(|_| span)
        };
        match granted {
            Ok(span) => {
                self.id = DISARMED_ID;
                if let Some((start, bytes, access)) = span {
                    crate::trace::on_region_unmap(start, bytes, access);
                }
                Ok(())
            }
            Err(error) => Err((self, error)),
        }
    }

    /// Retires and unmaps the region whose owner's last share was dropped: every lease of a
    /// region holds a share of its owner, so its drop is the evidence that no lease is held.
    ///
    /// Executes the state check, optional `Retire`, `Drain`, and `Unmap` under a single
    /// per-device lock acquisition to eliminate TOCTOU races.
    ///
    /// # Errors
    ///
    /// As [`Region::retire`] and [`Region::unmap`].
    pub(crate) fn release_owned(mut self) -> std::result::Result<(), (Self, Error)> {
        let granted = {
            let mut state = lock(&self.owner.state);
            let region = state.map.region(self.id);
            let span = region.map(|r| (r.start, r.end - r.start, r.access));
            let retired = region.is_some_and(|r| r.state == RegionState::Retiring);
            let retired_ok = if retired {
                Ok(self.id)
            } else {
                state.take(RegionInput::Retire { region: self.id })
            };
            retired_ok
                .and_then(|_| state.take(RegionInput::Drain { region: self.id }))
                .and_then(|_| state.take(RegionInput::Unmap { region: self.id }))
                .map(|_| span)
        };
        match granted {
            Ok(span) => {
                self.id = DISARMED_ID;
                if let Some((start, bytes, access)) = span {
                    crate::trace::on_region_unmap(start, bytes, access);
                }
                Ok(())
            }
            Err(error) => Err((self, error)),
        }
    }

    /// Asks to replace the region's backing or access permission at its addresses (a weight rebind
    /// or `protect`), while `quiet` states the device ran every use it was given; the region is
    /// resumed once the driver replaced it, whatever the driver reported, by `replace`.
    ///
    /// # Errors
    ///
    /// [`Error::Refused`] for a quiet of another device or a region that is not mapped; what
    /// `replace` fails with.
    pub(crate) fn rebind(
        &self,
        quiet: &Quiet,
        access: RegionAccess,
        replace: impl FnOnce() -> Result<()>,
    ) -> Result<()> {
        Self::rebind_many(&[self], quiet, access, replace)
    }

    /// Asks to replace the backing or access protection of every region in `regions` at
    /// unchanged addresses under one `quiet` observation, then runs `replace` once all are
    /// authorized and resumes every quiesced region afterward.
    ///
    /// If any region refuses `Quiesce` or `Rebind`, `replace` is not called and every region
    /// already quiesced or rebound is reverted and resumed atomically inside the same lock
    /// acquisition before returning the error.
    pub(crate) fn rebind_many(
        regions: &[&Self],
        quiet: &Quiet,
        access: RegionAccess,
        replace: impl FnOnce() -> Result<()>,
    ) -> Result<()> {
        struct Quiesced<'a> {
            region: &'a Region,
            prev: Option<(u64, u64, RegionAccess)>,
            rebound: bool,
        }

        let quiesced = {
            let mut guards = lock_owners(regions);
            for &region in regions {
                let Some(state) = owner_state_mut(&mut guards, &region.owner) else {
                    return Err(Error::invalid("region owner lock missing"));
                };
                state.check_quiet(region, quiet)?;
            }
            let mut quiesced: Vec<Quiesced<'_>> = Vec::with_capacity(regions.len());
            let mut authorized = Ok(());
            for &region in regions {
                let Some(state) = owner_state_mut(&mut guards, &region.owner) else {
                    authorized = Err(Error::invalid("region owner lock missing"));
                    break;
                };
                let prev = state
                    .map
                    .region(region.id)
                    .map(|r| (r.start, r.end - r.start, r.access));
                if let Err(error) = state.take(RegionInput::Quiesce { region: region.id }) {
                    authorized = Err(error);
                    break;
                }
                quiesced.push(Quiesced {
                    region,
                    prev,
                    rebound: false,
                });
                if let Err(error) = state.take(RegionInput::Rebind {
                    region: region.id,
                    access,
                }) {
                    authorized = Err(error);
                    break;
                }
                if let Some(last) = quiesced.last_mut() {
                    last.rebound = true;
                }
            }
            if let Err(error) = authorized {
                for entry in quiesced {
                    if let Some(state) = owner_state_mut(&mut guards, &entry.region.owner) {
                        if entry.rebound
                            && let Some((_, _, old_access)) = entry.prev
                        {
                            let _ = state.take(RegionInput::Rebind {
                                region: entry.region.id,
                                access: old_access,
                            });
                        }
                        let _ = state.take(RegionInput::Resume {
                            region: entry.region.id,
                        });
                    }
                }
                return Err(error);
            }
            quiesced
        };

        let replaced = replace();
        let mut resumed = Ok(());
        {
            let mut guards = lock_owners(regions);
            for entry in &quiesced {
                let Some(state) = owner_state_mut(&mut guards, &entry.region.owner) else {
                    resumed = resumed.and(Err(Error::invalid("region owner lock missing")));
                    continue;
                };
                if replaced.is_err()
                    && let Some((_, _, old_access)) = entry.prev
                {
                    let _ = state.take(RegionInput::Rebind {
                        region: entry.region.id,
                        access: old_access,
                    });
                }
                resumed = resumed.and(
                    state
                        .take(RegionInput::Resume {
                            region: entry.region.id,
                        })
                        .map(drop),
                );
            }
        }
        let outcome = replaced.and(resumed);
        if outcome.is_ok() {
            for entry in quiesced {
                if let Some((start, bytes, old_access)) = entry.prev
                    && old_access != access
                {
                    crate::trace::on_region_rebind(start, bytes, access);
                }
            }
        }
        outcome
    }

    /// Asks to give the region's backing back at its unchanged addresses, while `quiet` states the
    /// device ran every use it was given; nothing addresses it until it is restored.
    ///
    /// If `Suspend` fails after `Quiesce` succeeds, resumes the region atomically within the same
    /// lock so it is never stranded in `Quiet`.
    ///
    /// # Errors
    ///
    /// As [`Region::rebind`], before anything was given back.
    pub(crate) fn suspend(&self, quiet: &Quiet) -> Result<()> {
        let mut state = lock(&self.owner.state);
        state.check_quiet(self, quiet)?;
        state.take(RegionInput::Quiesce { region: self.id })?;
        if let Err(error) = state.take(RegionInput::Suspend { region: self.id }) {
            let _ = state.take(RegionInput::Resume { region: self.id });
            return Err(error);
        }
        Ok(())
    }

    /// The suspended region was mapped again at its addresses with its bytes: work may address it
    /// again.
    ///
    /// # Errors
    ///
    /// [`Error::Refused`] for a region that is not suspended.
    pub(crate) fn restore(&self) -> Result<()> {
        let mut state = lock(&self.owner.state);
        state.take(RegionInput::Restore { region: self.id })?;
        state
            .take(RegionInput::Resume { region: self.id })
            .map(drop)
    }
}

/// What the permission maps took and refused since the process started, as the `permission_map`
/// checker of the process's device interface: the operations taken, those refused, and the
/// refused ones kept.
pub(crate) fn conformance() -> (u64, u64, Vec<Refused>) {
    crate::context::active_table().regions_conformance()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::context::TestDeviceScope;

    #[test]
    fn an_unmap_needs_a_retirement_and_a_drain_and_a_refusal_is_counted() {
        crate::background::run(crate::Admission::Immediate, |background| {
            let scope = TestDeviceScope::new();
            let _entered = scope.enter();
            let device = DeviceId(0);

            let region = Region::map(device, 0x10_0000, 0x1000, RegionAccess::ReadWrite).unwrap();
            // Addresses a held region covers are refused.
            assert!(Region::map(device, 0x10_0800, 0x1000, RegionAccess::ReadWrite).is_err());

            let lender = crate::Lender::new();
            let (region, error) = region
                .unmap(lender.drained(background).unwrap().expect("idle lender"))
                .unwrap_err();
            assert!(matches!(
                error,
                Error::Refused {
                    operation: "drain",
                    ..
                }
            ));

            region.retire().unwrap();
            region
                .unmap(lender.drained(background).unwrap().expect("idle lender"))
                .unwrap();
            // The addresses are free once the region was unmapped.
            Region::map(device, 0x10_0800, 0x1000, RegionAccess::ReadWrite)
                .unwrap()
                .release_owned()
                .unwrap();

            let (inputs, refusals, refused) = conformance();
            assert_eq!(inputs, 10);
            assert_eq!(refusals, 2);
            assert!(refused.iter().any(|entry| entry.operation == "drain"));
        })
    }

    #[test]
    fn rebind_many_authorizes_all_and_resumes_after_partial_refusal() {
        crate::background::run(crate::Admission::Immediate, |background| {
            let scope = TestDeviceScope::new();
            let _entered = scope.enter();
            let device = DeviceId(0);
            let other = DeviceId(1);
            let a = Region::map(device, 0x400_0000, 0x20_0000, RegionAccess::ReadWrite).unwrap();
            let b = Region::map(device, 0x600_0000, 0x20_0000, RegionAccess::ReadWrite).unwrap();

            let quiet = crate::quiesce(background, device).unwrap();
            let wrong_quiet = crate::quiesce(background, other).unwrap();

            // Wrong-device quiet is refused before the replacement closure runs.
            let mut called = false;
            let err = Region::rebind_many(&[&a, &b], &wrong_quiet, RegionAccess::ReadOnly, || {
                called = true;
                Ok(())
            })
            .unwrap_err();
            assert!(!called);
            assert!(matches!(
                err,
                Error::Refused {
                    operation: "quiesce",
                    ..
                }
            ));

            // Multi-region rebind authorizes both, updates access, and resumes them to Mapped.
            Region::rebind_many(&[&a, &b], &quiet, RegionAccess::ReadOnly, || {
                called = true;
                Ok(())
            })
            .unwrap();
            assert!(called);
            assert_eq!(
                lookup_on(device, 0x400_0400),
                Some((0x400_0000, 0x20_0000, RegionAccess::ReadOnly))
            );

            // If the second region cannot quiesce (already retired), `replace` does not run and the
            // first region is reverted and resumed back to Mapped rather than stranded in Quiet.
            b.retire().unwrap();
            called = false;
            let err = Region::rebind_many(&[&a, &b], &quiet, RegionAccess::ReadWrite, || {
                called = true;
                Ok(())
            })
            .unwrap_err();
            assert!(!called);
            assert!(matches!(
                err,
                Error::Refused {
                    operation: "quiesce",
                    ..
                }
            ));
            assert_eq!(
                lookup_on(device, 0x400_0400),
                Some((0x400_0000, 0x20_0000, RegionAccess::ReadOnly))
            );

            // `a` was resumed to Mapped, so a subsequent rebind and release succeed.
            Region::rebind_many(&[&a], &quiet, RegionAccess::ReadWrite, || Ok(())).unwrap();
            assert_eq!(
                lookup_on(device, 0x400_0400),
                Some((0x400_0000, 0x20_0000, RegionAccess::ReadWrite))
            );
            a.release_owned().unwrap();
            let lender = crate::Lender::new();
            b.unmap(lender.drained(background).unwrap().expect("idle lender"))
                .unwrap();
        })
    }

    #[test]
    fn dropping_active_region_releases_va_range_for_reuse() {
        let scope = TestDeviceScope::new();
        let _entered = scope.enter();
        let device = DeviceId(0);
        {
            let _leaked_on_error =
                Region::map(device, 0x60_0000, 0x20_0000, RegionAccess::ReadWrite).unwrap();
            assert!(Region::map(device, 0x60_0000, 0x20_0000, RegionAccess::ReadWrite).is_err());
        }
        // `Drop` cleaned up the active region, so remapping the same VA succeeds.
        let reused = Region::map(device, 0x60_0000, 0x20_0000, RegionAccess::ReadWrite).unwrap();
        reused.release_owned().unwrap();
    }

    #[test]
    fn check_releasable_refuses_unknown_without_mutating_siblings_and_leak_keeps_va_occupied() {
        let scope = TestDeviceScope::new();
        let _entered = scope.enter();
        let device = DeviceId(0);
        let a = Region::map(device, 0x10_0000, 0x1000, RegionAccess::ReadWrite).unwrap();
        let b = Region::map(device, 0x20_0000, 0x1000, RegionAccess::ReadWrite).unwrap();
        let stale = Region::unknown_for_test(device);

        assert!(Region::check_releasable(&[&a, &stale]).is_err());
        // `a` was not mutated by the failed check on `stale`, so `a` can still be checked & released.
        Region::check_releasable(&[&a]).unwrap();
        a.release_owned().unwrap();

        // Leaking an active region disarms Drop so its VA stays permanently occupied.
        b.leak();
        assert!(Region::map(device, 0x20_0000, 0x1000, RegionAccess::ReadWrite).is_err());
    }
}
