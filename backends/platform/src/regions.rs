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

use std::collections::HashMap;
use std::fmt;
use std::sync::{Arc, Mutex, MutexGuard};

use hlse_core::machine::Machine;
pub(crate) use hlse_core::regions::RegionAccess;
use hlse_core::regions::{PermissionMap, RegionInput, RegionOutput, RegionState};

use crate::memory::lease::RegionLeaseGuard;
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
    /// Per-region single-shot lease guards keyed by region id; kept in `DeviceRegionsState` so
    /// `Region` stays 16 bytes (`Option<Region>` preserves its `Arc` niche).
    guards: HashMap<u64, Arc<RegionLeaseGuard>>,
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
        state.guards.clear();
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

    /// Refuses a [`Drained`] proof whose observed `(device, region)` does not match `region`.
    fn check_drained(&mut self, region: &Region, drained: &Drained) -> Result<()> {
        if drained.device() == region.owner.device && drained.region() == region.id {
            return Ok(());
        }
        self.inputs += 1;
        let rule = if drained.device() != region.owner.device {
            "Device"
        } else {
            "Region"
        };
        let input = format!(
            "Drain {{ region: {}, drained of: ({}, {}) }}",
            region.id,
            drained.device(),
            drained.region()
        );
        Err(self.refuse("drain", rule.to_owned(), input))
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

/// Looks up the active region covering `address`, checking `hint`'s [`PermissionMap`] first
/// before falling back to any other device in the active device table.
pub(crate) fn lookup_hint(hint: DeviceId, address: u64) -> Option<(u64, u64, RegionAccess)> {
    let table = crate::context::active_table();
    if let Some(state) = table.existing_device(hint)
        && let Some(found) = state.regions().find_address(address)
    {
        return Some(found);
    }
    for state in table.all_devices() {
        if state.regions().device == hint {
            continue;
        }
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

/// Sentinel `Region::id` marking a region disarmed after `unmap` or `leak`.
const DISARMED_ID: u64 = u64::MAX;

/// One region of the process's device, as the permission map numbers it. The owner that mapped
/// it holds it, and asks through it for every later operation.
///
/// Every transition to [`RegionState::Drained`] and [`RegionInput::Unmap`] passes exclusively
/// through [`Region::unmap`] with a verified [`Drained`] proof matching this region's
/// `(device, id)`. Dropping an active `Region` without calling [`Region::unmap`],
/// [`Region::retire_and_unmap`], or [`Region::leak`] never forges `Drain`/`Unmap`: it records a
/// conformance refusal and leaves the region permanently occupied in [`DeviceRegions`] so its
/// virtual address range cannot be reused over potentially live device memory.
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
        let mut state = lock(&self.owner.state);
        if state.map.region(id).is_some() {
            state.inputs += 1;
            let _ = state.refuse(
                "drop",
                "UndrainedDrop".to_owned(),
                format!("Drop {{ region: {id} }}"),
            );
        }
    }
}

impl Region {
    /// Disarms [`Drop`] refusal recording so a region whose unmap was already refused stays
    /// permanently marked occupied in its [`DeviceRegions`], preventing VA reuse over live device
    /// memory.
    pub(crate) fn leak(mut self) {
        self.id = DISARMED_ID;
    }

    /// Returns this region's single-shot [`RegionLeaseGuard`] so an owning [`crate::Buffer`] can
    /// bind at most one active [`crate::Lender`] whose [`Drained`] proof matches this region.
    pub(crate) fn lease_guard(&self) -> Arc<RegionLeaseGuard> {
        let mut state = lock(&self.owner.state);
        let device = self.owner.device;
        let id = self.id;
        Arc::clone(
            state
                .guards
                .entry(id)
                .or_insert_with(|| RegionLeaseGuard::new(device, id)),
        )
    }

    #[cfg(test)]
    pub(crate) fn bind_lender_for_test(&self) -> Result<crate::Lender> {
        self.lease_guard().bind_lender(())
    }

    #[cfg(test)]
    pub(crate) fn unknown_for_test(device: DeviceId) -> Self {
        Self {
            owner: crate::context::device_state(device).regions(),
            id: u64::MAX - 1,
        }
    }

    /// Verifies that every region in `regions` can be retired and unmapped via
    /// [`Self::retire_and_unmap`] without mutating any state. When any region is not eligible (for
    /// example unknown or already `Drained`), records the refusal and returns [`Error::Refused`]
    /// before any driver unmap runs.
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
        let id = {
            let mut state = lock(&owner.state);
            let id = state.take(RegionInput::Map {
                start,
                bytes,
                access,
            })?;
            state.guards.insert(id, RegionLeaseGuard::new(device, id));
            id
        };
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

    /// Asks to unmap the retired region, consuming `drained` after verifying that `drained` was
    /// observed for this exact `(device, region)` pair, before the driver unmaps it.
    ///
    /// This is the sole entry point that feeds [`RegionInput::Drain`] and [`RegionInput::Unmap`]
    /// into [`PermissionMap`]. A refused region stays held, and its owner keeps it mapped.
    ///
    /// # Errors
    ///
    /// [`Error::Refused`] when `drained` names another device or region, or when the region is
    /// not retired; the region is returned with the error.
    pub(crate) fn unmap(mut self, drained: Drained) -> std::result::Result<(), (Self, Error)> {
        let granted = {
            let mut state = lock(&self.owner.state);
            state.check_drained(&self, &drained).and_then(|()| {
                let span = state
                    .map
                    .region(self.id)
                    .map(|region| (region.start, region.end - region.start, region.access));
                state
                    .take(RegionInput::Drain { region: self.id })
                    .and_then(|_| state.take(RegionInput::Unmap { region: self.id }))
                    .map(|_| {
                        state.guards.remove(&self.id);
                        span
                    })
            })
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

    /// Retires (if not already `Retiring`), observes zero live leases through this region's
    /// [`RegionLeaseGuard`] to mint a verified [`Drained`] proof, and unmaps via [`Region::unmap`].
    ///
    /// Unlike an unchecked bypass, this refuses with [`Error::Leased`] if any bound [`crate::Lender`]
    /// or [`crate::Lease`] is still alive, and always routes `RegionInput::Drain` + `Unmap`
    /// through [`Region::unmap`] with a real [`Drained`] proof.
    ///
    /// # Errors
    ///
    /// [`Error::Refused`] if retirement or unmap is refused; [`Error::Leased`] if a bound lender
    /// or lease is still live.
    pub(crate) fn retire_and_unmap(self) -> std::result::Result<(), (Self, Error)> {
        let retired = {
            let mut state = lock(&self.owner.state);
            let already_retiring = state
                .map
                .region(self.id)
                .is_some_and(|r| r.state == RegionState::Retiring);
            if already_retiring {
                Ok(())
            } else {
                state
                    .take(RegionInput::Retire { region: self.id })
                    .map(drop)
            }
        };
        if let Err(error) = retired {
            return Err((self, error));
        }
        let drained = match self.lease_guard().observe_drained() {
            Ok(drained) => drained,
            Err(error) => return Err((self, error)),
        };
        self.unmap(drained)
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

            let lender = region.bind_lender_for_test().unwrap();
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
                .retire_and_unmap()
                .unwrap();

            let (inputs, refusals, refused) = conformance();
            assert_eq!(inputs, 10);
            assert_eq!(refusals, 2);
            assert!(refused.iter().any(|entry| entry.operation == "drain"));
        })
    }

    #[test]
    fn unmap_refuses_drained_proof_from_other_region_or_device() {
        crate::background::run(crate::Admission::Immediate, |background| {
            let scope = TestDeviceScope::new();
            let _entered = scope.enter();
            let d0 = DeviceId(0);
            let d1 = DeviceId(1);

            let a = Region::map(d0, 0x10_0000, 0x1000, RegionAccess::ReadWrite).unwrap();
            let b = Region::map(d0, 0x20_0000, 0x1000, RegionAccess::ReadWrite).unwrap();
            let c = Region::map(d1, 0x10_0000, 0x1000, RegionAccess::ReadWrite).unwrap();

            let lender_a = a.bind_lender_for_test().unwrap();
            let lender_b = b.bind_lender_for_test().unwrap();
            let lender_c = c.bind_lender_for_test().unwrap();

            a.retire().unwrap();
            b.retire().unwrap();
            c.retire().unwrap();

            // Proof from sibling region `b` on same device must be refused with rule `Region`.
            let (a, err) = a
                .unmap(lender_b.drained(background).unwrap().expect("idle b"))
                .unwrap_err();
            assert!(matches!(
                err,
                Error::Refused {
                    operation: "drain",
                    ref rule,
                } if rule == "Region"
            ));

            // Proof from `c` on another device must be refused with rule `Device`.
            let (a, err) = a
                .unmap(lender_c.drained(background).unwrap().expect("idle c"))
                .unwrap_err();
            assert!(matches!(
                err,
                Error::Refused {
                    operation: "drain",
                    ref rule,
                } if rule == "Device"
            ));

            // Each region still unmaps cleanly with its own verified proof.
            a.unmap(lender_a.drained(background).unwrap().expect("idle a"))
                .unwrap();
            b.unmap(lender_b.drained(background).unwrap().expect("idle b"))
                .unwrap();
            c.unmap(lender_c.drained(background).unwrap().expect("idle c"))
                .unwrap();
        })
    }

    #[test]
    fn retire_and_unmap_refuses_while_bound_lender_or_lease_is_live() {
        let scope = TestDeviceScope::new();
        let _entered = scope.enter();
        let device = DeviceId(0);

        let region = Region::map(device, 0x30_0000, 0x1000, RegionAccess::ReadWrite).unwrap();
        let lender = region.bind_lender_for_test().unwrap();
        // SAFETY: synthetic address used strictly to verify lease-guard refcounting.
        let lease = unsafe {
            lender.lease(crate::DeviceRange::new(
                crate::DevicePtr::from_address(0x30_0000),
                0x1000,
            ))
        };

        // While lender and lease are live, retire_and_unmap must refuse without unmapping.
        let (region, err) = region.retire_and_unmap().unwrap_err();
        assert!(matches!(err, Error::Leased { .. }));
        assert!(Region::map(device, 0x30_0000, 0x1000, RegionAccess::ReadWrite).is_err());

        // Dropping the lender while a lease survives still refuses.
        drop(lender);
        let (region, err) = region.retire_and_unmap().unwrap_err();
        assert!(matches!(err, Error::Leased { .. }));

        // Once the last lease drops, retire_and_unmap observes zero leases and succeeds.
        drop(lease);
        region.retire_and_unmap().unwrap();
        Region::map(device, 0x30_0000, 0x1000, RegionAccess::ReadWrite)
            .unwrap()
            .retire_and_unmap()
            .unwrap();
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
            a.retire_and_unmap().unwrap();
            let lender = b.bind_lender_for_test().unwrap();
            b.unmap(lender.drained(background).unwrap().expect("idle lender"))
                .unwrap();
        })
    }

    #[test]
    fn dropping_active_region_keeps_va_occupied_and_records_refusal() {
        let scope = TestDeviceScope::new();
        let _entered = scope.enter();
        let device = DeviceId(0);
        {
            let _dropped_without_drain =
                Region::map(device, 0x60_0000, 0x20_0000, RegionAccess::ReadWrite).unwrap();
            assert!(Region::map(device, 0x60_0000, 0x20_0000, RegionAccess::ReadWrite).is_err());
        }
        // Dropping an active region without a verified `Drained` proof must NOT bypass Drain/Unmap:
        // its VA stays permanently occupied and conformance records `UndrainedDrop`.
        assert!(Region::map(device, 0x60_0000, 0x20_0000, RegionAccess::ReadWrite).is_err());
        let (_, refusals, refused) = conformance();
        assert!(refusals >= 1);
        assert!(
            refused
                .iter()
                .any(|entry| entry.operation == "drop" && entry.rule == "UndrainedDrop")
        );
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
        a.retire_and_unmap().unwrap();

        // Leaking an active region disarms Drop so its VA stays permanently occupied.
        b.leak();
        assert!(Region::map(device, 0x20_0000, 0x1000, RegionAccess::ReadWrite).is_err());
    }
}
