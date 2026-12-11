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
use std::sync::{LazyLock, Mutex};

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

/// The device's permission maps and what they refused.
#[derive(Default)]
struct Permissions {
    maps: HashMap<DeviceId, PermissionMap>,
    /// Operations taken and refused since the process started.
    inputs: u64,
    refusals: RefusalLog,
}

static PERMISSIONS: LazyLock<Mutex<Permissions>> = LazyLock::new(|| {
    crate::context::on_reset(clear_permissions);
    Mutex::default()
});

/// Drops every device's tracked regions when primary contexts are reset so stale VA entries
/// cannot outlive a reset context.
fn clear_permissions() {
    lock(&PERMISSIONS).maps.clear();
}

impl Permissions {
    /// Counts a refused operation, keeps it while fewer than [`crate::trace::KEPT`] are, and
    /// returns the error the owner gets.
    fn refuse(&mut self, operation: &'static str, rule: String, input: String) -> Error {
        self.refusals.record(operation, rule.clone(), input);
        Error::Refused { operation, rule }
    }

    /// Takes `input` on `device`'s map while the caller already holds [`PERMISSIONS`].
    fn take(&mut self, device: DeviceId, input: RegionInput) -> Result<u64> {
        let map = self.maps.entry(device).or_default();
        map.take(input);
        let output = map.next();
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
        if quiet.device() == region.device {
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

/// Takes `input` on `device`'s map and returns the region it names when granted.
///
/// # Errors
///
/// [`Error::Refused`] naming the operation and the rule it broke.
fn take(device: DeviceId, input: RegionInput) -> Result<u64> {
    lock(&PERMISSIONS).take(device, input)
}

/// Looks up the active region covering `address` across all devices' [`PermissionMap`]s,
/// returning `(start, bytes, access)`.
pub(crate) fn lookup(address: u64) -> Option<(u64, u64, RegionAccess)> {
    let permissions = lock(&PERMISSIONS);
    for map in permissions.maps.values() {
        if let Some(region) = map.find_address(address) {
            return Some((region.start, region.end - region.start, region.access));
        }
    }
    None
}

#[cfg(test)]
fn lookup_on(device: DeviceId, address: u64) -> Option<(u64, u64, RegionAccess)> {
    let permissions = lock(&PERMISSIONS);
    permissions
        .maps
        .get(&device)
        .and_then(|map| map.find_address(address))
        .map(|region| (region.start, region.end - region.start, region.access))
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

/// One region of the process's device, as the permission map numbers it. The owner that mapped
/// it holds it, and asks through it for every later operation.
///
/// Dropping an active `Region` without calling [`Region::unmap`] or [`Region::release_owned`]
/// (for example on an early error unwind before the driver mapped the range) automatically
/// retires, drains, and unmaps the entry so its VA range is never stranded in [`PERMISSIONS`].
#[derive(Debug)]
pub(crate) struct Region {
    device: DeviceId,
    id: u64,
    active: bool,
}

impl Drop for Region {
    fn drop(&mut self) {
        if !self.active || crate::reclaim::discarding() {
            return;
        }
        self.active = false;
        let removed = {
            let mut permissions = lock(&PERMISSIONS);
            let Some(region) = permissions
                .maps
                .get(&self.device)
                .and_then(|map| map.region(self.id))
            else {
                return;
            };
            match region.state {
                RegionState::Mapped => {
                    let _ = permissions.take(self.device, RegionInput::Retire { region: self.id });
                }
                RegionState::Quiet => {
                    let _ = permissions.take(self.device, RegionInput::Resume { region: self.id });
                    let _ = permissions.take(self.device, RegionInput::Retire { region: self.id });
                }
                RegionState::Suspended => {
                    let _ = permissions.take(self.device, RegionInput::Restore { region: self.id });
                    let _ = permissions.take(self.device, RegionInput::Resume { region: self.id });
                    let _ = permissions.take(self.device, RegionInput::Retire { region: self.id });
                }
                RegionState::Retiring => {}
                RegionState::Drained => {
                    let _ = permissions.take(self.device, RegionInput::Unmap { region: self.id });
                    return;
                }
            }
            let _ = permissions.take(self.device, RegionInput::Drain { region: self.id });
            let ok = permissions
                .take(self.device, RegionInput::Unmap { region: self.id })
                .is_ok();
            ok.then_some((region.start, region.end - region.start, region.access))
        };
        if let Some((start, bytes, access)) = removed {
            crate::trace::on_region_unmap(start, bytes, access);
        }
    }
}

impl Region {
    /// Disarms automatic [`Drop`] cleanup so a region whose unmap was refused stays permanently
    /// marked occupied in [`PERMISSIONS`], preventing VA reuse over live device memory.
    pub(crate) fn leak(mut self) {
        self.active = false;
    }

    #[cfg(test)]
    pub(crate) fn unknown_for_test(device: DeviceId) -> Self {
        Self {
            device,
            id: u64::MAX - 1,
            active: false,
        }
    }

    /// Verifies under one [`PERMISSIONS`] lock that every region in `regions` can be retired and
    /// unmapped via [`Self::release_owned`] without mutating any state. When any region is not
    /// eligible (for example `Quiet`, `Suspended`, or unknown), records the refusal and returns
    /// [`Error::Refused`] before any driver unmap runs.
    pub(crate) fn check_releasable(regions: &[&Self]) -> Result<()> {
        let mut permissions = lock(&PERMISSIONS);
        for &region in regions {
            let state = permissions
                .maps
                .get(&region.device)
                .and_then(|map| map.region(region.id))
                .map(|r| r.state);
            if !matches!(
                state,
                Some(
                    RegionState::Mapped
                        | RegionState::Quiet
                        | RegionState::Suspended
                        | RegionState::Retiring
                )
            ) {
                permissions.take(region.device, RegionInput::Retire { region: region.id })?;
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
        let id = take(
            device,
            RegionInput::Map {
                start,
                bytes,
                access,
            },
        )?;
        if access == RegionAccess::Guard {
            crate::trace::declare_guard(start, bytes);
        }
        Ok(Self {
            device,
            id,
            active: true,
        })
    }

    /// The owner gives the region up: it lends no further lease of it, and unmaps it once it
    /// drained ([`Region::unmap`]).
    ///
    /// # Errors
    ///
    /// [`Error::Refused`] for a region retired already.
    pub(crate) fn retire(&self) -> Result<()> {
        take(self.device, RegionInput::Retire { region: self.id }).map(drop)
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
            let mut permissions = lock(&PERMISSIONS);
            let span = permissions
                .maps
                .get(&self.device)
                .and_then(|map| map.region(self.id))
                .map(|region| (region.start, region.end - region.start, region.access));
            permissions
                .take(self.device, RegionInput::Drain { region: self.id })
                .and_then(|_| permissions.take(self.device, RegionInput::Unmap { region: self.id }))
                .map(|_| span)
        };
        match granted {
            Ok(span) => {
                self.active = false;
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
    /// [`PERMISSIONS`] lock acquisition to eliminate TOCTOU races.
    ///
    /// # Errors
    ///
    /// As [`Region::retire`] and [`Region::unmap`].
    pub(crate) fn release_owned(mut self) -> std::result::Result<(), (Self, Error)> {
        let granted = {
            let mut permissions = lock(&PERMISSIONS);
            let region = permissions
                .maps
                .get(&self.device)
                .and_then(|map| map.region(self.id));
            let span = region.map(|r| (r.start, r.end - r.start, r.access));
            let retired = region.is_some_and(|r| r.state == RegionState::Retiring);
            let retired_ok = if retired {
                Ok(self.id)
            } else {
                permissions.take(self.device, RegionInput::Retire { region: self.id })
            };
            retired_ok
                .and_then(|_| permissions.take(self.device, RegionInput::Drain { region: self.id }))
                .and_then(|_| permissions.take(self.device, RegionInput::Unmap { region: self.id }))
                .map(|_| span)
        };
        match granted {
            Ok(span) => {
                self.active = false;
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
    /// already quiesced or rebound is reverted and resumed atomically inside the same
    /// [`PERMISSIONS`] lock acquisition before returning the error.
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
            let mut permissions = lock(&PERMISSIONS);
            for region in regions {
                permissions.check_quiet(region, quiet)?;
            }
            let mut quiesced: Vec<Quiesced<'_>> = Vec::with_capacity(regions.len());
            let mut authorized = Ok(());
            for &region in regions {
                let prev = permissions
                    .maps
                    .get(&region.device)
                    .and_then(|map| map.region(region.id))
                    .map(|r| (r.start, r.end - r.start, r.access));
                if let Err(error) =
                    permissions.take(region.device, RegionInput::Quiesce { region: region.id })
                {
                    authorized = Err(error);
                    break;
                }
                quiesced.push(Quiesced {
                    region,
                    prev,
                    rebound: false,
                });
                if let Err(error) = permissions.take(
                    region.device,
                    RegionInput::Rebind {
                        region: region.id,
                        access,
                    },
                ) {
                    authorized = Err(error);
                    break;
                }
                if let Some(last) = quiesced.last_mut() {
                    last.rebound = true;
                }
            }
            if let Err(error) = authorized {
                for entry in quiesced {
                    if entry.rebound
                        && let Some((_, _, old_access)) = entry.prev
                    {
                        let _ = permissions.take(
                            entry.region.device,
                            RegionInput::Rebind {
                                region: entry.region.id,
                                access: old_access,
                            },
                        );
                    }
                    let _ = permissions.take(
                        entry.region.device,
                        RegionInput::Resume {
                            region: entry.region.id,
                        },
                    );
                }
                return Err(error);
            }
            quiesced
        };

        let replaced = replace();
        let mut resumed = Ok(());
        {
            let mut permissions = lock(&PERMISSIONS);
            for entry in &quiesced {
                if replaced.is_err()
                    && let Some((_, _, old_access)) = entry.prev
                {
                    let _ = permissions.take(
                        entry.region.device,
                        RegionInput::Rebind {
                            region: entry.region.id,
                            access: old_access,
                        },
                    );
                }
                resumed = resumed.and(
                    permissions
                        .take(
                            entry.region.device,
                            RegionInput::Resume {
                                region: entry.region.id,
                            },
                        )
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
        let mut permissions = lock(&PERMISSIONS);
        permissions.check_quiet(self, quiet)?;
        permissions.take(self.device, RegionInput::Quiesce { region: self.id })?;
        if let Err(error) = permissions.take(self.device, RegionInput::Suspend { region: self.id })
        {
            let _ = permissions.take(self.device, RegionInput::Resume { region: self.id });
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
        let mut permissions = lock(&PERMISSIONS);
        permissions.take(self.device, RegionInput::Restore { region: self.id })?;
        permissions
            .take(self.device, RegionInput::Resume { region: self.id })
            .map(drop)
    }
}

/// What the permission maps took and refused since the process started, as the `permission_map`
/// checker of the process's device interface: the operations taken, those refused, and the
/// refused ones kept.
pub(crate) fn conformance() -> (u64, u64, Vec<Refused>) {
    let permissions = lock(&PERMISSIONS);
    (
        permissions.inputs,
        permissions.refusals.total(),
        permissions.refusals.kept().to_vec(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A device no other test of the process maps on, so the process-wide maps stay apart.
    const DEVICE: DeviceId = DeviceId(97);

    #[test]
    fn an_unmap_needs_a_retirement_and_a_drain_and_a_refusal_is_counted() {
        let region = Region::map(DEVICE, 0x10_0000, 0x1000, RegionAccess::ReadWrite).unwrap();
        // Addresses a held region covers are refused.
        assert!(Region::map(DEVICE, 0x10_0800, 0x1000, RegionAccess::ReadWrite).is_err());

        let lender = crate::Lender::new();
        let (region, error) = region
            .unmap(lender.drained().unwrap().expect("idle lender"))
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
            .unmap(lender.drained().unwrap().expect("idle lender"))
            .unwrap();
        // The addresses are free once the region was unmapped.
        Region::map(DEVICE, 0x10_0800, 0x1000, RegionAccess::ReadWrite)
            .unwrap()
            .release_owned()
            .unwrap();

        let (inputs, refusals, refused) = conformance();
        assert!(inputs >= 8);
        assert!(refusals >= 2);
        assert!(refused.iter().any(|entry| entry.operation == "drain"));
    }

    #[test]
    fn rebind_many_authorizes_all_and_resumes_after_partial_refusal() {
        let device = DeviceId(98);
        let other = DeviceId(99);
        let a = Region::map(device, 0x400_0000, 0x20_0000, RegionAccess::ReadWrite).unwrap();
        let b = Region::map(device, 0x600_0000, 0x20_0000, RegionAccess::ReadWrite).unwrap();

        let quiet = crate::quiesce(device).unwrap();
        let wrong_quiet = crate::quiesce(other).unwrap();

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
        b.unmap(lender.drained().unwrap().expect("idle lender"))
            .unwrap();
    }

    #[test]
    fn dropping_active_region_releases_va_range_for_reuse() {
        let device = DeviceId(100);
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
        let device = DeviceId(101);
        let a = Region::map(device, 0x10_0000, 0x1000, RegionAccess::ReadWrite).unwrap();
        let b = Region::map(device, 0x20_0000, 0x1000, RegionAccess::ReadWrite).unwrap();
        let stale = Region {
            device,
            id: u64::MAX - 1,
            active: false,
        };

        assert!(Region::check_releasable(&[&a, &stale]).is_err());
        // `a` was not mutated by the failed check on `stale`, so `a` can still be checked & released.
        Region::check_releasable(&[&a]).unwrap();
        a.release_owned().unwrap();

        // Leaking an active region disarms Drop so its VA stays permanently occupied.
        b.leak();
        assert!(Region::map(device, 0x20_0000, 0x1000, RegionAccess::ReadWrite).is_err());
    }
}
