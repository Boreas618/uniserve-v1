//! The mount points of a registry as resources on the core's permission map
//! (`evoserve_core::ledger`).
//!
//! A registry has the semantics of Linux mounts: an implementation is mounted at a path of an
//! interface, a later one at the same path covers the earlier one, and unmounting reveals what it
//! covered. Each `(interface, path)` here is a mount point on the permission map: a resource of
//! kind `MountPoint` whose content names the implementation mounted there, with the stack of the
//! implementations it covers. The permission map decides every change of it, and its rules are
//! the ones Verus proves of it:
//!
//! - **A decision in progress holds a share of its mount point** ([`MountTable::lease`]): a share
//!   lent until the call returns, to the implementation mounted there.
//! - **Replacement requires the whole** ([`MountTable::mount`], [`MountTable::unmount`]): neither
//!   is accepted while any share of the mount point is lent, so the implementation at a mount point
//!   is replaced only after every decision lent to it returned (Theorem 4,
//!   `evoserve_core::ledger::theorems::theorem_composition_in_time`).
//! - **A call that ends without an answer makes its mount point fall back**
//!   ([`MountTable::expired`]): the mount point is faulty, lends no new share, and once the last
//!   share returned it unmounts the implementation and reveals the one it covered, as sched_ext
//!   unloads a faulty BPF scheduler and returns every task to the default one.
//!
//! The table holds no decision itself: it names mount points and implementations by number and
//! hands every change to the permission map, whose refusal leaves the mount point as it was.

use std::collections::HashMap;

use evoserve_core::Machine;
use evoserve_core::ledger::{
    Access, Content, Element, Holder, Input, Kind, Ledger, Loan, Output, Refusal, ResourceId, Term,
    Watch,
};

/// The one quota every mount point is drawn from: a mount point is a name, not an amount of
/// memory, so the quota bounds nothing a registry could reach.
const QUOTA: u64 = 0;

/// The mount points of one registry on the permission map, each named by its interface and its
/// path.
///
/// The name follows the Linux mount table (`/proc/self/mounts`, proc(5); mount(8)), the record of
/// what is mounted where.
pub struct MountTable {
    /// The permission map: every mount point's record and every share lent out of it.
    permission_map: Ledger,
    /// The mount point of each `(interface, path)`.
    points: HashMap<(String, String), ResourceId>,
    /// The `(interface, path)` of each mount point, by its number.
    paths: Vec<(String, String)>,
}

/// A share of a mount point lent to the implementation mounted there for one call: the decision
/// in progress (Gray and Cheriton, "Leases: An Efficient Fault-Tolerant Mechanism for Distributed
/// File Cache Consistency", SOSP 1989: a grant bounded in time, which ends by its holder's return
/// or by its expiry).
///
/// It is not `Clone`: it ends exactly once, by [`MountTable::returned`] when the call returned,
/// or by [`MountTable::expired`] when the call ended without an answer.
#[derive(Debug)]
pub struct Lease {
    loan: Loan,
    watch: Watch,
    implementation: u64,
}

impl Lease {
    /// The implementation the share is lent to.
    pub fn implementation(&self) -> u64 {
        self.implementation
    }
}

/// A mount point that fell back: its interface, its path, and the implementation it now names
/// (`None` when it covered none).
pub type Revealed = (String, String, Option<u64>);

impl Default for MountTable {
    fn default() -> Self {
        Self::new()
    }
}

impl MountTable {
    /// A table of no mount point.
    pub fn new() -> Self {
        Self {
            permission_map: Ledger::new(vec![(QUOTA, u64::MAX)]),
            points: HashMap::new(),
            paths: Vec::new(),
        }
    }

    /// Mounts `implementation` at `path` of `interface`, covering what is mounted there.
    ///
    /// # Errors
    ///
    /// The permission map's refusal, which changes nothing: a share of the mount point is lent
    /// (a decision is in progress at it), or its covering depth is exhausted.
    pub fn mount(
        &mut self,
        interface: &str,
        path: &str,
        implementation: u64,
    ) -> Result<(), Refusal> {
        let point = self.point(interface, path)?;
        self.take(Input::Mount {
            point,
            implementation,
        })
        .map(drop)
    }

    /// Unmounts the implementation at `path` of `interface`, revealing the one it covered, and
    /// returns the implementation mounted there now (`None` when it covered none).
    ///
    /// # Errors
    ///
    /// The permission map's refusal, which changes nothing: a share of the mount point is lent,
    /// or nothing is mounted there.
    pub fn unmount(&mut self, interface: &str, path: &str) -> Result<Option<u64>, Refusal> {
        let point = self.known(interface, path)?;
        self.take(Input::Unmount { point })?;
        Ok(self.at(point))
    }

    /// The implementation mounted at `path` of `interface`, if any.
    pub fn mounted(&self, interface: &str, path: &str) -> Option<u64> {
        let point = *self.points.get(&(interface.to_owned(), path.to_owned()))?;
        self.at(point)
    }

    /// Lends a share of the mount point at `path` of `interface` to the implementation mounted
    /// there, for one call: the decision in progress there until [`MountTable::returned`] or
    /// [`MountTable::expired`] ends it.
    ///
    /// # Errors
    ///
    /// The permission map's refusal: nothing is mounted there, or a call of the implementation
    /// mounted there expired and the mount point waits to fall back.
    pub fn lease(&mut self, interface: &str, path: &str) -> Result<Lease, Refusal> {
        let point = self.known(interface, path)?;
        let implementation = self.at(point).ok_or(Refusal::NotLendable(point))?;
        self.permission_map.take(Input::Lend {
            holder: Holder::Implementation(implementation),
            term: Term::Call,
            share: 1,
            items: vec![(point, Access::Share)],
        });

        // A call's loan comes with the watch over it: the lender's means to report the call's end
        // without an answer.
        let (mut loan, mut watch, mut refusal) = (None, None, None);
        while let Some(output) = self.permission_map.next() {
            match output {
                Output::Lent(lent) => loan = Some(lent),
                Output::Watch(watched) => watch = Some(watched),
                Output::Refused(why) => refusal = Some(why),
                Output::Fence(_) | Output::Allowed(_) | Output::Mounted { .. } => {}
            }
        }
        match (loan, watch, refusal) {
            (Some(loan), Some(watch), _) => Ok(Lease {
                loan,
                watch,
                implementation,
            }),
            (_, _, Some(why)) => Err(why),
            _ => Err(Refusal::NotLendable(point)),
        }
    }

    /// The call `lease` was lent for returned: its share comes back, and every mount point that
    /// falls back once it is whole is returned with what it now names.
    pub fn returned(&mut self, lease: Lease) -> Vec<Revealed> {
        // The watch ends with the loan: the call's end is its return.
        let Lease { loan, .. } = lease;
        self.settle(loan.returned())
    }

    /// The call `lease` was lent for ended without an answer (it trapped, ran out of its
    /// instruction budget or passed its wall-clock bound): its share comes back, the mount point
    /// is faulty, and every mount point that falls back once it is whole is returned with what it
    /// now names.
    pub fn expired(&mut self, lease: Lease) -> Vec<Revealed> {
        // The loan ends on the lender's evidence, not by the borrower's return.
        let Lease { watch, .. } = lease;
        self.settle(watch.expired())
    }

    /// How many leases are outstanding in the name of `implementation`: the quiescence condition
    /// of Boos, Del Vecchio and Zhong ("A Characterization of State Spill in Modern Operating
    /// Systems", EuroSys 2017), "no outstanding foreign transactions", read off the permission map.
    /// It is zero for every implementation the table unmounted, since unmounting needs the whole.
    pub fn outstanding(&self, implementation: u64) -> usize {
        self.permission_map
            .loans()
            .filter(|(_, holder, _, _)| *holder == Holder::Implementation(implementation))
            .count()
    }

    /// The mount point of `path` of `interface`, drawn on first use.
    fn point(&mut self, interface: &str, path: &str) -> Result<ResourceId, Refusal> {
        let key = (interface.to_owned(), path.to_owned());
        if let Some(&point) = self.points.get(&key) {
            return Ok(point);
        }
        let point = self.paths.len() as ResourceId;
        self.take(Input::Draw {
            quota: QUOTA,
            resource: point,
            kind: Kind::MountPoint,
            amount: 1,
        })?;
        self.points.insert(key.clone(), point);
        self.paths.push(key);
        Ok(point)
    }

    /// The mount point of `path` of `interface`, which must exist.
    fn known(&self, interface: &str, path: &str) -> Result<ResourceId, Refusal> {
        self.points
            .get(&(interface.to_owned(), path.to_owned()))
            .copied()
            .ok_or(Refusal::UnknownResource(ResourceId::MAX))
    }

    /// The implementation mount point `point` names.
    fn at(&self, point: ResourceId) -> Option<u64> {
        match self.permission_map.record(point)?.content {
            Element::Frac(_, Content::Named(implementation)) => Some(implementation),
            _ => None,
        }
    }

    /// Applies `input` and reads its outputs: the mount points it made fall back, or its refusal.
    fn take(&mut self, input: Input) -> Result<Vec<Revealed>, Refusal> {
        self.permission_map.take(input);
        let mut revealed = Vec::new();
        let mut refusal = None;
        while let Some(output) = self.permission_map.next() {
            match output {
                Output::Mounted {
                    point,
                    implementation,
                } => {
                    if let Some((interface, path)) = self.paths.get(point as usize) {
                        revealed.push((interface.clone(), path.clone(), implementation));
                    }
                }
                Output::Refused(why) => refusal = Some(why),
                Output::Lent(_) | Output::Watch(_) | Output::Fence(_) | Output::Allowed(_) => {}
            }
        }
        match refusal {
            Some(why) => Err(why),
            None => Ok(revealed),
        }
    }

    /// Applies the end of a lease: the mount points it made fall back. An end the permission map
    /// refuses names a lease it does not hold, which only a lease of another table can.
    fn settle(&mut self, input: Input) -> Vec<Revealed> {
        match self.take(input) {
            Ok(revealed) => revealed,
            Err(refusal) => {
                tracing::error!(?refusal, "the permission map refused the end of a lease");
                Vec::new()
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SCHEDULE: &str = "Schedule";

    #[test]
    fn a_mount_point_is_replaced_only_while_no_decision_holds_a_share_of_it() {
        let mut table = MountTable::new();
        table.mount(SCHEDULE, "schedule", 1).unwrap();
        table.mount(SCHEDULE, "schedule", 2).unwrap();
        assert_eq!(table.mounted(SCHEDULE, "schedule"), Some(2));

        let lease = table.lease(SCHEDULE, "schedule").unwrap();
        assert_eq!(lease.implementation(), 2);
        assert_eq!(table.outstanding(2), 1);
        assert_eq!(
            table.mount(SCHEDULE, "schedule", 3),
            Err(Refusal::NotWhole(0))
        );
        assert_eq!(
            table.unmount(SCHEDULE, "schedule"),
            Err(Refusal::NotWhole(0))
        );

        assert!(table.returned(lease).is_empty());
        assert_eq!(table.outstanding(2), 0);
        assert_eq!(table.unmount(SCHEDULE, "schedule"), Ok(Some(1)));
    }

    #[test]
    fn an_expired_call_makes_its_mount_point_fall_back_once_whole() {
        let mut table = MountTable::new();
        table.mount(SCHEDULE, "schedule", 1).unwrap();
        table.mount(SCHEDULE, "schedule", 2).unwrap();
        table.mount(SCHEDULE, "schedule/decode", 3).unwrap();

        let first = table.lease(SCHEDULE, "schedule").unwrap();
        let second = table.lease(SCHEDULE, "schedule").unwrap();
        let child = table.lease(SCHEDULE, "schedule/decode").unwrap();

        // The child's call ends without an answer: its mount point, whole again, empties.
        assert_eq!(
            table.expired(child),
            [(SCHEDULE.to_owned(), "schedule/decode".to_owned(), None)]
        );
        // The first call expires while the second holds a share: no new share is lent, and the
        // mount point falls back once the second returns.
        assert!(table.expired(first).is_empty());
        assert!(table.lease(SCHEDULE, "schedule").is_err());
        assert_eq!(
            table.returned(second),
            [(SCHEDULE.to_owned(), "schedule".to_owned(), Some(1))]
        );
        assert_eq!(table.mounted(SCHEDULE, "schedule"), Some(1));
        assert_eq!(table.outstanding(2), 0);
        assert!(table.lease(SCHEDULE, "schedule").is_ok());
    }
}
