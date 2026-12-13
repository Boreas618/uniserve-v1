//! Daemon adapter over the Verus-verified failure-domain standby machine in
//! [`hlse_core::standby`].
//!
//! All failure-domain standby state transitions execute inside [`hlse_core::standby::Standbys`]
//! through [`hlse_core::Machine::take`] and [`hlse_core::Machine::next`]. This module only
//! converts daemon/proto configuration and storage-usage reports into core inputs and drives
//! [`Standbys`] via [`drive`].

use std::collections::BTreeMap;

use hlse_core::Machine as _;
pub use hlse_core::standby::{
    Action, DomainState, Input, Phase, RunningProcess, StandbyOptions, StandbyRoom, Standbys,
    Storage, StoragePolicy,
};

use crate::config::StandbyStorage;

/// Maps daemon [`StandbyStorage`] configuration to [`StoragePolicy`].
pub(crate) fn storage_policy(storage: StandbyStorage) -> StoragePolicy {
    match storage {
        StandbyStorage::Auto => StoragePolicy::Auto,
        StandbyStorage::Resident => StoragePolicy::Resident,
        StandbyStorage::Suspended => StoragePolicy::Suspended,
    }
}

/// Applies `input` to `standbys` through [`hlse_core::Machine::take`] and drains all emitted
/// [`Action`]s in FIFO order.
pub(crate) fn drive(standbys: &mut Standbys, input: Input) -> Vec<Action> {
    standbys.take(input);
    hlse_core::machine::drain(standbys)
}

/// What each host's devices can keep of a parked standby, as the hosts' Storage Server quotas of
/// `deployment` state it: `reports` holds one report per node (`EngineControl::storage_reports`).
///
/// A standby keeps graph pools of the serving process's size beside it. A device is crowded when
/// what its quota leaves unreserved is less than the graph pools the deployment reserves on it: a
/// resident standby's would not fit. Suspended pools move to host storage, so they fit when the
/// host's Storage Server admits every graph pool its devices reserve.
pub(crate) fn rooms(
    reports: &[proto::admin::NodeUsage],
    deployment: &str,
) -> BTreeMap<String, StandbyRoom> {
    let mut rooms = BTreeMap::new();
    for report in reports {
        let mut crowded = false;
        let mut graphs = 0_u64;
        for quota in report
            .quotas
            .iter()
            .filter(|quota| quota.deployment.as_deref() == Some(deployment))
        {
            let reserved: u64 = quota.reservations.iter().map(|entry| entry.bytes).sum();
            let graph: u64 = quota
                .reservations
                .iter()
                .filter(|entry| entry.tag == storage::StorageTag::GraphPool)
                .map(|entry| entry.bytes)
                .sum();
            graphs += graph;
            crowded |= quota.total.saturating_sub(reserved) < graph;
        }
        rooms.insert(
            report.host.clone(),
            StandbyRoom {
                crowded,
                fits_suspended: report.host_storage.room() >= graphs,
            },
        );
    }
    rooms
}

#[cfg(test)]
mod tests;
