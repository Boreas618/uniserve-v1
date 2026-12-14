//! Cluster-wide GPU collective execution lease arbiter hosted by [`LeaderService`].
//!
//! Thin wire adapter over the Verus-verified [`hlse_core::graph_lease::CollectiveLease`] state
//! machine: interns `(host, device)` GPU coordinates and per-connection client holder IDs into
//! dense canonical IDs, feeds every [`proto::process::CollectiveLeaseRequest`] and connection
//! disconnect exclusively through [`Machine::take`], and translates emitted outputs into targeted
//! `(connection, CollectiveLeaseEvent)` deliveries.

use std::collections::HashMap;

use hlse_core::graph_lease::{
    CollectiveLease, CollectiveLeaseInput, CollectiveLeaseOutput, GpuId, HolderId,
};
use hlse_core::machine::Machine;
use proto::process::{
    CollectiveLeaseEvent, CollectiveLeaseGrantExclusive, CollectiveLeaseRegistered,
    CollectiveLeaseRequest, CollectiveLeaseRevokeExclusive, CollectiveLeaseStepGranted,
    collective_lease_event, collective_lease_request,
};

/// Leader-side adapter around the verified [`CollectiveLease`] machine.
#[derive(Default)]
pub(super) struct CollectiveArbiter {
    machine: CollectiveLease,
    gpu_ids: HashMap<(String, u32), GpuId>,
    next_gpu_id: GpuId,
    client_to_global: HashMap<(u64, u64), HolderId>,
    global_to_client: HashMap<HolderId, (u64, u64)>,
    next_holder_id: HolderId,
}

impl CollectiveArbiter {
    fn intern_gpu(&mut self, host: String, device: u32) -> GpuId {
        if let Some(&id) = self.gpu_ids.get(&(host.clone(), device)) {
            return id;
        }
        self.next_gpu_id = self.next_gpu_id.wrapping_add(1).max(1);
        let id = self.next_gpu_id;
        self.gpu_ids.insert((host, device), id);
        id
    }

    fn drain_outputs(&mut self) -> Vec<(u64, CollectiveLeaseEvent)> {
        let mut out = Vec::new();
        while let Some(ev) = self.machine.next() {
            let (owner, global_holder, kind) = match ev {
                CollectiveLeaseOutput::Registered {
                    owner,
                    holder,
                    exclusive,
                } => (
                    owner,
                    holder,
                    collective_lease_event::Kind::Registered(CollectiveLeaseRegistered {
                        holder: 0,
                        exclusive,
                    }),
                ),
                CollectiveLeaseOutput::RevokeExclusive { owner, holder } => (
                    owner,
                    holder,
                    collective_lease_event::Kind::RevokeExclusive(CollectiveLeaseRevokeExclusive {
                        holder: 0,
                    }),
                ),
                CollectiveLeaseOutput::GrantExclusive { owner, holder } => (
                    owner,
                    holder,
                    collective_lease_event::Kind::GrantExclusive(CollectiveLeaseGrantExclusive {
                        holder: 0,
                    }),
                ),
                CollectiveLeaseOutput::StepGranted { owner, holder, seq } => (
                    owner,
                    holder,
                    collective_lease_event::Kind::StepGranted(CollectiveLeaseStepGranted {
                        holder: 0,
                        seq,
                    }),
                ),
            };
            let Some(&(target_conn, local_holder)) = self.global_to_client.get(&global_holder)
            else {
                continue;
            };
            debug_assert_eq!(target_conn, owner);
            let kind = match kind {
                collective_lease_event::Kind::Registered(mut m) => {
                    m.holder = local_holder;
                    collective_lease_event::Kind::Registered(m)
                }
                collective_lease_event::Kind::RevokeExclusive(mut m) => {
                    m.holder = local_holder;
                    collective_lease_event::Kind::RevokeExclusive(m)
                }
                collective_lease_event::Kind::GrantExclusive(mut m) => {
                    m.holder = local_holder;
                    collective_lease_event::Kind::GrantExclusive(m)
                }
                collective_lease_event::Kind::StepGranted(mut m) => {
                    m.holder = local_holder;
                    collective_lease_event::Kind::StepGranted(m)
                }
            };
            out.push((target_conn, CollectiveLeaseEvent { kind: Some(kind) }));
        }
        out
    }

    /// Applies one incoming [`CollectiveLeaseRequest`] from `connection`, normalizing host names
    /// with `canonical_host`, and returns all outbound events to deliver.
    pub(super) fn handle(
        &mut self,
        connection: u64,
        request: CollectiveLeaseRequest,
        canonical_host: impl Fn(&str) -> String,
    ) -> Vec<(u64, CollectiveLeaseEvent)> {
        let Some(kind) = request.kind else {
            return Vec::new();
        };
        match kind {
            collective_lease_request::Kind::Register(reg) => {
                if reg.gpus.is_empty() {
                    return Vec::new();
                }
                let gpus: Vec<GpuId> = reg
                    .gpus
                    .into_iter()
                    .map(|gpu| self.intern_gpu(canonical_host(&gpu.host), gpu.device))
                    .collect();
                let global_holder = match self.client_to_global.get(&(connection, reg.holder)) {
                    Some(&existing_global) => existing_global,
                    None => {
                        self.next_holder_id = self.next_holder_id.wrapping_add(1).max(1);
                        let allocated = self.next_holder_id;
                        self.client_to_global
                            .insert((connection, reg.holder), allocated);
                        self.global_to_client
                            .insert(allocated, (connection, reg.holder));
                        allocated
                    }
                };
                self.machine.take(CollectiveLeaseInput::Register {
                    owner: connection,
                    holder: global_holder,
                    gpus,
                });
                self.drain_outputs()
            }
            collective_lease_request::Kind::Unregister(unreg) => {
                let Some(&global_holder) = self.client_to_global.get(&(connection, unreg.holder))
                else {
                    return Vec::new();
                };
                self.machine.take(CollectiveLeaseInput::Unregister {
                    owner: connection,
                    holder: global_holder,
                });
                let events = self.drain_outputs();
                self.client_to_global.remove(&(connection, unreg.holder));
                self.global_to_client.remove(&global_holder);
                events
            }
            collective_lease_request::Kind::Yielded(yielded) => {
                let Some(&global_holder) = self.client_to_global.get(&(connection, yielded.holder))
                else {
                    return Vec::new();
                };
                self.machine.take(CollectiveLeaseInput::Yielded {
                    owner: connection,
                    holder: global_holder,
                });
                self.drain_outputs()
            }
            collective_lease_request::Kind::AcquireStep(acq) => {
                let Some(&global_holder) = self.client_to_global.get(&(connection, acq.holder))
                else {
                    return Vec::new();
                };
                self.machine.take(CollectiveLeaseInput::AcquireStep {
                    owner: connection,
                    holder: global_holder,
                    seq: acq.seq,
                });
                self.drain_outputs()
            }
            collective_lease_request::Kind::ReleaseStep(rel) => {
                let Some(&global_holder) = self.client_to_global.get(&(connection, rel.holder))
                else {
                    return Vec::new();
                };
                self.machine.take(CollectiveLeaseInput::ReleaseStep {
                    owner: connection,
                    holder: global_holder,
                    seq: rel.seq,
                });
                self.drain_outputs()
            }
        }
    }

    /// Atomically removes all holders and step leases owned by `connection` and returns all
    /// resulting grant/promotion events for surviving connections.
    pub(super) fn disconnect(&mut self, connection: u64) -> Vec<(u64, CollectiveLeaseEvent)> {
        let dropped: Vec<HolderId> = self
            .client_to_global
            .iter()
            .filter_map(|(&(conn, _), &gid)| (conn == connection).then_some(gid))
            .collect();
        self.machine
            .take(CollectiveLeaseInput::Disconnect { owner: connection });
        let events = self.drain_outputs();
        self.client_to_global
            .retain(|&(conn, _), _| conn != connection);
        for gid in dropped {
            self.global_to_client.remove(&gid);
        }
        events
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proto::process::{
        CollectiveLeaseAcquireStep, CollectiveLeaseRegister, CollectiveLeaseReleaseStep,
        CollectiveLeaseUnregister, CollectiveLeaseYielded, GpuRef, collective_lease_event,
    };

    fn gpu(host: &str, device: u32) -> GpuRef {
        GpuRef {
            host: host.to_owned(),
            device,
        }
    }

    fn req(kind: collective_lease_request::Kind) -> CollectiveLeaseRequest {
        CollectiveLeaseRequest { kind: Some(kind) }
    }

    #[test]
    fn arbiter_enforces_cross_connection_exclusion_host_normalization_and_disconnect_cleanup() {
        let mut arbiter = CollectiveArbiter::default();
        let canonical = |h: &str| {
            if h == "old-r0" {
                "r0".to_owned()
            } else {
                h.to_owned()
            }
        };

        // Connection 1 (old binary using previous host name "old-r0") registers TP8 across r0+r1.
        let ev1 = arbiter.handle(
            1,
            req(collective_lease_request::Kind::Register(
                CollectiveLeaseRegister {
                    holder: 10,
                    gpus: vec![
                        gpu("old-r0", 0),
                        gpu("old-r0", 1),
                        gpu("r1", 0),
                        gpu("r1", 1),
                    ],
                },
            )),
            canonical,
        );
        assert_eq!(ev1.len(), 1);
        assert_eq!(ev1[0].0, 1);
        assert!(matches!(
            ev1[0].1.kind,
            Some(collective_lease_event::Kind::Registered(ref r)) if r.holder == 10 && r.exclusive
        ));

        // Connection 2 (new binary using canonical "r0") registers overlapping TP8 across r0+r1.
        let ev2 = arbiter.handle(
            2,
            req(collective_lease_request::Kind::Register(
                CollectiveLeaseRegister {
                    holder: 20,
                    gpus: vec![gpu("r0", 0), gpu("r0", 1), gpu("r1", 0), gpu("r1", 1)],
                },
            )),
            canonical,
        );
        assert_eq!(ev2.len(), 2);
        assert_eq!(ev2[0].0, 1);
        assert!(matches!(
            ev2[0].1.kind,
            Some(collective_lease_event::Kind::RevokeExclusive(ref r)) if r.holder == 10
        ));
        assert_eq!(ev2[1].0, 2);
        assert!(matches!(
            ev2[1].1.kind,
            Some(collective_lease_event::Kind::Registered(ref r)) if r.holder == 20 && !r.exclusive
        ));

        // Connection 2 requests a step while Connection 1 is still Revoking -> must wait.
        let ev_wait = arbiter.handle(
            2,
            req(collective_lease_request::Kind::AcquireStep(
                CollectiveLeaseAcquireStep { holder: 20, seq: 1 },
            )),
            canonical,
        );
        assert!(ev_wait.is_empty());

        // Connection 1 yields -> Connection 2 immediately receives StepGranted(seq=1).
        let ev_yield = arbiter.handle(
            1,
            req(collective_lease_request::Kind::Yielded(
                CollectiveLeaseYielded { holder: 10 },
            )),
            canonical,
        );
        assert_eq!(ev_yield.len(), 1);
        assert_eq!(ev_yield[0].0, 2);
        assert!(matches!(
            ev_yield[0].1.kind,
            Some(collective_lease_event::Kind::StepGranted(ref g)) if g.holder == 20 && g.seq == 1
        ));

        // Connection 1 queues a step while Connection 2 holds active step 1.
        let ev_c1_wait = arbiter.handle(
            1,
            req(collective_lease_request::Kind::AcquireStep(
                CollectiveLeaseAcquireStep { holder: 10, seq: 1 },
            )),
            canonical,
        );
        assert!(ev_c1_wait.is_empty());

        // Connection 2 crashes / disconnects -> Connection 1 immediately gets StepGranted(seq=1).
        let ev_disc = arbiter.disconnect(2);
        assert_eq!(ev_disc.len(), 1);
        assert_eq!(ev_disc[0].0, 1);
        assert!(matches!(
            ev_disc[0].1.kind,
            Some(collective_lease_event::Kind::StepGranted(ref g)) if g.holder == 10 && g.seq == 1
        ));

        // Connection 1 releases step 1 -> automatically promoted back to Exclusive!
        let ev_rel = arbiter.handle(
            1,
            req(collective_lease_request::Kind::ReleaseStep(
                CollectiveLeaseReleaseStep { holder: 10, seq: 1 },
            )),
            canonical,
        );
        assert_eq!(ev_rel.len(), 1);
        assert_eq!(ev_rel[0].0, 1);
        assert!(matches!(
            ev_rel[0].1.kind,
            Some(collective_lease_event::Kind::GrantExclusive(ref g)) if g.holder == 10
        ));

        // Unregister cleans up cleanly.
        let ev_unreg = arbiter.handle(
            1,
            req(collective_lease_request::Kind::Unregister(
                CollectiveLeaseUnregister { holder: 10 },
            )),
            canonical,
        );
        assert!(ev_unreg.is_empty());
    }

    #[test]
    fn duplicate_register_and_disconnect_route_through_verified_machine() {
        let mut arbiter = CollectiveArbiter::default();
        let canonical = |h: &str| h.to_owned();

        // Register connection 1 -> Exclusive.
        let ev1 = arbiter.handle(
            1,
            req(collective_lease_request::Kind::Register(
                CollectiveLeaseRegister {
                    holder: 10,
                    gpus: vec![gpu("r0", 0)],
                },
            )),
            canonical,
        );
        assert!(matches!(
            ev1.as_slice(),
            [(
                1,
                CollectiveLeaseEvent {
                    kind: Some(collective_lease_event::Kind::Registered(r)),
                }
            )] if r.holder == 10 && r.exclusive
        ));

        // Duplicate Register for same (connection, holder) routes through Machine and replays mode.
        let ev_dup = arbiter.handle(
            1,
            req(collective_lease_request::Kind::Register(
                CollectiveLeaseRegister {
                    holder: 10,
                    gpus: vec![gpu("r0", 0)],
                },
            )),
            canonical,
        );
        assert!(matches!(
            ev_dup.as_slice(),
            [(
                1,
                CollectiveLeaseEvent {
                    kind: Some(collective_lease_event::Kind::Registered(r)),
                }
            )] if r.holder == 10 && r.exclusive
        ));

        // Register overlapping connection 2 -> connection 1 transitions to Revoking (non-exclusive).
        let _ = arbiter.handle(
            2,
            req(collective_lease_request::Kind::Register(
                CollectiveLeaseRegister {
                    holder: 20,
                    gpus: vec![gpu("r0", 0)],
                },
            )),
            canonical,
        );
        let ev_dup_contended = arbiter.handle(
            1,
            req(collective_lease_request::Kind::Register(
                CollectiveLeaseRegister {
                    holder: 10,
                    gpus: vec![gpu("r0", 0)],
                },
            )),
            canonical,
        );
        assert!(matches!(
            ev_dup_contended.as_slice(),
            [(
                1,
                CollectiveLeaseEvent {
                    kind: Some(collective_lease_event::Kind::Registered(r)),
                }
            )] if r.holder == 10 && !r.exclusive
        ));

        // Disconnect of unknown connection is forwarded cleanly with empty outputs.
        assert!(arbiter.disconnect(999).is_empty());
    }
}
