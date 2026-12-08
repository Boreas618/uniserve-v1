//! The exec handover: the durable state one daemon image hands the next, and the machine the
//! next image restores from it.

use std::collections::BTreeMap;

// The machine's imports, types and specification.
use super::*;

verus! {

/// The live connections and closed identity ranges as [`Connections::snapshot`] hands them over
/// from a machine that keeps `inv` ([`lemma_inv_hands_over`]): live connections sorted by
/// identity, each open with offsets that fit `usize` and outside every closed range, and the
/// closed ranges well-formed.
pub(super) open spec fn spec_handed_over(
    entries: Seq<(ConnId, ConnectionRecord)>,
    closed: Seq<(ConnId, ConnId)>,
) -> bool {
    &&& entries_sorted(entries)
    &&& ranges_wf(closed)
    &&& forall|i: int| 0 <= i < entries.len() ==> {
        let r = (#[trigger] entries[i]).1;
        &&& r.state == ConnState::Open
        &&& (r.rx_off as int) + r.rx_buf@.len() <= usize::MAX as int
        &&& (r.tx_off as int) + r.tx_buf@.len() <= usize::MAX as int
        &&& !ranges_contains(closed, entries[i].0)
    }
}

/// C3 theorem across the process boundary: what [`Connections::snapshot`] hands over from a
/// machine that keeps `inv` (its live connections and closed identity ranges, which it copies)
/// is a handover `try_restore_entries` reproduces exactly (`spec_handed_over`), so the next
/// image's machine holds every live connection with its offsets and buffered bytes and every
/// closed identity of the image that executed it.
pub(super) proof fn lemma_inv_hands_over(m: Connections)
    requires
        m.inv(),
    ensures
        spec_handed_over(m.connections@, m.closed_ranges@),
{
    assert forall|i: int| 0 <= i < m.connections@.len() implies {
        let r = (#[trigger] m.connections@[i]).1;
        &&& r.state == ConnState::Open
        &&& (r.rx_off as int) + r.rx_buf@.len() <= usize::MAX as int
        &&& (r.tx_off as int) + r.tx_buf@.len() <= usize::MAX as int
        &&& !ranges_contains(m.closed_ranges@, m.connections@[i].0)
    } by {
        m.lemma_inv_conn_at(i);
        lemma_entries_map_at(m.connections@, i);
    };
}

impl Connections {
    /// Validates and builds the sorted live connection table and its ghost histories against
    /// well-formed `closed_ranges`, failing closed on any non-`Open` record, live/closed overlap,
    /// offset overflow, or duplicate connection ID.
    fn build_restored_conns(
        entries: Vec<(ConnId, ConnectionRecord)>,
        closed_ranges: &Vec<(ConnId, ConnId)>,
    ) -> (res: Result<
        (
            Vec<(ConnId, ConnectionRecord)>,
            Ghost<Map<ConnId, Seq<u8>>>,
            Ghost<Map<ConnId, Seq<u8>>>,
        ),
        &'static str,
    >)
        requires
            ranges_wf(closed_ranges@),
        ensures
            spec_handed_over(entries@, closed_ranges@) ==> res.is_ok(),
            match res {
                Ok((sorted_conns, ghost_rx_delivered, ghost_tx_written)) => {
                    &&& entries_sorted(sorted_conns@)
                    &&& forall|c: ConnId|
                        !(entries_to_map(sorted_conns@).dom().contains(c)
                            && #[trigger] ranges_contains(closed_ranges@, c))
                    &&& ghost_rx_delivered@.dom() =~= entries_to_map(sorted_conns@).dom()
                    &&& ghost_tx_written@.dom() =~= entries_to_map(sorted_conns@).dom()
                    &&& forall|k: int| 0 <= k < sorted_conns@.len() ==> {
                        let cid = (#[trigger] sorted_conns@[k]).0;
                        let r = sorted_conns@[k].1;
                        &&& r.state == ConnState::Open
                        &&& ghost_rx_delivered@.dom().contains(cid)
                        &&& ghost_rx_delivered@[cid].len() == r.rx_off as int
                        &&& ghost_tx_written@.dom().contains(cid)
                        &&& ghost_tx_written@[cid].len() == r.tx_off as int
                        &&& (r.rx_off as int) + r.rx_buf@.len() <= usize::MAX as int
                        &&& (r.tx_off as int) + r.tx_buf@.len() <= usize::MAX as int
                    }
                    &&& (spec_handed_over(entries@, closed_ranges@) ==>
                        entries_to_map(sorted_conns@) =~= entries_to_map(entries@))
                }
                Err(_) => !spec_handed_over(entries@, closed_ranges@),
            },
    {
        let mut sorted_conns: Vec<(ConnId, ConnectionRecord)> = Vec::with_capacity(entries.len());
        let mut ghost_rx_delivered: Ghost<Map<ConnId, Seq<u8>>> = Ghost(Map::empty());
        let mut ghost_tx_written: Ghost<Map<ConnId, Seq<u8>>> = Ghost(Map::empty());
        let ghost handed = spec_handed_over(entries@, closed_ranges@);
        let ghost given = entries@;

        proof {
            assert forall|c: ConnId| !entries_to_map(sorted_conns@).dom().contains(c) by {
                lemma_entries_map_absent(sorted_conns@, c);
            };
            assert(ghost_rx_delivered@.dom() =~= entries_to_map(sorted_conns@).dom());
            assert(ghost_tx_written@.dom() =~= entries_to_map(sorted_conns@).dom());
            assert(sorted_conns@ =~= given.subrange(0, 0));
        }

        let mut remaining = entries;
        let n = remaining.len();
        let mut j: usize = 0;
        while j < n
            invariant
                j <= n,
                remaining@.len() == n,
                given == entries@,
                given.len() == n,
                forall|k: int| j <= k < n ==> remaining@[k] == given[k],
                handed == spec_handed_over(given, closed_ranges@),
                ranges_wf(closed_ranges@),
                entries_sorted(sorted_conns@),
                forall|c: ConnId|
                    !(entries_to_map(sorted_conns@).dom().contains(c)
                        && #[trigger] ranges_contains(closed_ranges@, c)),
                ghost_rx_delivered@.dom() =~= entries_to_map(sorted_conns@).dom(),
                ghost_tx_written@.dom() =~= entries_to_map(sorted_conns@).dom(),
                forall|k: int| 0 <= k < sorted_conns@.len() ==> {
                    let cid = (#[trigger] sorted_conns@[k]).0;
                    let r = sorted_conns@[k].1;
                    &&& r.state == ConnState::Open
                    &&& ghost_rx_delivered@.dom().contains(cid)
                    &&& ghost_rx_delivered@[cid].len() == r.rx_off as int
                    &&& ghost_tx_written@.dom().contains(cid)
                    &&& ghost_tx_written@[cid].len() == r.tx_off as int
                    &&& (r.rx_off as int) + r.rx_buf@.len() <= usize::MAX as int
                    &&& (r.tx_off as int) + r.tx_buf@.len() <= usize::MAX as int
                },
                handed ==> entries_to_map(sorted_conns@) =~= entries_to_map(given.subrange(0, j as int)),
            decreases n - j,
        {
            let (cid, rec) = vec_replace(&mut remaining, j, (0u64, ConnectionRecord::default()));
            proof {
                assert((cid, rec) == given[j as int]);
                if handed {
                    assert(given[j as int].1.state == ConnState::Open);
                    assert(!ranges_contains(closed_ranges@, given[j as int].0));
                    assert((given[j as int].1.rx_off as int) + given[j as int].1.rx_buf@.len() <= usize::MAX as int);
                    assert((given[j as int].1.tx_off as int) + given[j as int].1.tx_buf@.len() <= usize::MAX as int);
                    lemma_entries_prefix_map(given, j as int);
                }
            }
            match rec.state {
                ConnState::Open => {}
                _ => {
                    proof {
                        assert(!handed);
                    }
                    return Err("snapshot contains a non-open connection record");
                }
            }
            if range_contains(closed_ranges, cid).is_ok() {
                proof {
                    assert(!handed);
                }
                return Err("snapshot live connection overlaps closed ranges");
            }
            if rec.rx_off > usize::MAX - rec.rx_buf.len()
                || rec.tx_off > usize::MAX - rec.tx_buf.len()
            {
                proof {
                    assert(!handed);
                }
                return Err("snapshot connection offset overflows buffer length");
            }
            let ins = match entries_search(&sorted_conns, cid) {
                Ok(_) => {
                    proof {
                        if handed {
                            lemma_entries_dom_index(given.subrange(0, j as int), cid);
                            let k = choose|k: int|
                                0 <= k < j as int && given.subrange(0, j as int)[k].0 == cid;
                            assert(given[k].0 == cid);
                            assert(given[k].0 < given[j as int].0);
                        }
                    }
                    return Err("snapshot contains duplicate connection id");
                }
                Err(ins) => ins,
            };
            let ghost prev_conns = sorted_conns@;
            let ghost rx_prefix = Seq::new(rec.rx_off as nat, |_idx: int| 0u8);
            let ghost tx_prefix = Seq::new(rec.tx_off as nat, |_idx: int| 0u8);
            entries_insert_at(&mut sorted_conns, ins, cid, rec);
            ghost_rx_delivered = Ghost(ghost_rx_delivered@.insert(cid, rx_prefix));
            ghost_tx_written = Ghost(ghost_tx_written@.insert(cid, tx_prefix));
            proof {
                assert(ghost_rx_delivered@.dom() =~= entries_to_map(sorted_conns@).dom());
                assert(ghost_tx_written@.dom() =~= entries_to_map(sorted_conns@).dom());
                assert forall|k: int| 0 <= k < sorted_conns@.len() implies {
                    let id = (#[trigger] sorted_conns@[k]).0;
                    let r = sorted_conns@[k].1;
                    &&& r.state == ConnState::Open
                    &&& ghost_rx_delivered@.dom().contains(id)
                    &&& ghost_rx_delivered@[id].len() == r.rx_off as int
                    &&& ghost_tx_written@.dom().contains(id)
                    &&& ghost_tx_written@[id].len() == r.tx_off as int
                    &&& (r.rx_off as int) + r.rx_buf@.len() <= usize::MAX as int
                    &&& (r.tx_off as int) + r.tx_buf@.len() <= usize::MAX as int
                } by {
                    lemma_entries_map_at(sorted_conns@, k);
                    let id = sorted_conns@[k].0;
                    if id != cid {
                        lemma_entries_dom_index(prev_conns, id);
                        let old_k = choose|old_k: int|
                            0 <= old_k < prev_conns.len() && prev_conns[old_k].0 == id;
                        lemma_entries_map_at(prev_conns, old_k);
                        assert(prev_conns[old_k].0 == id);
                    }
                };
            }
            j += 1;
        }
        proof {
            assert(given.subrange(0, n as int) =~= given);
        }
        Ok((sorted_conns, ghost_rx_delivered, ghost_tx_written))
    }

    /// Verified fail-closed restoration helper used by [`Connections::restore`]: returns the
    /// machine of the next image in the middle of the exec's handover (`execing`, intake stopped,
    /// no take or accept outstanding, no output queued) when all invariants hold, or `Err` on any
    /// corrupt snapshot (malformed `closed` ranges, non-`Open` record, live/closed overlap,
    /// offset overflow, or duplicate connection ID). When the parts satisfy
    /// [`spec_handed_over`], always succeeds and reproduces the handed-over state verbatim.
    pub(super) fn try_restore_entries(
        listeners: Vec<ListenerId>,
        entries: Vec<(ConnId, ConnectionRecord)>,
        closed: Vec<(ConnId, ConnId)>,
        exec_count: u64,
        engine_alive: bool,
        engine_gen: EngineGen,
        loss_count: u64,
    ) -> (res: Result<Self, &'static str>)
        ensures
            spec_handed_over(entries@, closed@) ==> res.is_ok(),
            match res {
                Ok(machine) => {
                    &&& machine.inv()
                    &&& machine.spec_execing()
                    &&& !machine.spec_intake_open()
                    &&& machine.spec_taking() == 0
                    &&& machine.spec_dialing() == 0
                    &&& machine.spec_listeners() =~= listeners@.to_set()
                    &&& machine.spec_exec_count() == exec_count
                    &&& machine.spec_engine_alive() == engine_alive
                    &&& machine.spec_engine_gen() == engine_gen
                    &&& machine.spec_loss_count() == loss_count
                    &&& forall|c: ConnId| machine.spec_flight(c).is_none()
                    &&& forall|c: ConnId| machine.spec_peek_off(c) == 0
                    &&& machine.spec_outputs() =~= Seq::<Output>::empty()
                    &&& (spec_handed_over(entries@, closed@) ==> {
                        &&& entries_to_map(machine.connections@) =~= entries_to_map(entries@)
                        &&& machine.closed_ranges@ =~= closed@
                    })
                }
                Err(_) => !spec_handed_over(entries@, closed@),
            },
    {
        if !ranges_check(&closed) {
            return Err("closed connection ranges are not well-formed");
        }
        let sorted_listeners = sort_listeners(listeners);
        let (sorted_conns, ghost_rx_delivered, ghost_tx_written) =
            match Self::build_restored_conns(entries, &closed) {
                Ok(built) => built,
                Err(msg) => return Err(msg),
            };
        let res = Self {
            listeners: sorted_listeners,
            connections: sorted_conns,
            closed_ranges: closed,
            execing: true,
            exec_count,
            intake_open: false,
            taking: 0,
            dialing: 0,
            engine_alive,
            engine_gen,
            loss_count,
            accept_flight: Vec::new(),
            outputs: FifoQueue::new(),
            refused: 0,
            ghost_rx_delivered,
            ghost_tx_written,
            ghost_closed: Ghost(Map::empty()),
        };
        proof {
            assert forall|c: ConnId| !entries_to_map(res.accept_flight@).dom().contains(c) by {
                lemma_entries_map_absent(res.accept_flight@, c);
            };
        }
        Ok(res)
    }
}

} // verus!

/// Durable daemon state serialized across in-place `exec` handovers (C3).
// Keep single-line serde cfg_attr intact for verus_core.sh's line-based audit.
#[rustfmt::skip]
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Serialize))]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Deserialize))]
pub struct HandoffSnapshot {
    pub listeners: Vec<ListenerId>,
    pub connections: BTreeMap<ConnId, ConnectionRecord>,
    /// Coalesced inclusive ranges `[lo, hi]` of closed connection identities, which the next
    /// image never reuses.
    pub closed: Vec<(ConnId, ConnId)>,
    pub exec_count: u64,
    pub engine_alive: bool,
    pub engine_gen: EngineGen,
    pub loss_count: u64,
}

impl Connections {
    /// The daemon's durable state for the next image of the exec `handover` holds: the
    /// listeners, every live connection with its offsets and unconsumed/unwritten bytes, the
    /// closed connection identities, and the exec, engine and loss counters. Only a machine
    /// held for a handover is handed over.
    pub fn snapshot(&self, handover: &Handover) -> HandoffSnapshot {
        assert_eq!(
            handover.exec_count, self.exec_count,
            "handover exec_count {} does not match machine exec_count {}",
            handover.exec_count, self.exec_count
        );
        assert!(
            self.execing || self.exec_count == 0,
            "snapshot requires an active handover (machine is not execing)"
        );
        HandoffSnapshot {
            listeners: self.listeners.clone(),
            connections: self.connections.iter().cloned().collect(),
            closed: self.closed_ranges.clone(),
            exec_count: self.exec_count,
            engine_alive: self.engine_alive,
            engine_gen: self.engine_gen,
            loss_count: self.loss_count,
        }
    }

    /// Restores the machine in the new daemon image during `exec` handover (`execing = true`,
    /// intake stopped), beside the [`Resumed`] whose [`Resumed::finished`] reports the image's
    /// adoption of the handed descriptors ([`Input::DaemonExecFinish`]). Restoring a
    /// [`Self::snapshot`] of a machine yields that machine's listeners, live connections with
    /// their offsets and buffered bytes, closed identities and counters exactly
    /// (`try_restore_entries`, `lemma_inv_hands_over`); no accept is in flight and no output
    /// queued. Corrupt snapshots fail closed rather than silently dropping closed ranges or
    /// clamping offsets.
    /// Nor did any handler peek a frame: the next image's backend holds none of the frames the
    /// image that executed it assembled, so its first call on a connection hands the whole
    /// frame with a peek offset of 0 (C5).
    pub fn restore(snapshot: HandoffSnapshot) -> (Self, Resumed) {
        let exec_count = snapshot.exec_count;
        let machine = Self::try_restore_entries(
            snapshot.listeners,
            snapshot.connections.into_iter().collect(),
            snapshot.closed,
            snapshot.exec_count,
            snapshot.engine_alive,
            snapshot.engine_gen,
            snapshot.loss_count,
        )
        .unwrap_or_else(|msg| panic!("corrupt handoff snapshot: {msg}"));
        (machine, Resumed { exec_count })
    }
}
