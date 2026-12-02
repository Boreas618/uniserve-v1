//! The exec handover: the durable state one daemon image hands the next, and the machine the
//! next image restores from it.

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
    &&& conns_sorted(entries)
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
/// is a handover `restore_entries` reproduces exactly (`spec_handed_over`), so the next image's
/// machine holds every live connection with its offsets and buffered bytes and every closed
/// identity of the image that executed it.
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
        lemma_conns_map_at(m.connections@, i);
    };
}

impl Connections {
    /// Verified core restoration helper used by [`Connections::restore`]: the machine of the
    /// next image, in the middle of the exec's handover (`execing`, intake stopped, no take or
    /// accept outstanding, no output queued), with `listeners`, the live connections `entries`,
    /// the closed identity ranges `closed`, and the counters. When the parts are what
    /// [`Connections::snapshot`] hands over from a machine that keeps `inv`
    /// ([`lemma_inv_hands_over`]), the restored machine holds exactly those live connections,
    /// each with its offsets and buffered bytes, and exactly those closed identities; parts that
    /// are not are restored to the nearest state that keeps `inv`.
    #[verifier::rlimit(100)]
    pub(super) fn restore_entries(
        listeners: Vec<ListenerId>,
        entries: Vec<(ConnId, ConnectionRecord)>,
        closed: Vec<(ConnId, ConnId)>,
        exec_count: u64,
        engine_alive: bool,
        engine_gen: EngineGen,
        loss_count: u64,
    ) -> (res: Self)
        ensures
            res.inv(),
            res.spec_execing(),
            !res.spec_intake_open(),
            res.spec_taking() == 0,
            res.spec_dialing() == 0,
            res.spec_listeners() =~= listeners@.to_set(),
            res.spec_exec_count() == exec_count,
            res.spec_engine_alive() == engine_alive,
            res.spec_engine_gen() == engine_gen,
            res.spec_loss_count() == loss_count,
            forall|c: ConnId| res.spec_flight(c).is_none(),
            forall|c: ConnId| res.spec_peek_off(c) == 0,
            res.spec_outputs() =~= Seq::<Output>::empty(),
            spec_handed_over(entries@, closed@) ==> {
                &&& conns_to_map(res.connections@) =~= conns_to_map(entries@)
                &&& res.closed_ranges@ =~= closed@
            },
    {
        let mut sorted_listeners: Vec<ListenerId> = Vec::with_capacity(listeners.len());
        let mut i: usize = 0;
        while i < listeners.len()
            invariant
                i <= listeners@.len(),
                listeners_sorted(sorted_listeners@),
                sorted_listeners@.to_set() =~= listeners@.subrange(0, i as int).to_set(),
            decreases listeners@.len() - i,
        {
            let lid = listeners[i];
            listener_insert_sorted(&mut sorted_listeners, lid);
            proof {
                let next_sub = listeners@.subrange(0, (i + 1) as int);
                let prev_sub = listeners@.subrange(0, i as int);
                assert(next_sub =~= prev_sub.push(lid));
                assert forall|x: ListenerId|
                    next_sub.to_set().contains(x) <==> prev_sub.to_set().insert(lid).contains(x)
                by {
                    if next_sub.to_set().contains(x) {
                        let k = choose|k: int| 0 <= k < next_sub.len() && next_sub[k] == x;
                        if k < i as int {
                            assert(prev_sub[k] == x);
                        }
                    }
                    if prev_sub.to_set().contains(x) {
                        let k = choose|k: int| 0 <= k < prev_sub.len() && prev_sub[k] == x;
                        assert(next_sub[k] == x);
                    }
                    if x == lid {
                        assert(next_sub[i as int] == lid);
                    }
                };
            }
            i += 1;
        }
        proof {
            assert(listeners@.subrange(0, listeners@.len() as int) =~= listeners@);
        }

        // The closed identities first: a well-formed range set is adopted as it is, and a live
        // connection inside one of its ranges is not restored (identities are never reused).
        let ghost closed_given = closed@;
        let closed_ranges: Vec<(ConnId, ConnId)> = if ranges_check(&closed) {
            closed
        } else {
            Vec::new()
        };
        let ghost closed_view = closed_ranges@;
        proof {
            if !ranges_wf(closed_given) {
                assert(ranges_wf(closed_view)) by {
                    reveal(ranges_wf);
                };
                assert forall|c: ConnId| !#[trigger] ranges_contains(closed_view, c) by {
                    lemma_ranges_empty_absent(closed_view, c);
                };
            }
        }
        // A closed connection's history is ghost, and the image that closed it kept it.
        let ghost_closed: Ghost<Map<ConnId, GhostClosedRecord>> = Ghost(Map::empty());

        let mut sorted_conns: Vec<(ConnId, ConnectionRecord)> = Vec::with_capacity(entries.len());
        let mut ghost_rx_delivered: Ghost<Map<ConnId, Seq<u8>>> = Ghost(Map::empty());
        let mut ghost_tx_written: Ghost<Map<ConnId, Seq<u8>>> = Ghost(Map::empty());
        let ghost handed = spec_handed_over(entries@, closed_given);
        let ghost given = entries@;

        proof {
            assert forall|c: ConnId| !conns_to_map(sorted_conns@).dom().contains(c) by {
                lemma_conns_map_absent(sorted_conns@, c);
            };
            assert(ghost_rx_delivered@.dom() =~= conns_to_map(sorted_conns@).dom());
            assert(ghost_tx_written@.dom() =~= conns_to_map(sorted_conns@).dom());
            assert(sorted_conns@ =~= given.subrange(0, 0));
        }

        let mut entries = entries;
        let n = entries.len();
        let mut j: usize = 0;
        while j < n
            invariant
                j <= n,
                entries@.len() == n,
                given.len() == n,
                forall|k: int| j <= k < n ==> entries@[k] == given[k],
                handed == spec_handed_over(given, closed_given),
                handed ==> closed_view == closed_given,
                closed_view == closed_ranges@,
                conns_sorted(sorted_conns@),
                ranges_wf(closed_ranges@),
                forall|c: ConnId|
                    !(conns_to_map(sorted_conns@).dom().contains(c)
                        && ranges_contains(closed_ranges@, c)),
                forall|c: ConnId|
                    ghost_closed@.dom().contains(c) ==> ranges_contains(closed_ranges@, c),
                forall|c: ConnId| ghost_closed@.dom().contains(c) ==> {
                    let g = #[trigger] ghost_closed@[c];
                    (g.rx_off as int) <= g.rx_buf.len() && (g.tx_off as int) <= g.tx_buf.len()
                },
                ghost_rx_delivered@.dom() =~= conns_to_map(sorted_conns@).dom(),
                ghost_tx_written@.dom() =~= conns_to_map(sorted_conns@).dom(),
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
                handed ==> conns_to_map(sorted_conns@) =~= conns_to_map(given.subrange(0, j as int)),
            decreases n - j,
        {
            let (cid, mut rec) = vec_replace(&mut entries, j, (0u64, ConnectionRecord::default()));
            proof {
                assert((cid, rec) == given[j as int]);
                if handed {
                    assert(given[j as int].1.state == ConnState::Open);
                    assert(!ranges_contains(closed_given, given[j as int].0));
                    lemma_conns_prefix_map(given, j as int);
                }
            }
            if matches!(rec.state, ConnState::Open) && range_contains(&closed_ranges, cid).is_err() {
                let max_rx_off = usize::MAX - rec.rx_buf.len();
                if rec.rx_off > max_rx_off {
                    rec.rx_off = max_rx_off;
                }
                let max_tx_off = usize::MAX - rec.tx_buf.len();
                if rec.tx_off > max_tx_off {
                    rec.tx_off = max_tx_off;
                }
                proof {
                    if handed {
                        assert(rec == given[j as int].1);
                    }
                }
                let ghost prev_conns = sorted_conns@;
                let ghost rx_prefix = Seq::new(rec.rx_off as nat, |_idx: int| 0u8);
                let ghost tx_prefix = Seq::new(rec.tx_off as nat, |_idx: int| 0u8);
                conn_upsert(&mut sorted_conns, cid, rec);
                ghost_rx_delivered = Ghost(ghost_rx_delivered@.insert(cid, rx_prefix));
                ghost_tx_written = Ghost(ghost_tx_written@.insert(cid, tx_prefix));
                proof {
                    assert(ghost_rx_delivered@.dom() =~= conns_to_map(sorted_conns@).dom());
                    assert(ghost_tx_written@.dom() =~= conns_to_map(sorted_conns@).dom());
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
                        lemma_conns_map_at(sorted_conns@, k);
                        let id = sorted_conns@[k].0;
                        if id != cid {
                            lemma_conns_dom_index(prev_conns, id);
                            let old_k = choose|old_k: int|
                                0 <= old_k < prev_conns.len() && prev_conns[old_k].0 == id;
                            lemma_conns_map_at(prev_conns, old_k);
                            assert(prev_conns[old_k].0 == id);
                        }
                    };
                }
            }
            j += 1;
        }
        proof {
            assert(given.subrange(0, n as int) =~= given);
        }

        let res = Self {
            listeners: sorted_listeners,
            connections: sorted_conns,
            closed_ranges,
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
            ghost_closed,
        };
        proof {
            assert forall|c: ConnId| !flights_to_map(res.accept_flight@).dom().contains(c) by {
                lemma_flights_map_absent(res.accept_flight@, c);
            };
        }
        res
    }
}

} // verus!

/// Durable daemon state serialized across in-place `exec` handovers (C3).
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(
    all(not(verus_keep_ghost), feature = "serde"),
    derive(serde::Serialize)
)]
#[cfg_attr(
    all(not(verus_keep_ghost), feature = "serde"),
    derive(serde::Deserialize)
)]
pub struct HandoffSnapshot {
    pub listeners: Vec<ListenerId>,
    pub connections: BTreeMap<ConnId, ConnectionRecord>,
    /// Coalesced inclusive ranges `[lo, hi]` of closed connection identities, which the next
    /// image never reuses.
    #[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), serde(default))]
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
        debug_assert_eq!(handover.exec_count, self.exec_count);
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
    /// (`restore_entries`, `lemma_inv_hands_over`); no accept is in flight and no output queued.
    /// Nor did any handler peek a frame: the next image's backend holds none of the frames the
    /// image that executed it assembled, so its first call on a connection hands the whole
    /// frame with a peek offset of 0 (C5).
    pub fn restore(snapshot: HandoffSnapshot) -> (Self, Resumed) {
        let exec_count = snapshot.exec_count;
        let machine = Self::restore_entries(
            snapshot.listeners,
            snapshot.connections.into_iter().collect(),
            snapshot.closed,
            snapshot.exec_count,
            snapshot.engine_alive,
            snapshot.engine_gen,
            snapshot.loss_count,
        );
        (machine, Resumed { exec_count })
    }
}
