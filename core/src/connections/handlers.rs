//! The action handlers, one per `Connections.tla` action: each performs its action on the
//! machine or refuses the input with a fault that leaves the machine unchanged.

// The machine's imports, types and specification.
use super::*;

verus! {

impl Connections {
    pub(super) proof fn lemma_inv_conn_at(&self, i: int)
        requires
            self.spec_inv(),
            0 <= i < self.connections@.len(),
        ensures
            self.connections@[i].1.state == ConnState::Open,
            self.ghost_rx_delivered@.dom().contains(self.connections@[i].0),
            self.ghost_rx_delivered@[self.connections@[i].0].len()
                == self.connections@[i].1.rx_off as int,
            self.ghost_tx_written@.dom().contains(self.connections@[i].0),
            self.ghost_tx_written@[self.connections@[i].0].len()
                == self.connections@[i].1.tx_off as int,
            (self.connections@[i].1.rx_off as int) + self.connections@[i].1.rx_buf@.len()
                <= usize::MAX as int,
            (self.connections@[i].1.tx_off as int) + self.connections@[i].1.tx_buf@.len()
                <= usize::MAX as int,
    {
        let cid = self.connections@[i].0;
        let r = self.connections@[i].1;
        assert(r.state == ConnState::Open
            && self.ghost_rx_delivered@.dom().contains(cid)
            && self.ghost_tx_written@.dom().contains(cid));
    }

    pub(super) proof fn lemma_inv_flight_at(&self, i: int)
        requires
            self.spec_inv(),
            0 <= i < self.accept_flight@.len(),
        ensures
            self.engine_alive,
            entries_to_map(self.connections@).dom().contains(self.accept_flight@[i].0),
            entries_to_map(self.connections@)[self.accept_flight@[i].0].state == ConnState::Open,
            self.accept_flight@[i].1.generation == self.engine_gen,
            self.accept_flight@[i].1.off
                == entries_to_map(self.connections@)[self.accept_flight@[i].0].rx_off,
            self.accept_flight@[i].1.len >= 1,
            self.accept_flight@[i].1.peek_off <= self.accept_flight@[i].1.len,
            (self.accept_flight@[i].1.len as int)
                <= entries_to_map(self.connections@)[self.accept_flight@[i].0].rx_buf@.len(),
    {
        let cid = self.accept_flight@[i].0;
        let fl = self.accept_flight@[i].1;
        assert(entries_to_map(self.connections@).dom().contains(cid) && fl.len >= 1);
    }

    pub(super) fn fault(&mut self, fault: ConnectionError)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            Self::spec_stutter_fault(*old(self), *final(self)),
    {
        let ghost f = fault;
        self.outputs.push_back(Output::Fault(fault));
        self.refused = self.refused.saturating_add(1);
        proof {
            assert(Self::spec_all_state_unchanged(*old(self), *self));
            assert(self.spec_outputs() =~= old(self).spec_outputs().push(Output::Fault(f)));
        }
    }

    /// Inserts a fresh `Open` record for an unused `connection` and initializes its ghost streams,
    /// leaving all other state untouched.
    fn open_conn(&mut self, connection: ConnId)
        requires
            old(self).inv(),
            old(self).spec_cstate(connection) == ConnState::Unused,
        ensures
            final(self).inv(),
            final(self).spec_listeners() == old(self).spec_listeners(),
            final(self).spec_execing() == old(self).spec_execing(),
            final(self).spec_exec_count() == old(self).spec_exec_count(),
            Self::spec_intake_unchanged(*old(self), *final(self)),
            Self::spec_engine_unchanged(*old(self), *final(self)),
            final(self).spec_refusals() == old(self).spec_refusals(),
            final(self).spec_outputs() == old(self).spec_outputs(),
            final(self).spec_cstate(connection) == ConnState::Open,
            final(self).spec_rx_buf(connection) == old(self).spec_rx_buf(connection),
            final(self).spec_rx_off(connection) == old(self).spec_rx_off(connection),
            final(self).spec_tx_buf(connection) == old(self).spec_tx_buf(connection),
            final(self).spec_tx_off(connection) == old(self).spec_tx_off(connection),
            forall|c: ConnId| c != connection ==> Self::spec_conn_unchanged(*old(self), *final(self), c),
    {
        let rec = ConnectionRecord {
            state: ConnState::Open,
            rx_buf: Vec::new(),
            rx_off: 0,
            tx_buf: Vec::new(),
            tx_off: 0,
        };
        entries_upsert(&mut self.connections, connection, rec);
        self.ghost_rx_delivered = Ghost(self.ghost_rx_delivered@.insert(connection, Seq::empty()));
        self.ghost_tx_written = Ghost(self.ghost_tx_written@.insert(connection, Seq::empty()));
        proof {
            assert(self.ghost_rx_delivered@.dom() =~= entries_to_map(self.connections@).dom());
            assert(self.ghost_tx_written@.dom() =~= entries_to_map(self.connections@).dom());
            assert forall|i: int| 0 <= i < self.connections@.len() implies {
                let id = (#[trigger] self.connections@[i]).0;
                let r = self.connections@[i].1;
                &&& r.state == ConnState::Open
                &&& self.ghost_rx_delivered@.dom().contains(id)
                &&& self.ghost_rx_delivered@[id].len() == r.rx_off as int
                &&& self.ghost_tx_written@.dom().contains(id)
                &&& self.ghost_tx_written@[id].len() == r.tx_off as int
                &&& (r.rx_off as int) + r.rx_buf@.len() <= usize::MAX as int
                &&& (r.tx_off as int) + r.tx_buf@.len() <= usize::MAX as int
            } by {
                lemma_entries_map_at(self.connections@, i);
                let id = self.connections@[i].0;
                if id != connection {
                    lemma_entries_dom_index(old(self).connections@, id);
                    let old_i = choose|old_i: int| 0 <= old_i < old(self).connections@.len()
                        && old(self).connections@[old_i].0 == id;
                    lemma_entries_map_at(old(self).connections@, old_i);
                    old(self).lemma_inv_conn_at(old_i);
                }
            };
            assert forall|i: int| 0 <= i < self.accept_flight@.len() implies {
                let cid = (#[trigger] self.accept_flight@[i]).0;
                let fl = self.accept_flight@[i].1;
                &&& self.engine_alive
                &&& entries_to_map(self.connections@).dom().contains(cid)
                &&& entries_to_map(self.connections@)[cid].state == ConnState::Open
                &&& fl.generation == self.engine_gen
                &&& fl.off == entries_to_map(self.connections@)[cid].rx_off
                &&& fl.len >= 1
                &&& fl.peek_off <= fl.len
                &&& (fl.len as int) <= entries_to_map(self.connections@)[cid].rx_buf@.len()
            } by {
                old(self).lemma_inv_flight_at(i);
                let cid = self.accept_flight@[i].0;
                assert(cid != connection);
            };
            assert(self.spec_rx_buf(connection) =~= Seq::empty());
            assert(self.spec_tx_buf(connection) =~= Seq::empty());
        }
    }

    /// Evicts open connection `connection` at sorted index `c_idx`, records it in `closed_ranges`
    /// and `ghost_closed`, drops any accept flight/peek entry, and emits `Output::Close`.
    fn close_open_at(&mut self, c_idx: usize, connection: ConnId)
        requires
            old(self).inv(),
            !old(self).execing,
            c_idx < old(self).connections@.len(),
            old(self).connections@[c_idx as int].0 == connection,
        ensures
            final(self).inv(),
            final(self).spec_listeners() == old(self).spec_listeners(),
            final(self).spec_execing() == old(self).spec_execing(),
            final(self).spec_exec_count() == old(self).spec_exec_count(),
            Self::spec_intake_unchanged(*old(self), *final(self)),
            final(self).spec_engine_alive() == old(self).spec_engine_alive(),
            final(self).spec_engine_gen() == old(self).spec_engine_gen(),
            final(self).spec_loss_count() == old(self).spec_loss_count(),
            final(self).spec_flight(connection).is_none(),
            forall|c: ConnId| c != connection ==> final(self).spec_flight(c) == old(self).spec_flight(c),
            final(self).spec_peek_off(connection) == 0,
            forall|c: ConnId| c != connection ==> final(self).spec_peek_off(c) == old(self).spec_peek_off(c),
            final(self).spec_cstate(connection) == ConnState::Closed,
            final(self).spec_rx_buf(connection) == old(self).spec_rx_buf(connection),
            final(self).spec_rx_off(connection) == old(self).spec_rx_off(connection),
            final(self).spec_tx_buf(connection) == old(self).spec_tx_buf(connection),
            final(self).spec_tx_off(connection) == old(self).spec_tx_off(connection),
            forall|c: ConnId| c != connection ==> Self::spec_conn_unchanged(*old(self), *final(self), c),
            final(self).spec_refusals() == old(self).spec_refusals(),
            final(self).spec_outputs() == old(self).spec_outputs().push(Output::spec_close(connection)),
    {
        proof {
            self.lemma_inv_conn_at(c_idx as int);
            lemma_entries_map_at(self.connections@, c_idx as int);
        }
        let ghost old_del = self.ghost_rx_delivered@[connection];
        let ghost old_wr = self.ghost_tx_written@[connection];
        let (_, _old_rec) = entries_remove_at(&mut self.connections, c_idx);
        let ghost closed_hist = GhostClosedRecord {
            rx_buf: old_del + _old_rec.rx_buf@,
            rx_off: _old_rec.rx_off,
            tx_buf: old_wr + _old_rec.tx_buf@,
            tx_off: _old_rec.tx_off,
        };
        range_insert(&mut self.closed_ranges, connection);
        self.ghost_rx_delivered = Ghost(self.ghost_rx_delivered@.remove(connection));
        self.ghost_tx_written = Ghost(self.ghost_tx_written@.remove(connection));
        self.ghost_closed = Ghost(self.ghost_closed@.insert(connection, closed_hist));
        entries_remove(&mut self.accept_flight, connection);
        self.outputs.push_back(Output::Close(Close { connection }));
        proof {
            assert(self.ghost_rx_delivered@.dom() =~= entries_to_map(self.connections@).dom());
            assert(self.ghost_tx_written@.dom() =~= entries_to_map(self.connections@).dom());
            assert forall|i: int| 0 <= i < self.connections@.len() implies {
                let id = (#[trigger] self.connections@[i]).0;
                let r = self.connections@[i].1;
                &&& r.state == ConnState::Open
                &&& self.ghost_rx_delivered@.dom().contains(id)
                &&& self.ghost_rx_delivered@[id].len() == r.rx_off as int
                &&& self.ghost_tx_written@.dom().contains(id)
                &&& self.ghost_tx_written@[id].len() == r.tx_off as int
                &&& (r.rx_off as int) + r.rx_buf@.len() <= usize::MAX as int
                &&& (r.tx_off as int) + r.tx_buf@.len() <= usize::MAX as int
            } by {
                lemma_entries_map_at(self.connections@, i);
                let id = self.connections@[i].0;
                assert(id != connection);
                lemma_entries_dom_index(old(self).connections@, id);
                let old_i = choose|old_i: int| 0 <= old_i < old(self).connections@.len()
                    && old(self).connections@[old_i].0 == id;
                lemma_entries_map_at(old(self).connections@, old_i);
                old(self).lemma_inv_conn_at(old_i);
            };
            assert forall|i: int| 0 <= i < self.accept_flight@.len() implies {
                let cid = (#[trigger] self.accept_flight@[i]).0;
                let fl = self.accept_flight@[i].1;
                &&& self.engine_alive
                &&& entries_to_map(self.connections@).dom().contains(cid)
                &&& entries_to_map(self.connections@)[cid].state == ConnState::Open
                &&& fl.generation == self.engine_gen
                &&& fl.off == entries_to_map(self.connections@)[cid].rx_off
                &&& fl.len >= 1
                &&& fl.peek_off <= fl.len
                &&& (fl.len as int) <= entries_to_map(self.connections@)[cid].rx_buf@.len()
            } by {
                lemma_entries_map_at(self.accept_flight@, i);
                let cid = self.accept_flight@[i].0;
                assert(cid != connection);
                lemma_entries_dom_index(old(self).accept_flight@, cid);
                let old_i = choose|old_i: int| 0 <= old_i < old(self).accept_flight@.len()
                    && old(self).accept_flight@[old_i].0 == cid;
                lemma_entries_map_at(old(self).accept_flight@, old_i);
                old(self).lemma_inv_flight_at(old_i);
            };
            assert(self.spec_cstate(connection) == ConnState::Closed);
            assert(self.spec_rx_buf(connection) =~= old(self).spec_rx_buf(connection));
            assert(self.spec_rx_off(connection) == old(self).spec_rx_off(connection));
            assert(self.spec_tx_buf(connection) =~= old(self).spec_tx_buf(connection));
            assert(self.spec_tx_off(connection) == old(self).spec_tx_off(connection));
            assert(self.spec_outputs()
                =~= old(self).spec_outputs().push(Output::Close(Close { connection })));
        }
    }

    pub(super) fn handle_accept(&mut self, listener: ListenerId, connection: ConnId)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            Self::spec_stutter_fault(*old(self), *final(self))
                || Self::spec_accept(*old(self), *final(self), listener, connection),
    {
        if self.execing {
            self.fault(ConnectionError::ExecInProgress);
            return;
        }
        if listener_search(&self.listeners, listener).is_err() {
            self.fault(ConnectionError::UnknownListener(listener));
            return;
        }
        if !matches!(self.state(connection), ConnState::Unused) {
            self.fault(ConnectionError::ConnectionAlreadyUsed(connection));
            return;
        }
        // C4: the connection settles the take the backend was granted before it took it.
        if self.taking == 0 {
            self.fault(ConnectionError::NotTaken(listener));
            return;
        }
        self.open_conn(connection);
        let ghost after_open = *self;
        self.taking = self.taking - 1;
        self.outputs.push_back(Output::Accepted(Accepted {
            listener,
            connection,
        }));
        proof {
            assert(Self::spec_engine_unchanged(*old(self), *self));
            assert forall|c: ConnId| c != connection implies Self::spec_conn_unchanged(*old(self), *self, c) by {
                assert(Self::spec_conn_unchanged(*old(self), after_open, c));
            };
            assert(self.spec_outputs()
                =~= old(self).spec_outputs().push(Output::Accepted(Accepted { listener, connection })));
            assert(Self::spec_accept(*old(self), *self, listener, connection));
        }
    }

    pub(super) fn handle_connect(&mut self, address: String)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            Self::spec_stutter_fault(*old(self), *final(self))
                || Self::spec_connect(*old(self), *final(self), address),
    {
        // C4: no dial begins once an exec stopped the intake, so the handover settles them all.
        if self.execing || !self.intake_open {
            self.fault(ConnectionError::IntakeStopped);
            return;
        }
        if self.dialing == u64::MAX {
            self.fault(ConnectionError::TooManyDials);
            return;
        }
        self.dialing = self.dialing + 1;
        self.outputs.push_back(Output::Connect(Dial { address }));
    }

    pub(super) fn handle_establish(&mut self, connection: ConnId)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            Self::spec_stutter_fault(*old(self), *final(self))
                || Self::spec_establish(*old(self), *final(self), connection),
    {
        if self.execing {
            self.fault(ConnectionError::ExecInProgress);
            return;
        }
        if !matches!(self.state(connection), ConnState::Unused) {
            self.fault(ConnectionError::ConnectionAlreadyUsed(connection));
            return;
        }
        // C4: the connection settles the dial the backend was asked before it dialed.
        if self.dialing == 0 {
            self.fault(ConnectionError::NoDial);
            return;
        }
        self.open_conn(connection);
        let ghost after_open = *self;
        self.dialing = self.dialing - 1;
        self.outputs.push_back(Output::Established(Established { connection }));
        proof {
            assert(Self::spec_engine_unchanged(*old(self), *self));
            assert forall|c: ConnId| c != connection implies Self::spec_conn_unchanged(*old(self), *self, c) by {
                assert(Self::spec_conn_unchanged(*old(self), after_open, c));
            };
            assert(self.spec_outputs()
                =~= old(self).spec_outputs().push(Output::Established(Established { connection })));
            assert(Self::spec_establish(*old(self), *self, connection));
        }
    }

    pub(super) fn handle_dial_failed(&mut self)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            Self::spec_stutter_fault(*old(self), *final(self))
                || Self::spec_dial_failed(*old(self), *final(self)),
    {
        if self.dialing == 0 {
            self.fault(ConnectionError::NoDial);
            return;
        }
        self.dialing = self.dialing - 1;
    }

    pub(super) fn handle_read(&mut self, connection: ConnId, bytes: Vec<u8>)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            Self::spec_stutter_fault(*old(self), *final(self))
                || Self::spec_socket_read(*old(self), *final(self), connection, bytes@),
    {
        if self.execing {
            self.fault(ConnectionError::ExecInProgress);
            return;
        }
        let Ok(idx) = entries_search(&self.connections, connection) else {
            self.fault(ConnectionError::ConnectionNotOpen(connection));
            return;
        };
        proof {
            self.lemma_inv_conn_at(idx as int);
        }
        let cur_total = self.connections[idx].1.rx_off + self.connections[idx].1.rx_buf.len();
        if bytes.len() > usize::MAX - cur_total {
            self.fault(ConnectionError::AcceptExceedsBuffer {
                connection,
                requested: bytes.len(),
                available: usize::MAX - cur_total,
            });
            return;
        }
        let ghost old_rec = self.connections@[idx as int].1;
        let ghost bytes_ghost = bytes@;
        let mut entry = vec_replace(&mut self.connections, idx, (0u64, ConnectionRecord::default()));
        append_vec(&mut entry.1.rx_buf, bytes);
        let ghost new_rec = entry.1;
        self.connections.set(idx, entry);
        proof {
            assert(new_rec.state == ConnState::Open);
            assert(new_rec.rx_buf@ =~= old_rec.rx_buf@ + bytes_ghost);
            assert(new_rec.rx_off == old_rec.rx_off);
            assert(new_rec.tx_buf@ =~= old_rec.tx_buf@);
            assert(new_rec.tx_off == old_rec.tx_off);
            lemma_entries_set_map(old(self).connections@, self.connections@, idx as int, connection, new_rec);
            assert(self.ghost_rx_delivered@.dom() =~= entries_to_map(self.connections@).dom());
            assert(self.ghost_tx_written@.dom() =~= entries_to_map(self.connections@).dom());
            assert forall|i: int| 0 <= i < self.connections@.len() implies {
                let id = (#[trigger] self.connections@[i]).0;
                let r = self.connections@[i].1;
                &&& r.state == ConnState::Open
                &&& self.ghost_rx_delivered@.dom().contains(id)
                &&& self.ghost_rx_delivered@[id].len() == r.rx_off as int
                &&& self.ghost_tx_written@.dom().contains(id)
                &&& self.ghost_tx_written@[id].len() == r.tx_off as int
                &&& (r.rx_off as int) + r.rx_buf@.len() <= usize::MAX as int
                &&& (r.tx_off as int) + r.tx_buf@.len() <= usize::MAX as int
            } by {
                old(self).lemma_inv_conn_at(i);
            };
            assert forall|i: int| 0 <= i < self.accept_flight@.len() implies {
                let cid = (#[trigger] self.accept_flight@[i]).0;
                let fl = self.accept_flight@[i].1;
                &&& self.engine_alive
                &&& entries_to_map(self.connections@).dom().contains(cid)
                &&& entries_to_map(self.connections@)[cid].state == ConnState::Open
                &&& fl.generation == self.engine_gen
                &&& fl.off == entries_to_map(self.connections@)[cid].rx_off
                &&& fl.len >= 1
                &&& fl.peek_off <= fl.len
                &&& (fl.len as int) <= entries_to_map(self.connections@)[cid].rx_buf@.len()
            } by {
                old(self).lemma_inv_flight_at(i);
            };
            let pre_del = spec_stream(old(self).ghost_rx_delivered@, connection);
            assert(pre_del + (old_rec.rx_buf@ + bytes_ghost) =~= (pre_del + old_rec.rx_buf@) + bytes_ghost);
            assert(self.spec_rx_buf(connection) =~= old(self).spec_rx_buf(connection) + bytes_ghost);
            assert(Self::spec_socket_read(*old(self), *self, connection, bytes_ghost));
        }
    }

    pub(super) fn handle_accept_start(&mut self, connection: ConnId, len: usize)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            Self::spec_stutter_fault(*old(self), *final(self))
                || Self::spec_accept_start(*old(self), *final(self), connection, len),
    {
        if self.execing {
            self.fault(ConnectionError::ExecInProgress);
            return;
        }
        if !self.engine_alive {
            self.fault(ConnectionError::EngineNotAlive);
            return;
        }
        if len == 0 {
            self.fault(ConnectionError::EmptyAccept(connection));
            return;
        }
        let Ok(idx) = entries_search(&self.connections, connection) else {
            self.fault(ConnectionError::ConnectionNotOpen(connection));
            return;
        };
        // The bytes the handler already peeked: an entry still in flight refuses a second call,
        // and the entry of a call that answered `NeedMore` states where this call's segment
        // starts. Reuse the binary search position for the update/insert below.
        let flight_pos = entries_search(&self.accept_flight, connection);
        let peek_off = match flight_pos {
            Ok(f_idx) => {
                let entry = self.accept_flight[f_idx].1;
                if entry.peek_off < entry.len {
                    self.fault(ConnectionError::AcceptAlreadyInFlight(connection));
                    return;
                }
                entry.peek_off
            },
            Err(_) => 0,
        };
        // C5: a call hands at least one byte the handler has not peeked; one over the bytes it
        // already answered `NeedMore` for would hand it nothing new.
        if len <= peek_off {
            self.fault(ConnectionError::EmptyAccept(connection));
            return;
        }
        let rx_off = self.connections[idx].1.rx_off;
        let available = self.connections[idx].1.rx_buf.len();
        if len > available {
            self.fault(ConnectionError::AcceptExceedsBuffer {
                connection,
                requested: len,
                available,
            });
            return;
        }
        let flight = AcceptFlight {
            generation: self.engine_gen,
            off: rx_off,
            peek_off,
            len,
        };
        match flight_pos {
            Ok(f_idx) => {
                self.accept_flight.set(f_idx, (connection, flight));
                proof {
                    lemma_entries_set_map(
                        old(self).accept_flight@,
                        self.accept_flight@,
                        f_idx as int,
                        connection,
                        flight,
                    );
                }
            },
            Err(ins) => {
                entries_insert_at(&mut self.accept_flight, ins, connection, flight);
            },
        }
        proof {
            old(self).lemma_inv_conn_at(idx as int);
            lemma_entries_map_at(self.connections@, idx as int);
        }
        // C5: the segment starts at the peek offset, so the handler's peeked bytes followed by
        // the segment are the unread prefix of `len` bytes.
        let bytes = clone_bytes(vstd::slice::slice_subrange(
            self.connections[idx].1.rx_buf.as_slice(),
            peek_off,
            len,
        ));
        let ghost bytes_val = bytes;
        self.outputs.push_back(Output::Call(Call {
            connection,
            generation: self.engine_gen,
            offset: rx_off,
            peek_off,
            bytes,
        }));
        proof {
            let pre_del = spec_stream(old(self).ghost_rx_delivered@, connection);
            let unread = self.connections@[idx as int].1.rx_buf@;
            assert(pre_del.len() == rx_off as int);
            assert((pre_del + unread).subrange(
                rx_off as int + peek_off as int,
                rx_off as int + len as int,
            ) =~= unread.subrange(peek_off as int, len as int));
            assert(bytes_val@ =~= old(self).spec_rx_buf(connection).subrange(
                rx_off as int + peek_off as int,
                rx_off as int + len as int,
            ));
            assert(self.spec_outputs() =~= old(self).spec_outputs().push(Output::Call(Call {
                connection,
                generation: old(self).engine_gen,
                offset: rx_off,
                peek_off,
                bytes: bytes_val,
            })));
            assert(old(self).spec_peek_off(connection) == peek_off);
            assert(old(self).spec_flight(connection).is_none());
            assert forall|c: ConnId| self.spec_peek_off(c) == old(self).spec_peek_off(c) by {};
            assert forall|c: ConnId| c != connection implies self.spec_flight(c) == old(self).spec_flight(c) by {};
            assert forall|i: int| 0 <= i < self.accept_flight@.len() implies {
                let cid = (#[trigger] self.accept_flight@[i]).0;
                let fl = self.accept_flight@[i].1;
                &&& self.engine_alive
                &&& entries_to_map(self.connections@).dom().contains(cid)
                &&& entries_to_map(self.connections@)[cid].state == ConnState::Open
                &&& fl.generation == self.engine_gen
                &&& fl.off == entries_to_map(self.connections@)[cid].rx_off
                &&& fl.len >= 1
                &&& fl.peek_off <= fl.len
                &&& (fl.len as int) <= entries_to_map(self.connections@)[cid].rx_buf@.len()
            } by {
                lemma_entries_map_at(self.accept_flight@, i);
                let cid = self.accept_flight@[i].0;
                if cid == connection {
                    lemma_entries_map_at(self.connections@, idx as int);
                } else {
                    lemma_entries_dom_index(old(self).accept_flight@, cid);
                    let old_i = choose|old_i: int| 0 <= old_i < old(self).accept_flight@.len()
                        && old(self).accept_flight@[old_i].0 == cid;
                    lemma_entries_map_at(old(self).accept_flight@, old_i);
                    old(self).lemma_inv_flight_at(old_i);
                }
            };
        }
    }

    pub(super) fn handle_accept_need_more(&mut self, connection: ConnId, generation: Launch)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            Self::spec_stutter_fault(*old(self), *final(self))
                || Self::spec_accept_need_more(*old(self), *final(self), connection, generation),
    {
        if self.execing {
            self.fault(ConnectionError::ExecInProgress);
            return;
        }
        if !self.engine_alive {
            self.fault(ConnectionError::EngineNotAlive);
            return;
        }
        if generation != self.engine_gen {
            self.fault(ConnectionError::StaleGeneration {
                connection,
                expected: self.engine_gen,
                found: generation,
            });
            return;
        }
        let Ok(f_idx) = entries_search(&self.accept_flight, connection) else {
            self.fault(ConnectionError::NoAcceptInFlight(connection));
            return;
        };
        let flight = self.accept_flight[f_idx].1;
        // An entry whose handler peeked all its bytes is no call in flight.
        if flight.peek_off >= flight.len {
            self.fault(ConnectionError::NoAcceptInFlight(connection));
            return;
        }
        // `inv()` guarantees `flight.generation == self.engine_gen`.
        proof {
            self.lemma_inv_flight_at(f_idx as int);
        }
        // The handler peeked the call's `len` bytes and keeps them: the next call hands only
        // what follows them. Update in place at `f_idx` without re-searching.
        let peeked = AcceptFlight {
            generation: flight.generation,
            off: flight.off,
            peek_off: flight.len,
            len: flight.len,
        };
        self.accept_flight.set(f_idx, (connection, peeked));
        proof {
            lemma_entries_set_map(
                old(self).accept_flight@,
                self.accept_flight@,
                f_idx as int,
                connection,
                peeked,
            );
            assert(old(self).spec_flight(connection) == Some(flight));
            assert(self.spec_peek_off(connection) == flight.len);
            assert(self.spec_flight(connection).is_none());
            assert forall|c: ConnId| c != connection implies {
                &&& self.spec_flight(c) == old(self).spec_flight(c)
                &&& self.spec_peek_off(c) == old(self).spec_peek_off(c)
            } by {};
            assert forall|i: int| 0 <= i < self.accept_flight@.len() implies {
                let cid = (#[trigger] self.accept_flight@[i]).0;
                let fl = self.accept_flight@[i].1;
                &&& self.engine_alive
                &&& entries_to_map(self.connections@).dom().contains(cid)
                &&& entries_to_map(self.connections@)[cid].state == ConnState::Open
                &&& fl.generation == self.engine_gen
                &&& fl.off == entries_to_map(self.connections@)[cid].rx_off
                &&& fl.len >= 1
                &&& fl.peek_off <= fl.len
                &&& (fl.len as int) <= entries_to_map(self.connections@)[cid].rx_buf@.len()
            } by {
                lemma_entries_map_at(self.accept_flight@, i);
                let cid = self.accept_flight@[i].0;
                lemma_entries_dom_index(old(self).accept_flight@, cid);
                let old_i = choose|old_i: int| 0 <= old_i < old(self).accept_flight@.len()
                    && old(self).accept_flight@[old_i].0 == cid;
                lemma_entries_map_at(old(self).accept_flight@, old_i);
                old(self).lemma_inv_flight_at(old_i);
            };
        }
    }

    pub(super) fn handle_accept_abandon(&mut self, connection: ConnId, generation: Launch)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            Self::spec_stutter_fault(*old(self), *final(self))
                || Self::spec_accept_abandon(*old(self), *final(self), connection, generation),
    {
        if self.execing {
            self.fault(ConnectionError::ExecInProgress);
            return;
        }
        if !self.engine_alive {
            self.fault(ConnectionError::EngineNotAlive);
            return;
        }
        if generation != self.engine_gen {
            self.fault(ConnectionError::StaleGeneration {
                connection,
                expected: self.engine_gen,
                found: generation,
            });
            return;
        }
        let Ok(f_idx) = entries_search(&self.accept_flight, connection) else {
            self.fault(ConnectionError::NoAcceptInFlight(connection));
            return;
        };
        let flight = self.accept_flight[f_idx].1;
        if flight.peek_off >= flight.len {
            self.fault(ConnectionError::NoAcceptInFlight(connection));
            return;
        }
        proof {
            self.lemma_inv_flight_at(f_idx as int);
        }
        if flight.peek_off == 0 {
            let _ = entries_remove_at(&mut self.accept_flight, f_idx);
            proof {
                assert(old(self).spec_flight(connection) == Some(flight));
                assert(old(self).spec_peek_off(connection) == 0);
                assert(self.spec_flight(connection).is_none());
                assert(self.spec_peek_off(connection) == 0);
                assert forall|c: ConnId| c != connection implies {
                    &&& self.spec_flight(c) == old(self).spec_flight(c)
                    &&& self.spec_peek_off(c) == old(self).spec_peek_off(c)
                } by {};
                assert forall|i: int| 0 <= i < self.accept_flight@.len() implies {
                    let cid = (#[trigger] self.accept_flight@[i]).0;
                    let fl = self.accept_flight@[i].1;
                    &&& self.engine_alive
                    &&& entries_to_map(self.connections@).dom().contains(cid)
                    &&& entries_to_map(self.connections@)[cid].state == ConnState::Open
                    &&& fl.generation == self.engine_gen
                    &&& fl.off == entries_to_map(self.connections@)[cid].rx_off
                    &&& fl.len >= 1
                    &&& fl.peek_off <= fl.len
                    &&& (fl.len as int) <= entries_to_map(self.connections@)[cid].rx_buf@.len()
                } by {
                    lemma_entries_map_at(self.accept_flight@, i);
                    let cid = self.accept_flight@[i].0;
                    assert(cid != connection);
                    lemma_entries_dom_index(old(self).accept_flight@, cid);
                    let old_i = choose|old_i: int| 0 <= old_i < old(self).accept_flight@.len()
                        && old(self).accept_flight@[old_i].0 == cid;
                    lemma_entries_map_at(old(self).accept_flight@, old_i);
                    old(self).lemma_inv_flight_at(old_i);
                };
            }
        } else {
            let restored = AcceptFlight {
                generation: flight.generation,
                off: flight.off,
                peek_off: flight.peek_off,
                len: flight.peek_off,
            };
            self.accept_flight.set(f_idx, (connection, restored));
            proof {
                lemma_entries_set_map(
                    old(self).accept_flight@,
                    self.accept_flight@,
                    f_idx as int,
                    connection,
                    restored,
                );
                assert(old(self).spec_flight(connection) == Some(flight));
                assert(old(self).spec_peek_off(connection) == flight.peek_off);
                assert(self.spec_flight(connection).is_none());
                assert(self.spec_peek_off(connection) == flight.peek_off);
                assert forall|c: ConnId| c != connection implies {
                    &&& self.spec_flight(c) == old(self).spec_flight(c)
                    &&& self.spec_peek_off(c) == old(self).spec_peek_off(c)
                } by {};
                assert forall|i: int| 0 <= i < self.accept_flight@.len() implies {
                    let cid = (#[trigger] self.accept_flight@[i]).0;
                    let fl = self.accept_flight@[i].1;
                    &&& self.engine_alive
                    &&& entries_to_map(self.connections@).dom().contains(cid)
                    &&& entries_to_map(self.connections@)[cid].state == ConnState::Open
                    &&& fl.generation == self.engine_gen
                    &&& fl.off == entries_to_map(self.connections@)[cid].rx_off
                    &&& fl.len >= 1
                    &&& fl.peek_off <= fl.len
                    &&& (fl.len as int) <= entries_to_map(self.connections@)[cid].rx_buf@.len()
                } by {
                    lemma_entries_map_at(self.accept_flight@, i);
                    let cid = self.accept_flight@[i].0;
                    lemma_entries_dom_index(old(self).accept_flight@, cid);
                    let old_i = choose|old_i: int| 0 <= old_i < old(self).accept_flight@.len()
                        && old(self).accept_flight@[old_i].0 == cid;
                    lemma_entries_map_at(old(self).accept_flight@, old_i);
                    old(self).lemma_inv_flight_at(old_i);
                };
            }
        }
    }

    pub(super) fn handle_accept_commit(&mut self, connection: ConnId, generation: Launch, consumed: usize)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            Self::spec_stutter_fault(*old(self), *final(self))
                || Self::spec_accept_commit(*old(self), *final(self), connection, generation, consumed),
    {
        if self.execing {
            self.fault(ConnectionError::ExecInProgress);
            return;
        }
        if !self.engine_alive {
            self.fault(ConnectionError::EngineNotAlive);
            return;
        }
        if generation != self.engine_gen {
            self.fault(ConnectionError::StaleGeneration {
                connection,
                expected: self.engine_gen,
                found: generation,
            });
            return;
        }
        let Ok(c_idx) = entries_search(&self.connections, connection) else {
            self.fault(ConnectionError::ConnectionNotOpen(connection));
            return;
        };
        let Ok(f_idx) = entries_search(&self.accept_flight, connection) else {
            self.fault(ConnectionError::NoAcceptInFlight(connection));
            return;
        };
        let flight = self.accept_flight[f_idx].1;
        // An entry whose handler peeked all its bytes is no call in flight.
        if flight.peek_off >= flight.len {
            self.fault(ConnectionError::NoAcceptInFlight(connection));
            return;
        }
        // `inv()` establishes `flight.generation == self.engine_gen`,
        // `flight.off == self.connections[c_idx].1.rx_off`, and
        // `flight.len <= self.connections[c_idx].1.rx_buf.len()`.
        proof {
            self.lemma_inv_conn_at(c_idx as int);
            lemma_entries_map_at(self.connections@, c_idx as int);
            self.lemma_inv_flight_at(f_idx as int);
        }
        if consumed == 0 {
            self.fault(ConnectionError::EmptyAccept(connection));
            return;
        }
        if consumed > flight.len {
            self.fault(ConnectionError::AcceptExceedsBuffer {
                connection,
                requested: consumed,
                available: flight.len,
            });
            return;
        }

        // All preconditions verified: atomically clear in-flight accept at `f_idx` (which ends the
        // handler's peek: it drops the frame the commit consumed from), drain consumed prefix
        // from runtime `rx_buf`, advance `rx_off`, and emit C1 delivery witness.
        let _ = entries_remove_at(&mut self.accept_flight, f_idx);
        let ghost old_rec = self.connections@[c_idx as int].1;
        let ghost old_del = self.ghost_rx_delivered@[connection];
        let mut entry = vec_replace(&mut self.connections, c_idx, (0u64, ConnectionRecord::default()));
        let chunk = take_prefix(&mut entry.1.rx_buf, consumed);
        entry.1.rx_off = flight.off + consumed;
        let ghost new_rec = entry.1;
        let ghost chunk_ghost = chunk;
        self.connections.set(c_idx, entry);
        self.ghost_rx_delivered = Ghost(self.ghost_rx_delivered@.insert(connection, old_del + chunk_ghost@));
        self.outputs.push_back(Output::Delivered(Delivered {
            connection,
            offset: flight.off,
            bytes: chunk,
        }));
        proof {
            assert(new_rec.state == ConnState::Open);
            assert(chunk_ghost@ =~= old_rec.rx_buf@.subrange(0, consumed as int));
            assert(new_rec.rx_buf@ =~= old_rec.rx_buf@.subrange(consumed as int, old_rec.rx_buf@.len() as int));
            assert(new_rec.rx_off as int == flight.off as int + consumed as int);
            assert(new_rec.tx_buf@ =~= old_rec.tx_buf@);
            assert(new_rec.tx_off == old_rec.tx_off);
            lemma_entries_set_map(old(self).connections@, self.connections@, c_idx as int, connection, new_rec);
            assert(self.ghost_rx_delivered@.dom() =~= entries_to_map(self.connections@).dom());
            assert(self.ghost_tx_written@.dom() =~= entries_to_map(self.connections@).dom());
            assert forall|i: int| 0 <= i < self.connections@.len() implies {
                let id = (#[trigger] self.connections@[i]).0;
                let r = self.connections@[i].1;
                &&& r.state == ConnState::Open
                &&& self.ghost_rx_delivered@.dom().contains(id)
                &&& self.ghost_rx_delivered@[id].len() == r.rx_off as int
                &&& self.ghost_tx_written@.dom().contains(id)
                &&& self.ghost_tx_written@[id].len() == r.tx_off as int
                &&& (r.rx_off as int) + r.rx_buf@.len() <= usize::MAX as int
                &&& (r.tx_off as int) + r.tx_buf@.len() <= usize::MAX as int
            } by {
                old(self).lemma_inv_conn_at(i);
            };
            assert forall|i: int| 0 <= i < self.accept_flight@.len() implies {
                let cid = (#[trigger] self.accept_flight@[i]).0;
                let fl = self.accept_flight@[i].1;
                &&& self.engine_alive
                &&& entries_to_map(self.connections@).dom().contains(cid)
                &&& entries_to_map(self.connections@)[cid].state == ConnState::Open
                &&& fl.generation == self.engine_gen
                &&& fl.off == entries_to_map(self.connections@)[cid].rx_off
                &&& fl.len >= 1
                &&& fl.peek_off <= fl.len
                &&& (fl.len as int) <= entries_to_map(self.connections@)[cid].rx_buf@.len()
            } by {
                lemma_entries_map_at(self.accept_flight@, i);
                let cid = self.accept_flight@[i].0;
                assert(cid != connection);
                lemma_entries_dom_index(old(self).accept_flight@, cid);
                let old_i = choose|old_i: int| 0 <= old_i < old(self).accept_flight@.len()
                    && old(self).accept_flight@[old_i].0 == cid;
                lemma_entries_map_at(old(self).accept_flight@, old_i);
                old(self).lemma_inv_flight_at(old_i);
            };
            assert((old_del + chunk_ghost@) + new_rec.rx_buf@ =~= old_del + old_rec.rx_buf@);
            assert(self.spec_rx_buf(connection) =~= old(self).spec_rx_buf(connection));
            assert(chunk_ghost@ =~= old(self).spec_rx_buf(connection).subrange(
                flight.off as int,
                flight.off as int + consumed as int,
            ));
            assert(self.spec_outputs() =~= old(self).spec_outputs().push(Output::Delivered(Delivered {
                connection,
                offset: flight.off,
                bytes: chunk_ghost,
            })));
            assert(self.spec_peek_off(connection) == 0);
            assert forall|c: ConnId| c != connection implies {
                &&& self.spec_flight(c) == old(self).spec_flight(c)
                &&& self.spec_peek_off(c) == old(self).spec_peek_off(c)
            } by {};
            assert(Self::spec_accept_commit(*old(self), *self, connection, generation, consumed));
        }
    }

    pub(super) fn handle_respond(&mut self, connection: ConnId, generation: Launch, bytes: Vec<u8>)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            Self::spec_stutter_fault(*old(self), *final(self))
                || Self::spec_handler_respond(*old(self), *final(self), connection, generation, bytes),
    {
        if self.execing {
            self.fault(ConnectionError::ExecInProgress);
            return;
        }
        if !self.engine_alive {
            self.fault(ConnectionError::EngineNotAlive);
            return;
        }
        if generation != self.engine_gen {
            self.fault(ConnectionError::StaleGeneration {
                connection,
                expected: self.engine_gen,
                found: generation,
            });
            return;
        }
        let Ok(c_idx) = entries_search(&self.connections, connection) else {
            self.fault(ConnectionError::ConnectionNotOpen(connection));
            return;
        };
        if bytes.len() == 0 {
            proof {
                assert(Self::spec_handler_respond(*old(self), *self, connection, generation, bytes));
            }
            return;
        }
        proof {
            self.lemma_inv_conn_at(c_idx as int);
        }
        let offset = self.connections[c_idx].1.tx_off + self.connections[c_idx].1.tx_buf.len();
        if bytes.len() > usize::MAX - offset {
            self.fault(ConnectionError::WriteExceedsBuffer {
                connection,
                requested: bytes.len(),
                available: usize::MAX - offset,
            });
            return;
        }
        let ghost old_rec = self.connections@[c_idx as int].1;
        let mut entry = vec_replace(&mut self.connections, c_idx, (0u64, ConnectionRecord::default()));
        append_bytes(&mut entry.1.tx_buf, bytes.as_slice());
        let ghost new_rec = entry.1;
        self.connections.set(c_idx, entry);
        let ghost bytes_ghost = bytes@;
        let ghost bytes_val = bytes;
        self.outputs.push_back(Output::Write(SocketWrite {
            connection,
            offset,
            pos: 0,
            bytes,
        }));
        proof {
            assert(new_rec.state == ConnState::Open);
            assert(new_rec.rx_buf@ =~= old_rec.rx_buf@);
            assert(new_rec.rx_off == old_rec.rx_off);
            assert(new_rec.tx_buf@ =~= old_rec.tx_buf@ + bytes_ghost);
            assert(new_rec.tx_off == old_rec.tx_off);
            lemma_entries_set_map(old(self).connections@, self.connections@, c_idx as int, connection, new_rec);
            assert(self.ghost_rx_delivered@.dom() =~= entries_to_map(self.connections@).dom());
            assert(self.ghost_tx_written@.dom() =~= entries_to_map(self.connections@).dom());
            assert forall|i: int| 0 <= i < self.connections@.len() implies {
                let id = (#[trigger] self.connections@[i]).0;
                let r = self.connections@[i].1;
                &&& r.state == ConnState::Open
                &&& self.ghost_rx_delivered@.dom().contains(id)
                &&& self.ghost_rx_delivered@[id].len() == r.rx_off as int
                &&& self.ghost_tx_written@.dom().contains(id)
                &&& self.ghost_tx_written@[id].len() == r.tx_off as int
                &&& (r.rx_off as int) + r.rx_buf@.len() <= usize::MAX as int
                &&& (r.tx_off as int) + r.tx_buf@.len() <= usize::MAX as int
            } by {
                old(self).lemma_inv_conn_at(i);
            };
            assert forall|i: int| 0 <= i < self.accept_flight@.len() implies {
                let cid = (#[trigger] self.accept_flight@[i]).0;
                let fl = self.accept_flight@[i].1;
                &&& self.engine_alive
                &&& entries_to_map(self.connections@).dom().contains(cid)
                &&& entries_to_map(self.connections@)[cid].state == ConnState::Open
                &&& fl.generation == self.engine_gen
                &&& fl.off == entries_to_map(self.connections@)[cid].rx_off
                &&& fl.len >= 1
                &&& fl.peek_off <= fl.len
                &&& (fl.len as int) <= entries_to_map(self.connections@)[cid].rx_buf@.len()
            } by {
                old(self).lemma_inv_flight_at(i);
            };
            let pre_wr = spec_stream(old(self).ghost_tx_written@, connection);
            assert(pre_wr + (old_rec.tx_buf@ + bytes_ghost) =~= (pre_wr + old_rec.tx_buf@) + bytes_ghost);
            assert(self.spec_tx_buf(connection) =~= old(self).spec_tx_buf(connection) + bytes_ghost);
            assert(offset as int == old(self).spec_tx_buf(connection).len());
            assert(self.spec_outputs() =~= old(self).spec_outputs().push(Output::Write(SocketWrite {
                connection,
                offset,
                pos: 0,
                bytes: bytes_val,
            })));
            assert(Self::spec_handler_respond(*old(self), *self, connection, generation, bytes_val));
        }
    }

    pub(super) fn handle_written(&mut self, connection: ConnId, offset: usize, count: usize)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            Self::spec_stutter_fault(*old(self), *final(self))
                || Self::spec_socket_write(*old(self), *final(self), connection, offset, count),
    {
        if self.execing {
            self.fault(ConnectionError::ExecInProgress);
            return;
        }
        let Ok(c_idx) = entries_search(&self.connections, connection) else {
            self.fault(ConnectionError::ConnectionNotOpen(connection));
            return;
        };
        let committed = self.connections[c_idx].1.tx_off;
        // The report answers the write the machine handed at its committed offset: one of an
        // earlier handing, already reported, or of bytes never handed, is refused.
        if offset != committed {
            self.fault(ConnectionError::WriteOffsetMismatch {
                connection,
                expected: committed,
                found: offset,
            });
            return;
        }
        let pending = self.connections[c_idx].1.tx_buf.len();
        if count == 0 || count > pending {
            self.fault(ConnectionError::WriteExceedsBuffer {
                connection,
                requested: count,
                available: pending,
            });
            return;
        }
        proof {
            self.lemma_inv_conn_at(c_idx as int);
        }
        let ghost old_rec = self.connections@[c_idx as int].1;
        let ghost old_wr = self.ghost_tx_written@[connection];
        let mut entry = vec_replace(&mut self.connections, c_idx, (0u64, ConnectionRecord::default()));
        let chunk = take_prefix(&mut entry.1.tx_buf, count);
        entry.1.tx_off = offset + count;
        let ghost new_rec = entry.1;
        let ghost chunk_ghost = chunk;
        self.connections.set(c_idx, entry);
        self.ghost_tx_written = Ghost(self.ghost_tx_written@.insert(connection, old_wr + chunk_ghost@));
        self.outputs.push_back(Output::Flushed {
            connection,
            offset,
            bytes: chunk,
        });
        proof {
            assert(new_rec.state == ConnState::Open);
            assert(new_rec.rx_buf@ =~= old_rec.rx_buf@);
            assert(new_rec.rx_off == old_rec.rx_off);
            assert(chunk_ghost@ =~= old_rec.tx_buf@.subrange(0, count as int));
            assert(new_rec.tx_buf@ =~= old_rec.tx_buf@.subrange(count as int, old_rec.tx_buf@.len() as int));
            assert(new_rec.tx_off as int == offset as int + count as int);
            lemma_entries_set_map(old(self).connections@, self.connections@, c_idx as int, connection, new_rec);
            assert(self.ghost_rx_delivered@.dom() =~= entries_to_map(self.connections@).dom());
            assert(self.ghost_tx_written@.dom() =~= entries_to_map(self.connections@).dom());
            assert forall|i: int| 0 <= i < self.connections@.len() implies {
                let id = (#[trigger] self.connections@[i]).0;
                let r = self.connections@[i].1;
                &&& r.state == ConnState::Open
                &&& self.ghost_rx_delivered@.dom().contains(id)
                &&& self.ghost_rx_delivered@[id].len() == r.rx_off as int
                &&& self.ghost_tx_written@.dom().contains(id)
                &&& self.ghost_tx_written@[id].len() == r.tx_off as int
                &&& (r.rx_off as int) + r.rx_buf@.len() <= usize::MAX as int
                &&& (r.tx_off as int) + r.tx_buf@.len() <= usize::MAX as int
            } by {
                old(self).lemma_inv_conn_at(i);
            };
            assert forall|i: int| 0 <= i < self.accept_flight@.len() implies {
                let cid = (#[trigger] self.accept_flight@[i]).0;
                let fl = self.accept_flight@[i].1;
                &&& self.engine_alive
                &&& entries_to_map(self.connections@).dom().contains(cid)
                &&& entries_to_map(self.connections@)[cid].state == ConnState::Open
                &&& fl.generation == self.engine_gen
                &&& fl.off == entries_to_map(self.connections@)[cid].rx_off
                &&& fl.len >= 1
                &&& fl.peek_off <= fl.len
                &&& (fl.len as int) <= entries_to_map(self.connections@)[cid].rx_buf@.len()
            } by {
                old(self).lemma_inv_flight_at(i);
            };
            assert((old_wr + chunk_ghost@) + new_rec.tx_buf@ =~= old_wr + old_rec.tx_buf@);
            assert(self.spec_tx_buf(connection) =~= old(self).spec_tx_buf(connection));
            assert(chunk_ghost@ =~= old(self).spec_tx_buf(connection).subrange(
                offset as int,
                offset as int + count as int,
            ));
            assert(self.spec_outputs() =~= old(self).spec_outputs().push(Output::Flushed {
                connection,
                offset,
                bytes: chunk_ghost,
            }));
            assert(Self::spec_socket_write(*old(self), *self, connection, offset, count));
        }
    }

    pub(super) fn handle_write_error(&mut self, connection: ConnId)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            Self::spec_stutter_fault(*old(self), *final(self))
                || Self::spec_write_error(*old(self), *final(self), connection),
    {
        if self.execing {
            self.fault(ConnectionError::ExecInProgress);
            return;
        }
        let Ok(c_idx) = entries_search(&self.connections, connection) else {
            self.fault(ConnectionError::ConnectionNotOpen(connection));
            return;
        };
        if self.connections[c_idx].1.tx_buf.is_empty() {
            self.fault(ConnectionError::NothingPendingToWrite(connection));
            return;
        }
        proof {
            self.lemma_inv_conn_at(c_idx as int);
        }
        // C2: never silently drop unwritten outbound bytes; close and evict the connection instead.
        self.close_open_at(c_idx, connection);
    }

    pub(super) fn handle_close(&mut self, connection: ConnId)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            Self::spec_stutter_fault(*old(self), *final(self))
                || Self::spec_close_conn(*old(self), *final(self), connection),
    {
        if self.execing {
            self.fault(ConnectionError::ExecInProgress);
            return;
        }
        let Ok(c_idx) = entries_search(&self.connections, connection) else {
            self.fault(ConnectionError::ConnectionNotOpen(connection));
            return;
        };
        self.close_open_at(c_idx, connection);
    }

    pub(super) fn handle_take(&mut self, listener: ListenerId)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            Self::spec_stutter_fault(*old(self), *final(self))
                || Self::spec_take(*old(self), *final(self), listener),
    {
        if self.execing || !self.intake_open {
            self.fault(ConnectionError::IntakeStopped);
            return;
        }
        if listener_search(&self.listeners, listener).is_err() {
            self.fault(ConnectionError::UnknownListener(listener));
            return;
        }
        if self.taking == u64::MAX {
            self.fault(ConnectionError::TooManyTakes);
            return;
        }
        self.taking = self.taking + 1;
        self.outputs.push_back(Output::Grant(AcceptPermit { listener }));
    }

    pub(super) fn handle_untake(&mut self)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            Self::spec_stutter_fault(*old(self), *final(self))
                || Self::spec_untake(*old(self), *final(self)),
    {
        if self.taking == 0 {
            self.fault(ConnectionError::NoTake);
            return;
        }
        self.taking = self.taking - 1;
    }

    pub(super) fn handle_stop_intake(&mut self)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            Self::spec_stutter_fault(*old(self), *final(self))
                || Self::spec_stop_intake(*old(self), *final(self)),
    {
        if self.execing {
            self.fault(ConnectionError::AlreadyExecing);
            return;
        }
        self.intake_open = false;
    }

    pub(super) fn handle_resume_intake(&mut self)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            Self::spec_stutter_fault(*old(self), *final(self))
                || Self::spec_resume_intake(*old(self), *final(self)),
    {
        if self.execing {
            self.fault(ConnectionError::AlreadyExecing);
            return;
        }
        self.intake_open = true;
    }

    /// Returns the first connection with an active in-flight `Handler::accept` call (`peek_off < len`),
    /// or `None` when every entry in `accept_flight` is a settled `NeedMore` peek.
    fn find_active_accept_flight(&self) -> (res: Option<ConnId>)
        requires
            self.inv(),
        ensures
            res.is_none() ==> forall|c: ConnId| self.spec_flight(c).is_none(),
    {
        let mut f: usize = 0;
        while f < self.accept_flight.len()
            invariant
                f <= self.accept_flight@.len(),
                self.inv(),
                forall|k: int| 0 <= k < f ==>
                    self.accept_flight@[k].1.peek_off >= self.accept_flight@[k].1.len,
            decreases self.accept_flight@.len() - f,
        {
            let cid = self.accept_flight[f].0;
            let flight = self.accept_flight[f].1;
            if flight.peek_off < flight.len {
                return Some(cid);
            }
            f += 1;
        }
        proof {
            assert forall|c: ConnId| self.spec_flight(c).is_none() by {
                if entries_to_map(self.accept_flight@).dom().contains(c) {
                    lemma_entries_dom_index(self.accept_flight@, c);
                    let k = choose|k: int| 0 <= k < self.accept_flight@.len()
                        && self.accept_flight@[k].0 == c;
                    lemma_entries_map_at(self.accept_flight@, k);
                    assert(self.accept_flight@[k].1.peek_off >= self.accept_flight@[k].1.len);
                }
            };
        }
        None
    }

    pub(super) fn handle_daemon_exec_start(&mut self)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            Self::spec_stutter_fault(*old(self), *final(self))
                || Self::spec_daemon_exec_start(*old(self), *final(self)),
    {
        if self.execing {
            self.fault(ConnectionError::AlreadyExecing);
            return;
        }
        // C4: the handover holds every connection taken or dialed: the intake is stopped, and
        // every take and dial settled.
        if self.intake_open || self.taking != 0 || self.dialing != 0 {
            self.fault(ConnectionError::IntakeOpen);
            return;
        }
        // C4/C5: refuse exec while any Handler::accept call is still in flight; completed
        // NeedMore peek offsets clear below so snapshot/restore and in-place handover agree.
        if let Some(cid) = self.find_active_accept_flight() {
            self.fault(ConnectionError::AcceptAlreadyInFlight(cid));
            return;
        }
        // C3: preserve every listener, connection, rx_buf/rx_off, and tx_buf/tx_off verbatim.
        self.execing = true;
        self.exec_count = self.exec_count.saturating_add(1);
        self.accept_flight.clear();
        self.outputs.push_back(Output::Handover(Checkpoint {
            exec_count: self.exec_count,
        }));
        proof {
            assert forall|c: ConnId| !entries_to_map(self.accept_flight@).dom().contains(c) by {
                lemma_entries_map_absent(self.accept_flight@, c);
            };
        }
    }

    pub(super) fn handle_daemon_exec_finish(&mut self, exec_count: u64)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            Self::spec_stutter_fault(*old(self), *final(self))
                || Self::spec_daemon_exec_finish(*old(self), *final(self), exec_count),
    {
        if !self.execing || exec_count != self.exec_count {
            self.fault(ConnectionError::NotExecing);
            return;
        }
        self.push_resumed_writes(Output::ExecFinished { exec_count });
        let ghost after_push = *self;
        self.execing = false;
        // The image that goes on with the deployment takes from its inherited listeners.
        self.intake_open = true;
        proof {
            assert(self.spec_outputs() =~= after_push.spec_outputs());
            assert(Self::spec_resumed_writes(
                *old(self),
                *self,
                Output::ExecFinished { exec_count },
            ));
        }
    }

    pub(super) fn handle_daemon_exec_cancel(&mut self, exec_count: u64)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            Self::spec_stutter_fault(*old(self), *final(self))
                || Self::spec_daemon_exec_cancel(*old(self), *final(self), exec_count),
    {
        if !self.execing || exec_count != self.exec_count {
            self.fault(ConnectionError::NotExecing);
            return;
        }
        // The intake stays stopped: the exec's stop gives the listeners back (`ResumeIntake`).
        self.push_resumed_writes(Output::ExecCancelled { exec_count });
        let ghost after_push = *self;
        self.execing = false;
        proof {
            assert(self.spec_outputs() =~= after_push.spec_outputs());
            assert(Self::spec_resumed_writes(
                *old(self),
                *self,
                Output::ExecCancelled { exec_count },
            ));
        }
    }

    /// Queues `first`, then a `SocketWrite` of every open connection's unwritten bytes in strictly
    /// ascending `ConnId` order, changing nothing else ([`Self::spec_resumed_writes`]): what the
    /// image that goes on with the machine after an exec's handover asks of its OS backend.
    pub(super) fn push_resumed_writes(&mut self, first: Output)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).listeners@ =~= old(self).listeners@,
            final(self).connections@ =~= old(self).connections@,
            final(self).closed_ranges@ =~= old(self).closed_ranges@,
            final(self).ghost_rx_delivered@ =~= old(self).ghost_rx_delivered@,
            final(self).ghost_tx_written@ =~= old(self).ghost_tx_written@,
            final(self).ghost_closed@ =~= old(self).ghost_closed@,
            final(self).execing == old(self).execing,
            final(self).exec_count == old(self).exec_count,
            final(self).intake_open == old(self).intake_open,
            final(self).taking == old(self).taking,
            final(self).dialing == old(self).dialing,
            final(self).engine_alive == old(self).engine_alive,
            final(self).engine_gen == old(self).engine_gen,
            final(self).loss_count == old(self).loss_count,
            final(self).accept_flight@ =~= old(self).accept_flight@,
            final(self).refused == old(self).refused,
            Self::spec_resumed_writes(*old(self), *final(self), first),
    {
        let ghost pre_out_len = old(self).outputs.view().len();
        let ghost first_val = first;
        self.outputs.push_back(first);

        let n = self.connections.len();
        let mut i: usize = 0;
        while i < n
            invariant
                i <= n,
                n == self.connections@.len(),
                old(self).inv(),
                self.outputs.wf(),
                self.execing == old(self).execing,
                self.exec_count == old(self).exec_count,
                self.intake_open == old(self).intake_open,
                self.taking == old(self).taking,
                self.dialing == old(self).dialing,
                self.listeners == old(self).listeners,
                self.connections == old(self).connections,
                self.closed_ranges == old(self).closed_ranges,
                self.ghost_rx_delivered == old(self).ghost_rx_delivered,
                self.ghost_tx_written == old(self).ghost_tx_written,
                self.ghost_closed == old(self).ghost_closed,
                self.engine_alive == old(self).engine_alive,
                self.engine_gen == old(self).engine_gen,
                self.loss_count == old(self).loss_count,
                self.accept_flight == old(self).accept_flight,
                self.refused == old(self).refused,
                pre_out_len == old(self).outputs.view().len(),
                self.outputs.view().len() > pre_out_len,
                self.outputs.view().subrange(0, pre_out_len as int) =~= old(self).outputs.view(),
                self.outputs.view()[pre_out_len as int] == first_val,
                // Soundness & upper bound below `connections[i].0`.
                forall|k: int| pre_out_len + 1 <= k < self.outputs.view().len() ==>
                    match #[trigger] self.outputs.view()[k] {
                        Output::Write(write) =>
                            old(self).spec_cstate(write.spec_connection()) == ConnState::Open
                            && write.spec_offset() == old(self).spec_tx_off(write.spec_connection())
                            && write.spec_bytes() =~= old(self).spec_tx_buf(write.spec_connection()).subrange(
                                write.spec_offset() as int,
                                old(self).spec_tx_buf(write.spec_connection()).len() as int,
                            )
                            && write.spec_bytes().len() > 0
                            && (i < n ==> write.spec_connection() < self.connections@[i as int].0),
                        _ => false,
                    },
                // Completeness over scanned prefix `0..i`.
                forall|j: int| 0 <= j < i && self.connections@[j].1.tx_buf@.len() > 0 ==>
                    exists|k: int| pre_out_len + 1 <= k < self.outputs.view().len() &&
                        match #[trigger] self.outputs.view()[k] {
                            Output::Write(write) => write.spec_connection() == self.connections@[j].0,
                            _ => false,
                        },
                // Strictly ascending `ConnId` order among emitted writes.
                forall|k1: int, k2: int| pre_out_len + 1 <= k1 < k2 < self.outputs.view().len() ==>
                    match (#[trigger] self.outputs.view()[k1], #[trigger] self.outputs.view()[k2]) {
                        (Output::Write(w1), Output::Write(w2)) => w1.spec_connection() < w2.spec_connection(),
                        _ => false,
                    },
            decreases n - i,
        {
            let cid = self.connections[i].0;
            let tx_off = self.connections[i].1.tx_off;
            let ghost prev_outs = self.outputs.view();
            if !self.connections[i].1.tx_buf.is_empty() {
                let bytes = clone_bytes(self.connections[i].1.tx_buf.as_slice());
                proof {
                    lemma_entries_map_at(self.connections@, i as int);
                    old(self).lemma_inv_conn_at(i as int);
                }
                self.outputs.push_back(Output::Write(SocketWrite {
                    connection: cid,
                    offset: tx_off,
                    pos: 0,
                    bytes,
                }));
                proof {
                    let new_k = prev_outs.len() as int;
                    assert(self.outputs.view()[new_k] == Output::Write(SocketWrite {
                        connection: cid,
                        offset: tx_off,
                        pos: 0,
                        bytes,
                    }));
                    assert(bytes@.subrange(0, bytes@.len() as int) =~= bytes@);
                    assert forall|k: int| pre_out_len + 1 <= k < self.outputs.view().len() implies
                        match #[trigger] self.outputs.view()[k] {
                            Output::Write(write) =>
                                old(self).spec_cstate(write.spec_connection()) == ConnState::Open
                                && write.spec_offset() == old(self).spec_tx_off(write.spec_connection())
                                && write.spec_bytes() =~= old(self).spec_tx_buf(write.spec_connection()).subrange(
                                    write.spec_offset() as int,
                                    old(self).spec_tx_buf(write.spec_connection()).len() as int,
                                )
                                && write.spec_bytes().len() > 0
                                && (i + 1 < n ==> write.spec_connection() < self.connections@[(i + 1) as int].0),
                            _ => false,
                        }
                    by {
                        if k < prev_outs.len() {
                            assert(self.outputs.view()[k] == prev_outs[k]);
                            if i + 1 < n {
                                assert(self.connections@[i as int].0 < self.connections@[(i + 1) as int].0);
                            }
                        } else if i + 1 < n {
                            assert(self.connections@[i as int].0 < self.connections@[(i + 1) as int].0);
                        }
                    };
                    assert forall|j: int| 0 <= j < i + 1 && self.connections@[j].1.tx_buf@.len() > 0 implies
                        exists|k: int| pre_out_len + 1 <= k < self.outputs.view().len() &&
                            match #[trigger] self.outputs.view()[k] {
                                Output::Write(write) => write.spec_connection() == self.connections@[j].0,
                                _ => false,
                            }
                    by {
                        if j < i as int {
                            let k0 = choose|k: int| pre_out_len + 1 <= k < prev_outs.len() &&
                                match #[trigger] prev_outs[k] {
                                    Output::Write(write) => write.spec_connection() == self.connections@[j].0,
                                    _ => false,
                                };
                            assert(self.outputs.view()[k0] == prev_outs[k0]);
                        } else {
                            assert(match self.outputs.view()[new_k] {
                                Output::Write(write) => write.spec_connection() == self.connections@[j].0,
                                _ => false,
                            });
                        }
                    };
                    assert forall|k1: int, k2: int| pre_out_len + 1 <= k1 < k2 < self.outputs.view().len() implies
                        match (#[trigger] self.outputs.view()[k1], #[trigger] self.outputs.view()[k2]) {
                            (Output::Write(w1), Output::Write(w2)) => w1.spec_connection() < w2.spec_connection(),
                            _ => false,
                        }
                    by {
                        if k2 < prev_outs.len() {
                            assert(self.outputs.view()[k1] == prev_outs[k1]);
                            assert(self.outputs.view()[k2] == prev_outs[k2]);
                        } else {
                            assert(self.outputs.view()[k1] == prev_outs[k1]);
                            assert(k2 == new_k);
                        }
                    };
                }
            } else {
                proof {
                    if i + 1 < n {
                        assert(self.connections@[i as int].0 < self.connections@[(i + 1) as int].0);
                    }
                }
            }
            i += 1;
        }
        proof {
            assert forall|c: ConnId|
                old(self).spec_cstate(c) == ConnState::Open
                    && (old(self).spec_tx_off(c) as int) < old(self).spec_tx_buf(c).len()
                implies exists|k: int| pre_out_len + 1 <= k < self.outputs.view().len() &&
                    match #[trigger] self.outputs.view()[k] {
                        Output::Write(write) => write.spec_connection() == c,
                        _ => false,
                    }
            by {
                lemma_entries_dom_index(self.connections@, c);
                let j = choose|j: int| 0 <= j < self.connections@.len() && self.connections@[j].0 == c;
                lemma_entries_map_at(self.connections@, j);
                old(self).lemma_inv_conn_at(j);
                assert(self.connections@[j].1.tx_buf@.len() > 0);
            };
        }
    }

    pub(super) fn handle_lose_engine(&mut self)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            Self::spec_stutter_fault(*old(self), *final(self))
                || Self::spec_lose_engine(*old(self), *final(self)),
    {
        if !self.engine_alive {
            self.fault(ConnectionError::EngineNotAlive);
            return;
        }
        // C3: drop all engine in-flight accept state, preserve every daemon-held buffer and offset.
        self.engine_alive = false;
        self.loss_count = self.loss_count.saturating_add(1);
        self.accept_flight.clear();
        self.outputs.push_back(Output::EngineLost {
            loss_count: self.loss_count,
        });
        proof {
            assert forall|c: ConnId| !entries_to_map(self.accept_flight@).dom().contains(c) by {
                lemma_entries_map_absent(self.accept_flight@, c);
            };
        }
    }

    pub(super) fn handle_restart_engine(&mut self)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            Self::spec_stutter_fault(*old(self), *final(self))
                || Self::spec_restart_engine(*old(self), *final(self)),
    {
        if self.engine_alive {
            self.fault(ConnectionError::EngineAlreadyAlive);
            return;
        }
        // Since `!old(self).engine_alive`, `old(self).inv()` guarantees `accept_flight` is empty,
        // so advancing `engine_gen` preserves `FlightInv` vacuously.
        proof {
            assert(self.accept_flight@.len() == 0) by {
                if self.accept_flight@.len() > 0 {
                    self.lemma_inv_flight_at(0);
                    assert(self.engine_alive);
                }
            };
        }
        self.engine_alive = true;
        self.engine_gen = self.engine_gen.saturating_add(1);
        self.outputs.push_back(Output::EngineRestarted {
            generation: self.engine_gen,
        });
        proof {
            assert(self.spec_outputs() =~= old(self).spec_outputs().push(Output::EngineRestarted {
                generation: self.engine_gen,
            }));
        }
    }
}

} // verus!
