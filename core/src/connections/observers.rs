//! The machine's observers: the listeners, each connection's state, buffers and offsets, the
//! engine and exec counters, and the check of the machine's invariant.

// The machine's imports, types and specification.
use super::*;

verus! {

impl Connections {
    /// Active listening sockets (invariant C3: never dropped).
    pub fn listeners(&self) -> (res: ListenerSet)
        requires
            self.inv(),
        ensures
            res.set_view() =~= self.spec_listeners(),
    {
        ListenerSet {
            items: self.listeners.clone(),
        }
    }

    /// Lifecycle state of `connection`.
    pub fn state(&self, connection: ConnId) -> (res: ConnState)
        requires
            self.inv(),
        ensures
            res == self.spec_cstate(connection),
    {
        if conn_search(&self.connections, connection).is_ok() {
            ConnState::Open
        } else if range_contains(&self.closed_ranges, connection).is_ok() {
            ConnState::Closed
        } else {
            ConnState::Unused
        }
    }

    /// Number of currently live (`ConnState::Open`) connections held in runtime memory.
    pub fn live_count(&self) -> (res: usize)
        requires
            self.inv(),
        ensures
            res as nat == self.spec_live_count(),
    {
        self.connections.len()
    }

    /// All open connection identifiers in ascending order.
    pub fn open_connections(&self) -> (res: Vec<ConnId>)
        requires
            self.inv(),
        ensures
            forall|i: int, j: int| 0 <= i < j < res@.len() ==> res@[i] < res@[j],
            forall|c: ConnId| res@.to_set().contains(c) <==> self.spec_cstate(c) == ConnState::Open,
    {
        let mut out: Vec<ConnId> = Vec::with_capacity(self.connections.len());
        let mut i: usize = 0;
        while i < self.connections.len()
            invariant
                i <= self.connections@.len(),
                self.inv(),
                out@.len() == i,
                forall|a: int| 0 <= a < i ==> out@[a] == self.connections@[a].0,
                forall|a: int, b: int| 0 <= a < b < out@.len() ==> out@[a] < out@[b],
            decreases self.connections@.len() - i,
        {
            let cid = self.connections[i].0;
            out.push(cid);
            proof {
                assert forall|a: int, b: int| 0 <= a < b < out@.len() implies out@[a] < out@[b] by {
                    assert(out@[a] == self.connections@[a].0);
                    assert(out@[b] == self.connections@[b].0);
                };
            }
            i += 1;
        }
        proof {
            assert forall|c: ConnId| out@.to_set().contains(c) <==> self.spec_cstate(c) == ConnState::Open by {
                if out@.to_set().contains(c) {
                    let k = choose|k: int| 0 <= k < out@.len() && out@[k] == c;
                    assert(self.connections@[k].0 == c);
                    lemma_conns_map_at(self.connections@, k);
                }
                if self.spec_cstate(c) == ConnState::Open {
                    assert(conns_to_map(self.connections@).dom().contains(c));
                    lemma_conns_dom_index(self.connections@, c);
                    let k = choose|k: int| 0 <= k < self.connections@.len() && self.connections@[k].0 == c;
                    assert(out@[k] == c);
                }
            };
        }
        out
    }

    /// Live unconsumed receive buffer of `connection` (drained on `AcceptCommit`, empty once closed).
    pub fn rx_buf(&self, connection: ConnId) -> (res: &[u8])
        requires
            self.inv(),
        ensures
            self.spec_cstate(connection) == ConnState::Open ==>
                res@ =~= self.spec_rx_buf(connection).subrange(
                    self.spec_rx_off(connection) as int,
                    self.spec_rx_buf(connection).len() as int,
                ),
            self.spec_cstate(connection) != ConnState::Open ==> res@ =~= Seq::empty(),
    {
        match conn_search(&self.connections, connection) {
            Ok(idx) => {
                proof {
                    self.lemma_inv_conn_at(idx as int);
                    lemma_conns_map_at(self.connections@, idx as int);
                }
                self.connections[idx].1.rx_buf.as_slice()
            }
            Err(_) => &[],
        }
    }

    /// Cumulative committed `Handler::accept` byte offset of a live connection (`0` if not open).
    pub fn rx_off(&self, connection: ConnId) -> (res: usize)
        requires
            self.inv(),
        ensures
            self.spec_cstate(connection) == ConnState::Open ==> res == self.spec_rx_off(connection),
            self.spec_cstate(connection) != ConnState::Open ==> res == 0,
    {
        match conn_search(&self.connections, connection) {
            Ok(idx) => self.connections[idx].1.rx_off,
            Err(_) => 0,
        }
    }

    /// Unconsumed inbound bytes waiting in the live receive buffer for `Handler::accept`.
    pub fn unread(&self, connection: ConnId) -> (res: &[u8])
        requires
            self.inv(),
        ensures
            self.spec_cstate(connection) == ConnState::Open ==>
                res@ =~= self.spec_rx_buf(connection).subrange(
                    self.spec_rx_off(connection) as int,
                    self.spec_rx_buf(connection).len() as int,
                ),
            self.spec_cstate(connection) != ConnState::Open ==> res@ =~= Seq::empty(),
    {
        self.rx_buf(connection)
    }

    /// Live unwritten send buffer of `connection` (drained on `Written`, empty once closed).
    pub fn tx_buf(&self, connection: ConnId) -> (res: &[u8])
        requires
            self.inv(),
        ensures
            self.spec_cstate(connection) == ConnState::Open ==>
                res@ =~= self.spec_tx_buf(connection).subrange(
                    self.spec_tx_off(connection) as int,
                    self.spec_tx_buf(connection).len() as int,
                ),
            self.spec_cstate(connection) != ConnState::Open ==> res@ =~= Seq::empty(),
    {
        match conn_search(&self.connections, connection) {
            Ok(idx) => {
                proof {
                    self.lemma_inv_conn_at(idx as int);
                    lemma_conns_map_at(self.connections@, idx as int);
                }
                self.connections[idx].1.tx_buf.as_slice()
            }
            Err(_) => &[],
        }
    }

    /// Cumulative committed OS socket write byte offset of a live connection (`0` if not open).
    pub fn tx_off(&self, connection: ConnId) -> (res: usize)
        requires
            self.inv(),
        ensures
            self.spec_cstate(connection) == ConnState::Open ==> res == self.spec_tx_off(connection),
            self.spec_cstate(connection) != ConnState::Open ==> res == 0,
    {
        match conn_search(&self.connections, connection) {
            Ok(idx) => self.connections[idx].1.tx_off,
            Err(_) => 0,
        }
    }

    /// Unflushed outbound bytes waiting in the live send buffer to be written to the OS socket.
    pub fn pending_write(&self, connection: ConnId) -> (res: &[u8])
        requires
            self.inv(),
        ensures
            self.spec_cstate(connection) == ConnState::Open ==>
                res@ =~= self.spec_tx_buf(connection).subrange(
                    self.spec_tx_off(connection) as int,
                    self.spec_tx_buf(connection).len() as int,
                ),
            self.spec_cstate(connection) != ConnState::Open ==> res@ =~= Seq::empty(),
    {
        self.tx_buf(connection)
    }

    /// Whether an engine process is currently alive.
    pub fn engine_alive(&self) -> (res: bool)
        ensures
            res == self.spec_engine_alive(),
    {
        self.engine_alive
    }

    /// Current engine generation number.
    pub fn engine_gen(&self) -> (res: EngineGen)
        ensures
            res == self.spec_engine_gen(),
    {
        self.engine_gen
    }

    /// Whether a daemon `exec` handover is currently in progress.
    pub fn execing(&self) -> (res: bool)
        ensures
            res == self.spec_execing(),
    {
        self.execing
    }

    /// Whether takes from the listeners' backlogs are granted (`Take`).
    pub fn intake_open(&self) -> (res: bool)
        ensures
            res == self.spec_intake_open(),
    {
        self.intake_open
    }

    /// Granted takes not yet settled by an `Accept` or an `Untake`: zero once an exec's stopped
    /// intake holds every connection the backend took.
    pub fn taking(&self) -> (res: u64)
        ensures
            res == self.spec_taking(),
    {
        self.taking
    }

    /// Dials asked and not yet settled by an `Establish` or a `DialFailed`: zero once an exec's
    /// stopped intake holds every connection the backend dialed.
    pub fn dialing(&self) -> (res: u64)
        ensures
            res == self.spec_dialing(),
    {
        self.dialing
    }

    /// Number of daemon `exec` handovers started so far.
    pub fn exec_count(&self) -> (res: u64)
        ensures
            res == self.spec_exec_count(),
    {
        self.exec_count
    }

    /// Number of engine losses observed so far.
    pub fn loss_count(&self) -> (res: u64)
        ensures
            res == self.spec_loss_count(),
    {
        self.loss_count
    }

    /// Number of inputs refused so far (each answered by one [`Output::Fault`] and no state
    /// change), among them every response that answers nothing the machine asked for.
    pub fn refusals(&self) -> (res: u64)
        ensures
            res == self.spec_refusals(),
    {
        self.refused
    }

    /// Current in-flight `Handler::accept` record for `connection`, if any.
    pub fn accept_flight(&self, connection: ConnId) -> (res: Option<AcceptFlight>)
        requires
            self.inv(),
        ensures
            res == self.spec_flight(connection),
    {
        match flight_search(&self.accept_flight, connection) {
            Ok(idx) if self.accept_flight[idx].1.peek_off < self.accept_flight[idx].1.len => {
                Some(self.accept_flight[idx].1)
            },
            _ => None,
        }
    }

    /// Unread bytes of `connection` the current engine generation's handler already peeked in
    /// calls that answered `NeedMore` (Linux `SO_PEEK_OFF`): the next call offers more than
    /// these and hands only the bytes past them. 0 once a commit, a close or the engine's loss
    /// ended the peek.
    pub fn peek_off(&self, connection: ConnId) -> (res: usize)
        requires
            self.inv(),
        ensures
            res == self.spec_peek_off(connection),
    {
        match flight_search(&self.accept_flight, connection) {
            Ok(idx) => self.accept_flight[idx].1.peek_off,
            Err(_) => 0,
        }
    }

    /// Verifies the local runtime invariants (`TypeOK`, `C1_InboundOrder`, `C2_OutboundOrder`,
    /// `FlightInv`, live/closed disjointness). Proven always `true` whenever `self.inv()` holds.
    pub fn invariants_hold(&self) -> (ok: bool)
        requires
            self.inv(),
        ensures
            ok,
    {
        let mut i: usize = 0;
        while i < self.connections.len()
            invariant
                i <= self.connections@.len(),
                self.inv(),
            decreases self.connections@.len() - i,
        {
            let cid = self.connections[i].0;
            let rec = &self.connections[i].1;
            proof {
                self.lemma_inv_conn_at(i as int);
                lemma_conns_map_at(self.connections@, i as int);
            }
            if !matches!(rec.state, ConnState::Open)
                || range_contains(&self.closed_ranges, cid).is_ok()
                || rec.rx_off > usize::MAX - rec.rx_buf.len()
                || rec.tx_off > usize::MAX - rec.tx_buf.len()
            {
                return false;
            }
            if let Ok(fi) = flight_search(&self.accept_flight, cid) {
                let flight = self.accept_flight[fi].1;
                proof {
                    self.lemma_inv_flight_at(fi as int);
                }
                if !self.engine_alive
                    || flight.generation != self.engine_gen
                    || flight.off != rec.rx_off
                    || flight.len == 0
                    || flight.peek_off > flight.len
                    || flight.len > rec.rx_buf.len()
                {
                    return false;
                }
            }
            i += 1;
        }
        let mut f: usize = 0;
        while f < self.accept_flight.len()
            invariant
                f <= self.accept_flight@.len(),
                self.inv(),
            decreases self.accept_flight@.len() - f,
        {
            let cid = self.accept_flight[f].0;
            let flight = self.accept_flight[f].1;
            proof {
                self.lemma_inv_flight_at(f as int);
            }
            let Ok(ci) = conn_search(&self.connections, cid) else {
                return false;
            };
            let rec = &self.connections[ci].1;
            if !self.engine_alive
                || !matches!(rec.state, ConnState::Open)
                || flight.generation != self.engine_gen
                || flight.off != rec.rx_off
                || flight.len == 0
                || flight.peek_off > flight.len
                || flight.len > rec.rx_buf.len()
            {
                return false;
            }
            f += 1;
        }
        true
    }
}

} // verus!
