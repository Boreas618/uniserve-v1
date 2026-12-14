//! The `Connections.tla` safety theorems: C1 (inbound order), C2 (outbound order), C3
//! (survival across exec and engine loss) and C5 (peeked frames), stated of the machine with
//! the byte streams it delivered and wrote.

// The machine's imports, types and specification.
use super::*;

verus! {

/// Full observable `Connections.tla` state pairing [`Connections`] with the initial listener set
/// (`Listeners`) and the accumulated observable byte streams (`delivered`, `written`).
pub ghost struct ConnectionsModel {
    pub state: Connections,
    pub init_listeners: Set<ListenerId>,
    pub delivered: Map<ConnId, Seq<u8>>,
    pub written: Map<ConnId, Seq<u8>>,
    /// The bytes each connection's handler holds of the frame it was handed (`peeked` in
    /// `Connections.tla`): a call's handler keeps the first `peek_off` bytes it holds and appends
    /// the call's segment; a commit, a close and the engine's loss drop them.
    pub peeked: Map<ConnId, Seq<u8>>,
}

/// C1 (`C1_InboundOrder` in `ConnectionsSafety.tla`): for every connection `c`,
/// `rx_off <= rx_buf.len()` and `delivered[c] == rx_buf[c][..rx_off[c]]`.
pub open spec fn spec_c1_inbound_order(m: ConnectionsModel) -> bool {
    forall|c: ConnId| {
        &&& (m.state.spec_rx_off(c) as int) <= m.state.spec_rx_buf(c).len()
        &&& spec_stream(m.delivered, c) == m.state.spec_delivered(c)
    }
}

/// C2 (`C2_OutboundOrder` in `ConnectionsSafety.tla`): for every connection `c`,
/// `tx_off <= tx_buf.len()` and `written[c] == tx_buf[c][..tx_off[c]]`.
pub open spec fn spec_c2_outbound_order(m: ConnectionsModel) -> bool {
    forall|c: ConnId| {
        &&& (m.state.spec_tx_off(c) as int) <= m.state.spec_tx_buf(c).len()
        &&& spec_stream(m.written, c) == m.state.spec_written(c)
    }
}

/// C3 (`C3_ListenersKept` in `ConnectionsSafety.tla`): listeners never change from `Listeners`.
pub open spec fn spec_c3_listeners_kept(m: ConnectionsModel) -> bool {
    m.state.spec_listeners() == m.init_listeners
}

/// C3 (`SurvivalAction` in `ConnectionsSafety.tla`): daemon `exec` and engine loss/restart lose
/// no listener, no open connection, and no received/queued bytes or offsets; `rx_buf` and `tx_buf`
/// only grow by prefix extension across every transition.
pub open spec fn spec_c3_survival(pre: Connections, post: Connections) -> bool {
    &&& post.spec_listeners() == pre.spec_listeners()
    &&& ((post.spec_execing() != pre.spec_execing() || post.spec_engine_alive() != pre.spec_engine_alive())
        ==> Connections::spec_durable_unchanged(pre, post))
    &&& forall|c: ConnId|
        spec_is_prefix(pre.spec_rx_buf(c), post.spec_rx_buf(c))
        && spec_is_prefix(pre.spec_tx_buf(c), post.spec_tx_buf(c))
}

/// C4 (`C4_HandoverHoldsTaken` in `ConnectionsSafety.tla`): while an exec hands the machine over,
/// intake is stopped, every take and dial has settled, and no accept call or peek remains active.
pub open spec fn spec_c4_handover_holds_taken(m: ConnectionsModel) -> bool {
    m.state.spec_execing()
        ==> (!m.state.spec_intake_open()
            && m.state.spec_taking() == 0
            && m.state.spec_dialing() == 0
            && forall|c: ConnId| m.state.spec_flight(c).is_none() && m.state.spec_peek_off(c) == 0)
}

/// C5 (`C5_PeekedPrefix` in `ConnectionsSafety.tla`): for every connection `c`, the bytes its
/// handler holds are exactly the unread bytes from `rx_off` (no byte handed twice, none skipped,
/// none committed before), and the machine's peek offset counts no more bytes than it holds, so
/// a call's segment always continues the handler's frame.
pub open spec fn spec_c5_peeked_prefix(m: ConnectionsModel) -> bool {
    forall|c: ConnId| {
        let held = #[trigger] spec_stream(m.peeked, c);
        let off = m.state.spec_rx_off(c) as int;
        &&& (m.state.spec_peek_off(c) as int) <= held.len()
        &&& off + held.len() <= m.state.spec_rx_buf(c).len()
        &&& held == m.state.spec_rx_buf(c).subrange(off, off + held.len())
    }
}

/// C5 (`C5_NewBytes` in `ConnectionsSafety.tla`): a call in flight offers more bytes than its
/// handler peeked, so it hands at least one byte new to the handler.
pub open spec fn spec_c5_new_bytes(m: ConnectionsModel) -> bool {
    forall|c: ConnId| #[trigger] m.state.spec_flight(c).is_some()
        ==> m.state.spec_peek_off(c) < m.state.spec_flight(c).unwrap().len
}

/// The handler of a call in flight holds exactly the call's frame (`PeekInv` in
/// `ConnectionsInductive.tla`).
pub open spec fn spec_peek_frame(m: ConnectionsModel) -> bool {
    forall|c: ConnId| #[trigger] m.state.spec_flight(c).is_some()
        ==> spec_stream(m.peeked, c).len() == m.state.spec_flight(c).unwrap().len as int
}

/// Combined inductive invariant (`IndInv` in `ConnectionsInductive.tla`).
pub open spec fn spec_model_inv(m: ConnectionsModel) -> bool {
    &&& m.state.inv()
    &&& spec_c1_inbound_order(m)
    &&& spec_c2_outbound_order(m)
    &&& spec_c3_listeners_kept(m)
    &&& spec_c5_peeked_prefix(m)
    &&& spec_peek_frame(m)
}

/// Initial model predicate (`Init` in `Connections.tla`).
pub open spec fn spec_model_init(m: ConnectionsModel) -> bool {
    &&& m.state.inv()
    &&& Connections::spec_init(m.state, m.init_listeners)
    &&& m.delivered == Map::empty()
    &&& m.written == Map::empty()
    &&& m.peeked == Map::empty()
}

/// Model transition coupling `Connections::spec_next` with `delivered` and `written` accumulation.
pub closed spec fn spec_model_next(
    pre: ConnectionsModel,
    post: ConnectionsModel,
    input: Input,
) -> bool {
    &&& post.init_listeners == pre.init_listeners
    &&& post.state.inv()
    &&& Connections::spec_next(pre.state, post.state, input)
    &&& if Connections::spec_stutter_fault(pre.state, post.state) {
        post.delivered == pre.delivered && post.written == pre.written && post.peeked == pre.peeked
    } else {
        match input {
            Input::AcceptStart { connection, len } => {
                &&& post.delivered == pre.delivered
                &&& post.written == pre.written
                &&& post.peeked == pre.peeked.insert(
                    connection,
                    spec_handed_frame(pre.state, pre.peeked, connection, len),
                )
            }
            Input::AcceptCommit(commit) => {
                let connection = commit.spec_connection();
                let consumed = commit.spec_consumed();
                &&& Connections::spec_accept_commit(
                    pre.state,
                    post.state,
                    connection,
                    commit.spec_generation(),
                    consumed,
                )
                &&& {
                    let off = pre.state.spec_rx_off(connection) as int;
                    let chunk = pre.state.spec_rx_buf(connection).subrange(off, off + consumed as int);
                    post.delivered == pre.delivered.insert(
                        connection,
                        spec_stream(pre.delivered, connection) + chunk,
                    )
                }
                &&& post.written == pre.written
                &&& post.peeked == pre.peeked.insert(connection, Seq::empty())
            }
            Input::Written(written) => {
                let connection = written.spec_connection();
                let count = written.spec_count();
                &&& Connections::spec_socket_write(
                    pre.state,
                    post.state,
                    connection,
                    written.spec_offset(),
                    count,
                )
                &&& post.delivered == pre.delivered
                &&& {
                    let off = pre.state.spec_tx_off(connection) as int;
                    let chunk = pre.state.spec_tx_buf(connection).subrange(off, off + count as int);
                    post.written == pre.written.insert(
                        connection,
                        spec_stream(pre.written, connection) + chunk,
                    )
                }
                &&& post.peeked == pre.peeked
            }
            Input::WriteError(failed) => {
                &&& post.delivered == pre.delivered
                &&& post.written == pre.written
                &&& post.peeked == pre.peeked.insert(failed.spec_connection(), Seq::empty())
            }
            Input::Close { connection } => {
                &&& post.delivered == pre.delivered
                &&& post.written == pre.written
                &&& post.peeked == pre.peeked.insert(connection, Seq::empty())
            }
            Input::DaemonExecStart | Input::LoseEngine => {
                &&& post.delivered == pre.delivered
                &&& post.written == pre.written
                &&& post.peeked == Map::<ConnId, Seq<u8>>::empty()
            }
            _ => post.delivered == pre.delivered && post.written == pre.written && post.peeked == pre.peeked,
        }
    }
}

/// What a call of `AcceptStart(connection, len)` leaves its handler holding: the first
/// `peek_off` bytes it held (all it holds, should it hold fewer), then the call's segment, the
/// unread bytes from `rx_off + peek_off` to `rx_off + len`.
pub open spec fn spec_handed_frame(
    pre: Connections,
    peeked: Map<ConnId, Seq<u8>>,
    connection: ConnId,
    len: usize,
) -> Seq<u8> {
    let held = spec_stream(peeked, connection);
    let peek_off = pre.spec_peek_off(connection) as int;
    let kept = if peek_off <= held.len() { peek_off } else { held.len() as int };
    let off = pre.spec_rx_off(connection) as int;
    held.subrange(0, kept) + pre.spec_rx_buf(connection).subrange(off + peek_off, off + len as int)
}

/// Initiation theorem (`Init => IndInv`, matching `ConnectionsProof.tla`).
pub proof fn lemma_conn_init_implies_inv(m: ConnectionsModel)
    requires
        spec_model_init(m),
    ensures
        spec_model_inv(m),
{
    assert forall|c: ConnId|
        (m.state.spec_rx_off(c) as int) <= m.state.spec_rx_buf(c).len()
        && spec_stream(m.delivered, c) =~= m.state.spec_delivered(c)
    by {};
    assert forall|c: ConnId|
        (m.state.spec_tx_off(c) as int) <= m.state.spec_tx_buf(c).len()
        && spec_stream(m.written, c) =~= m.state.spec_written(c)
    by {};
    assert forall|c: ConnId| {
        let held = #[trigger] spec_stream(m.peeked, c);
        let off = m.state.spec_rx_off(c) as int;
        &&& (m.state.spec_peek_off(c) as int) <= held.len()
        &&& off + held.len() <= m.state.spec_rx_buf(c).len()
        &&& held == m.state.spec_rx_buf(c).subrange(off, off + held.len())
    } by {
        assert(m.state.spec_rx_buf(c).subrange(0, 0) =~= Seq::<u8>::empty());
    };
}

/// Safety implication (`IndInv => C1 /\ C2 /\ C3_ListenersKept /\ C4 /\ C5`, matching
/// `ConnectionsProof.tla`).
pub proof fn lemma_conn_inv_implies_safety(m: ConnectionsModel)
    requires
        spec_model_inv(m),
    ensures
        spec_c1_inbound_order(m),
        spec_c2_outbound_order(m),
        spec_c3_listeners_kept(m),
        spec_c4_handover_holds_taken(m),
        spec_c5_peeked_prefix(m),
        spec_c5_new_bytes(m),
{
    m.state.lemma_inv_c4();
}

/// Helper lemma: concatenating `buf[off..off+n]` onto `buf[0..off]` yields `buf[0..off+n]`
/// (`ConcatSubSeq` in `ConnectionsProof.tla`).
pub(super) proof fn lemma_concat_subrange(buf: Seq<u8>, off: int, n: int)
    requires
        0 <= off,
        0 <= n,
        off + n <= buf.len(),
    ensures
        buf.subrange(0, off) + buf.subrange(off, off + n) =~= buf.subrange(0, off + n),
{
}

/// The connection whose durable state an input may change, when it changes one connection's
/// only; `None` for an input that changes no connection's buffers or state.
pub(super) open spec fn spec_touched(input: Input) -> Option<ConnId> {
    match input {
        Input::Accept(accepting) => Some(accepting.connection),
        Input::Establish(establishing) => Some(establishing.connection),
        Input::Read { connection, .. } => Some(connection),
        Input::AcceptCommit(commit) => Some(commit.connection),
        Input::Respond { connection, .. } => Some(connection),
        Input::Written(written) => Some(written.connection),
        Input::WriteError(failed) => Some(failed.connection),
        Input::Close { connection } => Some(connection),
        _ => None,
    }
}

/// Every connection but the one an accepted input touches keeps its durable state.
pub(super) proof fn lemma_untouched_unchanged(pre: Connections, post: Connections, input: Input, c: ConnId)
    requires
        Connections::spec_next(pre, post, input),
        !Connections::spec_stutter_fault(pre, post),
        spec_touched(input) != Some(c),
    ensures
        Connections::spec_conn_unchanged(pre, post, c),
{
    match input {
        Input::Take { .. } | Input::Untake(_) | Input::StopIntake | Input::ResumeIntake => {},
        Input::Accept(_) | Input::Connect { .. } | Input::Read { .. } => {},
        Input::Establish(_) | Input::DialFailed(_) => {},
        Input::AcceptStart { .. }
        | Input::AcceptNeedMore(_)
        | Input::AcceptAbandon(_)
        | Input::AcceptCommit(_) => {},
        Input::Respond { .. } | Input::Written(_) | Input::WriteError(_) | Input::Close { .. } => {},
        Input::DaemonExecStart | Input::DaemonExecFinish(_) | Input::DaemonExecCancel(_) => {},
        Input::LoseEngine | Input::RestartEngine => {},
    }
}

/// Direct C3 survival theorem on every `Connections::spec_next` step (`C3_Survival`).
pub proof fn lemma_conn_step_c3_survival(pre: Connections, post: Connections, input: Input)
    requires
        pre.inv(),
        post.inv(),
        Connections::spec_next(pre, post, input),
    ensures
        spec_c3_survival(pre, post),
{
    assert forall|c: ConnId|
        spec_is_prefix(pre.spec_rx_buf(c), post.spec_rx_buf(c))
        && spec_is_prefix(pre.spec_tx_buf(c), post.spec_tx_buf(c))
    by {
        let rx0 = pre.spec_rx_buf(c);
        let tx0 = pre.spec_tx_buf(c);
        assert(rx0.subrange(0, rx0.len() as int) =~= rx0);
        assert(tx0.subrange(0, tx0.len() as int) =~= tx0);
        if Connections::spec_stutter_fault(pre, post) {
            assert(Connections::spec_conn_unchanged(pre, post, c));
        } else if spec_touched(input) != Some(c) {
            lemma_untouched_unchanged(pre, post, input, c);
        } else {
            match input {
                Input::Read { connection, bytes } => {
                    assert((rx0 + bytes@).subrange(0, rx0.len() as int) =~= rx0);
                }
                Input::Respond { connection, bytes, .. } => {
                    if bytes@.len() == 0 {
                        assert(Connections::spec_conn_unchanged(pre, post, c));
                    } else {
                        assert((tx0 + bytes@).subrange(0, tx0.len() as int) =~= tx0);
                    }
                }
                _ => {}
            }
        }
    };
}

/// Every connection's committed receive/send offsets stay within its cumulative streams whenever
/// `state.inv()` holds.
proof fn lemma_inv_offsets_bounded(state: Connections)
    requires
        state.inv(),
    ensures
        forall|c: ConnId|
            (state.spec_rx_off(c) as int) <= state.spec_rx_buf(c).len()
            && (state.spec_tx_off(c) as int) <= state.spec_tx_buf(c).len(),
{
    assert forall|c: ConnId|
        (state.spec_rx_off(c) as int) <= state.spec_rx_buf(c).len()
        && (state.spec_tx_off(c) as int) <= state.spec_tx_buf(c).len()
    by {
        if entries_to_map(state.connections@).dom().contains(c) {
            lemma_entries_dom_index(state.connections@, c);
            let idx = choose|idx: int| 0 <= idx < state.connections@.len()
                && state.connections@[idx].0 == c;
            lemma_entries_map_at(state.connections@, idx);
            state.lemma_inv_conn_at(idx);
        } else if state.ghost_closed@.dom().contains(c) {
            let g = state.ghost_closed@[c];
            assert((g.rx_off as int) <= g.rx_buf.len() && (g.tx_off as int) <= g.tx_buf.len());
        }
    };
}

/// C1 preservation across one model step (`delivered[c] == rx_buf[c][..rx_off[c]]`).
proof fn lemma_next_preserves_c1(pre: ConnectionsModel, post: ConnectionsModel, input: Input)
    requires
        spec_model_inv(pre),
        spec_model_next(pre, post, input),
    ensures
        forall|c: ConnId| spec_stream(post.delivered, c) == post.state.spec_delivered(c),
{
    assert forall|c: ConnId| spec_stream(post.delivered, c) == post.state.spec_delivered(c) by {
        assert(spec_stream(pre.delivered, c) == pre.state.spec_delivered(c));
        if Connections::spec_stutter_fault(pre.state, post.state) {
            assert(Connections::spec_conn_unchanged(pre.state, post.state, c));
        } else if spec_touched(input) != Some(c) {
            lemma_untouched_unchanged(pre.state, post.state, input, c);
            match input {
                Input::AcceptCommit(_) | Input::Written(_) => {
                    assert(spec_stream(post.delivered, c) == spec_stream(pre.delivered, c));
                }
                _ => {}
            }
        } else {
            match input {
                Input::AcceptCommit(commit) => {
                    let consumed = commit.consumed;
                    let off = pre.state.spec_rx_off(c) as int;
                    let chunk = pre.state.spec_rx_buf(c).subrange(off, off + consumed as int);
                    lemma_concat_subrange(pre.state.spec_rx_buf(c), off, consumed as int);
                    assert(post.delivered.dom().contains(c));
                    assert(spec_stream(post.delivered, c) =~= spec_stream(pre.delivered, c) + chunk);
                    assert(post.state.spec_delivered(c)
                        =~= pre.state.spec_rx_buf(c).subrange(0, off + consumed as int));
                    assert(spec_stream(post.delivered, c) =~= post.state.spec_delivered(c));
                }
                Input::Read { connection, bytes } => {
                    let off = pre.state.spec_rx_off(c) as int;
                    assert((pre.state.spec_rx_buf(c) + bytes@).subrange(0, off)
                        =~= pre.state.spec_rx_buf(c).subrange(0, off));
                }
                Input::Respond { bytes, .. } => {
                    if bytes@.len() == 0 {
                        assert(Connections::spec_conn_unchanged(pre.state, post.state, c));
                    }
                }
                _ => {}
            }
        }
    };
}

/// C2 preservation across one model step (`written[c] == tx_buf[c][..tx_off[c]]`).
proof fn lemma_next_preserves_c2(pre: ConnectionsModel, post: ConnectionsModel, input: Input)
    requires
        spec_model_inv(pre),
        spec_model_next(pre, post, input),
    ensures
        forall|c: ConnId| spec_stream(post.written, c) == post.state.spec_written(c),
{
    assert forall|c: ConnId| spec_stream(post.written, c) == post.state.spec_written(c) by {
        assert(spec_stream(pre.written, c) == pre.state.spec_written(c));
        if Connections::spec_stutter_fault(pre.state, post.state) {
            assert(Connections::spec_conn_unchanged(pre.state, post.state, c));
        } else if spec_touched(input) != Some(c) {
            lemma_untouched_unchanged(pre.state, post.state, input, c);
            match input {
                Input::AcceptCommit(_) | Input::Written(_) => {
                    assert(spec_stream(post.written, c) == spec_stream(pre.written, c));
                }
                _ => {}
            }
        } else {
            match input {
                Input::Written(written) => {
                    let count = written.count;
                    let off = pre.state.spec_tx_off(c) as int;
                    let chunk = pre.state.spec_tx_buf(c).subrange(off, off + count as int);
                    lemma_concat_subrange(pre.state.spec_tx_buf(c), off, count as int);
                    assert(post.written.dom().contains(c));
                    assert(spec_stream(post.written, c) =~= spec_stream(pre.written, c) + chunk);
                    assert(post.state.spec_written(c)
                        =~= pre.state.spec_tx_buf(c).subrange(0, off + count as int));
                    assert(spec_stream(post.written, c) =~= post.state.spec_written(c));
                }
                Input::Respond { bytes, .. } => {
                    if bytes@.len() == 0 {
                        assert(Connections::spec_conn_unchanged(pre.state, post.state, c));
                    } else {
                        let off = pre.state.spec_tx_off(c) as int;
                        assert((pre.state.spec_tx_buf(c) + bytes@).subrange(0, off)
                            =~= pre.state.spec_tx_buf(c).subrange(0, off));
                    }
                }
                _ => {}
            }
        }
    };
}

/// Inductive step theorem (`IndInv /\ Next => IndInv' /\ C3_Survival`, matching `ConnectionsStep.tla`).
pub proof fn lemma_conn_next_preserves_inv(
    pre: ConnectionsModel,
    post: ConnectionsModel,
    input: Input,
)
    requires
        spec_model_inv(pre),
        spec_model_next(pre, post, input),
    ensures
        spec_model_inv(post),
        spec_c3_survival(pre.state, post.state),
{
    lemma_conn_step_c3_survival(pre.state, post.state, input);
    lemma_inv_offsets_bounded(post.state);
    lemma_next_preserves_c1(pre, post, input);
    lemma_next_preserves_c2(pre, post, input);

    // C5 (`C5_PeekedPrefix`) and the handler's frame of a call in flight (`PeekInv`).
    assert forall|c: ConnId| {
        let held = #[trigger] spec_stream(post.peeked, c);
        let off = post.state.spec_rx_off(c) as int;
        &&& (post.state.spec_peek_off(c) as int) <= held.len()
        &&& off + held.len() <= post.state.spec_rx_buf(c).len()
        &&& held == post.state.spec_rx_buf(c).subrange(off, off + held.len())
    } by {
        lemma_peek_step_at(pre, post, input, c);
    };
    assert forall|c: ConnId| #[trigger] post.state.spec_flight(c).is_some() implies
        spec_stream(post.peeked, c).len() == post.state.spec_flight(c).unwrap().len as int
    by {
        lemma_peek_step_at(pre, post, input, c);
    };
}

/// The connection whose handler state (its call in flight, its peek offset and the bytes it
/// holds) an input may change, when it changes one connection's only; `None` for an input that
/// changes none, or every connection's (`LoseEngine`).
pub(super) open spec fn spec_peek_touched(input: Input) -> Option<ConnId> {
    match input {
        Input::AcceptStart { connection, .. } => Some(connection),
        Input::AcceptNeedMore(answer) => Some(answer.connection),
        Input::AcceptAbandon(answer) => Some(answer.connection),
        Input::AcceptCommit(commit) => Some(commit.connection),
        Input::WriteError(failed) => Some(failed.connection),
        Input::Close { connection } => Some(connection),
        _ => None,
    }
}

pub(super) open spec fn spec_clears_peek(input: Input) -> bool {
    match input {
        Input::DaemonExecStart | Input::LoseEngine => true,
        _ => false,
    }
}

/// Every connection but the one an accepted input touches keeps its call in flight and its
/// peek offset, unless the input starts an exec handover or loses the engine.
pub(super) proof fn lemma_untouched_peek(pre: Connections, post: Connections, input: Input, c: ConnId)
    requires
        Connections::spec_next(pre, post, input),
        !Connections::spec_stutter_fault(pre, post),
        spec_peek_touched(input) != Some(c),
        !spec_clears_peek(input),
    ensures
        post.spec_flight(c) == pre.spec_flight(c),
        post.spec_peek_off(c) == pre.spec_peek_off(c),
{
    match input {
        Input::Take { .. } | Input::Untake(_) | Input::StopIntake | Input::ResumeIntake => {},
        Input::Accept(_) | Input::Connect { .. } | Input::Read { .. } => {},
        Input::Establish(_) | Input::DialFailed(_) => {},
        Input::AcceptStart { .. }
        | Input::AcceptNeedMore(_)
        | Input::AcceptAbandon(_)
        | Input::AcceptCommit(_) => {},
        Input::Respond { .. } | Input::Written(_) | Input::WriteError(_) | Input::Close { .. } => {},
        Input::DaemonExecStart | Input::DaemonExecFinish(_) | Input::DaemonExecCancel(_) => {},
        Input::LoseEngine | Input::RestartEngine => {},
    }
}

/// Every connection but the one a `Read` grows or an `AcceptCommit` consumes from keeps its
/// receive stream and committed offset.
pub(super) proof fn lemma_rx_kept(pre: Connections, post: Connections, input: Input, c: ConnId)
    requires
        Connections::spec_next(pre, post, input),
        match input {
            Input::Read { connection, .. } => connection != c,
            Input::AcceptCommit(commit) => commit.connection != c,
            _ => true,
        },
    ensures
        post.spec_rx_buf(c) == pre.spec_rx_buf(c),
        post.spec_rx_off(c) == pre.spec_rx_off(c),
{
    if Connections::spec_stutter_fault(pre, post) {
        assert(Connections::spec_conn_unchanged(pre, post, c));
    } else if spec_touched(input) != Some(c) {
        lemma_untouched_unchanged(pre, post, input, c);
    } else {
        match input {
            Input::Respond { bytes, .. } => {
                if bytes@.len() == 0 {
                    assert(Connections::spec_conn_unchanged(pre, post, c));
                }
            },
            _ => {},
        }
    }
}

/// C5 and the frame of a call in flight at connection `c` across one step of the model.
pub(super) proof fn lemma_peek_step_at(pre: ConnectionsModel, post: ConnectionsModel, input: Input, c: ConnId)
    requires
        spec_model_inv(pre),
        spec_model_next(pre, post, input),
        forall|d: ConnId| (post.state.spec_rx_off(d) as int) <= #[trigger] post.state.spec_rx_buf(d).len(),
    ensures
        ({
            let held = spec_stream(post.peeked, c);
            let off = post.state.spec_rx_off(c) as int;
            &&& (post.state.spec_peek_off(c) as int) <= held.len()
            &&& off + held.len() <= post.state.spec_rx_buf(c).len()
            &&& held == post.state.spec_rx_buf(c).subrange(off, off + held.len())
            &&& (post.state.spec_flight(c).is_some()
                ==> held.len() == post.state.spec_flight(c).unwrap().len as int)
        }),
{
    let held = spec_stream(pre.peeked, c);
    let rx = pre.state.spec_rx_buf(c);
    let off = pre.state.spec_rx_off(c) as int;
    let post_rx = post.state.spec_rx_buf(c);
    let post_off = post.state.spec_rx_off(c) as int;
    assert((pre.state.spec_peek_off(c) as int) <= held.len());
    assert(off + held.len() <= rx.len());
    assert(held == rx.subrange(off, off + held.len()));
    if pre.state.spec_flight(c).is_some() {
        assert(held.len() == pre.state.spec_flight(c).unwrap().len as int);
    }
    assert(post_off <= post_rx.len());
    // The handler holds nothing: C5 holds of any receive stream past its committed offset.
    assert(post_rx.subrange(post_off, post_off) =~= Seq::<u8>::empty());

    if Connections::spec_stutter_fault(pre.state, post.state) {
        assert(Connections::spec_conn_unchanged(pre.state, post.state, c));
        return;
    }
    match input {
        Input::AcceptStart { connection, len } => {
            lemma_rx_kept(pre.state, post.state, input, c);
            if c == connection {
                let peek = pre.state.spec_peek_off(c) as int;
                let frame = spec_handed_frame(pre.state, pre.peeked, c, len);
                assert(spec_stream(post.peeked, c) == frame);
                assert(held.subrange(0, peek) =~= rx.subrange(off, off + peek));
                assert(frame =~= rx.subrange(off, off + len as int));
            } else {
                lemma_untouched_peek(pre.state, post.state, input, c);
                assert(spec_stream(post.peeked, c) == held);
            }
        },
        Input::AcceptNeedMore(answer) => {
            lemma_rx_kept(pre.state, post.state, input, c);
            if c != answer.connection {
                lemma_untouched_peek(pre.state, post.state, input, c);
            }
        },
        Input::AcceptAbandon(answer) => {
            lemma_rx_kept(pre.state, post.state, input, c);
            if c != answer.connection {
                lemma_untouched_peek(pre.state, post.state, input, c);
            }
        },
        Input::AcceptCommit(commit) => {
            if c == commit.connection {
                assert(spec_stream(post.peeked, c) =~= Seq::<u8>::empty());
            } else {
                lemma_rx_kept(pre.state, post.state, input, c);
                lemma_untouched_peek(pre.state, post.state, input, c);
                assert(spec_stream(post.peeked, c) == held);
            }
        },
        Input::WriteError(failed) => {
            if c == failed.connection {
                assert(spec_stream(post.peeked, c) =~= Seq::<u8>::empty());
            } else {
                lemma_rx_kept(pre.state, post.state, input, c);
                lemma_untouched_peek(pre.state, post.state, input, c);
                assert(spec_stream(post.peeked, c) == held);
            }
        },
        Input::Close { connection } => {
            if c == connection {
                assert(spec_stream(post.peeked, c) =~= Seq::<u8>::empty());
            } else {
                lemma_rx_kept(pre.state, post.state, input, c);
                lemma_untouched_peek(pre.state, post.state, input, c);
                assert(spec_stream(post.peeked, c) == held);
            }
        },
        Input::DaemonExecStart | Input::LoseEngine => {
            assert(spec_stream(post.peeked, c) =~= Seq::<u8>::empty());
        },
        Input::Read { connection, bytes } => {
            lemma_untouched_peek(pre.state, post.state, input, c);
            if c == connection {
                assert(post_rx =~= rx + bytes@);
                assert((rx + bytes@).subrange(off, off + held.len()) =~= rx.subrange(off, off + held.len()));
            } else {
                lemma_rx_kept(pre.state, post.state, input, c);
            }
        },
        _ => {
            lemma_rx_kept(pre.state, post.state, input, c);
            lemma_untouched_peek(pre.state, post.state, input, c);
        },
    }
}

/// C2 write-error safety theorem: on a non-faulting `WriteError`, the connection transitions to
/// `Closed` without advancing `tx_off` (no unwritten bytes are silently dropped).
pub proof fn lemma_conn_write_error_closes_without_drop(
    pre: Connections,
    post: Connections,
    connection: ConnId,
)
    requires
        Connections::spec_write_error(pre, post, connection),
    ensures
        post.spec_cstate(connection) == ConnState::Closed,
        post.spec_tx_off(connection) == pre.spec_tx_off(connection),
        post.spec_written(connection) =~= pre.spec_written(connection),
        post.spec_flight(connection).is_none(),
{
}

/// C4 theorem: a daemon `exec` starts only once every connection the OS backend took from a
/// listener's backlog under a granted take, or dialed under a dial the machine asked for, is a
/// connection of the machine (or a dial that failed), so the handover's snapshot holds it, and no
/// take or dial is granted while the exec holds the machine: a client that connects meanwhile is
/// in the backlog of a listener the next image inherits.
pub proof fn lemma_conn_exec_holds_every_taken_connection(pre: Connections, post: Connections)
    requires
        pre.inv(),
        Connections::spec_daemon_exec_start(pre, post),
    ensures
        pre.spec_taking() == 0,
        pre.spec_dialing() == 0,
        !pre.spec_intake_open(),
        forall|c: ConnId| pre.spec_flight(c).is_none(),
        post.spec_taking() == 0,
        post.spec_dialing() == 0,
        !post.spec_intake_open(),
        forall|c: ConnId| post.spec_flight(c).is_none() && post.spec_peek_off(c) == 0,
{
}

/// C4/C5 theorem: no accept call starts while an exec holds the machine.
pub proof fn lemma_conn_no_accept_start_while_execing(
    pre: Connections,
    post: Connections,
    connection: ConnId,
    len: usize,
)
    requires
        pre.inv(),
        pre.spec_execing(),
        Connections::spec_next(pre, post, Input::AcceptStart { connection, len }),
    ensures
        Connections::spec_stutter_fault(pre, post),
{
}

/// C4/C5 theorem: no `AcceptNeedMore` is accepted while an exec holds the machine.
pub proof fn lemma_conn_no_accept_need_more_while_execing(
    pre: Connections,
    post: Connections,
    answer: NeedMore,
)
    requires
        pre.inv(),
        pre.spec_execing(),
        Connections::spec_next(pre, post, Input::AcceptNeedMore(answer)),
    ensures
        Connections::spec_stutter_fault(pre, post),
{
}

/// C4/C5 theorem: no `AcceptAbandon` is accepted while an exec holds the machine.
pub proof fn lemma_conn_no_accept_abandon_while_execing(
    pre: Connections,
    post: Connections,
    answer: Abandon,
)
    requires
        pre.inv(),
        pre.spec_execing(),
        Connections::spec_next(pre, post, Input::AcceptAbandon(answer)),
    ensures
        Connections::spec_stutter_fault(pre, post),
{
}

/// C4 theorem: no dial is asked while an exec holds the machine.
pub proof fn lemma_conn_no_dial_while_execing(pre: Connections, post: Connections, address: String)
    requires
        pre.inv(),
        pre.spec_execing(),
        Connections::spec_next(pre, post, Input::Connect { address }),
    ensures
        Connections::spec_stutter_fault(pre, post),
{
}

/// C4 theorem: no take is granted while an exec holds the machine.
pub proof fn lemma_conn_no_take_while_execing(pre: Connections, post: Connections, listener: ListenerId)
    requires
        pre.inv(),
        pre.spec_execing(),
        Connections::spec_next(pre, post, Input::Take { listener }),
    ensures
        Connections::spec_stutter_fault(pre, post),
{
}

} // verus!
