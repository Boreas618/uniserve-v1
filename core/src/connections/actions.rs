//! The `Connections.tla` actions, one specification per action, each relating the machine
//! before and after the input that performs it.

// The machine's imports, types and specification.
use super::*;

verus! {

impl Connections {
    /// `Accept(l, c)` in `Connections.tla`.
    pub open spec fn spec_accept(
        pre: Connections,
        post: Connections,
        listener: ListenerId,
        connection: ConnId,
    ) -> bool {
        &&& !pre.spec_execing()
        &&& pre.spec_listeners().contains(listener)
        &&& pre.spec_cstate(connection) == ConnState::Unused
        &&& pre.spec_taking() > 0
        &&& post.spec_taking() == pre.spec_taking() - 1
        &&& post.spec_intake_open() == pre.spec_intake_open()
        &&& post.spec_dialing() == pre.spec_dialing()
        &&& post.spec_listeners() == pre.spec_listeners()
        &&& post.spec_execing() == pre.spec_execing()
        &&& post.spec_exec_count() == pre.spec_exec_count()
        &&& Self::spec_engine_unchanged(pre, post)
        &&& post.spec_cstate(connection) == ConnState::Open
        &&& post.spec_rx_buf(connection) == pre.spec_rx_buf(connection)
        &&& post.spec_rx_off(connection) == pre.spec_rx_off(connection)
        &&& post.spec_tx_buf(connection) == pre.spec_tx_buf(connection)
        &&& post.spec_tx_off(connection) == pre.spec_tx_off(connection)
        &&& forall|c: ConnId| c != connection ==> Self::spec_conn_unchanged(pre, post, c)
        &&& post.spec_refusals() == pre.spec_refusals()
        &&& post.spec_outputs()
            == pre.spec_outputs().push(Output::spec_accepted(listener, connection))
    }

    /// `Connect` in `Connections.tla` (C4): a dial of `address`, asked while the intake is open.
    pub open spec fn spec_connect(pre: Connections, post: Connections, address: String) -> bool {
        &&& !pre.spec_execing()
        &&& pre.spec_intake_open()
        &&& pre.spec_dialing() < u64::MAX
        &&& post.spec_dialing() == pre.spec_dialing() + 1
        &&& post.spec_intake_open() == pre.spec_intake_open()
        &&& post.spec_taking() == pre.spec_taking()
        &&& Self::spec_durable_unchanged(pre, post)
        &&& post.spec_execing() == pre.spec_execing()
        &&& post.spec_exec_count() == pre.spec_exec_count()
        &&& Self::spec_engine_unchanged(pre, post)
        &&& post.spec_refusals() == pre.spec_refusals()
        &&& post.spec_outputs() == pre.spec_outputs().push(Output::spec_dial(address))
    }

    /// `Establish(c)` in `Connections.tla` (C4): a dial reached its peer, which opens as
    /// `connection` and settles the dial.
    pub open spec fn spec_establish(pre: Connections, post: Connections, connection: ConnId) -> bool {
        &&& !pre.spec_execing()
        &&& pre.spec_cstate(connection) == ConnState::Unused
        &&& pre.spec_dialing() > 0
        &&& post.spec_dialing() == pre.spec_dialing() - 1
        &&& post.spec_intake_open() == pre.spec_intake_open()
        &&& post.spec_taking() == pre.spec_taking()
        &&& post.spec_listeners() == pre.spec_listeners()
        &&& post.spec_execing() == pre.spec_execing()
        &&& post.spec_exec_count() == pre.spec_exec_count()
        &&& Self::spec_engine_unchanged(pre, post)
        &&& post.spec_cstate(connection) == ConnState::Open
        &&& post.spec_rx_buf(connection) == pre.spec_rx_buf(connection)
        &&& post.spec_rx_off(connection) == pre.spec_rx_off(connection)
        &&& post.spec_tx_buf(connection) == pre.spec_tx_buf(connection)
        &&& post.spec_tx_off(connection) == pre.spec_tx_off(connection)
        &&& forall|c: ConnId| c != connection ==> Self::spec_conn_unchanged(pre, post, c)
        &&& post.spec_refusals() == pre.spec_refusals()
        &&& post.spec_outputs()
            == pre.spec_outputs().push(Output::spec_established(connection))
    }

    /// `DialFailed` in `Connections.tla` (C4): a dial failed and settles; no connection opens.
    pub open spec fn spec_dial_failed(pre: Connections, post: Connections) -> bool {
        &&& pre.spec_dialing() > 0
        &&& post.spec_dialing() == pre.spec_dialing() - 1
        &&& post.spec_intake_open() == pre.spec_intake_open()
        &&& post.spec_taking() == pre.spec_taking()
        &&& Self::spec_durable_unchanged(pre, post)
        &&& post.spec_execing() == pre.spec_execing()
        &&& post.spec_exec_count() == pre.spec_exec_count()
        &&& Self::spec_engine_unchanged(pre, post)
        &&& post.spec_refusals() == pre.spec_refusals()
        &&& post.spec_outputs() == pre.spec_outputs()
    }

    /// `SocketRead(c, bytes)` in `Connections.tla`.
    pub open spec fn spec_socket_read(
        pre: Connections,
        post: Connections,
        connection: ConnId,
        bytes: Seq<u8>,
    ) -> bool {
        &&& !pre.spec_execing()
        &&& pre.spec_cstate(connection) == ConnState::Open
        &&& post.spec_listeners() == pre.spec_listeners()
        &&& post.spec_execing() == pre.spec_execing()
        &&& post.spec_exec_count() == pre.spec_exec_count()
        &&& Self::spec_intake_unchanged(pre, post)
        &&& Self::spec_engine_unchanged(pre, post)
        &&& post.spec_cstate(connection) == ConnState::Open
        &&& post.spec_rx_buf(connection) == pre.spec_rx_buf(connection) + bytes
        &&& post.spec_rx_off(connection) == pre.spec_rx_off(connection)
        &&& post.spec_tx_buf(connection) == pre.spec_tx_buf(connection)
        &&& post.spec_tx_off(connection) == pre.spec_tx_off(connection)
        &&& forall|c: ConnId| c != connection ==> Self::spec_conn_unchanged(pre, post, c)
        &&& post.spec_refusals() == pre.spec_refusals()
        &&& post.spec_outputs() == pre.spec_outputs()
    }

    /// `AcceptStart(c, len)` in `Connections.tla`: the call offers the first `len` unread bytes,
    /// more than the handler peeked (C5: every call hands at least one byte new to it), and
    /// hands only the segment past its peek offset (C5: the handler's peeked bytes and the
    /// segment are exactly the unread prefix, no byte twice and none skipped).
    pub open spec fn spec_accept_start(
        pre: Connections,
        post: Connections,
        connection: ConnId,
        len: usize,
    ) -> bool {
        let peek_off = pre.spec_peek_off(connection);
        let rx_off = pre.spec_rx_off(connection);
        &&& !pre.spec_execing()
        &&& pre.spec_engine_alive()
        &&& pre.spec_cstate(connection) == ConnState::Open
        &&& pre.spec_flight(connection).is_none()
        &&& len > peek_off
        &&& rx_off as int + len as int <= pre.spec_rx_buf(connection).len()
        &&& Self::spec_durable_unchanged(pre, post)
        &&& post.spec_execing() == pre.spec_execing()
        &&& post.spec_exec_count() == pre.spec_exec_count()
        &&& Self::spec_intake_unchanged(pre, post)
        &&& post.spec_engine_alive() == pre.spec_engine_alive()
        &&& post.spec_engine_gen() == pre.spec_engine_gen()
        &&& post.spec_loss_count() == pre.spec_loss_count()
        &&& post.spec_flight(connection) == Some(AcceptFlight {
            generation: pre.spec_engine_gen(),
            off: rx_off,
            peek_off,
            len,
        })
        &&& forall|c: ConnId| c != connection ==> post.spec_flight(c) == pre.spec_flight(c)
        &&& forall|c: ConnId| post.spec_peek_off(c) == pre.spec_peek_off(c)
        &&& post.spec_refusals() == pre.spec_refusals()
        &&& exists|bytes: Vec<u8>|
            bytes@ == pre.spec_rx_buf(connection).subrange(
                rx_off as int + peek_off as int,
                rx_off as int + len as int,
            ) && post.spec_outputs() == pre.spec_outputs().push(Output::spec_call(
                connection,
                pre.spec_engine_gen(),
                rx_off,
                peek_off,
                bytes,
            ))
    }

    /// `AcceptNeedMore(c)` in `Connections.tla`.
    pub open spec fn spec_accept_need_more(
        pre: Connections,
        post: Connections,
        connection: ConnId,
        generation: Launch,
    ) -> bool {
        &&& !pre.spec_execing()
        &&& pre.spec_engine_alive()
        &&& generation == pre.spec_engine_gen()
        &&& pre.spec_flight(connection).is_some()
        &&& pre.spec_flight(connection).unwrap().generation == pre.spec_engine_gen()
        &&& Self::spec_durable_unchanged(pre, post)
        &&& post.spec_execing() == pre.spec_execing()
        &&& post.spec_exec_count() == pre.spec_exec_count()
        &&& Self::spec_intake_unchanged(pre, post)
        &&& post.spec_engine_alive() == pre.spec_engine_alive()
        &&& post.spec_engine_gen() == pre.spec_engine_gen()
        &&& post.spec_loss_count() == pre.spec_loss_count()
        &&& post.spec_flight(connection).is_none()
        &&& forall|c: ConnId| c != connection ==> post.spec_flight(c) == pre.spec_flight(c)
        &&& post.spec_peek_off(connection) == pre.spec_flight(connection).unwrap().len
        &&& forall|c: ConnId| c != connection ==> post.spec_peek_off(c) == pre.spec_peek_off(c)
        &&& post.spec_refusals() == pre.spec_refusals()
        &&& post.spec_outputs() == pre.spec_outputs()
    }

    /// `AcceptAbandon(c)` in `Connections.tla`: clears the in-flight call without advancing
    /// `peek_off`, so all unread bytes past `peek_off` remain eligible for the next `AcceptStart`.
    pub open spec fn spec_accept_abandon(
        pre: Connections,
        post: Connections,
        connection: ConnId,
        generation: Launch,
    ) -> bool {
        &&& !pre.spec_execing()
        &&& pre.spec_engine_alive()
        &&& generation == pre.spec_engine_gen()
        &&& pre.spec_flight(connection).is_some()
        &&& pre.spec_flight(connection).unwrap().generation == pre.spec_engine_gen()
        &&& Self::spec_durable_unchanged(pre, post)
        &&& post.spec_execing() == pre.spec_execing()
        &&& post.spec_exec_count() == pre.spec_exec_count()
        &&& Self::spec_intake_unchanged(pre, post)
        &&& post.spec_engine_alive() == pre.spec_engine_alive()
        &&& post.spec_engine_gen() == pre.spec_engine_gen()
        &&& post.spec_loss_count() == pre.spec_loss_count()
        &&& post.spec_flight(connection).is_none()
        &&& forall|c: ConnId| c != connection ==> post.spec_flight(c) == pre.spec_flight(c)
        &&& forall|c: ConnId| post.spec_peek_off(c) == pre.spec_peek_off(c)
        &&& post.spec_refusals() == pre.spec_refusals()
        &&& post.spec_outputs() == pre.spec_outputs()
    }

    /// `AcceptCommit(c, consumed)` in `Connections.tla`: the handler consumed `consumed` bytes,
    /// `1..=flight.len`, from the front of the call's frame, and ends its peek.
    pub open spec fn spec_accept_commit(
        pre: Connections,
        post: Connections,
        connection: ConnId,
        generation: Launch,
        consumed: usize,
    ) -> bool {
        &&& !pre.spec_execing()
        &&& pre.spec_engine_alive()
        &&& generation == pre.spec_engine_gen()
        &&& pre.spec_cstate(connection) == ConnState::Open
        &&& pre.spec_flight(connection).is_some()
        &&& {
            let fl = pre.spec_flight(connection).unwrap();
            let off = fl.off;
            &&& fl.generation == pre.spec_engine_gen()
            &&& off == pre.spec_rx_off(connection)
            &&& consumed >= 1
            &&& consumed <= fl.len
            &&& off as int + consumed as int <= pre.spec_rx_buf(connection).len()
            &&& post.spec_listeners() == pre.spec_listeners()
            &&& post.spec_execing() == pre.spec_execing()
            &&& post.spec_exec_count() == pre.spec_exec_count()
            &&& Self::spec_intake_unchanged(pre, post)
            &&& post.spec_engine_alive() == pre.spec_engine_alive()
            &&& post.spec_engine_gen() == pre.spec_engine_gen()
            &&& post.spec_loss_count() == pre.spec_loss_count()
            &&& post.spec_flight(connection).is_none()
            &&& forall|c: ConnId| c != connection ==> post.spec_flight(c) == pre.spec_flight(c)
            &&& post.spec_peek_off(connection) == 0
            &&& forall|c: ConnId| c != connection ==> post.spec_peek_off(c) == pre.spec_peek_off(c)
            &&& post.spec_cstate(connection) == ConnState::Open
            &&& post.spec_rx_buf(connection) == pre.spec_rx_buf(connection)
            &&& post.spec_rx_off(connection) as int == off as int + consumed as int
            &&& post.spec_tx_buf(connection) == pre.spec_tx_buf(connection)
            &&& post.spec_tx_off(connection) == pre.spec_tx_off(connection)
            &&& forall|c: ConnId| c != connection ==> Self::spec_conn_unchanged(pre, post, c)
            &&& post.spec_refusals() == pre.spec_refusals()
            &&& exists|chunk: Vec<u8>|
                chunk@ == pre.spec_rx_buf(connection).subrange(off as int, off as int + consumed as int)
                && post.spec_outputs()
                    == pre.spec_outputs().push(Output::spec_delivered(connection, off, chunk))
        }
    }

    /// `HandlerRespond(c, bytes)` in `Connections.tla`.
    pub open spec fn spec_handler_respond(
        pre: Connections,
        post: Connections,
        connection: ConnId,
        generation: Launch,
        bytes: Vec<u8>,
    ) -> bool {
        &&& !pre.spec_execing()
        &&& pre.spec_engine_alive()
        &&& generation == pre.spec_engine_gen()
        &&& pre.spec_cstate(connection) == ConnState::Open
        &&& post.spec_refusals() == pre.spec_refusals()
        &&& if bytes@.len() == 0 {
            Self::spec_all_state_unchanged(pre, post)
            && post.spec_outputs() == pre.spec_outputs()
        } else {
            &&& post.spec_listeners() == pre.spec_listeners()
            &&& post.spec_execing() == pre.spec_execing()
            &&& post.spec_exec_count() == pre.spec_exec_count()
            &&& Self::spec_intake_unchanged(pre, post)
            &&& Self::spec_engine_unchanged(pre, post)
            &&& post.spec_cstate(connection) == ConnState::Open
            &&& post.spec_rx_buf(connection) == pre.spec_rx_buf(connection)
            &&& post.spec_rx_off(connection) == pre.spec_rx_off(connection)
            &&& post.spec_tx_buf(connection) == pre.spec_tx_buf(connection) + bytes@
            &&& post.spec_tx_off(connection) == pre.spec_tx_off(connection)
            &&& forall|c: ConnId| c != connection ==> Self::spec_conn_unchanged(pre, post, c)
            &&& post.spec_outputs() == pre.spec_outputs().push(Output::spec_write(
                connection,
                pre.spec_tx_buf(connection).len() as usize,
                bytes,
            ))
        }
    }

    /// `SocketWrite(c, count)` in `Connections.tla`.
    pub open spec fn spec_socket_write(
        pre: Connections,
        post: Connections,
        connection: ConnId,
        offset: usize,
        count: usize,
    ) -> bool {
        let off = pre.spec_tx_off(connection);
        &&& !pre.spec_execing()
        &&& pre.spec_cstate(connection) == ConnState::Open
        &&& offset == off
        &&& count >= 1
        &&& off as int + count as int <= pre.spec_tx_buf(connection).len()
        &&& post.spec_listeners() == pre.spec_listeners()
        &&& post.spec_execing() == pre.spec_execing()
        &&& post.spec_exec_count() == pre.spec_exec_count()
        &&& Self::spec_intake_unchanged(pre, post)
        &&& Self::spec_engine_unchanged(pre, post)
        &&& post.spec_cstate(connection) == ConnState::Open
        &&& post.spec_rx_buf(connection) == pre.spec_rx_buf(connection)
        &&& post.spec_rx_off(connection) == pre.spec_rx_off(connection)
        &&& post.spec_tx_buf(connection) == pre.spec_tx_buf(connection)
        &&& post.spec_tx_off(connection) as int == off as int + count as int
        &&& forall|c: ConnId| c != connection ==> Self::spec_conn_unchanged(pre, post, c)
        &&& post.spec_refusals() == pre.spec_refusals()
        &&& exists|chunk: Vec<u8>|
            chunk@ == pre.spec_tx_buf(connection).subrange(off as int, off as int + count as int)
            && post.spec_outputs() == pre.spec_outputs().push(Output::Flushed {
                connection,
                offset: off,
                bytes: chunk,
            })
    }

    /// `WriteError(c)` in `Connections.tla` (C2: closes connection without advancing `tx_off`).
    pub open spec fn spec_write_error(
        pre: Connections,
        post: Connections,
        connection: ConnId,
    ) -> bool {
        &&& !pre.spec_execing()
        &&& pre.spec_cstate(connection) == ConnState::Open
        &&& (pre.spec_tx_off(connection) as int) < pre.spec_tx_buf(connection).len()
        &&& post.spec_listeners() == pre.spec_listeners()
        &&& post.spec_execing() == pre.spec_execing()
        &&& post.spec_exec_count() == pre.spec_exec_count()
        &&& Self::spec_intake_unchanged(pre, post)
        &&& post.spec_engine_alive() == pre.spec_engine_alive()
        &&& post.spec_engine_gen() == pre.spec_engine_gen()
        &&& post.spec_loss_count() == pre.spec_loss_count()
        &&& post.spec_flight(connection).is_none()
        &&& forall|c: ConnId| c != connection ==> post.spec_flight(c) == pre.spec_flight(c)
        &&& post.spec_peek_off(connection) == 0
        &&& forall|c: ConnId| c != connection ==> post.spec_peek_off(c) == pre.spec_peek_off(c)
        &&& post.spec_cstate(connection) == ConnState::Closed
        &&& post.spec_rx_buf(connection) == pre.spec_rx_buf(connection)
        &&& post.spec_rx_off(connection) == pre.spec_rx_off(connection)
        &&& post.spec_tx_buf(connection) == pre.spec_tx_buf(connection)
        &&& post.spec_tx_off(connection) == pre.spec_tx_off(connection)
        &&& forall|c: ConnId| c != connection ==> Self::spec_conn_unchanged(pre, post, c)
        &&& post.spec_refusals() == pre.spec_refusals()
        &&& post.spec_outputs() == pre.spec_outputs().push(Output::spec_close(connection))
    }

    /// `CloseConn(c)` in `Connections.tla`.
    pub open spec fn spec_close_conn(
        pre: Connections,
        post: Connections,
        connection: ConnId,
    ) -> bool {
        &&& !pre.spec_execing()
        &&& pre.spec_cstate(connection) == ConnState::Open
        &&& post.spec_listeners() == pre.spec_listeners()
        &&& post.spec_execing() == pre.spec_execing()
        &&& post.spec_exec_count() == pre.spec_exec_count()
        &&& Self::spec_intake_unchanged(pre, post)
        &&& post.spec_engine_alive() == pre.spec_engine_alive()
        &&& post.spec_engine_gen() == pre.spec_engine_gen()
        &&& post.spec_loss_count() == pre.spec_loss_count()
        &&& post.spec_flight(connection).is_none()
        &&& forall|c: ConnId| c != connection ==> post.spec_flight(c) == pre.spec_flight(c)
        &&& post.spec_peek_off(connection) == 0
        &&& forall|c: ConnId| c != connection ==> post.spec_peek_off(c) == pre.spec_peek_off(c)
        &&& post.spec_cstate(connection) == ConnState::Closed
        &&& post.spec_rx_buf(connection) == pre.spec_rx_buf(connection)
        &&& post.spec_rx_off(connection) == pre.spec_rx_off(connection)
        &&& post.spec_tx_buf(connection) == pre.spec_tx_buf(connection)
        &&& post.spec_tx_off(connection) == pre.spec_tx_off(connection)
        &&& forall|c: ConnId| c != connection ==> Self::spec_conn_unchanged(pre, post, c)
        &&& post.spec_refusals() == pre.spec_refusals()
        &&& post.spec_outputs() == pre.spec_outputs().push(Output::spec_close(connection))
    }

    /// `Take(l)` (C4): a take from listener `l`'s backlog, granted while the intake is open.
    pub open spec fn spec_take(pre: Connections, post: Connections, listener: ListenerId) -> bool {
        &&& !pre.spec_execing()
        &&& pre.spec_intake_open()
        &&& pre.spec_listeners().contains(listener)
        &&& pre.spec_taking() < u64::MAX
        &&& post.spec_taking() == pre.spec_taking() + 1
        &&& post.spec_intake_open() == pre.spec_intake_open()
        &&& post.spec_dialing() == pre.spec_dialing()
        &&& Self::spec_durable_unchanged(pre, post)
        &&& post.spec_execing() == pre.spec_execing()
        &&& post.spec_exec_count() == pre.spec_exec_count()
        &&& Self::spec_engine_unchanged(pre, post)
        &&& post.spec_refusals() == pre.spec_refusals()
        &&& post.spec_outputs() == pre.spec_outputs().push(Output::spec_grant(listener))
    }

    /// `Untake(l)` (C4): a granted take that took no connection is settled.
    pub open spec fn spec_untake(pre: Connections, post: Connections) -> bool {
        &&& pre.spec_taking() > 0
        &&& post.spec_taking() == pre.spec_taking() - 1
        &&& post.spec_intake_open() == pre.spec_intake_open()
        &&& post.spec_dialing() == pre.spec_dialing()
        &&& Self::spec_durable_unchanged(pre, post)
        &&& post.spec_execing() == pre.spec_execing()
        &&& post.spec_exec_count() == pre.spec_exec_count()
        &&& Self::spec_engine_unchanged(pre, post)
        &&& post.spec_refusals() == pre.spec_refusals()
        &&& post.spec_outputs() == pre.spec_outputs()
    }

    /// `StopIntake` (C4): the exec's first transition stops granting takes; the takes granted
    /// before it are settled by their `Accept` or `Untake`.
    pub open spec fn spec_stop_intake(pre: Connections, post: Connections) -> bool {
        &&& !pre.spec_execing()
        &&& !post.spec_intake_open()
        &&& post.spec_taking() == pre.spec_taking()
        &&& post.spec_dialing() == pre.spec_dialing()
        &&& Self::spec_durable_unchanged(pre, post)
        &&& post.spec_execing() == pre.spec_execing()
        &&& post.spec_exec_count() == pre.spec_exec_count()
        &&& Self::spec_engine_unchanged(pre, post)
        &&& post.spec_refusals() == pre.spec_refusals()
        &&& post.spec_outputs() == pre.spec_outputs()
    }

    /// `ResumeIntake` (C4): an exec that did not happen grants takes again.
    pub open spec fn spec_resume_intake(pre: Connections, post: Connections) -> bool {
        &&& !pre.spec_execing()
        &&& post.spec_intake_open()
        &&& post.spec_taking() == pre.spec_taking()
        &&& post.spec_dialing() == pre.spec_dialing()
        &&& Self::spec_durable_unchanged(pre, post)
        &&& post.spec_execing() == pre.spec_execing()
        &&& post.spec_exec_count() == pre.spec_exec_count()
        &&& Self::spec_engine_unchanged(pre, post)
        &&& post.spec_refusals() == pre.spec_refusals()
        &&& post.spec_outputs() == pre.spec_outputs()
    }

    /// `DaemonExecStart` in `Connections.tla` (C3: preserves every listener, conn, and buffer;
    /// C4: holds only once the intake is stopped, every take and dial settled, and no accept
    /// call is in flight; completed `NeedMore` peek offsets clear so snapshot/restore and in-place
    /// exec share the exact same post-state).
    pub open spec fn spec_daemon_exec_start(pre: Connections, post: Connections) -> bool {
        let next_cnt = spec_sat_inc_u64(pre.spec_exec_count());
        &&& !pre.spec_execing()
        &&& !pre.spec_intake_open()
        &&& pre.spec_taking() == 0
        &&& pre.spec_dialing() == 0
        &&& forall|c: ConnId| pre.spec_flight(c).is_none()
        &&& Self::spec_intake_unchanged(pre, post)
        &&& post.spec_execing()
        &&& post.spec_exec_count() == next_cnt
        &&& Self::spec_durable_unchanged(pre, post)
        &&& post.spec_engine_alive() == pre.spec_engine_alive()
        &&& post.spec_engine_gen() == pre.spec_engine_gen()
        &&& post.spec_loss_count() == pre.spec_loss_count()
        &&& forall|c: ConnId| post.spec_flight(c).is_none()
        &&& forall|c: ConnId| post.spec_peek_off(c) == 0
        &&& post.spec_refusals() == pre.spec_refusals()
        &&& post.spec_outputs()
            == pre.spec_outputs().push(Output::spec_handover(next_cnt))
    }

    /// The outputs an image queues once it goes on with the machine after an exec's handover:
    /// `first`, then exactly one `SocketWrite` per open connection with unwritten bytes, in strictly
    /// ascending `ConnId` order, carrying its exact unwritten bytes from `tx_off`. The OS
    /// backend's writers stopped at the handover having reported every byte they wrote, so the
    /// backend writes each pending byte exactly once.
    pub open spec fn spec_resumed_writes(pre: Connections, post: Connections, first: Output) -> bool {
        let base = pre.spec_outputs().len() as int;
        let end = post.spec_outputs().len() as int;
        &&& end > base
        &&& post.spec_outputs().subrange(0, base) == pre.spec_outputs()
        &&& post.spec_outputs()[base] == first
        // Soundness: every appended item after `first` is a non-empty `SocketWrite` of an open
        // connection's pending outbound bytes starting at `tx_off`.
        &&& forall|k: int| base + 1 <= k < end ==>
            match #[trigger] post.spec_outputs()[k] {
                Output::Write(write) =>
                    pre.spec_cstate(write.spec_connection()) == ConnState::Open
                    && write.spec_offset() == pre.spec_tx_off(write.spec_connection())
                    && write.spec_bytes() == pre.spec_tx_buf(write.spec_connection()).subrange(
                        write.spec_offset() as int,
                        pre.spec_tx_buf(write.spec_connection()).len() as int,
                    )
                    && write.spec_bytes().len() > 0,
                _ => false,
            }
        // Completeness: every open connection with pending outbound bytes gets a resumed `SocketWrite`.
        &&& forall|c: ConnId|
            pre.spec_cstate(c) == ConnState::Open
                && (pre.spec_tx_off(c) as int) < pre.spec_tx_buf(c).len()
            ==> exists|k: int| base + 1 <= k < end && match #[trigger] post.spec_outputs()[k] {
                Output::Write(write) => write.spec_connection() == c,
                _ => false,
            }
        // Strictly ascending `ConnId` order (implies no connection receives duplicate `SocketWrite`s).
        &&& forall|k1: int, k2: int| base + 1 <= k1 < k2 < end ==>
            match (#[trigger] post.spec_outputs()[k1], #[trigger] post.spec_outputs()[k2]) {
                (Output::Write(w1), Output::Write(w2)) => w1.spec_connection() < w2.spec_connection(),
                _ => false,
            }
    }

    /// `DaemonExecFinish` in `Connections.tla` (C3: preserves every listener, conn, and buffer,
    /// then prompts the OS backend to resume any pending outbound writes).
    pub open spec fn spec_daemon_exec_finish(
        pre: Connections,
        post: Connections,
        exec_count: u64,
    ) -> bool {
        &&& pre.spec_execing()
        &&& exec_count == pre.spec_exec_count()
        &&& !post.spec_execing()
        &&& post.spec_intake_open()
        &&& post.spec_taking() == 0
        &&& post.spec_dialing() == 0
        &&& post.spec_exec_count() == pre.spec_exec_count()
        &&& Self::spec_durable_unchanged(pre, post)
        &&& Self::spec_engine_unchanged(pre, post)
        &&& post.spec_refusals() == pre.spec_refusals()
        &&& Self::spec_resumed_writes(
            pre,
            post,
            Output::ExecFinished { exec_count: pre.spec_exec_count() },
        )
    }

    /// `DaemonExecCancel` in `Connections.tla`: an exec whose handover began did not replace this
    /// image, which goes on with the machine it handed over (C3: preserves every listener,
    /// conn, and buffer). Its intake stays stopped (C4) until `ResumeIntake` gives the listeners
    /// back, and its OS backend, whose writers stopped at the handover, is prompted to resume
    /// every pending outbound write.
    pub open spec fn spec_daemon_exec_cancel(
        pre: Connections,
        post: Connections,
        exec_count: u64,
    ) -> bool {
        &&& pre.spec_execing()
        &&& exec_count == pre.spec_exec_count()
        &&& !post.spec_execing()
        &&& Self::spec_intake_unchanged(pre, post)
        &&& post.spec_exec_count() == pre.spec_exec_count()
        &&& Self::spec_durable_unchanged(pre, post)
        &&& Self::spec_engine_unchanged(pre, post)
        &&& post.spec_refusals() == pre.spec_refusals()
        &&& Self::spec_resumed_writes(
            pre,
            post,
            Output::ExecCancelled { exec_count: pre.spec_exec_count() },
        )
    }

    /// `LoseEngine` in `Connections.tla` (C3: drops accept_flight, preserves all daemon buffers).
    pub open spec fn spec_lose_engine(pre: Connections, post: Connections) -> bool {
        let next_loss = spec_sat_inc_u64(pre.spec_loss_count());
        &&& pre.spec_engine_alive()
        &&& !post.spec_engine_alive()
        &&& post.spec_loss_count() == next_loss
        &&& post.spec_engine_gen() == pre.spec_engine_gen()
        &&& forall|c: ConnId| post.spec_flight(c).is_none()
        &&& forall|c: ConnId| post.spec_peek_off(c) == 0
        &&& Self::spec_durable_unchanged(pre, post)
        &&& post.spec_execing() == pre.spec_execing()
        &&& post.spec_exec_count() == pre.spec_exec_count()
        &&& Self::spec_intake_unchanged(pre, post)
        &&& post.spec_refusals() == pre.spec_refusals()
        &&& post.spec_outputs() == pre.spec_outputs().push(Output::EngineLost { loss_count: next_loss })
    }

    /// `RestartEngine` in `Connections.tla` (C3: increments generation, preserves all daemon buffers).
    pub open spec fn spec_restart_engine(pre: Connections, post: Connections) -> bool {
        let next_gen = spec_sat_inc_u64(pre.spec_engine_gen());
        &&& !pre.spec_engine_alive()
        &&& post.spec_engine_alive()
        &&& post.spec_engine_gen() == next_gen
        &&& post.spec_loss_count() == pre.spec_loss_count()
        &&& forall|c: ConnId| post.spec_flight(c) == pre.spec_flight(c)
        &&& forall|c: ConnId| post.spec_peek_off(c) == pre.spec_peek_off(c)
        &&& Self::spec_durable_unchanged(pre, post)
        &&& post.spec_execing() == pre.spec_execing()
        &&& post.spec_exec_count() == pre.spec_exec_count()
        &&& Self::spec_intake_unchanged(pre, post)
        &&& post.spec_refusals() == pre.spec_refusals()
        &&& post.spec_outputs() == pre.spec_outputs().push(Output::EngineRestarted { generation: next_gen })
    }

    /// Stuttering fault refusal: leaves ALL daemon and engine state untouched and emits one `Output::Fault`.
    pub open spec fn spec_stutter_fault(pre: Connections, post: Connections) -> bool {
        &&& Self::spec_all_state_unchanged(pre, post)
        &&& post.spec_refusals() == spec_sat_inc_u64(pre.spec_refusals())
        &&& exists|f: ConnectionError| post.spec_outputs() == pre.spec_outputs().push(Output::Fault(f))
    }
}

} // verus!
