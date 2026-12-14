// The machine's inputs and outputs.
use super::*;

pub fn untake(listener: ListenerId) -> Input {
    Input::Untake(AcceptPermit { listener })
}

pub fn accept(listener: ListenerId, connection: ConnId) -> Input {
    Input::Accept(Accepting {
        listener,
        connection,
    })
}

pub fn need_more(connection: ConnId, generation: Launch) -> Input {
    Input::AcceptNeedMore(NeedMore {
        connection,
        generation,
    })
}

pub fn abandon(connection: ConnId, generation: Launch) -> Input {
    Input::AcceptAbandon(Abandon {
        connection,
        generation,
    })
}

pub fn commit(connection: ConnId, generation: Launch, consumed: usize) -> Input {
    Input::AcceptCommit(Commit {
        connection,
        generation,
        consumed,
    })
}

pub fn written(connection: ConnId, offset: usize, count: usize) -> Input {
    Input::Written(Written {
        connection,
        offset,
        count,
    })
}

pub fn write_error(connection: ConnId) -> Input {
    Input::WriteError(WriteFailed { connection })
}

pub fn establish(connection: ConnId) -> Input {
    Input::Establish(Establishing { connection })
}

pub fn dial_failed(address: String) -> Input {
    Input::DialFailed(Dial { address })
}

pub fn exec_finish(exec_count: u64) -> Input {
    Input::DaemonExecFinish(CheckpointRestored { exec_count })
}

pub fn exec_cancel(exec_count: u64) -> Input {
    Input::DaemonExecCancel(Checkpoint { exec_count })
}

pub fn grant(listener: ListenerId) -> Output {
    Output::Grant(AcceptPermit { listener })
}

pub fn accepted(listener: ListenerId, connection: ConnId) -> Output {
    Output::Accepted(Accepted {
        listener,
        connection,
    })
}

pub fn dial(address: String) -> Output {
    Output::Connect(Dial { address })
}

pub fn established(connection: ConnId) -> Output {
    Output::Established(Established { connection })
}

pub fn call(
    connection: ConnId,
    generation: Launch,
    offset: usize,
    peek_off: usize,
    bytes: Vec<u8>,
) -> Output {
    Output::Call(Call {
        connection,
        generation,
        offset,
        peek_off,
        bytes,
    })
}

pub fn delivered(connection: ConnId, offset: usize, bytes: Vec<u8>) -> Output {
    Output::Delivered(Delivered {
        connection,
        offset,
        bytes,
    })
}

pub fn write(connection: ConnId, offset: usize, bytes: Vec<u8>) -> Output {
    Output::Write(SocketWrite {
        connection,
        offset,
        pos: 0,
        bytes,
    })
}

pub fn close(connection: ConnId) -> Output {
    Output::Close(Close { connection })
}

pub fn handover(exec_count: u64) -> Output {
    Output::Handover(Checkpoint { exec_count })
}

/// The handover permit of `exec_count`, for snapshotting a machine a trace replays.
pub fn handover_permit(exec_count: u64) -> Checkpoint {
    Checkpoint { exec_count }
}
