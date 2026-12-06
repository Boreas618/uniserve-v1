use std::io::{self, BufRead, Write};
use std::str::FromStr;

use hlse_core::device_storage::{
    DeploymentId, EpochId, LocationId, ReclaimInput, ReclaimOutput, ReclaimQueue, WindowOwner,
};
use hlse_core::machine::{Machine, drain};

fn num<T: FromStr>(s: &str) -> T
where
    T::Err: std::fmt::Debug,
{
    s.parse().unwrap_or_else(|e| panic!("bad number {s:?}: {e:?}"))
}

fn list<T: FromStr>(s: &str) -> Vec<T>
where
    T::Err: std::fmt::Debug,
{
    if s == "-" { Vec::new() } else { s.split(',').map(num).collect() }
}

fn list_targets(s: &str) -> Vec<(DeploymentId, EpochId)> {
    if s == "-" {
        return Vec::new();
    }
    s.split(',')
        .map(|pair| {
            let mut it = pair.split(':');
            let d: DeploymentId = num(it.next().expect("dep"));
            let e: EpochId = num(it.next().expect("epoch"));
            (d, e)
        })
        .collect()
}

fn owner_id(owner: WindowOwner) -> String {
    match owner {
        WindowOwner::Proc(p) => p.to_string(),
        WindowOwner::TransferServer => "null".to_string(),
    }
}

fn format_output(out: &ReclaimOutput) -> String {
    match out {
        ReclaimOutput::WindowGranted { owner, gpu, tag } => {
            format!(r#"{{"kind":"WindowGranted","owner":{},"gpu":{gpu},"tag":{tag}}}"#, owner_id(*owner))
        }
        ReclaimOutput::WindowQueued { owner, gpu, tag } => {
            format!(r#"{{"kind":"WindowQueued","owner":{},"gpu":{gpu},"tag":{tag}}}"#, owner_id(*owner))
        }
        ReclaimOutput::WindowExited { owner, gpu } => {
            format!(r#"{{"kind":"WindowExited","owner":{},"gpu":{gpu}}}"#, owner_id(*owner))
        }
        ReclaimOutput::WindowRefused { owner, gpu, tag } => {
            format!(r#"{{"kind":"WindowRefused","owner":{},"gpu":{gpu},"tag":{tag}}}"#, owner_id(*owner))
        }
        ReclaimOutput::PendingQueued { id, gpu } => {
            format!(r#"{{"kind":"PendingQueued","id":{id},"gpu":{gpu}}}"#)
        }
        ReclaimOutput::PendingGranted { id, requester, gpu } => {
            format!(
                r#"{{"kind":"PendingGranted","id":{id},"requester":{},"gpu":{gpu}}}"#,
                owner_id(*requester)
            )
        }
        ReclaimOutput::PendingRefused { id, requester, gpu, reason } => {
            format!(
                r#"{{"kind":"PendingRefused","id":{id},"requester":{},"gpu":{gpu},"reason":"{reason:?}"}}"#,
                owner_id(*requester)
            )
        }
        ReclaimOutput::SendReclaim { proc_id, gpu, deployment, epoch, bytes } => {
            format!(
                r#"{{"kind":"SendReclaim","proc_id":{proc_id},"gpu":{gpu},"deployment":{deployment},"epoch":{epoch},"bytes":{bytes}}}"#
            )
        }
        ReclaimOutput::LiftReclaim { gpu, deployment, epoch } => {
            format!(
                r#"{{"kind":"LiftReclaim","gpu":{gpu},"deployment":{deployment},"epoch":{epoch}}}"#
            )
        }
        ReclaimOutput::RetryPending { gpu } => {
            format!(r#"{{"kind":"RetryPending","gpu":{gpu}}}"#)
        }
    }
}

fn emit_state(out: &mut impl Write, q: &ReclaimQueue, gpus: &[LocationId], outs: &[ReclaimOutput]) {
    let outs_json: Vec<String> = outs.iter().map(format_output).collect();
    let wins_json: Vec<String> = gpus
        .iter()
        .map(|&g| {
            let holder = match q.window_holder(g) {
                Some(WindowOwner::Proc(p)) => p.to_string(),
                Some(WindowOwner::TransferServer) => r#""ts""#.to_string(),
                None => "null".to_string(),
            };
            format!("[{g},{holder}]")
        })
        .collect();
    let pending_json: Vec<String> = gpus
        .iter()
        .map(|&g| {
            let ids: Vec<String> = q.pending_on(g).into_iter().map(|id| id.to_string()).collect();
            format!("[{g},[{}]]", ids.join(","))
        })
        .collect();
    let overruns_json: Vec<String> = q
        .overruns()
        .iter()
        .map(|ov| {
            let tgts: Vec<String> = ov.targets.iter().map(|(d, e)| format!("[{d},{e}]")).collect();
            format!(
                r#"{{"owner":{},"gpu":{},"item":{},"bytes":{},"targets":[{}]}}"#,
                owner_id(ov.owner),
                ov.gpu,
                ov.item,
                ov.bytes,
                tgts.join(",")
            )
        })
        .collect();
    let demands_json: Vec<String> = q
        .demands()
        .iter()
        .map(|d| {
            format!(
                r#"{{"gpu":{},"deployment":{},"epoch":{},"bytes":{},"exhausted":{}}}"#,
                d.gpu, d.deployment, d.epoch, d.bytes, d.exhausted
            )
        })
        .collect();
    writeln!(
        out,
        r#"{{"outs":[{}],"windows":[{}],"pending":[{}],"overruns":[{}],"demands":[{}]}}"#,
        outs_json.join(","),
        wins_json.join(","),
        pending_json.join(","),
        overruns_json.join(","),
        demands_json.join(",")
    )
    .unwrap();
    out.flush().unwrap();
}

fn main() {
    let stdin = io::stdin();
    let mut stdout = io::BufWriter::new(io::stdout());
    let mut q = ReclaimQueue::new();
    let mut gpus: Vec<LocationId> = Vec::new();

    for line in stdin.lock().lines() {
        let line = line.unwrap();
        let w: Vec<&str> = line.split_whitespace().collect();
        if w.is_empty() {
            continue;
        }
        if w[0] == "reset" {
            q = ReclaimQueue::new();
            gpus = list(w[1]);
            emit_state(&mut stdout, &q, &gpus, &[]);
            continue;
        }
        let inp = match w[0] {
            "proc_connected" => ReclaimInput::ProcConnected {
                proc_id: num(w[1]),
                deployment: num(w[2]),
                epoch: num(w[3]),
                reclaimable: num::<u8>(w[4]) != 0,
            },
            "proc_gone" => ReclaimInput::ProcGone { proc_id: num(w[1]) },
            "enter_window" => ReclaimInput::EnterWindow {
                owner: WindowOwner::Proc(num(w[1])),
                gpu: num(w[2]),
                tag: num(w[3]),
            },
            "exit_window" => ReclaimInput::ExitWindow {
                owner: WindowOwner::Proc(num(w[1])),
                gpu: num(w[2]),
            },
            "set_overrun" => ReclaimInput::SetOverrun {
                owner: WindowOwner::Proc(num(w[1])),
                gpu: num(w[2]),
                item: num(w[3]),
                bytes: num(w[4]),
                targets: list_targets(w[5]),
            },
            "enqueue" => ReclaimInput::Enqueue {
                id: num(w[1]),
                requester: WindowOwner::Proc(num(w[2])),
                gpu: num(w[3]),
                deployment: if w[4] == "-" { None } else { Some(num(w[4])) },
                epoch: if w[5] == "-" { None } else { Some(num(w[5])) },
                bytes: num(w[6]),
                targets: list_targets(w[7]),
            },
            "promote" => ReclaimInput::Promote {
                id: num(w[1]),
                bytes: num(w[2]),
                targets: list_targets(w[3]),
            },
            "reclaimed" => ReclaimInput::Reclaimed {
                proc_id: num(w[1]),
                gpu: num(w[2]),
                exhausted: num::<u8>(w[3]) != 0,
            },
            "target_released" => ReclaimInput::TargetReleased {
                gpu: num(w[1]),
                deployment: num(w[2]),
                epoch: num(w[3]),
            },
            "resolve" => ReclaimInput::Resolve {
                id: num(w[1]),
                granted: num::<u8>(w[2]) != 0,
            },
            "expire_one" => ReclaimInput::ExpireOne { id: num(w[1]) },
            other => panic!("unknown command {other:?}"),
        };
        q.take(inp);
        let outs = drain(&mut q);
        emit_state(&mut stdout, &q, &gpus, &outs);
    }
}
