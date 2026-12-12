use std::collections::BTreeMap;
use std::io::{self, BufRead, Write};
use std::str::FromStr;

use hlse_core::device_storage::{
    Allocate, AllocateBatch, Close, DeploymentId, Derive, DeviceStorage, GetMode, Input, Kill, LocationId, Move, Open,
    Output, ProcId, ProcIdentity, Put, SessionId, StorageId, TensorAccess,
};
use hlse_core::key::Key;
use hlse_core::machine::{Machine, drain};

/// The outputs that await an answer, by what they name.
#[derive(Default)]
struct Held {
    kill: BTreeMap<ProcId, Kill>,
    allocate: BTreeMap<StorageId, Allocate>,
    allocate_batch: BTreeMap<StorageId, AllocateBatch>,
    moves: BTreeMap<StorageId, Move>,
    derives: BTreeMap<StorageId, Derive>,
    open: BTreeMap<SessionId, Open>,
    close: BTreeMap<SessionId, Close>,
}

fn num<T: FromStr>(s: &str) -> T
where
    T::Err: std::fmt::Debug,
{
    s.parse().unwrap_or_else(|e| panic!("bad number {s:?}: {e:?}"))
}

/// A comma-separated list, `-` for an empty one.
fn list<T: FromStr>(s: &str) -> Vec<T>
where
    T::Err: std::fmt::Debug,
{
    if s == "-" { Vec::new() } else { s.split(',').map(num).collect() }
}

/// Key number `i` is the content address of 32 bytes `i`.
fn keys(s: &str) -> Vec<Key> {
    list::<u8>(s).into_iter().map(|i| Key([i; 32])).collect()
}

fn token(s: &str) -> Option<u128> {
    if s == "-" { None } else { Some(num(s)) }
}

fn session(s: &str) -> SessionId {
    let v: Vec<u64> = list(s);
    (v[0] as DeploymentId, v[1], v[2])
}

fn input(w: &[&str]) -> Input {
    match w[0] {
        "head_connect" => Input::HeadConnect { head: num(w[1]), deployment: num(w[2]) },
        "head_disconnect" => Input::HeadDisconnect { head: num(w[1]) },
        "head_move" => Input::HeadMove { from: num(w[1]), to: num(w[2]) },
        "claim" => Input::Claim {
            head: num(w[1]),
            claimant: num(w[2]),
            epoch: num(w[3]),
            secret: num(w[4]),
            scopes: list(w[5]),
            retire: list(w[6]),
        },
        "unclaim" => Input::Unclaim { head: num(w[1]), epoch: num(w[2]), scopes: list(w[3]) },
        "publish" => Input::Publish { head: num(w[1]), epochs: list(w[2]) },
        "keep" => Input::KeepWeights { head: num(w[1]), epochs: list(w[2]), keep_exclusive: keys(w[3]) },
        "launch" => Input::LaunchProc {
            proc_id: num(w[1]),
            identity: ProcIdentity { deployment: num(w[2]), scope: num(w[3]), generation: num(w[4]) },
            epoch: num(w[5]),
            token: token(w[6]),
        },
        "connect" => Input::ConnectProc { proc_id: num(w[1]) },
        "disconnect" => Input::DisconnectProc { proc_id: num(w[1]) },
        "died" => Input::ProcDied { proc_id: num(w[1]) },
        "allocate" => Input::Allocate { proc_id: num(w[1]), location: num(w[2]), bytes: num(w[3]), tag: num(w[4]) },
        "allocate_batch" => Input::AllocateBatch { proc_id: num(w[1]), location: num(w[2]), sizes: list(w[3]), tag: num(w[4]) },
        // `put P TENSORS STORAGES`: the tensors `key:access:storage:offset:len` and the storages
        // the put names, each comma-separated, `-` for none.
        "put" => Input::Put {
            proc_id: num(w[1]),
            tensors: if w[2] == "-" { Vec::new() } else { w[2].split(',').collect() }
                .into_iter()
                .map(|t| {
                    let f: Vec<&str> = t.split(':').collect();
                    Put {
                        key: Key([num(f[0]); 32]),
                        access: if f[1] == "x" { TensorAccess::Private } else { TensorAccess::Shared },
                        storage: num(f[2]),
                        offset: num(f[3]),
                        len: num(f[4]),
                        meta: Vec::new(),
                    }
                })
                .collect(),
            storages: list(w[3]),
        },
        "get" => Input::Get {
            proc_id: num(w[1]),
            keys: keys(w[2]),
            at: list(w[3]),
            mode: match w[4] {
                "read" => GetMode::Read,
                "write" => GetMode::Write,
                _ => GetMode::Standby,
            },
        },
        "retain" => Input::Retain { proc_id: num(w[1]), keys: keys(w[2]), at: list(w[3]) },
        "promote" => Input::Promote { proc_id: num(w[1]), keys: keys(w[2]) },
        "release" => Input::ReleaseWrite { proc_id: num(w[1]), keys: keys(w[2]) },
        "reserve" => Input::Reserve {
            proc_id: num(w[1]),
            gpu: num(w[2]),
            limit: if w[3] == "-" { None } else { Some(num(w[3])) },
            items: w[4].split(',').map(|x| {
                let f: Vec<&str> = x.split(':').collect();
                (num(f[0]), num(f[1]))
            }).collect(),
        },
        "ts_reserve" => Input::TransferServerReserve {
            gpu: num(w[1]),
            items: w[2].split(',').map(|x| {
                let f: Vec<&str> = x.split(':').collect();
                (num(f[0]), num(f[1]))
            }).collect(),
        },
        "ts_reset" => Input::TransferServerReset,
        "offload" => Input::Offload { head: num(w[1]), epoch: num(w[2]), host: num(w[3]), tag: num(w[4]) },
        "restore" => Input::Restore { head: num(w[1]), epoch: num(w[2]), tag: num(w[3]) },
        "calibrate" => Input::Calibrate { gpu: num(w[1]), bytes: num(w[2]) },
        "set_outside_limit" => Input::SetOutsideLimit { deployment: num(w[1]), gpu: num(w[2]), bytes: num(w[3]) },
        "derive" => {
            let bytes = num(w[4]);
            Input::Derive {
                proc_id: num(w[1]),
                key: Key([num(w[2]); 32]),
                location: num(w[3]),
                bytes,
                len: bytes,
                sources: if w[5] == "-" {
                    Vec::new()
                } else {
                    w[5]
                        .split(',')
                        .map(|x| {
                            let f: Vec<&str> = x.split(':').collect();
                            (Key([num(f[0]); 32]), num(f[1]))
                        })
                        .collect()
                },
                meta: Vec::new(),
                tag: num(w[6]),
            }
        }
        "open" => Input::OpenSession { head: num(w[1]), epoch: num(w[2]), generation: num(w[3]), token: token(w[4]) },
        "close" => Input::CloseSession { head: num(w[1]), epoch: num(w[2]), generation: num(w[3]) },
        "prune" => Input::Prune,
        other => panic!("unknown input {other:?}"),
    }
}

/// The input that answers a held output, consuming it; `None` when none is held.
fn answer(held: &mut Held, w: &[&str]) -> Option<Input> {
    match w[0] {
        "kill" => held.kill.remove(&num(w[1])).map(|k| if w[2] == "exited" { k.exited() } else { k.failed() }),
        "allocate" => held.allocate.remove(&num(w[1])).map(|a| if w[2] == "done" { a.done(num(w[3])) } else { a.failed() }),
        "allocate_batch" => held.allocate_batch.remove(&num(w[1])).map(|a| if w[2] == "done" { a.done(list(w[3])) } else { a.failed() }),
        "move" => held.moves.remove(&num(w[1])).map(|m| if w[2] == "done" { m.done(num(w[3])) } else { m.failed() }),
        "derive" => held.derives.remove(&num(w[1])).map(|d| if w[2] == "done" { d.done(num(w[3])) } else { d.failed() }),
        "open" => held.open.remove(&session(w[1])).map(|o| o.refused()),
        "close" => {
            // A session that closes was not refused: its opening needs no answer any more.
            let s = session(w[1]);
            held.open.remove(&s);
            held.close.remove(&s).map(|c| c.closed())
        }
        other => panic!("unknown answer {other:?}"),
    }
}

/// Prints the outputs the machine gave and holds the ones that await an answer.
fn hold(held: &mut Held, outputs: Vec<Output>) {
    for out in outputs {
        println!("OUT {out:?}");
        let fresh = match out {
            Output::Kill(k) => held.kill.insert(k.proc_id(), k).is_none(),
            Output::Allocate(a) => held.allocate.insert(a.storage(), a).is_none(),
            Output::AllocateBatch(a) => held.allocate_batch.insert(a.storages()[0].0, a).is_none(),
            Output::Move(m) => held.moves.insert(m.target(), m).is_none(),
            Output::Derive(d) => held.derives.insert(d.storage(), d).is_none(),
            Output::Open(o) => held.open.insert(o.session(), o).is_none(),
            Output::Close(c) => held.close.insert(c.session(), c).is_none(),
            _ => true,
        };
        if !fresh {
            println!("ERR an output awaiting an answer was given again");
        }
    }
}

fn report(m: &DeviceStorage, pairs: &[(DeploymentId, LocationId)]) {
    let image = m.image();
    println!("IMG {image:?}");
    for &(d, g) in pairs {
        println!("QUOTA {d} {g} {:?}", m.quota(d, g));
    }
    let restored = DeviceStorage::restore(m.image()).map(|r| r.image() == image);
    println!("INV {}", if restored == Some(true) { "ok" } else { "fail" });
}

fn main() {
    let stdin = io::stdin();
    let mut m = DeviceStorage::new(Vec::new());
    let mut held = Held::default();
    let mut pairs: Vec<(DeploymentId, LocationId)> = Vec::new();
    for line in stdin.lock().lines() {
        let line = line.expect("read command");
        let w: Vec<&str> = line.split_whitespace().collect();
        match w[0] {
            "new" => {
                m = DeviceStorage::new(list(w[1]));
                held = Held::default();
                pairs = w[2]
                    .split(',')
                    .map(|p| {
                        let f: Vec<&str> = p.split(':').collect();
                        (num(f[0]), num(f[1]))
                    })
                    .collect();
            }
            "take" => {
                m.take(input(&w[1..]));
                hold(&mut held, drain(&mut m));
            }
            "answer" => match answer(&mut held, &w[1..]) {
                Some(inp) => {
                    m.take(inp);
                    hold(&mut held, drain(&mut m));
                }
                None => println!("ERR no output awaits the answer {:?}", &w[1..]),
            },
            "handover" => {
                // The handover stops the Transfer Server and passes the machine on as its
                // image, which the successor restores.
                m.take(Input::TransferServerReset);
                hold(&mut held, drain(&mut m));
                match DeviceStorage::restore(m.image()) {
                    Some(next) => m = next,
                    None => println!("ERR the image of the machine was not restored"),
                }
            }
            other => panic!("unknown command {other:?}"),
        }
        report(&m, &pairs);
        println!("END");
        io::stdout().flush().expect("flush");
    }
}
