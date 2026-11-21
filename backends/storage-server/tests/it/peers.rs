//! What another host reaches of a server: an exposure reaches exactly the byte ranges it names,
//! each within its region, and writes none it was not checked for; and a lend's blocks that
//! another host borrowed are given to no other request until whatever may still read them was
//! revoked, also once the borrower's connection closed.
//!
//! A server here runs the real Transfer Server, copying host storage alone; no case needs NIXL:
//! each is decided before a range is registered, or whatever its registration comes to.

use std::os::fd::AsFd;
use std::time::{Duration, Instant};

use ::storage::protocol::{self, ErrorKind, Extent, Lent, Region};
use ::storage::runtime::{Completion, OwnerId, Request};
use ::storage::{Claimant, Client, Error, Sharing};

use crate::PATIENCE;
use crate::server::{engine_head, head, host, key, memfd, scope, server_error, tensor, worker};
use crate::sessions::{KV, PREFILL, Scheduler, attach, handoff_ranks, layout};
use crate::transfer::{Gpus, serving, span, tensor_region, transfer_pid};

/// The extent a read of `bytes` from `offset` of tensor `key`'s region names.
fn extent(byte: u8, offset: u64, bytes: u64) -> Extent {
    Extent {
        region: tensor_region(byte),
        offset,
        bytes,
    }
}

/// An exposure reaches exactly the ranges it names, each within its region: a range of a tensor
/// that reaches past the tensor's own bytes, into the tensor packed after it in its storage, is
/// refused, and so is a span of a task that does; a range of a read-only tensor is refused for
/// writes, and is exposed for reads; a range of an exclusive tensor is exposed for writes.
#[test]
fn an_exposure_reaches_its_ranges_alone_and_writes_none_it_may_not() {
    let server = serving(Gpus::Hidden);
    let claim = head(&server.socket)
        .claim(Claimant::Head, 0, vec![scope("text", 0)], Vec::new())
        .unwrap();
    let mut source = worker(&server.socket, scope("text", 0), 1, claim);
    // One storage of 64 bytes holds the read-only weights, 32 bytes, then 32 bytes of an
    // exclusive cache, packed.
    let storage = memfd(&[7; 64]);
    let mut weights = tensor(key(1), "weights", 0, 0, Sharing::Shared);
    weights.shape = vec![32];
    let mut cache = tensor(key(2), "cache", 0, 32, Sharing::Private);
    cache.shape = vec![32];
    source
        .put(vec![weights, cache], &[(host(64), storage.as_fd())])
        .unwrap();

    let mut peer = Client::connect_peer(&server.tcp).unwrap();
    let mut expose = |ranges: Vec<Extent>, write: bool| {
        peer.expose("model".into(), ranges, evoserve::kv::Transport::Nixl, write)
    };
    // Past the weights' 32 bytes, into the cache packed after them.
    assert_eq!(
        server_error(expose(vec![extent(1, 16, 32)], false)),
        ErrorKind::Invalid
    );
    assert_eq!(
        server_error(expose(vec![extent(2, 0, 33)], false)),
        ErrorKind::Invalid
    );
    // The read-only weights are not exposed for writes.
    assert_eq!(
        server_error(expose(vec![extent(1, 0, 32)], true)),
        ErrorKind::Invalid
    );
    // Within their tensors, the ranges pass the server's checks: registering them is the
    // Transfer Server's, which on a host without NIXL fails as the agent does.
    for (ranges, write) in [
        (vec![extent(1, 0, 32)], false),
        (vec![extent(2, 8, 24)], true),
    ] {
        match expose(ranges, write) {
            Ok(_) => {}
            Err(Error::Server {
                kind: ErrorKind::Resource,
                ..
            }) => {}
            other => panic!("an exposure within its tensor was answered {other:?}"),
        }
    }
    // A task's span reaches its tensor's bytes alone, too.
    let copied = source.copy(
        vec![span(tensor_region(2), 0, tensor_region(2), 16, 32)],
        protocol::Priority::Background,
        1,
    );
    assert_eq!(server_error(copied), ErrorKind::Invalid);
}

/// The byte ranges of the lent blocks of `lent`, as the borrower's host's Transfer Server
/// exposes them to READ them: each lent unit of each field of each rank of this host.
fn lent_extents(lent: &Lent) -> Vec<Extent> {
    let mut extents = Vec::new();
    for (_, _, runs) in &lent.blocks {
        for (region, first, count) in runs {
            for rank in lent.ranks.iter().filter(|rank| &rank.region == region) {
                for run in &rank.runs {
                    let (from, to) = (
                        (*first).max(run.first),
                        (first + count).min(run.first + run.count),
                    );
                    if from < to {
                        extents.push(Extent {
                            region: Region::Tensor {
                                key: run.key,
                                at: Some(run.location),
                            },
                            offset: run.offset + u64::from(from - run.first) * run.bytes,
                            bytes: u64::from(to - from) * run.bytes,
                        });
                    }
                }
            }
        }
    }
    extents
}

/// Whether `prefill` is given `count` units for owner `owner` now: `false` when the pool has
/// fewer free ones, which it refuses as full.
fn allocates(prefill: &mut Scheduler, owner: u64, count: u32) -> bool {
    let allocate = Request::Allocate {
        owner: OwnerId(owner),
        class: KV,
        at: 0,
        count,
        units: 0,
    };
    match prefill.ask(allocate) {
        Completion::Allocated { .. } => true,
        Completion::Full { .. } => false,
        other => panic!("an allocation was answered {other:?}"),
    }
}

/// Sends `signal` to the process `pid`.
fn signal(pid: i32, signal: rustix::process::Signal) {
    let pid = rustix::process::Pid::from_raw(pid).unwrap();
    rustix::process::kill_process(pid, signal).unwrap();
}

/// A borrow whose connection closes while its host may still read the lent blocks (its read's
/// exposure of their bytes is being registered by this host's Transfer Server, which the test
/// holds stopped) keeps them: once the lend's lease passed, no other owner is given them while
/// this host's Transfer Server has not answered for that exposure, and they are given again
/// once it has. On a close the server took for the end of the reads, the lend's units were
/// free again as soon as its lease passed.
#[test]
fn a_borrow_whose_connection_closes_mid_read_keeps_its_blocks_until_the_read_is_revoked() {
    let lender = serving(Gpus::Hidden);
    let claim = head(&lender.socket)
        .claim(
            Claimant::Head,
            0,
            vec![scope("prefill", 0), scope("decode", 1), scope("decode", 2)],
            Vec::new(),
        )
        .unwrap();
    let _ranks = handoff_ranks(&lender.socket, claim);
    let mut engine = engine_head(&lender.socket, 0, claim);
    let (opened, descriptors) = engine.open_pool(layout(0)).unwrap();
    let units = opened.regions[crate::sessions::UNITS].1;
    let mut schedulers = Scheduler::all(&opened, descriptors);
    let prefill = &mut schedulers[0];

    // Owner 1 lends two units for a lease that passes within the test.
    attach(prefill, 1, PREFILL);
    assert!(allocates(prefill, 1, 2));
    let lease = Duration::from_millis(300);
    let lend = Request::Lend {
        owner: OwnerId(1),
        lease: lease.as_nanos() as u64,
        after: Vec::new(),
    };
    assert_eq!(prefill.ask(lend), Completion::Done);

    // Another host's server borrows the lend, and its read asks for the lent blocks' bytes
    // while this host's Transfer Server is stopped: the exposure waits for its registration.
    // The borrower's connection then closes, the read still in flight.
    let transfer = transfer_pid(&lender.socket, None);
    let mut borrower = Client::connect_peer(&lender.tcp).unwrap();
    let lent = borrower.borrow("model".into(), opened.session, 1).unwrap();
    let ranges = lent_extents(&lent);
    assert!(!ranges.is_empty());
    signal(transfer, rustix::process::Signal::STOP);
    let read = protocol::Request::Expose {
        deployment: "model".into(),
        ranges,
        transport: evoserve::kv::Transport::Nixl,
        write: false,
    };
    borrower.submit(&read, &[]).unwrap();
    borrower.close().unwrap();

    // The lease passes, which ends the lend: the borrowed units stay held.
    std::thread::sleep(lease * 2);
    attach(prefill, 3, PREFILL);
    let all_but_one = units - 1;
    let held = !allocates(prefill, 3, all_but_one);
    signal(transfer, rustix::process::Signal::CONT);
    assert!(
        held,
        "a borrowed unit was given while the read of its connection may still run"
    );

    // Once this host's Transfer Server answered for the exposure (its registration and its
    // revocation, or its failure), the units are given again.
    let deadline = Instant::now() + PATIENCE;
    while !allocates(prefill, 3, all_but_one) {
        assert!(
            Instant::now() < deadline,
            "the borrowed units were never released"
        );
        std::thread::sleep(Duration::from_millis(20));
    }
}
