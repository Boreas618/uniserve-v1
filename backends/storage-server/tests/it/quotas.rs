//! GPU quota accounting, weight-only retention, offload refusals, standby promotion, and
//! cross-deployment isolation tests against the Storage Server.

use std::os::fd::AsFd;

use ::storage::protocol::{ErrorKind, StorageTag};
use ::storage::{Claimant, Client, Error, Mode, Role, Scope, Sharing};

use crate::server::{
    GPU, Running, contents, device, epoch_worker, head, host, key, memfd, publish, quota_of,
    reserved, scope, server_error, tensor, with_stand_in, worker,
};

/// Segment `ordinal` of `epoch`.
fn segment(epoch: u64, ordinal: u32) -> Option<::storage::Segment> {
    Some(::storage::Segment { epoch, ordinal })
}

/// Two epochs of a deployment share a GPU within one quota: each storage is
/// reserved once, however many epochs map it, an epoch's reserved items end with
/// its processes, nothing takes a GPU past its quota, and a commit
/// passes the predecessor's segments the successor maps to the successor on
/// the quota, as a transfer rather than a release and an allocation.
#[test]
fn two_epochs_share_a_gpus_quota_and_a_commit_transfers_the_segments() {
    let server = with_stand_in();
    let mut head = head(&server.socket);
    let claim = head
        .claim(Claimant::Head, 1, vec![scope("text", 0)], Vec::new())
        .unwrap();
    head.publish(vec![1]).unwrap();

    // Epoch 1 states its quota of 700 bytes of the GPU's 1000 and reserves its
    // process and graph pool, then publishes its weights, a KV cache
    // segment and its buffer.
    let mut first = epoch_worker(&server.socket, scope("text", 0), 1, claim);
    first
        .reserve(
            GPU,
            1000,
            Some(700),
            vec![(StorageTag::Process, 100), (StorageTag::GraphPool, 100)],
        )
        .unwrap();
    let storages = [memfd(&[1; 4]), memfd(&[2; 4]), memfd(&[3; 4])];
    publish(
        &mut first,
        vec![
            tensor(key(1), "weights", 0, 0, Sharing::Shared),
            tensor(key(2), "values#0/0", 1, 0, Sharing::Private),
            tensor(key(3), "buffer", 2, 0, Sharing::Private),
        ],
        &[
            (device(200, None), storages[0].as_fd()),
            (device(50, segment(1, 0)), storages[1].as_fd()),
            (device(20, None), storages[2].as_fd()),
        ],
    )
    .unwrap();
    let quota = quota_of(&mut head);
    assert_eq!(
        (quota.limit, quota.total, quota.usage()),
        (Some(700), 1000, 470)
    );
    assert_eq!(reserved(&quota, StorageTag::CacheSegment, &[1]), 50);
    assert_eq!(reserved(&quota, StorageTag::Exclusive, &[1]), 20);

    // Epoch 2 maps the weights and the segment: each is reserved once, held
    // by both epochs, beside the process and graph pool epoch 2 reserves.
    head.claim(Claimant::Head, 2, vec![scope("text", 0)], Vec::new())
        .unwrap();
    let mut second = epoch_worker(&server.socket, scope("text", 0), 2, claim);
    second.get(vec![key(1)], Mode::Read, Vec::new()).unwrap();
    second.get(vec![key(2)], Mode::Standby, Vec::new()).unwrap();
    let quota = second
        .reserve(
            GPU,
            1000,
            Some(700),
            vec![(StorageTag::Process, 100), (StorageTag::GraphPool, 100)],
        )
        .unwrap()
        .remove(0);
    assert_eq!(quota.usage(), 670);
    assert_eq!(reserved(&quota, StorageTag::Weights, &[1, 2]), 200);
    assert_eq!(reserved(&quota, StorageTag::CacheSegment, &[1, 2]), 50);

    // The successor's own segment takes the quota to its quota; one byte
    // more is refused, naming every entry of the quota.
    let own = memfd(&[4; 4]);
    publish(
        &mut second,
        vec![tensor(key(4), "values#0/0", 0, 0, Sharing::Private)],
        &[(device(30, segment(2, 0)), own.as_fd())],
    )
    .unwrap();
    let more = memfd(&[5; 4]);
    let refused = publish(
        &mut second,
        vec![tensor(key(5), "values#0/1", 0, 0, Sharing::Private)],
        &[(device(1, segment(2, 1)), more.as_fd())],
    );
    match refused {
        Err(Error::Server {
            kind: ErrorKind::Quota,
            message,
        }) => {
            assert!(message.contains("past its quota of 700 bytes"), "{message}");
            assert!(
                message.contains("graph_pool of model/text/0 of epoch 1: 100 bytes"),
                "{message}"
            );
            assert!(
                message.contains("cache_segment 1/0 of model/text/0 of epoch 1 and 2: 50 bytes"),
                "{message}"
            );
        }
        other => panic!("expected a refusal past the quota, got {other:?}"),
    }
    assert_eq!(quota_of(&mut head).usage(), 700);

    // The commit: epoch 1's processes end in order, withdrawing what they
    // reserved, and the claim retires epoch 1, which releases its buffer. The
    // segment epoch 2 maps is epoch 2's alone, its bytes unchanged.
    first
        .reserve(
            GPU,
            1000,
            Some(700),
            vec![(StorageTag::Process, 0), (StorageTag::GraphPool, 0)],
        )
        .unwrap();
    first.close().unwrap();
    assert_eq!(quota_of(&mut head).usage(), 500);
    head.claim(Claimant::Head, 2, vec![scope("text", 0)], vec![1])
        .unwrap();
    let quota = quota_of(&mut head);
    assert_eq!(quota.usage(), 480);
    assert_eq!(reserved(&quota, StorageTag::CacheSegment, &[2]), 80);
    assert_eq!(reserved(&quota, StorageTag::Weights, &[2]), 200);
    assert_eq!(reserved(&quota, StorageTag::Exclusive, &[1]), 0);
    assert_eq!(quota.limit, Some(700));
}

/// A previous epoch kept as its weights keeps nothing else once its
/// processes exited: what they reserved ends with them, and the head ends its
/// retention of every exclusive storage, so its buffer is released and the
/// segment its successor maps is the successor's alone, while the weights
/// both map stay reserved once for both. The successor's room on the quota
/// grows by all of it.
#[test]
fn a_epoch_kept_as_its_weights_leaves_its_successor_the_rest() {
    let server = with_stand_in();
    let mut head = head(&server.socket);
    let claim = head
        .claim(Claimant::Head, 1, vec![scope("text", 0)], Vec::new())
        .unwrap();
    head.publish(vec![1]).unwrap();
    let mut first = epoch_worker(&server.socket, scope("text", 0), 1, claim);
    first
        .reserve(GPU, 1000, Some(700), vec![(StorageTag::Process, 100)])
        .unwrap();
    let storages = [memfd(&[1; 4]), memfd(&[2; 4]), memfd(&[3; 4])];
    publish(
        &mut first,
        vec![
            tensor(key(1), "weights", 0, 0, Sharing::Shared),
            tensor(key(2), "values#0/0", 1, 0, Sharing::Private),
            tensor(key(3), "buffer", 2, 0, Sharing::Private),
        ],
        &[
            (device(200, None), storages[0].as_fd()),
            (device(50, segment(1, 0)), storages[1].as_fd()),
            (device(20, None), storages[2].as_fd()),
        ],
    )
    .unwrap();
    head.claim(Claimant::Head, 2, vec![scope("text", 0)], Vec::new())
        .unwrap();
    let mut second = epoch_worker(&server.socket, scope("text", 0), 2, claim);
    second.get(vec![key(1)], Mode::Read, Vec::new()).unwrap();
    second.get(vec![key(2)], Mode::Standby, Vec::new()).unwrap();
    assert_eq!(quota_of(&mut head).usage(), 370);

    // The previous epoch's processes exit; the head keeps its weights.
    // The kept epoch's processes end in order, withdrawing what they reserved.
    first
        .reserve(GPU, 1000, Some(700), vec![(StorageTag::Process, 0)])
        .unwrap();
    first.close().unwrap();
    assert_eq!(quota_of(&mut head).usage(), 270);
    assert_eq!(head.keep_weights(vec![1], Vec::new()).unwrap(), 1);
    let quota = quota_of(&mut head);
    assert_eq!(quota.usage(), 250);
    assert_eq!(reserved(&quota, StorageTag::Weights, &[1, 2]), 200);
    assert_eq!(reserved(&quota, StorageTag::CacheSegment, &[2]), 50);
    assert_eq!(reserved(&quota, StorageTag::Exclusive, &[1]), 0);
    // A worker is no head.
    let (refused, _) = second
        .call(
            &::storage::protocol::Request::KeepWeights {
                epochs: vec![1],
                cache_keys: Vec::new(),
            },
            &[],
        )
        .unwrap();
    assert!(
        matches!(
            refused,
            ::storage::protocol::Response::Error {
                kind: ErrorKind::Invalid,
                ..
            }
        ),
        "{:?}",
        refused
    );
}

/// The bytes reserved on `GPU` over every quota: none when nothing is
/// reserved there and the GPU has no quota.
fn usage_on_gpu(client: &mut Client) -> u64 {
    let quotas = client.usage(vec![GPU]).unwrap().quotas;
    quotas.iter().map(::storage::Quota::usage).sum()
}

/// A previous epoch's processes the head stopped end without withdrawing what
/// they reserved, as lost processes do. Once the epoch keeps its weights
/// alone, nothing of theirs stays reserved, whether a process ended before the
/// request or after it; a rollback's relaunch reserves again, and its
/// reservation is kept for its own relaunch.
#[test]
fn a_epoch_kept_as_its_weights_keeps_nothing_its_stopped_processes_reserved() {
    let server = Running::start();
    let mut head = head(&server.socket);
    let scopes = vec![scope("text", 0), scope("text", 1)];
    let claim = head
        .claim(Claimant::Head, 1, scopes.clone(), Vec::new())
        .unwrap();
    head.publish(vec![1]).unwrap();
    let mut stopped = epoch_worker(&server.socket, scope("text", 0), 1, claim);
    stopped
        .reserve(
            GPU,
            1000,
            Some(700),
            vec![(StorageTag::Process, 300), (StorageTag::GraphPool, 200)],
        )
        .unwrap();
    let mut later = epoch_worker(&server.socket, scope("text", 1), 1, claim);
    later
        .reserve(GPU, 1000, Some(700), vec![(StorageTag::Process, 100)])
        .unwrap();
    head.claim(Claimant::Head, 2, scopes, Vec::new()).unwrap();

    // One process is stopped before the request: its 500 bytes are kept as a
    // lost process's until the epoch keeps its weights alone.
    stopped.close().unwrap();
    head.keep_weights(vec![1], Vec::new()).unwrap();
    assert_eq!(quota_of(&mut head).usage(), 100);

    // The other is stopped after it.
    later.close().unwrap();
    assert_eq!(usage_on_gpu(&mut head), 0);

    // A rollback starts the epoch again: its process reserves, and a loss of
    // it keeps the reservation for its relaunch, once the server has seen the
    // connection end.
    let mut relaunch = epoch_worker(&server.socket, scope("text", 0), 1, claim);
    relaunch
        .reserve(GPU, 1000, Some(700), vec![(StorageTag::Process, 250)])
        .unwrap();
    relaunch.close().unwrap();
    assert_eq!(usage_on_gpu(&mut head), 250);
}

/// A process of an epoch that a commit retired while the process was still
/// connected, as a head's stop and its claim race, keeps nothing reserved once
/// its connection ends: no relaunch of a retired epoch takes it over.
#[test]
fn a_retired_epoch_s_process_keeps_nothing_reserved_when_it_ends() {
    let server = Running::start();
    let mut head = head(&server.socket);
    let claim = head
        .claim(Claimant::Head, 1, vec![scope("text", 0)], Vec::new())
        .unwrap();
    head.publish(vec![1]).unwrap();
    let mut stopped = epoch_worker(&server.socket, scope("text", 0), 1, claim);
    stopped
        .reserve(
            GPU,
            1000,
            Some(700),
            vec![(StorageTag::Process, 300), (StorageTag::GraphPool, 200)],
        )
        .unwrap();
    head.claim(Claimant::Head, 2, vec![scope("text", 0)], Vec::new())
        .unwrap();
    head.publish(vec![2]).unwrap();
    head.claim(Claimant::Head, 2, vec![scope("text", 0)], vec![1])
        .unwrap();
    assert_eq!(usage_on_gpu(&mut head), 500);

    stopped.close().unwrap();
    assert_eq!(usage_on_gpu(&mut head), 0);
}

/// Device storage is created by the Transfer Server alone: without one, a worker's allocation
/// of device storage is refused and leaves nothing behind, and a head's weight move of an epoch
/// with no weights to move (none that it alone retains on a GPU, none in host storage) gets its
/// response at once. Only the head moves weights.
#[test]
fn device_storage_without_a_transfer_server_is_refused_and_leaves_nothing() {
    let server = Running::start();
    let mut head = head(&server.socket);
    let claim = head
        .claim(Claimant::Head, 1, vec![scope("text", 0)], Vec::new())
        .unwrap();
    head.publish(vec![1]).unwrap();
    let mut first = epoch_worker(&server.socket, scope("text", 0), 1, claim);
    first
        .reserve(GPU, 1000, Some(700), vec![(StorageTag::Process, 100)])
        .unwrap();
    let refused = first.allocate(device(200, None).location, 200, None);
    assert_eq!(server_error(refused), ErrorKind::Unavailable);
    // The refused allocation is in no quota.
    assert_eq!(quota_of(&mut head).usage(), 100);

    // Epoch 2 retains nothing; epoch 1 has nothing in host storage.
    assert_eq!(head.offload(2).unwrap(), (0, 0));
    assert_eq!(head.restore(1).unwrap(), (0, 0));
    // A worker is no head.
    let (refused, _) = first
        .call(&::storage::protocol::Request::Offload { epoch: 1 }, &[])
        .unwrap();
    assert!(
        matches!(
            refused,
            ::storage::protocol::Response::Error {
                kind: ErrorKind::Invalid,
                ..
            }
        ),
        "{:?}",
        refused
    );
}

/// The processes of one scope and epoch serve in turn: a standby or a
/// relaunch that reserves beside the rank it replaces counts once, as the
/// larger reservation.
#[test]
fn the_processes_of_one_scope_count_as_their_largest_reservation() {
    let server = Running::start();
    let mut head = head(&server.socket);
    let claim = head
        .claim(Claimant::Head, 1, vec![scope("text", 0)], Vec::new())
        .unwrap();
    head.publish(vec![1]).unwrap();
    let mut rank = epoch_worker(&server.socket, scope("text", 0), 1, claim);
    rank.reserve(GPU, 1000, Some(700), vec![(StorageTag::Process, 300)])
        .unwrap();
    let mut standby = epoch_worker(&server.socket, scope("text", 0), 1, claim);
    standby
        .reserve(GPU, 1000, Some(700), vec![(StorageTag::Process, 350)])
        .unwrap();
    assert_eq!(quota_of(&mut head).usage(), 350);
    standby.close().unwrap();
    assert_eq!(quota_of(&mut head).usage(), 300);
}

/// A lost rank's reservation stays reserved for the process that replaces it:
/// another scope cannot reserve into it, and the relaunch takes each item over
/// as it reserves it.
#[test]
fn a_lost_rank_s_reservation_is_kept_for_its_relaunch() {
    let server = Running::start();
    let mut head = head(&server.socket);
    let claim = head
        .claim(
            Claimant::Head,
            1,
            vec![scope("text", 0), scope("text", 1)],
            Vec::new(),
        )
        .unwrap();
    head.publish(vec![1]).unwrap();
    let mut rank = epoch_worker(&server.socket, scope("text", 0), 1, claim);
    rank.reserve(
        GPU,
        1000,
        Some(700),
        vec![(StorageTag::Process, 300), (StorageTag::GraphPool, 200)],
    )
    .unwrap();
    rank.close().unwrap();

    // The lost rank's 500 bytes leave 200 of the quota to another scope.
    let mut other = epoch_worker(&server.socket, scope("text", 1), 1, claim);
    assert_eq!(
        server_error(other.reserve(GPU, 1000, Some(700), vec![(StorageTag::Process, 300)])),
        ErrorKind::Quota
    );
    assert_eq!(quota_of(&mut head).usage(), 500);

    // The relaunch reserves a smaller process and takes that item over; the
    // graph pool it has not reserved yet stays reserved.
    let mut relaunch = epoch_worker(&server.socket, scope("text", 0), 1, claim);
    relaunch
        .reserve(GPU, 1000, Some(700), vec![(StorageTag::Process, 250)])
        .unwrap();
    assert_eq!(quota_of(&mut head).usage(), 450);
    relaunch
        .reserve(GPU, 1000, Some(700), vec![(StorageTag::GraphPool, 150)])
        .unwrap();
    assert_eq!(quota_of(&mut head).usage(), 400);
}

/// A new head's claim stands once every process of the previous claim is out,
/// so nothing those processes reserved is kept: a deployment started again,
/// whose new head numbers its epoch as the previous one did, reserves its
/// processes against the whole quota.
#[test]
fn a_new_head_keeps_nothing_the_previous_claim_s_processes_reserved() {
    let server = Running::start();
    let mut previous = head(&server.socket);
    let claim = previous
        .claim(Claimant::Head, 1, vec![scope("text", 0)], Vec::new())
        .unwrap();
    previous.publish(vec![1]).unwrap();
    let mut rank = epoch_worker(&server.socket, scope("text", 0), 1, claim);
    rank.reserve(
        GPU,
        1000,
        Some(700),
        vec![(StorageTag::Process, 300), (StorageTag::GraphPool, 200)],
    )
    .unwrap();
    rank.close().unwrap();
    assert_eq!(quota_of(&mut previous).usage(), 500);
    previous.close().unwrap();

    let mut started = head(&server.socket);
    let claim = started
        .claim(Claimant::Head, 1, vec![scope("text", 0)], Vec::new())
        .unwrap();
    started.publish(vec![1]).unwrap();
    assert_eq!(quota_of(&mut started).usage(), 0);

    let mut rank = epoch_worker(&server.socket, scope("text", 0), 1, claim);
    rank.reserve(GPU, 1000, Some(700), vec![(StorageTag::Process, 600)])
        .unwrap();
    assert_eq!(quota_of(&mut started).usage(), 600);
}

/// A rank that withdraws its reservations before its connection ends, as a
/// worker that ends in order does, leaves nothing reserved, and a lost
/// rank's reservation ends with its epoch's retirement.
#[test]
fn reservations_end_with_a_withdrawal_or_the_epoch_s_retirement() {
    let server = Running::start();
    let mut head = head(&server.socket);
    let claim = head
        .claim(
            Claimant::Head,
            1,
            vec![scope("text", 0), scope("text", 1)],
            Vec::new(),
        )
        .unwrap();
    head.publish(vec![1]).unwrap();
    let mut closed = epoch_worker(&server.socket, scope("text", 0), 1, claim);
    closed
        .reserve(GPU, 1000, Some(700), vec![(StorageTag::Process, 300)])
        .unwrap();
    closed
        .reserve(GPU, 1000, Some(700), vec![(StorageTag::Process, 0)])
        .unwrap();
    closed.close().unwrap();
    assert_eq!(quota_of(&mut head).usage(), 0);

    let mut lost = epoch_worker(&server.socket, scope("text", 1), 1, claim);
    lost.reserve(GPU, 1000, Some(700), vec![(StorageTag::Process, 300)])
        .unwrap();
    lost.close().unwrap();
    assert_eq!(quota_of(&mut head).usage(), 300);
    head.claim(Claimant::Head, 2, vec![scope("text", 0)], Vec::new())
        .unwrap();
    head.publish(vec![2]).unwrap();
    head.claim(Claimant::Head, 2, vec![scope("text", 0)], vec![1])
        .unwrap();
    // Nothing is reserved on the GPU any more: it has no quota, or an empty
    // one.
    let quotas = head.usage(vec![GPU]).unwrap().quotas;
    assert_eq!(quotas.iter().map(::storage::Quota::usage).sum::<u64>(), 0);
}

/// A worker reserves only its own items, and a reservation that leaves a quota
/// past its quota (as a smaller fraction an epoch states since may) shrinks
/// it but never grows it.
#[test]
fn a_limit_below_what_its_quota_holds_is_refused() {
    let server = Running::start();
    let mut head = head(&server.socket);
    let claim = head
        .claim(Claimant::Head, 1, vec![scope("text", 0)], Vec::new())
        .unwrap();
    head.publish(vec![1]).unwrap();
    let mut worker = epoch_worker(&server.socket, scope("text", 0), 1, claim);
    worker
        .reserve(GPU, 1000, Some(700), vec![(StorageTag::Process, 600)])
        .unwrap();
    for item in [
        StorageTag::TransferContext,
        StorageTag::Weights,
        StorageTag::CacheSegment,
    ] {
        assert_eq!(
            server_error(worker.reserve(GPU, 1000, None, vec![(item, 1)])),
            ErrorKind::Invalid
        );
    }

    // A smaller limit over what the quota holds is refused whole: the usage never exceeds the
    // limit, whichever of the two changes.
    assert_eq!(
        server_error(worker.reserve(GPU, 1000, Some(500), vec![(StorageTag::Process, 550)])),
        ErrorKind::Quota
    );
    assert_eq!(
        server_error(worker.reserve(GPU, 1000, Some(500), vec![(StorageTag::Process, 600)])),
        ErrorKind::Quota
    );
    let quota = quota_of(&mut worker);
    assert_eq!((quota.limit, quota.usage()), (Some(700), 600));
    worker
        .reserve(GPU, 1000, Some(500), vec![(StorageTag::Process, 450)])
        .unwrap();
    let quota = quota_of(&mut worker);
    assert_eq!((quota.limit, quota.usage()), (Some(500), 450));
}

/// A put that takes the place of a read-only tensor an epoch on trial keeps to itself creates a
/// storage of its own, which the quota admits like any new one.
#[test]
fn a_put_in_place_of_a_tensor_its_caller_does_not_see_is_admitted_against_the_quota() {
    let server = with_stand_in();
    let mut head = head(&server.socket);
    let claim = head
        .claim(Claimant::Head, 1, vec![scope("text", 0)], Vec::new())
        .unwrap();
    head.publish(vec![1]).unwrap();
    head.claim(Claimant::Head, 2, vec![scope("text", 0)], Vec::new())
        .unwrap();
    let mut serving = epoch_worker(&server.socket, scope("text", 0), 1, claim);
    let mut trial = epoch_worker(&server.socket, scope("text", 0), 2, claim);
    serving
        .reserve(GPU, 1000, Some(300), vec![(StorageTag::Process, 100)])
        .unwrap();
    let weights = memfd(&[1; 4]);
    publish(
        &mut trial,
        vec![tensor(key(3), "weights", 0, 0, Sharing::Shared)],
        &[(device(100, None), weights.as_fd())],
    )
    .unwrap();

    // The serving epoch does not see what the epoch on trial put: its bytes would take the
    // place of the trial's, in a storage of their own past the quota.
    let larger = memfd(&[2; 4]);
    let result = publish(
        &mut serving,
        vec![tensor(key(3), "weights", 0, 0, Sharing::Shared)],
        &[(device(150, None), larger.as_fd())],
    );
    assert_eq!(server_error(result), ErrorKind::Quota);
    let quota = quota_of(&mut serving);
    assert_eq!((quota.limit, quota.usage()), (Some(300), 200));
}

/// A process of a previous claim reaches nothing of its deployment: no tensor, not even to read,
/// no reservation of its quota and no task of its Transfer Server.
#[test]
fn a_process_of_a_previous_claim_reads_reserves_and_copies_nothing() {
    let server = Running::start();
    let mut first = head(&server.socket);
    let claim = first
        .claim(Claimant::Head, 1, vec![scope("text", 0)], Vec::new())
        .unwrap();
    first.publish(vec![1]).unwrap();
    let mut serving = epoch_worker(&server.socket, scope("text", 0), 1, claim);
    let weights = memfd(&[1; 4]);
    publish(
        &mut serving,
        vec![tensor(key(4), "weights", 0, 0, Sharing::Shared)],
        &[(host(4), weights.as_fd())],
    )
    .unwrap();
    serving.close().unwrap();
    first.close().unwrap();
    let mut second = head(&server.socket);
    let current = second
        .claim(Claimant::Head, 1, vec![scope("text", 0)], Vec::new())
        .unwrap();
    second.publish(vec![1]).unwrap();
    assert_ne!(current, claim);

    // A process the first head started connects after the second claimed.
    let mut late = epoch_worker(&server.socket, scope("text", 0), 1, claim);
    assert_eq!(
        server_error(late.get(vec![key(4)], Mode::Read, Vec::new())),
        ErrorKind::Invalid
    );
    assert_eq!(
        server_error(late.reserve(GPU, 1000, Some(500), vec![(StorageTag::Process, 10)])),
        ErrorKind::Invalid
    );
    assert_eq!(
        server_error(late.cancel(Vec::new(), Some(1))),
        ErrorKind::Invalid
    );
    // A process of the current claim reads the tensor.
    let mut current = epoch_worker(&server.socket, scope("text", 0), 1, current);
    let (got, _) = current.get(vec![key(4)], Mode::Read, Vec::new()).unwrap();
    assert_eq!(got.tensors.len(), 1);
}

/// A deployment's storage is its own: a process of another deployment on the same server does not
/// see, retain or replace a tensor the first published, even of the same key.
#[test]
fn a_deployment_s_tensors_are_not_seen_by_another_deployment() {
    let server = Running::start();
    let mut head = head(&server.socket);
    let claim = head
        .claim(Claimant::Head, 1, vec![scope("text", 0)], Vec::new())
        .unwrap();
    head.publish(vec![1]).unwrap();
    let mut owner = epoch_worker(&server.socket, scope("text", 0), 1, claim);
    let weights = memfd(&[1; 4]);
    publish(
        &mut owner,
        vec![tensor(key(6), "weights", 0, 0, Sharing::Shared)],
        &[(host(4), weights.as_fd())],
    )
    .unwrap();

    let other_scope = Scope {
        deployment: "other".into(),
        group: "text".into(),
        rank: 0,
    };
    let mut other_head = Client::connect(
        &server.socket,
        Role::Head {
            deployment: "other".into(),
            epoch: 0,
            generation: 0,
            claim: None,
        },
    )
    .unwrap();
    let other_claim = other_head
        .claim(Claimant::Head, 1, vec![other_scope.clone()], Vec::new())
        .unwrap();
    other_head.publish(vec![1]).unwrap();
    let mut other = epoch_worker(&server.socket, other_scope, 1, other_claim);
    let (got, _) = other.get(vec![key(6)], Mode::Read, Vec::new()).unwrap();
    assert!(got.tensors.is_empty());
    assert_eq!(got.missing, vec![key(6)]);
    assert_eq!(other.retain(vec![key(6)], Vec::new()).unwrap(), 0);
    let copy = memfd(&[2; 4]);
    let result = publish(
        &mut other,
        vec![tensor(key(6), "weights", 0, 0, Sharing::Shared)],
        &[(host(4), copy.as_fd())],
    );
    assert_eq!(server_error(result), ErrorKind::Invalid);

    // The owner's tensor is as it put it.
    let (got, descriptors) = owner.get(vec![key(6)], Mode::Read, Vec::new()).unwrap();
    assert_eq!(got.tensors.len(), 1);
    assert_eq!(contents(descriptors.into_iter().next().unwrap()), [1; 4]);
}

/// A standby promotes only a copy it still reads: once the epoch that published the copy is
/// retired and its number claimed again on trial, the copy is that epoch on trial's own, and
/// a standby of another epoch is refused it.
#[test]
fn a_standby_promotes_only_a_copy_it_still_reads() {
    let server = Running::start();
    let mut daemon = head(&server.socket);
    let claim = daemon
        .claim(Claimant::Head, 1, vec![scope("text", 0)], Vec::new())
        .unwrap();
    daemon.publish(vec![1]).unwrap();
    let mut first = epoch_worker(&server.socket, scope("text", 0), 1, claim);
    let planes = memfd(&[1; 4]);
    publish(
        &mut first,
        vec![tensor(key(12), "planes", 0, 0, Sharing::Private)],
        &[(host(4), planes.as_fd())],
    )
    .unwrap();
    first.release(vec![key(12)]).unwrap();
    daemon
        .claim(Claimant::Head, 2, vec![scope("text", 0)], Vec::new())
        .unwrap();
    let mut second = epoch_worker(&server.socket, scope("text", 0), 2, claim);
    second
        .get(vec![key(12)], Mode::Standby, Vec::new())
        .unwrap();

    // Epoch 1 retires, and its number is claimed again, on trial.
    daemon
        .claim(Claimant::Head, 2, vec![scope("text", 0)], vec![1])
        .unwrap();
    daemon
        .claim(Claimant::Head, 1, vec![scope("text", 0)], Vec::new())
        .unwrap();
    assert_eq!(
        server_error(second.promote(vec![key(12)])),
        ErrorKind::Invalid
    );
}

/// A standby of a scope maps the scope's exclusive storage without writing
/// it, and adopts it by promotion once its writer gave it up; a worker of
/// another scope cannot take it from the promoted writer.
#[test]
fn a_standby_of_the_scope_adopts_its_storage_by_promotion() {
    let server = Running::start();
    let claim = head(&server.socket)
        .claim(
            Claimant::Head,
            0,
            vec![scope("flow", 0), scope("flow", 1)],
            Vec::new(),
        )
        .unwrap();

    let mut writer = worker(&server.socket, scope("flow", 0), 1, claim);
    let storage = memfd(&[7; 4]);
    publish(
        &mut writer,
        vec![tensor(key(9), "planes", 0, 0, Sharing::Private)],
        &[(host(4), storage.as_fd())],
    )
    .unwrap();

    // The standby maps the very storage, and a key it does not hold in
    // standby is not promoted.
    let mut standby = worker(&server.socket, scope("flow", 0), 2, claim);
    let (mapped, descriptors) = standby
        .get(vec![key(9)], Mode::Standby, Vec::new())
        .unwrap();
    assert_eq!(mapped.tensors.len(), 1);
    assert_eq!(
        contents(descriptors.into_iter().next().unwrap()),
        vec![7; 4]
    );
    assert_eq!(
        server_error(standby.promote(vec![key(8)])),
        ErrorKind::Invalid
    );

    writer.release(vec![key(9)]).unwrap();
    standby.promote(vec![key(9)]).unwrap();

    // The storage has one writer: another scope's worker is refused it.
    let mut other = worker(&server.socket, scope("flow", 1), 1, claim);
    assert_eq!(
        server_error(other.get(vec![key(9)], Mode::Write, Vec::new())),
        ErrorKind::Held
    );
}

/// A GPU's quota counts each storage at the size its creator made it, never at a size a client
/// states: a worker that asks for fewer bytes than the Transfer Server allocates (the stand-in
/// allocates whole multiples of 10 bytes) is counted the bytes it was given, and one whose
/// allocation the quota cannot hold at that size is refused, its storage freed, though the size
/// it asked for would have fit.
#[test]
fn a_quota_counts_the_size_the_creator_made_not_the_size_asked_for() {
    let server = with_stand_in();
    let mut head = head(&server.socket);
    let claim = head
        .claim(Claimant::Head, 1, vec![scope("text", 0)], Vec::new())
        .unwrap();
    let mut worker = epoch_worker(&server.socket, scope("text", 0), 1, claim);
    worker
        .reserve(GPU, 1000, Some(100), vec![(StorageTag::Process, 85)])
        .unwrap();

    // One byte asked for is ten bytes made: the quota and the storage's record state ten.
    let (_, record, _) = worker.allocate(device(1, None).location, 1, None).unwrap();
    assert_eq!(record.bytes, 10);
    assert_eq!(quota_of(&mut head).usage(), 95);

    // One byte more fits the quota as asked for, but not as made: refused, and nothing of it
    // stays in the quota.
    let refused = worker.allocate(device(1, None).location, 1, None);
    assert_eq!(server_error(refused), ErrorKind::Quota);
    assert_eq!(quota_of(&mut head).usage(), 95);
}

/// A request the server refuses changes nothing it holds: a put that names a storage the caller
/// was not granted, beside one it was, publishes neither tensor, leaves the granted storage the
/// caller's to put, and leaves the quota as it was.
#[test]
fn a_refused_request_changes_nothing() {
    let server = with_stand_in();
    let mut head = head(&server.socket);
    let claim = head
        .claim(
            Claimant::Head,
            1,
            vec![scope("text", 0), scope("text", 1)],
            Vec::new(),
        )
        .unwrap();
    let mut first = epoch_worker(&server.socket, scope("text", 0), 1, claim);
    let mut second = epoch_worker(&server.socket, scope("text", 1), 1, claim);
    let (own, _, _) = first.allocate(device(20, None).location, 20, None).unwrap();
    let (other, _, _) = second
        .allocate(device(30, None).location, 30, None)
        .unwrap();
    let usage = quota_of(&mut head).usage();
    assert_eq!(usage, 50);

    let refused = first.put(
        vec![own, other],
        vec![
            tensor(key(1), "weights", 0, 0, Sharing::Shared),
            tensor(key(2), "weights", 1, 0, Sharing::Shared),
        ],
    );
    assert_eq!(server_error(refused), ErrorKind::Invalid);
    assert!(head.list().unwrap().tensors.is_empty());
    assert_eq!(quota_of(&mut head).usage(), usage);

    // Each storage is still its caller's to put.
    first
        .put(
            vec![own],
            vec![tensor(key(1), "weights", 0, 0, Sharing::Shared)],
        )
        .unwrap();
    second
        .put(
            vec![other],
            vec![tensor(key(2), "weights", 0, 0, Sharing::Shared)],
        )
        .unwrap();
    assert_eq!(head.list().unwrap().tensors.len(), 2);
    assert_eq!(quota_of(&mut head).usage(), usage);
}

/// A put frees each storage it names that no tensor lies in once it is taken: a worker that
/// names an allocation and puts nothing in it gives the allocation back and the quota stops
/// counting it, while the allocation it put a tensor in stays. A put that names a storage its
/// caller does not hold pending (the freed one, another worker's) is refused and changes
/// nothing.
#[test]
fn a_put_frees_a_named_storage_no_tensor_lies_in() {
    let server = with_stand_in();
    let mut head = head(&server.socket);
    let claim = head
        .claim(
            Claimant::Head,
            1,
            vec![scope("text", 0), scope("text", 1)],
            Vec::new(),
        )
        .unwrap();
    let mut first = epoch_worker(&server.socket, scope("text", 0), 1, claim);
    let mut second = epoch_worker(&server.socket, scope("text", 1), 1, claim);
    let (scratch, _, _) = first.allocate(device(20, None).location, 20, None).unwrap();
    let (weights, _, _) = first.allocate(device(30, None).location, 30, None).unwrap();
    let (other, _, _) = second
        .allocate(device(40, None).location, 40, None)
        .unwrap();
    assert_eq!(quota_of(&mut head).usage(), 90);

    // Named with no tensor: the scratch allocation is freed.
    first.put(vec![scratch], Vec::new()).unwrap();
    assert_eq!(quota_of(&mut head).usage(), 70);

    // Neither the freed storage nor another worker's pending one is the caller's to name.
    for named in [scratch, other] {
        let refused = first.put(
            vec![weights, named],
            vec![tensor(key(1), "weights", 0, 0, Sharing::Shared)],
        );
        assert_eq!(server_error(refused), ErrorKind::Invalid);
        assert!(head.list().unwrap().tensors.is_empty());
        assert_eq!(quota_of(&mut head).usage(), 70);
    }

    // The weights stay in the storage the tensor lies in.
    first
        .put(
            vec![weights],
            vec![tensor(key(1), "weights", 0, 0, Sharing::Shared)],
        )
        .unwrap();
    assert_eq!(head.list().unwrap().tensors.len(), 1);
    assert_eq!(quota_of(&mut head).usage(), 70);
}

/// Device storage outlives the head that claimed its deployment and the Storage Server's
/// handover to a successor: a new head of the deployment that names the storage's scope finds it
/// retained at the size its creator made it, its quota counting it once, and after the server's
/// handover the successor maps the same bytes.
#[test]
fn device_storage_survives_a_head_handover_and_a_server_handover() {
    use crate::server::stand_in_program;

    let mut server = with_stand_in();
    let mut first = head(&server.socket);
    let claim = first
        .claim(Claimant::Head, 1, vec![scope("text", 0)], Vec::new())
        .unwrap();
    first.publish(vec![1]).unwrap();
    let mut worker = epoch_worker(&server.socket, scope("text", 0), 1, claim);
    let weights = memfd(&[7; 4]);
    publish(
        &mut worker,
        vec![tensor(key(1), "weights", 0, 0, Sharing::Shared)],
        &[(device(25, None), weights.as_fd())],
    )
    .unwrap();
    // The worker of the first head closes, acknowledged, before the next head's claim, which
    // shoots down every process of the previous claim still connected.
    worker.close().unwrap();
    first.close().unwrap();

    // The handover: a new head claims the deployment and names the scope.
    let mut second = head(&server.socket);
    let claim = second
        .claim(Claimant::Head, 1, vec![scope("text", 0)], Vec::new())
        .unwrap();
    second.publish(vec![1]).unwrap();
    let mut reader = epoch_worker(&server.socket, scope("text", 0), 1, claim);
    let (got, _) = reader.get(vec![key(1)], Mode::Read, Vec::new()).unwrap();
    assert_eq!(got.storages.len(), 1);
    assert_eq!(got.storages[0].bytes, 30);
    reader
        .reserve(GPU, 1000, Some(700), vec![(StorageTag::Process, 100)])
        .unwrap();
    assert_eq!(quota_of(&mut second).usage(), 130);

    // The server's handover: the successor holds the same storage, its quota and the claim.
    server.hand_over(Some(stand_in_program()));
    let (got, descriptors) = reader.get(vec![key(1)], Mode::Read, Vec::new()).unwrap();
    assert_eq!(got.storages[0].bytes, 30);
    let bytes = contents(descriptors.into_iter().next().unwrap());
    assert_eq!(&bytes[..4], &[7; 4]);
    let quota = quota_of(&mut second);
    assert_eq!((quota.limit, quota.usage()), (Some(700), 130));
    assert_eq!(reserved(&quota, StorageTag::Weights, &[1]), 30);
}

/// Non-blocking reclaim queue: a successor epoch's allocation that exceeds GPU room queues without
/// blocking the server, sends `Event::Reclaim` to the predecessor engine head (including after a
/// dead predecessor relaunches and reconnects), grants FIFO once memory frees, emits
/// `Event::LiftReclaim`, and refuses cleanly on `Reclaimed(exhausted = true)` or `ExpirePending`.
#[test]
fn pending_allocation_triggers_reclaim_survives_predecessor_restart_and_lifts_on_resolve() {
    let server = with_stand_in();
    let mut daemon = head(&server.socket);
    let claim = daemon
        .claim(Claimant::Head, 1, vec![scope("text", 0)], Vec::new())
        .unwrap();
    daemon.publish(vec![1]).unwrap();
    daemon
        .claim(Claimant::Head, 2, vec![scope("text", 0)], Vec::new())
        .unwrap();

    // Predecessor engine head connects (epoch 1) and worker fills 800 of 1000 limit.
    let pred_head = Client::connect(
        &server.socket,
        Role::Head {
            deployment: "model".to_owned(),
            epoch: 1,
            generation: 1,
            claim: Some(claim),
        },
    )
    .unwrap();
    let mut pred_worker = epoch_worker(&server.socket, scope("text", 0), 1, claim);
    pred_worker
        .reserve(GPU, 2000, Some(1000), vec![(StorageTag::Private, 800)])
        .unwrap();

    // Simulate predecessor head crashing right before target epoch 2 requests 400 bytes (shortfall
    // = 200): epoch 1 is still a known engine epoch holding 800 bytes, so epoch 2 queues cleanly.
    drop(pred_head);

    let socket = server.socket.clone();
    let target_thread = std::thread::spawn(move || {
        let mut target_worker = epoch_worker(&socket, scope("text", 0), 2, claim);
        let usage = target_worker
            .reserve(GPU, 2000, Some(1000), vec![(StorageTag::Private, 400)])
            .unwrap();
        (target_worker, usage)
    });

    // Give target worker a moment to enqueue while predecessor head is down, and verify the main
    // loop is NOT blocked (daemon `usage` answers immediately).
    std::thread::sleep(std::time::Duration::from_millis(50));
    let _ = quota_of(&mut daemon);

    // Predecessor head relaunches and connects: standing demand immediately delivers
    // `Event::Reclaim { gpu: GPU, bytes: 200 }` to it.
    let mut relaunched_head = Client::connect(
        &server.socket,
        Role::Head {
            deployment: "model".to_owned(),
            epoch: 1,
            generation: 2,
            claim: Some(claim),
        },
    )
    .unwrap();
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    let reclaim_event = match relaunched_head
        .wait_next_event(None, Some(deadline))
        .unwrap()
    {
        ::storage::client::Wait::Done((event, _)) => event,
        other => panic!("expected Event::Reclaim on relaunched head, got {other:?}"),
    };
    assert_eq!(
        reclaim_event,
        ::storage::protocol::Event::Reclaim {
            gpu: GPU,
            bytes: 200,
        }
    );

    // Predecessor lowers its private reservation from 800 to 600, freeing 200 bytes.
    pred_worker
        .reserve(GPU, 2000, Some(1000), vec![(StorageTag::Private, 600)])
        .unwrap();

    // Target's pending reservation succeeds immediately and `Event::LiftReclaim` is delivered.
    let (_target_worker, _usage) = target_thread.join().unwrap();
    let lift_event = match relaunched_head
        .wait_next_event(None, Some(deadline))
        .unwrap()
    {
        ::storage::client::Wait::Done((event, _)) => event,
        other => panic!("expected Event::LiftReclaim after resolve, got {other:?}"),
    };
    assert_eq!(
        lift_event,
        ::storage::protocol::Event::LiftReclaim { gpu: GPU }
    );

    // Now test explicit exhaustion: while `pred_worker` holds 600 and `_target_worker` holds 400
    // (total 1000 == limit), another epoch-2 worker asks for 500 more (exact shortfall = 500).
    // Predecessor reports `reclaimed(GPU, true)` (exhausted) -> target gets ErrorKind::Quota
    // immediately and predecessor receives `Event::LiftReclaim`.
    let socket2 = server.socket.clone();
    let target2 = std::thread::spawn(move || {
        let mut w = epoch_worker(&socket2, scope("text", 0), 2, claim);
        w.reserve(GPU, 2000, Some(1000), vec![(StorageTag::Private, 500)])
    });
    let ev2 = match relaunched_head
        .wait_next_event(None, Some(deadline))
        .unwrap()
    {
        ::storage::client::Wait::Done((event, _)) => event,
        other => panic!("expected second Event::Reclaim, got {other:?}"),
    };
    assert_eq!(
        ev2,
        ::storage::protocol::Event::Reclaim {
            gpu: GPU,
            bytes: 500,
        }
    );
    relaunched_head.reclaimed(GPU, true).unwrap();
    assert_eq!(server_error(target2.join().unwrap()), ErrorKind::Quota);
    let lift2 = match relaunched_head
        .wait_next_event(None, Some(deadline))
        .unwrap()
    {
        ::storage::client::Wait::Done((event, _)) => event,
        other => panic!("expected second Event::LiftReclaim, got {other:?}"),
    };
    assert_eq!(lift2, ::storage::protocol::Event::LiftReclaim { gpu: GPU });

    // Finally test `ExpirePending` (update deadline / rollback) against an unresponsive engine.
    let socket3 = server.socket.clone();
    let target3 = std::thread::spawn(move || {
        let mut w = epoch_worker(&socket3, scope("text", 0), 2, claim);
        w.reserve(GPU, 2000, Some(1000), vec![(StorageTag::Private, 500)])
    });
    let _ = relaunched_head
        .wait_next_event(None, Some(deadline))
        .unwrap();
    assert_eq!(daemon.expire_pending("model".to_owned(), 2).unwrap(), 1);
    assert_eq!(server_error(target3.join().unwrap()), ErrorKind::Quota);
    let lift3 = match relaunched_head
        .wait_next_event(None, Some(deadline))
        .unwrap()
    {
        ::storage::client::Wait::Done((event, _)) => event,
        other => panic!("expected Event::LiftReclaim after expire_pending, got {other:?}"),
    };
    assert_eq!(lift3, ::storage::protocol::Event::LiftReclaim { gpu: GPU });
}

/// Exclusive per-GPU device measurement windows serialize concurrent processes FIFO and settle
/// physically measured bytes unconditionally (recording and absorbing any overrun past soft limit).
#[test]
fn device_measurement_window_serializes_callers_and_accounts_overrun_exact() {
    let server = with_stand_in();
    let mut daemon = head(&server.socket);
    let claim = daemon
        .claim(
            Claimant::Head,
            1,
            vec![scope("text", 0), scope("text", 1)],
            Vec::new(),
        )
        .unwrap();
    daemon.publish(vec![1]).unwrap();

    let mut w0 = epoch_worker(&server.socket, scope("text", 0), 1, claim);
    w0.reserve(GPU, 2000, Some(500), vec![(StorageTag::Process, 100)])
        .unwrap();

    // w0 enters the exclusive window on GPU.
    w0.window_begin(GPU).unwrap();

    // w1 asks to enter the same GPU's window concurrently and must wait until w0 exits.
    let socket = server.socket.clone();
    let entered = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let entered_flag = std::sync::Arc::clone(&entered);
    let w1_thread = std::thread::spawn(move || {
        let mut w1 = epoch_worker(&socket, scope("text", 1), 1, claim);
        w1.window_begin(GPU).unwrap();
        entered_flag.store(true, std::sync::atomic::Ordering::SeqCst);
        let usage = w1.window_end(GPU, 2000, StorageTag::Process, 50).unwrap();
        (w1, usage)
    });

    std::thread::sleep(std::time::Duration::from_millis(50));
    assert!(
        !entered.load(std::sync::atomic::Ordering::SeqCst),
        "second caller must wait while first holds the GPU device window"
    );

    // w0 exits settling 600 bytes (100 past soft limit 500): unconditionally accepted and reported
    // in `Quota` as 600 bytes (500 booked + 100 exact overrun).
    let usage0 = w0.window_end(GPU, 2000, StorageTag::Process, 600).unwrap();
    assert_eq!(usage0.quotas[0].usage(), 600);

    // w1 is promoted immediately after w0 exits.
    let (_w1, usage1) = w1_thread.join().unwrap();
    assert!(entered.load(std::sync::atomic::Ordering::SeqCst));
    assert_eq!(usage1.quotas[0].usage(), 650);

    // Once w0 shrinks to 200, w1's 50-byte overrun is absorbed cleanly into DeviceStorage.
    w0.reserve(GPU, 2000, Some(500), vec![(StorageTag::Process, 200)])
        .unwrap();
    assert_eq!(quota_of(&mut daemon).usage(), 250);
}

/// One quota as [`every_quota`] states it: its deployment, GPU, limit and entries.
type Stated = (Option<String>, [u8; 16], Option<u64>, String);

/// Every quota the server states, of every deployment and GPU, as an operator reads them, in a
/// fixed order.
fn every_quota(operator: &mut Client) -> Vec<Stated> {
    let mut quotas: Vec<_> = operator
        .usage(Vec::new())
        .unwrap()
        .quotas
        .into_iter()
        .map(|quota| {
            (
                quota.deployment.clone(),
                quota.gpu,
                quota.limit,
                format!("{:?}", quota.reservations),
            )
        })
        .collect();
    quotas.sort();
    quotas
}

/// The quotas the server states as storages are created, mapped by a successor epoch, put,
/// released and retired equal the quotas a successor of the server counts afresh from the ledger
/// it takes over: what the server keeps as the ledger changes is what a count of every storage
/// states.
#[test]
fn quotas_kept_through_changes_equal_a_count_afresh() {
    use crate::server::stand_in_program;

    let mut server = with_stand_in();
    let mut operator = Client::connect(&server.socket, Role::Operator).unwrap();
    // The quotas the server kept, checked against those its successor counts afresh.
    fn checked(server: &mut Running, operator: &mut Client, stage: &str) -> Vec<Stated> {
        let kept = every_quota(operator);
        server.hand_over(Some(stand_in_program()));
        assert_eq!(kept, every_quota(operator), "{stage}");
        kept
    }

    let mut head = head(&server.socket);
    let claim = head
        .claim(Claimant::Head, 1, vec![scope("text", 0)], Vec::new())
        .unwrap();
    head.publish(vec![1]).unwrap();

    // Epoch 1 publishes weights, a KV cache segment and a buffer, and holds an allocation it has
    // not put, which counts under its scope and epoch at the size the stand-in made it.
    let mut first = epoch_worker(&server.socket, scope("text", 0), 1, claim);
    first
        .reserve(GPU, 1000, Some(900), vec![(StorageTag::Process, 100)])
        .unwrap();
    let storages = [memfd(&[1; 4]), memfd(&[2; 4]), memfd(&[3; 4])];
    publish(
        &mut first,
        vec![
            tensor(key(1), "weights", 0, 0, Sharing::Shared),
            tensor(key(2), "values#0/0", 1, 0, Sharing::Private),
            tensor(key(3), "buffer", 2, 0, Sharing::Private),
        ],
        &[
            (device(200, None), storages[0].as_fd()),
            (device(50, segment(1, 0)), storages[1].as_fd()),
            (device(20, None), storages[2].as_fd()),
        ],
    )
    .unwrap();
    let (unput, _, _) = first.allocate(device(3, None).location, 3, None).unwrap();
    let created = checked(&mut server, &mut operator, "created");
    assert!(!created.is_empty());

    // Epoch 2 maps the weights and the segment, which its epoch then holds with epoch 1's, and
    // publishes a segment of its own; epoch 1 puts its allocation.
    head.claim(Claimant::Head, 2, vec![scope("text", 0)], Vec::new())
        .unwrap();
    let mut second = epoch_worker(&server.socket, scope("text", 0), 2, claim);
    second.get(vec![key(1)], Mode::Read, Vec::new()).unwrap();
    second.get(vec![key(2)], Mode::Standby, Vec::new()).unwrap();
    let own = memfd(&[4; 4]);
    publish(
        &mut second,
        vec![tensor(key(4), "values#0/1", 0, 0, Sharing::Private)],
        &[(device(30, segment(2, 0)), own.as_fd())],
    )
    .unwrap();
    first
        .put(
            vec![unput],
            vec![tensor(key(5), "scratch", 0, 0, Sharing::Private)],
        )
        .unwrap();
    let mapped = checked(&mut server, &mut operator, "mapped by the successor");
    assert_ne!(mapped, created);

    // Epoch 2 holds an allocation of its own when the commit ends epoch 1: its processes end
    // and the claim retires it, which releases what only it retained and leaves epoch 2 the
    // segment and the weights.
    second.allocate(device(4, None).location, 4, None).unwrap();
    first
        .reserve(GPU, 1000, Some(900), vec![(StorageTag::Process, 0)])
        .unwrap();
    first.close().unwrap();
    head.claim(Claimant::Head, 2, vec![scope("text", 0)], vec![1])
        .unwrap();
    let committed = checked(&mut server, &mut operator, "committed");
    assert_ne!(committed, mapped);

    // Epoch 2's process ends with its allocation not put.
    second.close().unwrap();
    let ended = checked(&mut server, &mut operator, "the successor's process ended");
    assert_ne!(ended, committed);
}

/// `StorageTag::Sanitizer` lies outside its deployment's quota while counting against the GPU's calibrated
/// whole-device room, which spans deployments and survives a handover.
#[test]
fn calibrated_gpu_room_counts_shadow_outside_quota_and_survives_handover() {
    use crate::server::{stand_in_program, with_stand_in_configured};

    let mut server = with_stand_in_configured(|server| {
        server.calibrate_gpu(GPU, 200).unwrap();
    });

    // Deployment "serving" fills its 120-byte quota and also holds 60 bytes of `StorageTag::Sanitizer`
    // outside that quota: 120 inside quota, 180 on the calibrated 200-byte GPU.
    let mut head = head(&server.socket);
    let claim = head
        .claim(Claimant::Head, 1, vec![scope("text", 0)], Vec::new())
        .unwrap();
    head.publish(vec![1]).unwrap();
    let mut worker = epoch_worker(&server.socket, scope("text", 0), 1, claim);
    worker
        .reserve(
            GPU,
            1000,
            Some(120),
            vec![(StorageTag::Process, 120), (StorageTag::Sanitizer, 60)],
        )
        .unwrap();

    let quota = quota_of(&mut head);
    assert_eq!(quota.limit, Some(120));
    assert_eq!(quota.usage(), 120);
    assert_eq!(reserved(&quota, StorageTag::Sanitizer, &[1]), 60);

    // Raising `StorageTag::Sanitizer` past the 200-byte GPU room (120 + 90 = 210 > 200) is refused with
    // `ErrorKind::Quota`, leaving the 60-byte reservation intact.
    let refused = worker.reserve(
        GPU,
        1000,
        Some(120),
        vec![(StorageTag::Process, 120), (StorageTag::Sanitizer, 90)],
    );
    assert_eq!(server_error(refused), ErrorKind::Quota);
    assert_eq!(
        reserved(&quota_of(&mut head), StorageTag::Sanitizer, &[1]),
        60
    );

    // A second deployment on the same GPU has no quota limit of its own, yet is bounded by the
    // remaining 20 bytes of the GPU's 200-byte room.
    let mut other_head = Client::connect(
        &server.socket,
        Role::Head {
            deployment: "other".to_owned(),
            epoch: 0,
            generation: 0,
            claim: None,
        },
    )
    .unwrap();
    let other_scope = Scope {
        deployment: "other".into(),
        group: "text".into(),
        rank: 0,
    };
    let other_claim = other_head
        .claim(Claimant::Head, 1, vec![other_scope.clone()], Vec::new())
        .unwrap();
    let mut other_worker = Client::connect(
        &server.socket,
        Role::Worker {
            scope: other_scope,
            generation: 1,
            claim: other_claim,
            epoch: 1,
        },
    )
    .unwrap();
    assert_eq!(
        server_error(other_worker.allocate(device(30, None).location, 30, None)),
        ErrorKind::Quota
    );

    // After a handover, the calibrated 200-byte room still holds: 30 bytes is still refused, while
    // 20 bytes fits.
    server.hand_over(Some(stand_in_program()));
    assert_eq!(
        server_error(other_worker.allocate(device(30, None).location, 30, None)),
        ErrorKind::Quota
    );
    other_worker
        .allocate(device(20, None).location, 20, None)
        .unwrap();
}

/// Regression for `#334`: a single-epoch `Allocate(CacheSegment)` with zero shortfall arriving
/// while another process holds a GPU's device measurement window must queue FIFO inside the
/// unified `ReclaimQueue` (never spuriously refused with `ErrorKind::Quota`) and succeed once
/// the window exits or the window holder disconnects.
#[test]
fn zero_shortfall_single_epoch_allocate_queues_behind_window_and_wakes_on_exit() {
    let server = with_stand_in();
    let mut daemon = head(&server.socket);
    let claim = daemon
        .claim(
            Claimant::Head,
            1,
            vec![scope("text", 0), scope("text", 1)],
            Vec::new(),
        )
        .unwrap();
    daemon.publish(vec![1]).unwrap();

    // Single epoch 1, generous 1000-byte limit; no other epoch holds memory on GPU.
    let mut holder = epoch_worker(&server.socket, scope("text", 0), 1, claim);
    holder
        .reserve(GPU, 2000, Some(1000), vec![(StorageTag::Process, 100)])
        .unwrap();
    holder.window_begin(GPU).unwrap();

    // Another worker in the SAME single epoch submits a zero-shortfall `Allocate(CacheSegment)`
    // while the measurement window is held.
    let socket = server.socket.clone();
    let alloc_done = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let done_flag = std::sync::Arc::clone(&alloc_done);
    let alloc_thread = std::thread::spawn(move || {
        let mut w1 = epoch_worker(&socket, scope("text", 1), 1, claim);
        let res = w1.allocate(device(64, None).location, 64, segment(1, 0));
        done_flag.store(true, std::sync::atomic::Ordering::SeqCst);
        res
    });

    std::thread::sleep(std::time::Duration::from_millis(50));
    assert!(
        !alloc_done.load(std::sync::atomic::Ordering::SeqCst),
        "zero-shortfall allocate must wait behind active measurement window"
    );

    // Exiting the measurement window immediately wakes and grants the queued allocation.
    holder
        .window_end(GPU, 2000, StorageTag::Process, 120)
        .unwrap();
    let (storage_id, record, _fd) = alloc_thread.join().unwrap().unwrap();
    assert!(storage_id > 0 || record.bytes >= 64);
    assert_eq!(record.segment, segment(1, 0));

    // Also verify wakeup when the window holder disconnects mid-window.
    holder.window_begin(GPU).unwrap();
    let socket2 = server.socket.clone();
    let alloc_thread2 = std::thread::spawn(move || {
        let mut w1 = epoch_worker(&socket2, scope("text", 1), 1, claim);
        w1.allocate(device(64, None).location, 64, segment(1, 1))
    });
    std::thread::sleep(std::time::Duration::from_millis(50));
    drop(holder);
    let (_sid2, record2, _fd2) = alloc_thread2.join().unwrap().unwrap();
    assert_eq!(record2.segment, segment(1, 1));
}

/// Physical driver-measured overruns recorded via `WindowEnd` share `ReclaimQueue`'s single
/// standing demand table: if the target predecessor engine head is disconnected when the overrun
/// happens, the demand stays in state and is immediately delivered as `Event::Reclaim` when a
/// relaunched engine head connects, then lifted with `Event::LiftReclaim` once absorbed.
#[test]
fn overrun_demand_survives_predecessor_disconnect_and_lifts_on_absorb() {
    let server = with_stand_in();
    let mut daemon = head(&server.socket);
    let claim = daemon
        .claim(Claimant::Head, 1, vec![scope("text", 0)], Vec::new())
        .unwrap();
    daemon.publish(vec![1]).unwrap();

    // Epoch 1 engine head connects (marking epoch 1 reclaimable), its worker reserves 400 bytes,
    // and then the engine head disconnects (simulating predecessor restart).
    let head_e1 = Client::connect(
        &server.socket,
        Role::Head {
            deployment: "model".to_owned(),
            epoch: 1,
            generation: 1,
            claim: Some(claim),
        },
    )
    .unwrap();
    let mut w1 = epoch_worker(&server.socket, scope("text", 0), 1, claim);
    w1.reserve(GPU, 2000, Some(600), vec![(StorageTag::Process, 400)])
        .unwrap();
    drop(head_e1);

    // Epoch 2 worker enters a window and settles 350 bytes (total 750 > limit 600 -> 150 overrun).
    let claim2 = daemon
        .claim(Claimant::Head, 2, vec![scope("text", 1)], Vec::new())
        .unwrap();
    let mut w2 = epoch_worker(&server.socket, scope("text", 1), 2, claim2);
    w2.window_begin(GPU).unwrap();
    let settled = w2.window_end(GPU, 2000, StorageTag::Process, 350).unwrap();
    assert_eq!(settled.quotas[0].usage(), 750);

    // A relaunched engine head for epoch 1 connects: ReclaimQueue must immediately re-deliver the
    // standing 150-byte overrun reclaim demand.
    let mut relaunched_e1 = Client::connect(
        &server.socket,
        Role::Head {
            deployment: "model".to_owned(),
            epoch: 1,
            generation: 2,
            claim: Some(claim2),
        },
    )
    .unwrap();
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    let event = match relaunched_e1.wait_next_event(None, Some(deadline)).unwrap() {
        ::storage::client::Wait::Done((ev, _)) => ev,
        other => panic!("expected Event::Reclaim on relaunched predecessor head, got {other:?}"),
    };
    assert_eq!(
        event,
        ::storage::protocol::Event::Reclaim {
            gpu: GPU,
            bytes: 150,
        }
    );

    // Once epoch 1 frees 200 bytes (400 -> 200), total becomes 550 <= 600: the 150-byte overrun
    // absorbs cleanly into DeviceStorage and ReclaimQueue emits `Event::LiftReclaim`.
    w1.reserve(GPU, 2000, Some(600), vec![(StorageTag::Process, 200)])
        .unwrap();
    assert_eq!(quota_of(&mut daemon).usage(), 550);
    let lift = match relaunched_e1.wait_next_event(None, Some(deadline)).unwrap() {
        ::storage::client::Wait::Done((ev, _)) => ev,
        other => panic!("expected Event::LiftReclaim after overrun absorbed, got {other:?}"),
    };
    assert_eq!(lift, ::storage::protocol::Event::LiftReclaim { gpu: GPU });
}

/// `Client::allocate_batch` (protocol v53) admits or refuses the combined batch atomically
/// through `DeviceStorage`: an observed-size rounding overflow rolls back every storage in the
/// batch without leaking quota, a fitting batch grants all storages with matching descriptors in
/// one round-trip, and calibrated GPU room is enforced across the combined batch.
#[test]
fn allocate_batch_is_atomic_under_quota_device_room_and_rounding() {
    use crate::server::with_stand_in_configured;

    let server = with_stand_in_configured(|server| {
        server.calibrate_gpu(GPU, 40).unwrap();
    });
    let mut head = head(&server.socket);
    let claim = head
        .claim(Claimant::Head, 1, vec![scope("text", 0)], Vec::new())
        .unwrap();
    head.publish(vec![1]).unwrap();
    let mut worker = epoch_worker(&server.socket, scope("text", 0), 1, claim);
    let gpu = ::storage::Location::Device { gpu: GPU };

    // Set deployment quota limit to 25 bytes (stand-in granularity is 10 bytes).
    worker
        .reserve(GPU, 1000, Some(25), vec![(StorageTag::Process, 5)])
        .unwrap();

    // Asked sum 12 + 12 = 24 + 5 = 29 > 25: refused atomically before Transfer Server runs.
    let err = worker.allocate_batch(gpu, vec![12, 12]);
    assert_eq!(server_error(err), ErrorKind::Quota);
    assert_eq!(quota_of(&mut head).usage(), 5);

    // Asked sum 6 + 6 + 6 = 18 + 5 = 23 <= 25 fits at ask time, but stand-in rounds each to 10
    // bytes (observed sum 30 + 5 = 35 > 25): `DeviceStorage::do_allocated_batch` rolls back all
    // three storages atomically and leaves quota usage at 5.
    let err = worker.allocate_batch(gpu, vec![6, 6, 6]);
    assert_eq!(server_error(err), ErrorKind::Quota);
    assert_eq!(quota_of(&mut head).usage(), 5);

    // Asked sum 6 + 6 = 12 rounds to 10 + 10 = 20 (+ 5 = 25 <= 25): succeeds atomically in one
    // round-trip with both descriptors, and both can be published in one `put`.
    let batch = worker.allocate_batch(gpu, vec![6, 6]).unwrap();
    assert_eq!(batch.len(), 2);
    assert_eq!(batch[0].1.bytes, 10);
    assert_eq!(batch[1].1.bytes, 10);
    assert_eq!(quota_of(&mut head).usage(), 25);

    let storage_ids = vec![batch[0].0, batch[1].0];
    worker
        .put(
            storage_ids,
            vec![
                tensor(key(50), "w0", 0, 0, Sharing::Shared),
                tensor(key(51), "w1", 1, 0, Sharing::Shared),
            ],
        )
        .unwrap();
    assert_eq!(quota_of(&mut head).usage(), 25);

    // Raise quota limit to 50 while calibrated GPU room stays 40: batch [10, 10] (25 + 20 = 45 >
    // 40) is refused atomically with `Quota` (DeviceExceeded), while batch [6] (25 + 10 = 35 <= 40)
    // succeeds.
    worker
        .reserve(GPU, 1000, Some(50), vec![(StorageTag::Process, 5)])
        .unwrap();
    let err = worker.allocate_batch(gpu, vec![10, 10]);
    assert_eq!(server_error(err), ErrorKind::Quota);
    assert_eq!(quota_of(&mut head).usage(), 25);

    let extra = worker.allocate_batch(gpu, vec![6]).unwrap();
    assert_eq!(extra.len(), 1);
    assert_eq!(extra[0].1.bytes, 10);
    assert_eq!(quota_of(&mut head).usage(), 35);
}

/// Tensors published in batch-allocated device storages survive an in-place server handover.
#[test]
fn allocate_batch_survives_server_handover() {
    use crate::server::{stand_in_program, with_stand_in};

    let mut server = with_stand_in();
    let mut head = head(&server.socket);
    let claim = head
        .claim(Claimant::Head, 1, vec![scope("text", 0)], Vec::new())
        .unwrap();
    head.publish(vec![1]).unwrap();
    let mut worker = epoch_worker(&server.socket, scope("text", 0), 1, claim);
    let gpu = ::storage::Location::Device { gpu: GPU };

    let batch = worker.allocate_batch(gpu, vec![6, 6]).unwrap();
    worker
        .put(
            vec![batch[0].0, batch[1].0],
            vec![
                tensor(key(52), "w0", 0, 0, Sharing::Shared),
                tensor(key(53), "w1", 1, 0, Sharing::Shared),
            ],
        )
        .unwrap();
    assert_eq!(quota_of(&mut head).usage(), 20);

    server.hand_over(Some(stand_in_program()));
    assert_eq!(quota_of(&mut head).usage(), 20);
    let (got, fds) = worker
        .get(vec![key(52), key(53)], Mode::Read, vec![gpu])
        .unwrap();
    assert_eq!(got.tensors.len(), 2);
    assert_eq!(fds.len(), 2);
}
