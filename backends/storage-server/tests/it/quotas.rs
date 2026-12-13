//! GPU quota accounting, weight-only retention, offload refusals, standby promotion, and
//! cross-deployment isolation tests against the Storage Server.

use std::os::fd::AsFd;

use ::storage::protocol::{ErrorKind, StorageTag};
use ::storage::{Claimant, Client, Error, Mode, Role, Scope, Sharing};

use crate::server::{
    GPU, Running, contents, device, epoch_worker, head, host, key, memfd, publish, quota_of,
    reserved, scope, server_error, tensor, with_stand_in, worker,
};

/// Connects the head of an engine epoch that speaks version 59 as `role`: a demand on its epoch
/// is asked of it with a reclaim pass (`Event::Reclaim`), as during the rolling update to builds
/// of version 63, whose leaving epochs state release plans instead (`plans.rs`).
fn pass_head(socket: &std::path::Path, role: Role) -> ::storage::Result<Client> {
    Client::connect_speaking(socket, role, service::Versions::new(59, 59))
}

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
    let mut other_head = pass_head(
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
/// blocking the server, sends `Event::Reclaim` to the predecessor engine head, grants FIFO once
/// memory frees, emits `Event::LiftReclaim`, and refuses cleanly on `Reclaimed(exhausted = true)`
/// or `ExpirePending`.
#[test]
fn pending_allocation_triggers_reclaim_and_lifts_on_resolve() {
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
    let mut pred_head = pass_head(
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

    // Target epoch 2 requests 400 bytes (shortfall = 200): epoch 1's head can release them, so
    // epoch 2 queues cleanly.
    let socket = server.socket.clone();
    let target_thread = std::thread::spawn(move || {
        let mut target_worker = epoch_worker(&socket, scope("text", 0), 2, claim);
        let usage = target_worker
            .reserve(GPU, 2000, Some(1000), vec![(StorageTag::Private, 400)])
            .unwrap();
        (target_worker, usage)
    });

    // The standing demand delivers `Event::Reclaim { gpu: GPU, bytes: 200 }` to the predecessor
    // head while the main loop keeps answering (daemon `usage` answers immediately).
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    let reclaim_event = match pred_head.wait_next_event(None, Some(deadline)).unwrap() {
        ::storage::client::Wait::Done((event, _)) => event,
        other => panic!("expected Event::Reclaim on the predecessor head, got {other:?}"),
    };
    let _ = quota_of(&mut daemon);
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
    let lift_event = match pred_head.wait_next_event(None, Some(deadline)).unwrap() {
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
    let ev2 = match pred_head.wait_next_event(None, Some(deadline)).unwrap() {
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
    pred_head.reclaimed(GPU, true).unwrap();
    assert_eq!(server_error(target2.join().unwrap()), ErrorKind::Quota);
    let lift2 = match pred_head.wait_next_event(None, Some(deadline)).unwrap() {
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
    let _ = pred_head.wait_next_event(None, Some(deadline)).unwrap();
    assert_eq!(daemon.expire_pending("model".to_owned(), 2).unwrap(), 1);
    assert_eq!(server_error(target3.join().unwrap()), ErrorKind::Quota);
    let lift3 = match pred_head.wait_next_event(None, Some(deadline)).unwrap() {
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
    let mut other_head = pass_head(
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

/// 同一纪元的启动扩容在测量期间保留原始申请。窗口关闭后，该申请可用完剩余的配额。
#[test]
fn startup_cache_batch_fills_the_quota_when_measurement_ends() {
    use std::time::Instant;

    use ::storage::client::Wait;
    use ::storage::protocol::{Request, Response};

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

    let mut holder = epoch_worker(&server.socket, scope("text", 0), 1, claim);
    let mut growing = epoch_worker(&server.socket, scope("text", 1), 1, claim);
    let process = 120;
    let bytes = 440;
    let limit = process + 2 * bytes;
    holder
        .reserve(GPU, 2000, Some(limit), vec![(StorageTag::Process, process)])
        .unwrap();
    holder.window_begin(GPU).unwrap();

    let segments = vec![segment(1, 0), segment(1, 1)];
    let request = growing
        .submit(
            &Request::AllocateBatch {
                location: device(bytes, None).location,
                sizes: vec![bytes; segments.len()],
                segments: segments.clone(),
            },
            &[],
        )
        .unwrap();

    // 同一连接的用量查询返回时，服务器已收到扩容申请。申请仍在等待，不能提前占用空间。
    assert_eq!(quota_of(&mut growing).usage(), process);
    assert!(matches!(
        growing
            .wait_response(request, None, Some(Instant::now()))
            .unwrap(),
        Wait::TimedOut
    ));
    holder
        .window_end(GPU, 2000, StorageTag::Process, process)
        .unwrap();

    let deadline = Instant::now() + crate::PATIENCE;
    let Wait::Done((Response::AllocatedBatch { storages }, descriptors)) = growing
        .wait_response(request, None, Some(deadline))
        .unwrap()
    else {
        panic!("the pending cache batch did not complete on window exit");
    };
    assert_eq!(descriptors.len(), segments.len());
    assert_eq!(
        storages
            .iter()
            .map(|(_, record)| record.segment)
            .collect::<Vec<_>>(),
        segments
    );
    assert_eq!(quota_of(&mut growing).usage(), limit);
}

/// Physical driver-measured overruns recorded via `WindowEnd` share `ReclaimQueue`'s single
/// standing demand table: the predecessor engine head is told the overrun as an `Event::Reclaim`,
/// and the demand is lifted with `Event::LiftReclaim` once the overrun is absorbed.
#[test]
fn overrun_demand_reaches_the_predecessor_head_and_lifts_on_absorb() {
    let server = with_stand_in();
    let mut daemon = head(&server.socket);
    let claim = daemon
        .claim(Claimant::Head, 1, vec![scope("text", 0)], Vec::new())
        .unwrap();
    daemon.publish(vec![1]).unwrap();

    // Epoch 1 engine head connects (marking epoch 1 reclaimable) and its worker reserves 400
    // bytes.
    let mut head_e1 = pass_head(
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

    // Epoch 2 worker enters a window and settles 350 bytes (total 750 > limit 600 -> 150 overrun).
    let claim2 = daemon
        .claim(Claimant::Head, 2, vec![scope("text", 1)], Vec::new())
        .unwrap();
    let mut w2 = epoch_worker(&server.socket, scope("text", 1), 2, claim2);
    w2.window_begin(GPU).unwrap();
    let settled = w2.window_end(GPU, 2000, StorageTag::Process, 350).unwrap();
    assert_eq!(settled.quotas[0].usage(), 750);

    // The epoch 1 head is told the 150-byte overrun.
    assert_eq!(next_reclaim(&mut head_e1), 150);

    // Once epoch 1 frees 200 bytes (400 -> 200), total becomes 550 <= 600: the 150-byte overrun
    // absorbs cleanly into DeviceStorage and ReclaimQueue emits `Event::LiftReclaim`.
    w1.reserve(GPU, 2000, Some(600), vec![(StorageTag::Process, 200)])
        .unwrap();
    assert_eq!(quota_of(&mut daemon).usage(), 550);
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    let lift = match head_e1.wait_next_event(None, Some(deadline)).unwrap() {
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

    // Asked sum 6 + 6 + 6 rounds to 10 + 10 + 10 = 30 (+ 5 = 35 > 25): refused atomically
    // without leaking quota usage (stays at 5).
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

/// Regression test: a predecessor epoch currently targeted by an active switch reclaim must get an
/// immediate `ErrorKind::Quota` refusal on opportunistic KV segment growth (`segment.is_some()`)
/// rather than suspending behind the waiting successor and self-deadlocking its serial loop.
#[test]
fn kv_segment_growth_during_active_reclaim_fails_immediately_without_deadlock() {
    let server = with_stand_in();
    let mut daemon = head(&server.socket);
    let claim = daemon
        .claim(Claimant::Head, 1, vec![scope("text", 0)], Vec::new())
        .unwrap();
    daemon.publish(vec![1]).unwrap();
    daemon
        .claim(Claimant::Head, 2, vec![scope("text", 0)], Vec::new())
        .unwrap();

    let mut pred_head = pass_head(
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

    // Target epoch 2 requests 400 bytes -> suspends on `ReclaimQueue` and sends `Event::Reclaim`
    // to predecessor epoch 1.
    let socket = server.socket.clone();
    let target_thread = std::thread::spawn(move || {
        let mut target_worker = epoch_worker(&socket, scope("text", 0), 2, claim);
        target_worker
            .reserve(GPU, 2000, Some(1000), vec![(StorageTag::Private, 400)])
            .unwrap();
        target_worker
    });

    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    match pred_head.wait_next_event(None, Some(deadline)).unwrap() {
        ::storage::client::Wait::Done((::storage::protocol::Event::Reclaim { gpu, bytes }, _)) => {
            assert_eq!(gpu, GPU);
            assert_eq!(bytes, 200);
        }
        other => panic!("expected Event::Reclaim on predecessor head, got {other:?}"),
    }

    // While epoch 2 is pending reclaim from epoch 1, an opportunistic KV segment allocation from
    // epoch 1 MUST return `ErrorKind::Quota` immediately (not block for the 30s reclaim deadline).
    let started = std::time::Instant::now();
    let result = pred_worker.allocate(
        ::storage::protocol::Location::Device { gpu: GPU },
        64,
        Some(::storage::protocol::Segment {
            epoch: 1,
            ordinal: 1,
        }),
    );
    assert!(
        started.elapsed() < std::time::Duration::from_secs(2),
        "KV segment growth during active reclaim blocked for {:?}",
        started.elapsed()
    );
    assert_eq!(server_error(result), ErrorKind::Quota);

    // Predecessor frees 300 bytes and reports `Reclaimed` -> epoch 2 completes cleanly.
    pred_worker
        .reserve(GPU, 2000, Some(1000), vec![(StorageTag::Private, 500)])
        .unwrap();
    pred_head.reclaimed(GPU, false).unwrap();
    let _target_worker = target_thread.join().unwrap();
}

/// Regression test: when partial reclaim leaves a queued admission still short of its target (for
/// example after a partial release or concurrent `TransferContext` reservation), Storage Server
/// immediately re-emits `Event::Reclaim` with the exact remaining shortfall instead of stalling
/// until the 30s reclaim deadline.
#[test]
fn partial_reclaim_renotifies_exact_remaining_shortfall() {
    let server = with_stand_in();
    let mut daemon = head(&server.socket);
    let claim = daemon
        .claim(Claimant::Head, 1, vec![scope("text", 0)], Vec::new())
        .unwrap();
    daemon.publish(vec![1]).unwrap();
    daemon
        .claim(Claimant::Head, 2, vec![scope("text", 0)], Vec::new())
        .unwrap();

    let mut pred_head = pass_head(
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
        .reserve(GPU, 2000, Some(1000), vec![(StorageTag::Private, 900)])
        .unwrap();

    // Target epoch 2 requests 500 bytes -> shortfall = 400 bytes.
    let socket = server.socket.clone();
    let target_thread = std::thread::spawn(move || {
        let mut target_worker = epoch_worker(&socket, scope("text", 0), 2, claim);
        target_worker
            .reserve(GPU, 2000, Some(1000), vec![(StorageTag::Private, 500)])
            .unwrap();
        target_worker
    });

    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    match pred_head.wait_next_event(None, Some(deadline)).unwrap() {
        ::storage::client::Wait::Done((::storage::protocol::Event::Reclaim { gpu, bytes }, _)) => {
            assert_eq!(gpu, GPU);
            assert_eq!(bytes, 400);
        }
        other => panic!("expected initial Event::Reclaim(400), got {other:?}"),
    }

    // Predecessor frees only 150 bytes (900 -> 750) -> 250 bytes still short. Storage Server must
    // re-emit `Event::Reclaim` with exact remaining shortfall `250`.
    pred_worker
        .reserve(GPU, 2000, Some(1000), vec![(StorageTag::Private, 750)])
        .unwrap();
    pred_head.reclaimed(GPU, false).unwrap();

    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    match pred_head.wait_next_event(None, Some(deadline)).unwrap() {
        ::storage::client::Wait::Done((::storage::protocol::Event::Reclaim { gpu, bytes }, _)) => {
            assert_eq!(gpu, GPU);
            assert_eq!(bytes, 250);
        }
        other => panic!("expected re-notified Event::Reclaim(250), got {other:?}"),
    }

    // Predecessor frees the remaining 250 bytes (750 -> 500) -> epoch 2 completes cleanly.
    pred_worker
        .reserve(GPU, 2000, Some(1000), vec![(StorageTag::Private, 500)])
        .unwrap();
    pred_head.reclaimed(GPU, false).unwrap();
    let _target_worker = target_thread.join().unwrap();
}

/// The next Reclaim event `head` receives, failing the test on anything else.
fn next_reclaim(head: &mut Client) -> u64 {
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    match head.wait_next_event(None, Some(deadline)).unwrap() {
        ::storage::client::Wait::Done((::storage::protocol::Event::Reclaim { gpu, bytes }, _)) => {
            assert_eq!(gpu, GPU);
            bytes
        }
        other => panic!("expected Event::Reclaim, got {other:?}"),
    }
}

/// A transfer context that a successor's own transfer session pins, and that overruns the
/// quota beside the successor's waiting reservation, is no release the reservation can wait
/// for: the session ends only after the predecessor retires. The predecessor is told the
/// reservation's whole current gap, its ledger shortfall plus the overrun, both when the
/// overrun appears and after the overrun took the bytes the predecessor released; the
/// reservation completes once the predecessor frees that gap.
#[test]
fn overrun_beside_a_waiting_reservation_names_the_whole_gap_to_the_predecessor() {
    use ::storage::protocol::{
        ContextBytes, Link, LinkBandwidth, LinkEnd, Request as ServerRequest,
    };

    let (server, mut transfer, _transfer_keepalive, _handoff_dir) =
        crate::server::with_transfer_client();
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    let measured = transfer
        .submit(
            &ServerRequest::Measured {
                bandwidths: ::storage::protocol::Bandwidths {
                    links: vec![LinkBandwidth {
                        link: Link {
                            source: LinkEnd::Host,
                            destination: LinkEnd::Host,
                        },
                        bytes_per_second: 1 << 30,
                    }],
                    ..::storage::protocol::Bandwidths::default()
                },
                contexts: vec![ContextBytes {
                    gpu: GPU,
                    bytes: 300,
                }],
                platform: None,
                granularities: vec![(GPU, 1)],
            },
            &[],
        )
        .unwrap();
    transfer
        .wait_response(measured, None, Some(deadline))
        .unwrap();

    let mut daemon = head(&server.socket);
    let claim = daemon
        .claim(Claimant::Head, 1, vec![scope("text", 0)], Vec::new())
        .unwrap();
    daemon.publish(vec![1]).unwrap();
    daemon
        .claim(Claimant::Head, 2, vec![scope("text", 0)], Vec::new())
        .unwrap();

    let mut pred_head = pass_head(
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
        .reserve(GPU, 2000, Some(1000), vec![(StorageTag::Private, 900)])
        .unwrap();

    // The successor's head holds a transfer session on the GPU, as an epoch update's target
    // does from its start until its predecessor retires.
    let mut succ_head = Client::connect(
        &server.socket,
        Role::Head {
            deployment: "model".to_owned(),
            epoch: 2,
            generation: 2,
            claim: Some(claim),
        },
    )
    .unwrap();
    succ_head.open_session(vec![GPU]).unwrap();

    // The successor reserves 500 bytes of the 1000-byte quota the predecessor fills to 900:
    // its shortfall is 400 bytes.
    let socket = server.socket.clone();
    let succ_thread = std::thread::spawn(move || {
        let mut succ_worker = epoch_worker(&socket, scope("text", 0), 2, claim);
        succ_worker
            .reserve(GPU, 2000, Some(1000), vec![(StorageTag::Private, 500)])
            .unwrap();
        succ_worker
    });
    assert_eq!(next_reclaim(&mut pred_head), 400);

    // The session's context settles 300 bytes while only 100 are left in the quota: the
    // remaining 200 bytes stand as an overrun, and the reservation's gap becomes 500 bytes of
    // ledger shortfall plus the 200-byte overrun.
    transfer.window_begin(GPU).unwrap();
    transfer
        .window_end(GPU, 2000, StorageTag::TransferContext, 300)
        .unwrap();
    assert_eq!(next_reclaim(&mut pred_head), 700);

    // The predecessor releases 150 bytes and reports its pass: the overrun absorbs them and
    // drops to 50 bytes, so the gap is still 500 bytes of ledger shortfall plus the overrun.
    pred_worker
        .reserve(GPU, 2000, Some(1000), vec![(StorageTag::Private, 750)])
        .unwrap();
    pred_head.reclaimed(GPU, false).unwrap();
    let mut asked = next_reclaim(&mut pred_head);
    while asked != 550 {
        assert!(asked < 550, "the predecessor was asked for {asked} bytes");
        asked = next_reclaim(&mut pred_head);
    }

    // Releasing those 550 bytes absorbs the overrun and admits the reservation.
    pred_worker
        .reserve(GPU, 2000, Some(1000), vec![(StorageTag::Private, 200)])
        .unwrap();
    pred_head.reclaimed(GPU, false).unwrap();
    let _succ_worker = succ_thread.join().unwrap();
}

/// A reclaim command reaches an epoch only through a connected engine head, so no request
/// waits for the release of an epoch whose engine stopped while its epoch has not retired: a
/// reservation only that epoch could serve is refused at once with the quota it would exceed,
/// and a reservation already waiting on an epoch is answered the same way once the epoch's
/// last head disconnects.
#[test]
fn a_request_never_waits_for_an_epoch_without_a_connected_head() {
    let server = with_stand_in();
    let mut daemon = head(&server.socket);
    let claim = daemon
        .claim(Claimant::Head, 1, vec![scope("text", 0)], Vec::new())
        .unwrap();
    daemon.publish(vec![1]).unwrap();
    daemon
        .claim(Claimant::Head, 2, vec![scope("text", 0)], Vec::new())
        .unwrap();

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

    // The predecessor's engine stops without its epoch retiring: its worker keeps 800 bytes of
    // the 1000-byte quota, and no head of epoch 1 remains to carry out a reclaim command.
    drop(pred_head);

    // Epoch 2 reserves 400 bytes, 200 more than the quota leaves. Only epoch 1 could release
    // them, so the reservation is refused at once instead of waiting.
    let mut target_worker = epoch_worker(&server.socket, scope("text", 0), 2, claim);
    assert_eq!(
        server_error(target_worker.reserve(
            GPU,
            2000,
            Some(1000),
            vec![(StorageTag::Private, 400)]
        )),
        ErrorKind::Quota
    );

    // A head of epoch 1 connects again, and a reservation of epoch 2 waits on it: the head is
    // told the 200-byte shortfall.
    let mut relaunched_head = pass_head(
        &server.socket,
        Role::Head {
            deployment: "model".to_owned(),
            epoch: 1,
            generation: 1,
            claim: Some(claim),
        },
    )
    .unwrap();
    let socket = server.socket.clone();
    let waiting = std::thread::spawn(move || {
        let mut worker = epoch_worker(&socket, scope("text", 0), 2, claim);
        worker.reserve(GPU, 2000, Some(1000), vec![(StorageTag::Private, 400)])
    });
    assert_eq!(next_reclaim(&mut relaunched_head), 200);

    // The head disconnects before releasing anything: the waiting reservation is answered with
    // the refusal instead of waiting for a release no head can make.
    drop(relaunched_head);
    assert_eq!(server_error(waiting.join().unwrap()), ErrorKind::Quota);
}

/// An engine head whose reclaim pass failed is not taken for an exhausted epoch: the request
/// that waited for its memory is refused with the cause of the failure, and a pass the head
/// completes afterwards is answered as an exhausted one again.
#[test]
fn failed_reclaim_pass_refuses_the_waiting_request_with_its_cause() {
    let mut server = with_stand_in();
    let mut daemon = head(&server.socket);
    let claim = daemon
        .claim(Claimant::Head, 1, vec![scope("text", 0)], Vec::new())
        .unwrap();
    daemon.publish(vec![1]).unwrap();
    daemon
        .claim(Claimant::Head, 2, vec![scope("text", 0)], Vec::new())
        .unwrap();

    let mut pred_head = pass_head(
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
        .reserve(GPU, 2000, Some(1000), vec![(StorageTag::Private, 900)])
        .unwrap();

    let await_reclaim = |pred_head: &mut Client| {
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        match pred_head.wait_next_event(None, Some(deadline)).unwrap() {
            ::storage::client::Wait::Done((::storage::protocol::Event::Reclaim { gpu, .. }, _)) => {
                assert_eq!(gpu, GPU);
            }
            ::storage::client::Wait::Done((::storage::protocol::Event::LiftReclaim { .. }, _)) => {
                match pred_head.wait_next_event(None, Some(deadline)).unwrap() {
                    ::storage::client::Wait::Done((
                        ::storage::protocol::Event::Reclaim { gpu, .. },
                        _,
                    )) => assert_eq!(gpu, GPU),
                    other => panic!("expected Event::Reclaim after the lift, got {other:?}"),
                }
            }
            other => panic!("expected Event::Reclaim, got {other:?}"),
        }
    };

    // The target's request needs 400 bytes of the predecessor's 900.
    let waiting = std::thread::spawn({
        let socket = server.socket.clone();
        move || {
            let mut target_worker = epoch_worker(&socket, scope("text", 0), 2, claim);
            target_worker.reserve(GPU, 2000, Some(1000), vec![(StorageTag::Private, 500)])
        }
    });
    await_reclaim(&mut pred_head);
    pred_head
        .reclaim_failed(GPU, "the scheduler stopped")
        .unwrap();
    match waiting.join().unwrap() {
        Err(Error::Server { kind, message }) => {
            assert_eq!(kind, ErrorKind::Quota);
            assert!(
                message.contains("a reclaimable epoch's reclaim failed: the scheduler stopped"),
                "unexpected refusal message: {message}"
            );
            assert!(
                !message.contains("exhausted"),
                "a failed pass must not be stated as an exhausted epoch: {message}"
            );
        }
        other => panic!("expected the waiting request to be refused, got {other:?}"),
    }

    // The successor inherits the connected head and its last failed pass. The larger demand
    // triggers another pass whose exhaustion must supersede that failure.
    server.hand_over(Some(crate::server::stand_in_program()));
    let waiting = std::thread::spawn({
        let socket = server.socket.clone();
        move || {
            let mut target_worker = epoch_worker(&socket, scope("text", 0), 2, claim);
            target_worker.reserve(GPU, 2000, Some(1000), vec![(StorageTag::Private, 600)])
        }
    });
    await_reclaim(&mut pred_head);
    pred_head.reclaimed(GPU, true).unwrap();
    match waiting.join().unwrap() {
        Err(Error::Server { kind, message }) => {
            assert_eq!(kind, ErrorKind::Quota);
            assert!(
                message.contains("all reclaimable epochs exhausted"),
                "unexpected refusal message: {message}"
            );
        }
        other => panic!("expected the waiting request to be refused, got {other:?}"),
    }
}

/// Regression test: when a partial free releases space via `note_freed_gpu` / `drain_freed_gpus`
/// (e.g. a shared multi-GPU segment release via `Retain` or `Reserve`) while a pending admission
/// still has positive shortfall, the re-notified `Event::Reclaim` must be serialized and flushed
/// in the same `Server::turn` without waiting for any follow-up client RPC or deadline timer.
#[test]
fn partial_free_flushes_renotified_reclaim_without_followup_rpc() {
    let server = with_stand_in();
    let mut daemon = head(&server.socket);
    let claim = daemon
        .claim(Claimant::Head, 1, vec![scope("text", 0)], Vec::new())
        .unwrap();
    daemon.publish(vec![1]).unwrap();
    daemon
        .claim(Claimant::Head, 2, vec![scope("text", 0)], Vec::new())
        .unwrap();

    let mut pred_head = pass_head(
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
        .reserve(GPU, 2000, Some(1000), vec![(StorageTag::Private, 900)])
        .unwrap();

    // Target epoch 2 requests 500 bytes -> shortfall = 400 bytes.
    let socket = server.socket.clone();
    let target_thread = std::thread::spawn(move || {
        let mut target_worker = epoch_worker(&socket, scope("text", 0), 2, claim);
        target_worker
            .reserve(GPU, 2000, Some(1000), vec![(StorageTag::Private, 500)])
            .unwrap();
        target_worker
    });

    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    match pred_head.wait_next_event(None, Some(deadline)).unwrap() {
        ::storage::client::Wait::Done((::storage::protocol::Event::Reclaim { gpu, bytes }, _)) => {
            assert_eq!(gpu, GPU);
            assert_eq!(bytes, 400);
        }
        other => panic!("expected initial Event::Reclaim(400), got {other:?}"),
    }

    // Free 150 bytes mid-pass (remaining shortfall = 250 <= 400 in-flight): Storage Server must
    // suppress redundant mid-pass `Event::Reclaim(250)` while the engine's reclaim pass is active,
    // then immediately serialize and flush `Event::Reclaim(250)` in the same `Server::turn` once
    // `reclaimed(GPU, false)` ends the pass without needing any follow-up client RPC or timer.
    pred_worker
        .reserve(GPU, 2000, Some(1000), vec![(StorageTag::Private, 750)])
        .unwrap();
    assert!(
        matches!(
            pred_head
                .wait_next_event(
                    None,
                    Some(std::time::Instant::now() + std::time::Duration::from_millis(50))
                )
                .unwrap(),
            ::storage::client::Wait::TimedOut
        ),
        "mid-pass partial free with shrinking shortfall must not spam redundant Event::Reclaim"
    );

    pred_head.reclaimed(GPU, false).unwrap();
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
    match pred_head.wait_next_event(None, Some(deadline)).unwrap() {
        ::storage::client::Wait::Done((::storage::protocol::Event::Reclaim { gpu, bytes }, _)) => {
            assert_eq!(gpu, GPU);
            assert_eq!(bytes, 250);
        }
        other => panic!("expected immediate flushed Event::Reclaim(250), got {other:?}"),
    }

    // Free remaining 250 bytes -> target completes cleanly and `LiftReclaim` flushes immediately
    // from `drain_freed_gpus` in the same `Server::turn` without any follow-up `reclaimed()`.
    pred_worker
        .reserve(GPU, 2000, Some(1000), vec![(StorageTag::Private, 500)])
        .unwrap();
    let _target_worker = target_thread.join().unwrap();
    match pred_head.wait_next_event(None, Some(deadline)).unwrap() {
        ::storage::client::Wait::Done((::storage::protocol::Event::LiftReclaim { gpu }, _)) => {
            assert_eq!(gpu, GPU);
        }
        other => panic!("expected immediate flushed Event::LiftReclaim, got {other:?}"),
    }
}

/// Regression test: a raising reservation whose shortfall is 0 while another process holds the
/// GPU's measurement window must wait cleanly until `WindowEnd` (instead of passing `bytes = 0`
/// into `ReclaimQueue` and failing with `invalid reclaim request`) and must not emit a spurious
/// `Event::Reclaim`.
#[test]
fn window_deferred_zero_shortfall_reservation_completes_without_invalid_reclaim() {
    let server = with_stand_in();
    let mut daemon = head(&server.socket);
    let claim = daemon
        .claim(Claimant::Head, 1, vec![scope("text", 0)], Vec::new())
        .unwrap();
    daemon.publish(vec![1]).unwrap();
    daemon
        .claim(Claimant::Head, 2, vec![scope("text", 0)], Vec::new())
        .unwrap();

    let mut pred_head = pass_head(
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
        .reserve(GPU, 2000, Some(1000), vec![(StorageTag::Private, 500)])
        .unwrap();

    // Hold GPU's exclusive measurement window while 500 bytes remain free.
    pred_worker.window_begin(GPU).unwrap();

    // Epoch 2 raises by 200 bytes (shortfall == 0, blocked solely by the active window).
    let socket = server.socket.clone();
    let (entered_tx, entered_rx) = std::sync::mpsc::channel();
    let target_thread = std::thread::spawn(move || {
        let mut target_worker = epoch_worker(&socket, scope("text", 0), 2, claim);
        let _ = entered_tx.send(());
        target_worker
            .reserve(GPU, 2000, Some(1000), vec![(StorageTag::Private, 200)])
            .unwrap();
        target_worker
    });
    entered_rx.recv().unwrap();

    // No spurious `Event::Reclaim` should arrive while epoch 2 is deferred on the window.
    let quiet_deadline = std::time::Instant::now() + std::time::Duration::from_millis(150);
    assert!(matches!(
        pred_head
            .wait_next_event(None, Some(quiet_deadline))
            .unwrap(),
        ::storage::client::Wait::TimedOut
    ));

    // Exiting the window settles 0 new bytes and wakes the deferred reservation cleanly.
    pred_worker
        .window_end(GPU, 2000, StorageTag::Process, 0)
        .unwrap();
    let _target_worker = target_thread.join().unwrap();
}

/// Regression test: a reservation deferred while `shortfall == 0` under an active measurement window
/// promotes cleanly into `ReclaimQueue` with the exact newly created shortfall if `WindowEnd`
/// consumes the remaining headroom.
#[test]
fn window_deferred_reservation_promotes_to_reclaim_when_window_consumes_headroom() {
    let server = with_stand_in();
    let mut daemon = head(&server.socket);
    let claim = daemon
        .claim(Claimant::Head, 1, vec![scope("text", 0)], Vec::new())
        .unwrap();
    daemon.publish(vec![1]).unwrap();
    daemon
        .claim(Claimant::Head, 2, vec![scope("text", 0)], Vec::new())
        .unwrap();

    let mut pred_head = pass_head(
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
        .reserve(GPU, 2000, Some(1000), vec![(StorageTag::Private, 500)])
        .unwrap();

    pred_worker.window_begin(GPU).unwrap();

    // Epoch 2 raises by 300 bytes (shortfall == 0 while 500 bytes are still free -> deferred).
    let socket = server.socket.clone();
    let (entered_tx, entered_rx) = std::sync::mpsc::channel();
    let target_thread = std::thread::spawn(move || {
        let mut target_worker = epoch_worker(&socket, scope("text", 0), 2, claim);
        let _ = entered_tx.send(());
        target_worker
            .reserve(GPU, 2000, Some(1000), vec![(StorageTag::Private, 300)])
            .unwrap();
        target_worker
    });
    entered_rx.recv().unwrap();
    std::thread::sleep(std::time::Duration::from_millis(80));

    // Window settles 400 bytes of `StorageTag::Process` (usage 500 -> 900, leaving only 100 free),
    // creating an exact 200-byte shortfall for the deferred epoch 2 reservation.
    pred_worker
        .window_end(GPU, 2000, StorageTag::Process, 400)
        .unwrap();

    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    match pred_head.wait_next_event(None, Some(deadline)).unwrap() {
        ::storage::client::Wait::Done((::storage::protocol::Event::Reclaim { gpu, bytes }, _)) => {
            assert_eq!(gpu, GPU);
            assert_eq!(bytes, 200);
        }
        other => panic!("expected promoted Event::Reclaim(200), got {other:?}"),
    }

    // Predecessor frees 200 bytes -> epoch 2 completes cleanly.
    pred_worker
        .reserve(GPU, 2000, Some(1000), vec![(StorageTag::Private, 300)])
        .unwrap();
    pred_head.reclaimed(GPU, false).unwrap();
    let _target_worker = target_thread.join().unwrap();
}

/// Regression test: when an admission is already queued in `ReclaimQueue` (`shortfall > 0`) while
/// another owner holds the per-GPU measurement window and space frees during the window,
/// `WindowEnd` (even when settling positive bytes so `after_total >= prev_total`) must still wake
/// `try_resolve_pending` to resolve or re-notify the remaining shortfall instead of letting the
/// pending entry time out silently.
#[test]
fn window_exit_wakes_already_pending_reclaim_entry() {
    let server = with_stand_in();
    let mut daemon = head(&server.socket);
    let claim = daemon
        .claim(Claimant::Head, 1, vec![scope("text", 0)], Vec::new())
        .unwrap();
    daemon.publish(vec![1]).unwrap();
    daemon
        .claim(Claimant::Head, 2, vec![scope("text", 0)], Vec::new())
        .unwrap();

    let mut pred_head = pass_head(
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
    // Predecessor uses 900 / 1000 bytes (100 free).
    pred_worker
        .reserve(GPU, 2000, Some(1000), vec![(StorageTag::Private, 900)])
        .unwrap();

    // Predecessor holds the measurement window while epoch 2 attempts a 400-byte reservation
    // (`shortfall = 300 > 0` -> enters `ReclaimQueue.pending`, not `deferred`).
    pred_worker.window_begin(GPU).unwrap();

    let socket = server.socket.clone();
    let (entered_tx, entered_rx) = std::sync::mpsc::channel();
    let target_thread = std::thread::spawn(move || {
        let mut target_worker = epoch_worker(&socket, scope("text", 0), 2, claim);
        let _ = entered_tx.send(());
        target_worker
            .reserve(GPU, 2000, Some(1000), vec![(StorageTag::Private, 400)])
            .unwrap();
        target_worker
    });
    entered_rx.recv().unwrap();

    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    match pred_head.wait_next_event(None, Some(deadline)).unwrap() {
        ::storage::client::Wait::Done((::storage::protocol::Event::Reclaim { gpu, bytes }, _)) => {
            assert_eq!(gpu, GPU);
            assert_eq!(bytes, 300);
        }
        other => panic!("expected initial Event::Reclaim(300), got {other:?}"),
    }

    // While the window is still held, predecessor frees 500 bytes (`900 -> 400`), which cannot
    // resolve epoch 2 yet because the measurement window is still active.
    pred_worker
        .reserve(GPU, 2000, Some(1000), vec![(StorageTag::Private, 400)])
        .unwrap();

    // Window settles +200 bytes of `StorageTag::Process` (`after_total = 600 > prev_total = 400`).
    // Even though `after_total >= prev_total` and `deferred` is empty, exiting the window must
    // wake the already-pending `ReclaimQueue` entry (600 + 400 == 1000 fits immediately).
    pred_worker
        .window_end(GPU, 2000, StorageTag::Process, 200)
        .unwrap();

    let _target_worker = target_thread.join().unwrap();
}

/// Regression test: a newer epoch's `Allocate { segment: Some(_) }` (opening its own initial KV
/// arena during an epoch switch such as `tp4->tp4-q5` or `TP4->TP2`) enters `ReclaimQueue`,
/// triggers `Event::Reclaim` on the older predecessor epoch, and completes once space frees,
/// whereas the older predecessor's own `Allocate { segment: Some(_) }` refuses immediately.
#[test]
fn successor_kv_segment_allocation_reclaims_from_predecessor() {
    let server = with_stand_in();
    let mut daemon = head(&server.socket);
    let claim = daemon
        .claim(Claimant::Head, 1, vec![scope("text", 0)], Vec::new())
        .unwrap();
    daemon.publish(vec![1]).unwrap();
    daemon
        .claim(Claimant::Head, 2, vec![scope("text", 0)], Vec::new())
        .unwrap();

    let mut pred_head = pass_head(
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
        .reserve(GPU, 2000, Some(1000), vec![(StorageTag::Private, 900)])
        .unwrap();

    // Epoch 2 allocates a 300-byte KV cache segment -> shortfall = 200 bytes against epoch 1.
    let socket = server.socket.clone();
    let target_thread = std::thread::spawn(move || {
        let mut target_worker = epoch_worker(&socket, scope("text", 0), 2, claim);
        let (_storage_id, record, _) = target_worker
            .allocate(
                ::storage::protocol::Location::Device { gpu: GPU },
                300,
                Some(::storage::protocol::Segment {
                    epoch: 2,
                    ordinal: 0,
                }),
            )
            .unwrap();
        assert_eq!(record.bytes, 300);
        target_worker
    });

    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    match pred_head.wait_next_event(None, Some(deadline)).unwrap() {
        ::storage::client::Wait::Done((::storage::protocol::Event::Reclaim { gpu, bytes }, _)) => {
            assert_eq!(gpu, GPU);
            assert_eq!(bytes, 200);
        }
        other => panic!("expected Event::Reclaim(200) for successor KV segment, got {other:?}"),
    }

    // Predecessor frees 200 bytes and reports `Reclaimed` -> epoch 2's KV segment succeeds.
    pred_worker
        .reserve(GPU, 2000, Some(1000), vec![(StorageTag::Private, 700)])
        .unwrap();
    pred_head.reclaimed(GPU, false).unwrap();
    let _target_worker = target_thread.join().unwrap();
}

/// Regression test: disconnecting a shadow sandbox worker (as `HoldShadow` does before an epoch
/// update) immediately clears its `StorageTag::Sanitizer` reservation instead of carrying ghost shadow
/// bytes into `lost` for the rest of the epoch, while leaving the serving worker's own
/// reservations intact.
#[test]
fn disconnecting_shadow_worker_clears_shadow_reservation_without_leaking_to_lost() {
    let server = crate::server::with_stand_in_configured(|server| {
        server.calibrate_gpu(GPU, 1000).unwrap();
    });
    let mut head = head(&server.socket);
    let claim = head
        .claim(Claimant::Head, 1, vec![scope("text", 0)], Vec::new())
        .unwrap();
    head.publish(vec![1]).unwrap();

    let mut serving = epoch_worker(&server.socket, scope("text", 0), 1, claim);
    serving
        .reserve(GPU, 1000, Some(800), vec![(StorageTag::Process, 500)])
        .unwrap();

    let mut shadow = epoch_worker(&server.socket, scope("text", 0), 1, claim);
    shadow
        .reserve(GPU, 1000, None, vec![(StorageTag::Sanitizer, 250)])
        .unwrap();
    assert_eq!(
        reserved(&quota_of(&mut head), StorageTag::Sanitizer, &[1]),
        250
    );
    assert_eq!(
        reserved(&quota_of(&mut head), StorageTag::Process, &[1]),
        500
    );

    // Shadow worker disconnects (modeling `HoldShadow` closing the sandbox) while epoch 1 is
    // still serving.
    drop(shadow);

    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    loop {
        let quota = quota_of(&mut head);
        if reserved(&quota, StorageTag::Sanitizer, &[1]) == 0 {
            assert_eq!(reserved(&quota, StorageTag::Process, &[1]), 500);
            break;
        }
        assert!(
            std::time::Instant::now() < deadline,
            "shadow reservation leaked after shadow worker disconnect: {quota:?}"
        );
        std::thread::sleep(std::time::Duration::from_millis(10));
    }

    // Whole-GPU room is immediately restored for a successor shadow sandbox or deployment.
    let mut shadow2 = epoch_worker(&server.socket, scope("text", 0), 1, claim);
    shadow2
        .reserve(GPU, 1000, None, vec![(StorageTag::Sanitizer, 500)])
        .unwrap();
    assert_eq!(
        reserved(&quota_of(&mut head), StorageTag::Sanitizer, &[1]),
        500
    );
    drop(shadow2);
    drop(serving);
}

/// Regression test: cross-layout `Request::Derive` enters `ReclaimQueue` when remaining GPU quota
/// is smaller than the exact hardware-granularity-aligned target sum (not just the unaligned
/// tensor byte sum), triggers `Event::Reclaim` on the predecessor epoch for the exact aligned
/// shortfall, and completes cleanly once the predecessor frees room.
#[test]
fn derive_reclaims_predecessor_kv_cache_and_aligns_to_gpu_granularity() {
    use ::storage::protocol::{Location, Region, Rounds, Span, TensorRecord};

    // Stand-in Transfer Server allocates in 10-byte multiples (`GRANULARITY = 10`) and reports
    // that granularity for `GPU` in `Request::Measured.granularities`.
    let server = crate::server::with_stand_in_gpus(&[GPU]);
    let mut daemon = head(&server.socket);
    let claim = daemon
        .claim(Claimant::Head, 1, vec![scope("text", 0)], Vec::new())
        .unwrap();
    daemon.publish(vec![1]).unwrap();
    daemon
        .claim(Claimant::Head, 2, vec![scope("text", 0)], Vec::new())
        .unwrap();

    let mut pred_head = pass_head(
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

    // Epoch 1 publishes a 10-byte read-only source weight and fills 970 bytes of private memory
    // under a 1000-byte quota -> usage = 980 bytes (20 bytes free).
    pred_worker
        .reserve(GPU, 2000, Some(1000), vec![(StorageTag::Private, 970)])
        .unwrap();
    let src_fd = memfd(&[0x5a; 10]);
    let mut src_tensor = tensor(key(1), "src", 0, 0, Sharing::Shared);
    src_tensor.bytes = 10;
    src_tensor.shape = vec![10];
    let _ = publish(
        &mut pred_worker,
        vec![src_tensor],
        &[(device(10, None), src_fd.as_fd())],
    );

    // Epoch 2 retains the source weight and derives 3 tensors of 7 bytes each:
    // - unaligned sum = 21 bytes (shortfall would appear to be 1 byte);
    // - exact hardware-granularity-aligned sum = 3 * 10 = 30 bytes (exact shortfall = 10 bytes).
    let gpu_loc = Location::Device { gpu: GPU };
    let socket = server.socket.clone();
    let target_thread = std::thread::spawn(move || {
        let mut target_worker = epoch_worker(&socket, scope("text", 0), 2, claim);
        let (found, _) = target_worker
            .get(vec![key(1)], Mode::Read, vec![gpu_loc])
            .unwrap();
        assert_eq!(found.tensors.len(), 1);

        let mut derived_tensors = Vec::new();
        let mut spans = Vec::new();
        for idx in 0..3u8 {
            let k = key(10 + idx);
            derived_tensors.push((
                gpu_loc,
                TensorRecord {
                    key: k,
                    name: format!("derived_{idx}"),
                    storage: 0,
                    offset: 0,
                    bytes: 7,
                    dtype: "uint8".to_owned(),
                    shape: vec![7],
                    strides: vec![1],
                    access: Sharing::Shared,
                },
            ));
            spans.push(Span {
                source: Region::Tensor {
                    key: key(1),
                    at: Some(gpu_loc),
                },
                source_offset: 0,
                source_pitch: 7,
                destination: Region::Tensor {
                    key: k,
                    at: Some(gpu_loc),
                },
                destination_offset: 0,
                destination_pitch: 7,
                bytes: 7,
                rows: 1,
            });
        }
        let observed_bytes = target_worker
            .derive(derived_tensors, spans, Rounds::default())
            .unwrap();
        assert_eq!(observed_bytes, 30);
        target_worker
    });

    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    match pred_head.wait_next_event(None, Some(deadline)).unwrap() {
        ::storage::client::Wait::Done((::storage::protocol::Event::Reclaim { gpu, bytes }, _)) => {
            assert_eq!(gpu, GPU);
            // Exact aligned shortfall: 980 + 30 - 1000 = 10 (not 1).
            assert_eq!(bytes, 10);
        }
        other => {
            panic!("expected Event::Reclaim(10) for granularity-aligned Derive, got {other:?}")
        }
    }

    // Predecessor frees 10 bytes (970 -> 960, total 970 + 30 = 1000) and reports `Reclaimed`.
    pred_worker
        .reserve(GPU, 2000, Some(1000), vec![(StorageTag::Private, 960)])
        .unwrap();
    pred_head.reclaimed(GPU, false).unwrap();

    let _target_worker = target_thread.join().unwrap();
}

/// Regression test: `Request::AllocateBatch` aligns each storage size up to the GPU's exact VMM
/// allocation granularity before computing shortfall and admitting into `DeviceStorage`, so
/// `Event::Reclaim` asks predecessor epochs for the exact physical shortfall rather than letting
/// Transfer Server rounding overshoot `grant_batch`.
#[test]
fn allocate_batch_reclaims_predecessor_kv_cache_and_aligns_to_gpu_granularity() {
    use ::storage::protocol::Location;

    // Stand-in Transfer Server allocates in 10-byte multiples (`GRANULARITY = 10`) and reports
    // that granularity for `GPU` in `Request::Measured.granularities`.
    let server = crate::server::with_stand_in_gpus(&[GPU]);
    let mut daemon = head(&server.socket);
    let claim = daemon
        .claim(Claimant::Head, 1, vec![scope("text", 0)], Vec::new())
        .unwrap();
    daemon.publish(vec![1]).unwrap();
    daemon
        .claim(Claimant::Head, 2, vec![scope("text", 0)], Vec::new())
        .unwrap();

    let mut pred_head = pass_head(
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

    // Epoch 1 holds 980 / 1000 bytes (20 bytes free).
    pred_worker
        .reserve(GPU, 2000, Some(1000), vec![(StorageTag::Private, 980)])
        .unwrap();

    // Epoch 2 requests an unaligned batch [7, 7, 7]:
    // - unaligned sum = 21 bytes (shortfall would appear to be 1 byte);
    // - exact granularity-aligned sum = 3 * 10 = 30 bytes (exact shortfall = 10 bytes).
    let gpu_loc = Location::Device { gpu: GPU };
    let socket = server.socket.clone();
    let target_thread = std::thread::spawn(move || {
        let mut target_worker = epoch_worker(&socket, scope("text", 0), 2, claim);
        let batch = target_worker
            .allocate_batch(gpu_loc, vec![7, 7, 7])
            .unwrap();
        assert_eq!(batch.len(), 3);
        for (_, record, _) in &batch {
            assert_eq!(record.bytes, 10);
        }
        (target_worker, batch)
    });

    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    match pred_head.wait_next_event(None, Some(deadline)).unwrap() {
        ::storage::client::Wait::Done((::storage::protocol::Event::Reclaim { gpu, bytes }, _)) => {
            assert_eq!(gpu, GPU);
            // Exact aligned shortfall: 980 + 30 - 1000 = 10 (not 1).
            assert_eq!(bytes, 10);
        }
        other => {
            panic!(
                "expected Event::Reclaim(10) for granularity-aligned AllocateBatch, got {other:?}"
            )
        }
    }

    // Predecessor frees 10 bytes (980 -> 970, total 970 + 30 = 1000) and reports `Reclaimed`.
    pred_worker
        .reserve(GPU, 2000, Some(1000), vec![(StorageTag::Private, 970)])
        .unwrap();
    pred_head.reclaimed(GPU, false).unwrap();

    let (_target_worker, _batch) = target_thread.join().unwrap();
    assert_eq!(quota_of(&mut daemon).usage(), 1000);
}

/// Regression test: if `Input::AllocatedBatch(observed)` hits `QuotaExceeded` at settlement time
/// (for instance when the Transfer Server returns larger observed VMM allocations than the
/// upfront granularity-aligned estimate) while non-exhausted reclaimable epochs remain, the
/// server rolls back the batch, re-enqueues it in `ReclaimQueue` with the exact observed sizes,
/// reclaims the deficit, and retries cleanly.
#[test]
fn allocate_batch_reclaims_on_settlement_quota_refusal() {
    use ::storage::protocol::{Event, Location, Request as ServerRequest};

    let (server, mut transfer, _transfer_keepalive, _handoff_dir) =
        crate::server::with_transfer_client();
    let meas_id = transfer
        .submit(
            &ServerRequest::Measured {
                bandwidths: ::storage::protocol::Bandwidths::default(),
                contexts: Vec::new(),
                platform: None,
                granularities: vec![(GPU, 10)],
            },
            &[],
        )
        .unwrap();
    transfer.wait_response(meas_id, None, None).unwrap();

    let mut daemon = head(&server.socket);
    let claim = daemon
        .claim(Claimant::Head, 1, vec![scope("text", 0)], Vec::new())
        .unwrap();
    daemon.publish(vec![1]).unwrap();
    daemon
        .claim(Claimant::Head, 2, vec![scope("text", 0)], Vec::new())
        .unwrap();

    let mut pred_head = pass_head(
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

    // Epoch 1 holds 970 / 1000 bytes (30 bytes free).
    // Epoch 2 requests [7, 7, 7]: aligns upfront to [10, 10, 10] (30 <= 30) and reaches the
    // Transfer Server. The Transfer Server returns larger observed [20, 20, 20] (60 > 30) ->
    // `grant_batch` refuses with `QuotaExceeded` -> server rolls back and re-enqueues with exact
    // observed shortfall 30 bytes.
    pred_worker
        .reserve(GPU, 2000, Some(1000), vec![(StorageTag::Private, 970)])
        .unwrap();

    let gpu_loc = Location::Device { gpu: GPU };
    let socket = server.socket.clone();
    let target_thread = std::thread::spawn(move || {
        let mut target_worker = epoch_worker(&socket, scope("text", 0), 2, claim);
        let batch = target_worker
            .allocate_batch(gpu_loc, vec![7, 7, 7])
            .unwrap();
        assert_eq!(batch.len(), 3);
        for (_, record, _) in &batch {
            assert_eq!(record.bytes, 20);
        }
        (target_worker, batch)
    });

    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    // First attempt: upfront-aligned [10, 10, 10]; reply with larger observed [20, 20, 20].
    match transfer.wait_next_event(None, Some(deadline)).unwrap() {
        ::storage::client::Wait::Done((
            Event::AllocateBatch {
                request, storages, ..
            },
            _,
        )) => {
            assert_eq!(storages.len(), 3);
            let fds: Vec<_> = (0..3).map(|_| memfd(&[0u8; 20])).collect();
            let borrowed: Vec<_> = fds.iter().map(|fd| fd.as_fd()).collect();
            let entries: Vec<_> = storages.iter().map(|&(id, _)| (id, 20, None)).collect();
            let id = transfer
                .submit(
                    &ServerRequest::AllocatedBatch {
                        request,
                        storages: entries,
                        failure: None,
                    },
                    &borrowed,
                )
                .unwrap();
            transfer.wait_response(id, None, Some(deadline)).unwrap();
        }
        other => panic!("expected first Event::AllocateBatch, got {other:?}"),
    }

    match pred_head.wait_next_event(None, Some(deadline)).unwrap() {
        ::storage::client::Wait::Done((::storage::protocol::Event::Reclaim { gpu, bytes }, _)) => {
            assert_eq!(gpu, GPU);
            // Exact observed shortfall: 970 + 60 - 1000 = 30.
            assert_eq!(bytes, 30);
        }
        other => {
            panic!(
                "expected Event::Reclaim(30) after AllocatedBatch settlement QuotaExceeded, \
                 got {other:?}"
            )
        }
    }

    // Predecessor frees 30 bytes (970 -> 940, total 940 + 60 = 1000) and reports `Reclaimed`.
    pred_worker
        .reserve(GPU, 2000, Some(1000), vec![(StorageTag::Private, 940)])
        .unwrap();
    pred_head.reclaimed(GPU, false).unwrap();

    // Retry: server re-issues AllocateBatch with observed sizes [20, 20, 20], which now settle.
    match transfer.wait_next_event(None, Some(deadline)).unwrap() {
        ::storage::client::Wait::Done((
            Event::AllocateBatch {
                request, storages, ..
            },
            _,
        )) => {
            assert_eq!(storages.len(), 3);
            assert!(storages.iter().all(|&(_, bytes)| bytes == 20));
            let fds: Vec<_> = (0..3).map(|_| memfd(&[0u8; 20])).collect();
            let borrowed: Vec<_> = fds.iter().map(|fd| fd.as_fd()).collect();
            let entries: Vec<_> = storages.iter().map(|&(id, _)| (id, 20, None)).collect();
            let id = transfer
                .submit(
                    &ServerRequest::AllocatedBatch {
                        request,
                        storages: entries,
                        failure: None,
                    },
                    &borrowed,
                )
                .unwrap();
            transfer.wait_response(id, None, Some(deadline)).unwrap();
        }
        other => panic!("expected retry Event::AllocateBatch, got {other:?}"),
    }

    let (_target_worker, _batch) = target_thread.join().unwrap();
    assert_eq!(quota_of(&mut daemon).usage(), 1000);
}

/// Regression test: single `Request::Allocate` aligns to GPU VMM granularity up front and
/// reclaims the exact aligned deficit from a reclaimable predecessor epoch.
#[test]
fn allocate_single_reclaims_on_granularity_alignment() {
    use ::storage::protocol::Location;

    let server = crate::server::with_stand_in_gpus(&[GPU]);
    let mut daemon = head(&server.socket);
    let claim = daemon
        .claim(Claimant::Head, 1, vec![scope("text", 0)], Vec::new())
        .unwrap();
    daemon.publish(vec![1]).unwrap();
    daemon
        .claim(Claimant::Head, 2, vec![scope("text", 0)], Vec::new())
        .unwrap();

    let mut pred_head = pass_head(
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

    // Epoch 1 holds 992 / 1000 bytes (8 bytes free). Epoch 2 asks for 7 bytes (rounds to 10 ->
    // exact shortfall = 2 bytes).
    pred_worker
        .reserve(GPU, 2000, Some(1000), vec![(StorageTag::Private, 992)])
        .unwrap();

    let gpu_loc = Location::Device { gpu: GPU };
    let socket = server.socket.clone();
    let target_thread = std::thread::spawn(move || {
        let mut target_worker = epoch_worker(&socket, scope("text", 0), 2, claim);
        let (_, record, fd) = target_worker.allocate(gpu_loc, 7, None).unwrap();
        assert_eq!(record.bytes, 10);
        (target_worker, fd)
    });

    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    match pred_head.wait_next_event(None, Some(deadline)).unwrap() {
        ::storage::client::Wait::Done((::storage::protocol::Event::Reclaim { gpu, bytes }, _)) => {
            assert_eq!(gpu, GPU);
            assert_eq!(bytes, 2);
        }
        other => {
            panic!("expected Event::Reclaim(2) for single Allocate, got {other:?}")
        }
    }

    pred_worker
        .reserve(GPU, 2000, Some(1000), vec![(StorageTag::Private, 990)])
        .unwrap();
    pred_head.reclaimed(GPU, false).unwrap();

    let (_target_worker, _fd) = target_thread.join().unwrap();
    assert_eq!(quota_of(&mut daemon).usage(), 1000);
}

/// Regression test: rolling back to an offloaded epoch (`Request::Restore`) enters `ReclaimQueue`
/// when target GPUs lack room, triggers `Event::Reclaim` on the active epoch holding GPU memory,
/// and completes once that epoch frees space.
#[test]
fn restore_reclaims_active_epoch_before_restoring_offloaded_weights() {
    let server = crate::server::with_stand_in_gpus(&[GPU]);
    let mut daemon = head(&server.socket);
    let claim = daemon
        .claim(Claimant::Head, 1, vec![scope("text", 0)], Vec::new())
        .unwrap();
    daemon.publish(vec![1]).unwrap();

    // Use 655,360 B (10 * 64 KiB: exact multiple of 4 KiB / 64 KiB host page size AND stand-in
    // GRANULARITY=10) under a 1,000,000 B quota so host offload preserves exact storage size on
    // both 4 KiB-page x86_64 and 64 KiB-page ARM64 hosts.
    const WEIGHT_BYTES: u64 = 10 * 65_536;
    const QUOTA_BYTES: u64 = 1_000_000;
    const TOTAL_BYTES: u64 = 2_000_000;
    const EP2_INITIAL: u64 = 500_000;
    const EXPECTED_SHORTFALL: u64 = EP2_INITIAL + WEIGHT_BYTES - QUOTA_BYTES;

    // Epoch 1 publishes a 1 MiB weight tensor on GPU under a 2 MiB quota.
    let mut ep1_worker = epoch_worker(&server.socket, scope("text", 0), 1, claim);
    ep1_worker
        .reserve(
            GPU,
            TOTAL_BYTES,
            Some(QUOTA_BYTES),
            vec![(StorageTag::Process, 0)],
        )
        .unwrap();
    let weight_fd = memfd(&vec![0x3c; WEIGHT_BYTES as usize]);
    let mut w0 = tensor(key(1), "w0", 0, 0, Sharing::Shared);
    w0.bytes = WEIGHT_BYTES;
    w0.shape = vec![WEIGHT_BYTES];
    let _ = publish(
        &mut ep1_worker,
        vec![w0],
        &[(device(WEIGHT_BYTES, None), weight_fd.as_fd())],
    );
    drop(ep1_worker);

    // Advance to epoch 2, offload epoch 1's weights to host (freeing all GPU weight bytes), and
    // fill `EP2_INITIAL` bytes of GPU memory with epoch 2.
    daemon
        .claim(Claimant::Head, 2, vec![scope("text", 0)], Vec::new())
        .unwrap();
    assert_eq!(daemon.offload(1).unwrap(), (1, WEIGHT_BYTES));

    let mut ep2_head = pass_head(
        &server.socket,
        Role::Head {
            deployment: "model".to_owned(),
            epoch: 2,
            generation: 1,
            claim: Some(claim),
        },
    )
    .unwrap();
    let mut ep2_worker = epoch_worker(&server.socket, scope("text", 0), 2, claim);
    ep2_worker
        .reserve(
            GPU,
            TOTAL_BYTES,
            Some(QUOTA_BYTES),
            vec![(StorageTag::Private, EP2_INITIAL)],
        )
        .unwrap();

    // Daemon restores epoch 1's weight back to GPU -> shortfall = EXPECTED_SHORTFALL.
    let restore_thread = std::thread::spawn(move || {
        let moved = daemon.restore(1).unwrap();
        assert_eq!(moved, (1, WEIGHT_BYTES));
        daemon
    });

    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    match ep2_head.wait_next_event(None, Some(deadline)).unwrap() {
        ::storage::client::Wait::Done((::storage::protocol::Event::Reclaim { gpu, bytes }, _)) => {
            assert_eq!(gpu, GPU);
            assert_eq!(bytes, EXPECTED_SHORTFALL);
        }
        other => panic!("expected Event::Reclaim({EXPECTED_SHORTFALL}) for Restore, got {other:?}"),
    }

    // Epoch 2 frees `EXPECTED_SHORTFALL` bytes and reports `Reclaimed` -> Restore succeeds.
    ep2_worker
        .reserve(
            GPU,
            TOTAL_BYTES,
            Some(QUOTA_BYTES),
            vec![(StorageTag::Private, EP2_INITIAL - EXPECTED_SHORTFALL)],
        )
        .unwrap();
    ep2_head.reclaimed(GPU, false).unwrap();

    let _daemon = restore_thread.join().unwrap();
}

/// Regression test: a suspended `Role::Transfer` request (such as `Request::Quota(StorageTag::Staging)`
/// queued in `ReclaimQueue`) must not head-of-line block subsequent multiplexed requests
/// (`Request::Released`, `Request::Allocated`, `Request::WindowEnd`, etc.) on the Transfer
/// Server's single connection.
#[test]
fn transfer_server_held_staging_quota_does_not_block_subsequent_reports() {
    use ::storage::protocol::{Link, LinkBandwidth, LinkEnd, Request as ServerRequest, Response};

    let (server, mut transfer, _transfer_keepalive, _handoff_dir) =
        crate::server::with_transfer_client();
    let host_link = Link {
        source: LinkEnd::Host,
        destination: LinkEnd::Host,
    };
    let meas_id = transfer
        .submit(
            &ServerRequest::Measured {
                bandwidths: ::storage::protocol::Bandwidths {
                    links: vec![LinkBandwidth {
                        link: host_link,
                        bytes_per_second: 1 << 30,
                    }],
                    ..::storage::protocol::Bandwidths::default()
                },
                contexts: Vec::new(),
                platform: None,
                granularities: vec![(GPU, 10)],
            },
            &[],
        )
        .unwrap();
    transfer.wait_response(meas_id, None, None).unwrap();

    let mut daemon = head(&server.socket);
    let claim = daemon
        .claim(Claimant::Head, 1, vec![scope("text", 0)], Vec::new())
        .unwrap();
    daemon.publish(vec![1]).unwrap();
    let mut pred_head = pass_head(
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
        .reserve(GPU, 2000, Some(1000), vec![(StorageTag::Private, 900)])
        .unwrap();

    // Transfer Server submits a 200-byte staging quota raise (shortfall = 100 -> held in
    // `ReclaimQueue`), then immediately sends a `Released` report on the same connection.
    let staging_id = transfer
        .submit(
            &ServerRequest::Quota {
                gpu: GPU,
                total: 2000,
                limit: None,
                outside_limit: None,
                reservations: vec![(StorageTag::Staging, 200)],
            },
            &[],
        )
        .unwrap();
    let released_id = transfer
        .submit(&ServerRequest::Released { storages: vec![] }, &[])
        .unwrap();

    // The subsequent `Released` report must be answered promptly even though `staging_id` is still
    // suspended in `ReclaimQueue`.
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(3);
    let released_reply = match transfer
        .wait_response(released_id, None, Some(deadline))
        .unwrap()
    {
        ::storage::client::Wait::Done((reply, _)) => reply,
        other => panic!(
            "TransferServer connection was head-of-line blocked by held staging quota: {other:?}"
        ),
    };
    assert!(
        matches!(released_reply, Response::Noted),
        "unexpected Released reply: {released_reply:?}"
    );
    assert!(
        transfer.take(staging_id).is_none(),
        "staging quota should still be held waiting for reclaim"
    );

    // Predecessor receives `Event::Reclaim(100)`, frees 100 bytes, and `staging_id` completes.
    match pred_head.wait_next_event(None, Some(deadline)).unwrap() {
        ::storage::client::Wait::Done((::storage::protocol::Event::Reclaim { gpu, bytes }, _)) => {
            assert_eq!(gpu, GPU);
            assert_eq!(bytes, 100);
        }
        other => panic!("expected Event::Reclaim(100) for TransferServer staging, got {other:?}"),
    }
    pred_worker
        .reserve(GPU, 2000, Some(1000), vec![(StorageTag::Private, 800)])
        .unwrap();
    pred_head.reclaimed(GPU, false).unwrap();

    let staging_reply = match transfer
        .wait_response(staging_id, None, Some(deadline))
        .unwrap()
    {
        ::storage::client::Wait::Done((reply, _)) => reply,
        other => {
            panic!("held staging quota did not resolve after predecessor reclaimed: {other:?}")
        }
    };
    assert!(
        matches!(staging_reply, Response::Usage(_)),
        "unexpected staging quota reply: {staging_reply:?}"
    );
}

/// Regression test: a `WindowEnd` (such as `TransferServer` retaining a CUDA context during an
/// active cross-layout `Request::Derive`) and subsequent `absorb_overruns` see the full physical
/// granularity-aligned bytes booked directly in `DeviceStorage` so `Derive::done(observed)` never
/// fails with `QuotaExceeded`, while preserving each derived tensor's logical byte length.
#[test]
fn window_end_during_active_derive_preserves_rounding_headroom() {
    use ::storage::protocol::{
        Event, Link, LinkBandwidth, LinkEnd, Location, Region, Request as ServerRequest, Rounds,
        Span, TaskStatus, TensorRecord,
    };

    let (server, mut transfer, _transfer_keepalive, _handoff_dir) =
        crate::server::with_transfer_client();
    let host_link = Link {
        source: LinkEnd::Host,
        destination: LinkEnd::Host,
    };
    let meas_id = transfer
        .submit(
            &ServerRequest::Measured {
                bandwidths: ::storage::protocol::Bandwidths {
                    links: vec![LinkBandwidth {
                        link: host_link,
                        bytes_per_second: 1 << 30,
                    }],
                    ..::storage::protocol::Bandwidths::default()
                },
                contexts: Vec::new(),
                platform: None,
                granularities: vec![(GPU, 10)],
            },
            &[],
        )
        .unwrap();
    transfer.wait_response(meas_id, None, None).unwrap();

    let mut daemon = head(&server.socket);
    let claim = daemon
        .claim(Claimant::Head, 1, vec![scope("text", 0)], Vec::new())
        .unwrap();
    daemon.publish(vec![1]).unwrap();
    daemon
        .claim(Claimant::Head, 2, vec![scope("text", 0)], Vec::new())
        .unwrap();
    let mut pred_head = pass_head(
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

    // Epoch 1 holds a 10-byte host source weight and 900 bytes private memory on GPU under a
    // 1000-byte quota -> GPU usage = 900 bytes, 100 bytes free.
    pred_worker
        .reserve(GPU, 2000, Some(1000), vec![(StorageTag::Private, 900)])
        .unwrap();
    let src_fd = memfd(&[0x5a; 10]);
    let mut src_tensor = tensor(key(1), "src", 0, 0, Sharing::Shared);
    src_tensor.bytes = 10;
    src_tensor.shape = vec![10];
    let _ = publish(
        &mut pred_worker,
        vec![src_tensor],
        &[(host(10), src_fd.as_fd())],
    );

    // Epoch 2 derives 10 tensors of 1 byte each on GPU from the host source: logical sum = 10 B,
    // physical granularity-aligned sum = 100 B booked directly in `DeviceStorage` (900 + 100 = 1000).
    let host_loc = Location::Host { numa_node: None };
    let gpu_loc = Location::Device { gpu: GPU };
    let socket = server.socket.clone();
    let target_thread = std::thread::spawn(move || {
        let mut target_worker = epoch_worker(&socket, scope("text", 0), 2, claim);
        let (found, _) = target_worker
            .get(vec![key(1)], Mode::Read, vec![host_loc])
            .unwrap();
        assert_eq!(found.tensors.len(), 1);

        let mut derived_tensors = Vec::new();
        let mut spans = Vec::new();
        for idx in 0..10u8 {
            let k = key(20 + idx);
            derived_tensors.push((
                gpu_loc,
                TensorRecord {
                    key: k,
                    name: format!("d_{idx}"),
                    storage: 0,
                    offset: 0,
                    bytes: 1,
                    dtype: "uint8".to_owned(),
                    shape: vec![1],
                    strides: vec![1],
                    access: Sharing::Shared,
                },
            ));
            spans.push(Span {
                source: Region::Tensor {
                    key: key(1),
                    at: Some(host_loc),
                },
                source_offset: 0,
                source_pitch: 1,
                destination: Region::Tensor {
                    key: k,
                    at: Some(gpu_loc),
                },
                destination_offset: 0,
                destination_pitch: 1,
                bytes: 1,
                rows: 1,
            });
        }
        let observed = target_worker
            .derive(derived_tensors, spans, Rounds::default())
            .unwrap();
        assert_eq!(observed, 100);
        // Logical length of each derived tensor must remain 1 byte (not rounded to 10).
        let (got, _) = target_worker
            .get(vec![key(20)], Mode::Read, vec![gpu_loc])
            .unwrap();
        assert_eq!(got.tensors.len(), 1);
        assert_eq!(got.tensors[0].bytes, 1);
        target_worker
    });

    // Serve all 10 `Event::Allocate` events (each rounded to 10 B) until the derivation's
    // `Event::Task` arrives (completing any earlier `Server::time_task` calibration task cleanly).
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    let mut allocated = 0usize;
    let task_id = loop {
        match transfer.wait_next_event(None, Some(deadline)).unwrap() {
            ::storage::client::Wait::Done((Event::Allocate { request, .. }, _)) => {
                let fd = memfd(&[0u8; 10]);
                let id = transfer
                    .submit(
                        &ServerRequest::Allocated {
                            request,
                            bytes: 10,
                            fabric: None,
                            failure: None,
                        },
                        &[fd.as_fd()],
                    )
                    .unwrap();
                assert!(matches!(
                    transfer.wait_response(id, None, Some(deadline)).unwrap(),
                    ::storage::client::Wait::Done(_)
                ));
                allocated += 1;
            }
            ::storage::client::Wait::Done((Event::Task { task, .. }, _)) if allocated == 10 => {
                break task;
            }
            ::storage::client::Wait::Done((Event::Task { task, .. }, _)) => {
                let id = transfer
                    .submit(
                        &ServerRequest::Copied {
                            task,
                            bytes: 0,
                            status: Some(TaskStatus::Complete),
                        },
                        &[],
                    )
                    .unwrap();
                assert!(matches!(
                    transfer.wait_response(id, None, Some(deadline)).unwrap(),
                    ::storage::client::Wait::Done(_)
                ));
            }
            ::storage::client::Wait::Done(_) => {}
            other => panic!("unexpected wait while driving Derive allocation: {other:?}"),
        }
    };

    // While the derivation copy is in flight (ledger booked all 1000 B: 900 B private + 100 B
    // physical derived storages), TransferServer retains its CUDA context and settles 150 B via
    // WindowBegin/WindowEnd. Zero ledger headroom remains, so the full 150 B must enter overruns
    // (triggering `Event::Reclaim(150)`).
    let wb = transfer
        .submit(&ServerRequest::WindowBegin { gpu: GPU }, &[])
        .unwrap();
    assert!(matches!(
        transfer.wait_response(wb, None, Some(deadline)).unwrap(),
        ::storage::client::Wait::Done(_)
    ));
    let we = transfer
        .submit(
            &ServerRequest::WindowEnd {
                gpu: GPU,
                total: 2000,
                tag: StorageTag::TransferContext,
                bytes: 150,
            },
            &[],
        )
        .unwrap();
    assert!(matches!(
        transfer.wait_response(we, None, Some(deadline)).unwrap(),
        ::storage::client::Wait::Done(_)
    ));

    match pred_head.wait_next_event(None, Some(deadline)).unwrap() {
        ::storage::client::Wait::Done((Event::Reclaim { gpu, bytes }, _)) => {
            assert_eq!(gpu, GPU);
            assert_eq!(bytes, 150);
        }
        other => panic!("expected Event::Reclaim(150) preserving rounding slack, got {other:?}"),
    }

    // Even when predecessor partially frees 60 B (`absorb_overruns` runs), the 100 B of physical
    // derived storages remain booked in `DeviceStorage`.
    pred_worker
        .reserve(GPU, 2000, Some(1000), vec![(StorageTag::Private, 840)])
        .unwrap();

    // Complete the derivation copy: all 10 tensors must publish cleanly without `QuotaExceeded`.
    let copied = transfer
        .submit(
            &ServerRequest::Copied {
                task: task_id,
                bytes: 10,
                status: Some(TaskStatus::Complete),
            },
            &[],
        )
        .unwrap();
    assert!(matches!(
        transfer
            .wait_response(copied, None, Some(deadline))
            .unwrap(),
        ::storage::client::Wait::Done(_)
    ));

    let _target_worker = target_thread.join().unwrap();
}

/// Regression test (`HANDOFF.md:1094-1098`, `#2221`): when a target GPU's VMM allocation
/// granularity was not reported by the Transfer Server at startup, `Request::Allocate`,
/// `Request::AllocateBatch`, and `Request::Derive` MUST all fail explicitly with
/// `ErrorKind::Unavailable` rather than falling back to granularity `1`.
#[test]
fn device_allocations_and_derive_refuse_gpu_without_startup_granularity() {
    use ::storage::protocol::{
        ErrorKind, Link, LinkBandwidth, LinkEnd, Location, Region, Request as ServerRequest,
        Rounds, Span, TensorRecord,
    };

    let (server, mut transfer, _transfer_keepalive, _handoff_dir) =
        crate::server::with_transfer_client();
    let host_link = Link {
        source: LinkEnd::Host,
        destination: LinkEnd::Host,
    };
    let meas_id = transfer
        .submit(
            &ServerRequest::Measured {
                bandwidths: storage::protocol::Bandwidths {
                    links: vec![LinkBandwidth {
                        link: host_link,
                        bytes_per_second: 1 << 30,
                    }],
                    ends: Vec::new(),
                    reads: Vec::new(),
                    pools: Vec::new(),
                    rows: Vec::new(),
                },
                contexts: Vec::new(),
                platform: None,
                granularities: Vec::new(),
            },
            &[],
        )
        .unwrap();
    transfer.wait_response(meas_id, None, None).unwrap();

    let mut daemon = head(&server.socket);
    let claim = daemon
        .claim(Claimant::Head, 1, vec![scope("text", 0)], Vec::new())
        .unwrap();
    let mut worker = epoch_worker(&server.socket, scope("text", 0), 1, claim);

    let host_loc = Location::Host { numa_node: None };
    let gpu_loc = Location::Device { gpu: GPU };
    let src_fd = memfd(&[0x5a; 16]);
    let mut src_tensor = tensor(key(1), "src", 0, 0, Sharing::Shared);
    src_tensor.bytes = 16;
    src_tensor.shape = vec![16];
    let _ = publish(&mut worker, vec![src_tensor], &[(host(16), src_fd.as_fd())]);
    let (found, _) = worker
        .get(vec![key(1)], Mode::Read, vec![host_loc])
        .unwrap();
    assert_eq!(found.tensors.len(), 1);

    let alloc_err = worker
        .allocate(gpu_loc, 16, None)
        .expect_err("allocate targeting a GPU without startup granularity must fail explicitly");
    assert!(
        matches!(
            alloc_err,
            ::storage::Error::Server {
                kind: ErrorKind::Unavailable,
                ..
            }
        ),
        "expected ErrorKind::Unavailable on Allocate without startup granularity, got {alloc_err:?}"
    );
    let batch_err = worker.allocate_batch(gpu_loc, vec![16, 16]).expect_err(
        "allocate_batch targeting a GPU without startup granularity must fail explicitly",
    );
    assert!(
        matches!(
            batch_err,
            ::storage::Error::Server {
                kind: ErrorKind::Unavailable,
                ..
            }
        ),
        "expected ErrorKind::Unavailable on AllocateBatch without startup granularity, got {batch_err:?}"
    );

    let err = worker
        .derive(
            vec![(
                gpu_loc,
                TensorRecord {
                    key: key(2),
                    name: "d_0".to_owned(),
                    storage: 0,
                    offset: 0,
                    bytes: 16,
                    dtype: "uint8".to_owned(),
                    shape: vec![16],
                    strides: vec![1],
                    access: Sharing::Shared,
                },
            )],
            vec![Span {
                source: Region::Tensor {
                    key: key(1),
                    at: Some(host_loc),
                },
                source_offset: 0,
                source_pitch: 16,
                destination: Region::Tensor {
                    key: key(2),
                    at: Some(gpu_loc),
                },
                destination_offset: 0,
                destination_pitch: 16,
                bytes: 16,
                rows: 1,
            }],
            Rounds::default(),
        )
        .expect_err("derive targeting a GPU without startup granularity must fail explicitly");
    assert!(
        matches!(
            err,
            ::storage::Error::Server {
                kind: ErrorKind::Unavailable,
                ..
            }
        ),
        "expected ErrorKind::Unavailable when startup granularity is absent, got {err:?}"
    );
}

/// Regression test (`#2232` P0-A): a high-priority `Request::Allocate` queued by a worker with a
/// lower `ClientId` than a reconnected Transfer Server must wake immediately when `Request::Measured`
/// arrives (even with empty `links`, so `time_task()` does not trigger another turn).
#[test]
fn high_priority_allocate_with_lower_client_id_wakes_on_measured_without_time_task() {
    use ::storage::protocol::{Event, Location, Request as ServerRequest};

    let (server, handoff, transfer_1, peer_1) = crate::server::with_transfer_handoff(1);
    let mut daemon = head(&server.socket);
    let claim = daemon
        .claim(Claimant::Head, 1, vec![scope("text", 0)], Vec::new())
        .unwrap();
    let mut worker = epoch_worker(&server.socket, scope("text", 0), 1, claim);

    // Disconnect the initial Transfer Server so the respawned Transfer Server receives a strictly
    // higher `ClientId` than `worker` and starts with `awaiting_measurement() == true`.
    drop(transfer_1);
    drop(peer_1);
    let (mut transfer_2, _peer_2) = handoff.accept();

    let gpu_loc = Location::Device { gpu: GPU };
    let alloc_thread = std::thread::spawn(move || {
        let (_, record, fd) = worker.allocate(gpu_loc, 7, None).unwrap();
        assert_eq!(record.bytes, 10);
        (worker, fd)
    });

    // Give the server a turn to park `worker`'s high-priority `Allocate` behind
    // `awaiting_measurement()`, verifying no `Event::Allocate` is dispatched prematurely.
    let quiet_deadline = std::time::Instant::now() + std::time::Duration::from_millis(50);
    assert!(
        matches!(
            transfer_2
                .wait_next_event(None, Some(quiet_deadline))
                .unwrap(),
            ::storage::client::Wait::TimedOut
        ),
        "Allocate must wait until Transfer Server reports Measured"
    );

    // Report `Measured` with empty `links` (so `time_task()` is NOT triggered) and GPU granularity.
    let meas_id = transfer_2
        .submit(
            &ServerRequest::Measured {
                bandwidths: ::storage::protocol::Bandwidths::default(),
                contexts: Vec::new(),
                platform: None,
                granularities: vec![(GPU, 10)],
            },
            &[],
        )
        .unwrap();
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    transfer_2
        .wait_response(meas_id, None, Some(deadline))
        .unwrap();

    // `serve_high_queues` fixed-point loop must immediately re-visit the lower-`ClientId` worker
    // and dispatch `Event::Allocate { bytes: 10 }` in the same turn.
    match transfer_2.wait_next_event(None, Some(deadline)).unwrap() {
        ::storage::client::Wait::Done((
            Event::Allocate {
                request,
                gpu,
                bytes,
            },
            _,
        )) => {
            assert_eq!(gpu, GPU);
            assert_eq!(bytes, 10);
            let fd = memfd(&[0u8; 10]);
            let id = transfer_2
                .submit(
                    &ServerRequest::Allocated {
                        request,
                        bytes: 10,
                        fabric: None,
                        failure: None,
                    },
                    &[fd.as_fd()],
                )
                .unwrap();
            transfer_2.wait_response(id, None, Some(deadline)).unwrap();
        }
        other => panic!("expected Event::Allocate(10) immediately after Measured, got {other:?}"),
    }

    let (_worker, _fd) = alloc_thread.join().unwrap();
}

/// Regression test (`#2232` P0-B): a `Request::Derive` suspended in `ReclaimQueue` that hits
/// `awaiting_measurement() -> Handling::Wait` during `drain_freed_gpus()` must wake immediately
/// when `Request::Measured` arrives, even without further frees or `time_task()`.
#[test]
fn reclaim_queue_derive_wakes_on_transfer_measured() {
    use ::storage::protocol::{
        Event, Location, Region, Request as ServerRequest, Rounds, Span, TaskStatus, TensorRecord,
    };

    let (server, handoff, mut transfer_1, peer_1) = crate::server::with_transfer_handoff(1);
    let deadline = || std::time::Instant::now() + std::time::Duration::from_secs(5);
    let meas_1 = transfer_1
        .submit(
            &ServerRequest::Measured {
                bandwidths: ::storage::protocol::Bandwidths::default(),
                contexts: Vec::new(),
                platform: None,
                granularities: vec![(GPU, 10)],
            },
            &[],
        )
        .unwrap();
    transfer_1
        .wait_response(meas_1, None, Some(deadline()))
        .unwrap();

    let mut daemon = head(&server.socket);
    let claim = daemon
        .claim(Claimant::Head, 1, vec![scope("text", 0)], Vec::new())
        .unwrap();
    daemon.publish(vec![1]).unwrap();
    daemon
        .claim(Claimant::Head, 2, vec![scope("text", 0)], Vec::new())
        .unwrap();
    let mut pred_head = pass_head(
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

    // Epoch 1 holds 995/1000 private + a 10 B host source tensor.
    pred_worker
        .reserve(GPU, 2000, Some(1000), vec![(StorageTag::Private, 995)])
        .unwrap();
    let src_fd = memfd(&[0x5a; 10]);
    let mut src_tensor = tensor(key(1), "src", 0, 0, Sharing::Shared);
    src_tensor.bytes = 10;
    src_tensor.shape = vec![10];
    let _ = publish(
        &mut pred_worker,
        vec![src_tensor],
        &[(host(10), src_fd.as_fd())],
    );

    // Epoch 2 derives a 10 B GPU tensor (5 B shortfall) -> suspends in `ReclaimQueue`.
    let host_loc = Location::Host { numa_node: None };
    let gpu_loc = Location::Device { gpu: GPU };
    let socket = server.socket.clone();
    let target_thread = std::thread::spawn(move || {
        let mut target_worker = epoch_worker(&socket, scope("text", 0), 2, claim);
        let (found, _) = target_worker
            .get(vec![key(1)], Mode::Read, vec![host_loc])
            .unwrap();
        assert_eq!(found.tensors.len(), 1);
        let observed = target_worker
            .derive(
                vec![(
                    gpu_loc,
                    TensorRecord {
                        key: key(2),
                        name: "d_0".to_owned(),
                        storage: 0,
                        offset: 0,
                        bytes: 10,
                        dtype: "uint8".to_owned(),
                        shape: vec![10],
                        strides: vec![1],
                        access: Sharing::Shared,
                    },
                )],
                vec![Span {
                    source: Region::Tensor {
                        key: key(1),
                        at: Some(host_loc),
                    },
                    source_offset: 0,
                    source_pitch: 10,
                    destination: Region::Tensor {
                        key: key(2),
                        at: Some(gpu_loc),
                    },
                    destination_offset: 0,
                    destination_pitch: 10,
                    bytes: 10,
                    rows: 1,
                }],
                Rounds::default(),
            )
            .unwrap();
        assert_eq!(observed, 10);
        target_worker
    });

    match pred_head.wait_next_event(None, Some(deadline())).unwrap() {
        ::storage::client::Wait::Done((Event::Reclaim { gpu, bytes }, _)) => {
            assert_eq!(gpu, GPU);
            assert_eq!(bytes, 5);
        }
        other => panic!("expected Event::Reclaim(5) for Derive, got {other:?}"),
    }

    // Reconnect Transfer Server while `Derive` is suspended in `ReclaimQueue` so
    // `awaiting_measurement() == true`.
    drop(transfer_1);
    drop(peer_1);
    let (mut transfer_2, _peer_2) = handoff.accept();

    // Free space and report `Reclaimed` while `transfer_2` has not yet sent `Measured`:
    // `begin_derive_inner` returns `Handling::Wait` -> `RetryLater`, keeping `Derive` queued.
    pred_worker
        .reserve(GPU, 2000, Some(1000), vec![(StorageTag::Private, 990)])
        .unwrap();
    pred_head.reclaimed(GPU, false).unwrap();

    // Now report `Measured` with empty `links`: `on_any_gpu_space_freed()` must wake `Derive`
    // immediately from `ReclaimQueue`.
    let meas_2 = transfer_2
        .submit(
            &ServerRequest::Measured {
                bandwidths: ::storage::protocol::Bandwidths::default(),
                contexts: Vec::new(),
                platform: None,
                granularities: vec![(GPU, 10)],
            },
            &[],
        )
        .unwrap();
    transfer_2
        .wait_response(meas_2, None, Some(deadline()))
        .unwrap();

    let mut allocated = false;
    loop {
        match transfer_2.wait_next_event(None, Some(deadline())).unwrap() {
            ::storage::client::Wait::Done((
                Event::Allocate {
                    request,
                    gpu,
                    bytes,
                },
                _,
            )) => {
                assert_eq!(gpu, GPU);
                assert_eq!(bytes, 10);
                let fd = memfd(&[0u8; 10]);
                let id = transfer_2
                    .submit(
                        &ServerRequest::Allocated {
                            request,
                            bytes: 10,
                            fabric: None,
                            failure: None,
                        },
                        &[fd.as_fd()],
                    )
                    .unwrap();
                transfer_2
                    .wait_response(id, None, Some(deadline()))
                    .unwrap();
                allocated = true;
            }
            ::storage::client::Wait::Done((Event::Task { task, .. }, _)) if allocated => {
                let id = transfer_2
                    .submit(
                        &ServerRequest::Copied {
                            task,
                            bytes: 10,
                            status: Some(TaskStatus::Complete),
                        },
                        &[],
                    )
                    .unwrap();
                transfer_2
                    .wait_response(id, None, Some(deadline()))
                    .unwrap();
                break;
            }
            ::storage::client::Wait::Done(_) => {}
            other => panic!("expected Derive Allocate+Task after Measured, got {other:?}"),
        }
    }

    let _target_worker = target_thread.join().unwrap();
}

/// Regression test (`#2232` P1): `Request::Restore` guards disconnected Transfer Server
/// (`ErrorKind::Unavailable` without evicting live epochs) and `awaiting_measurement()`
/// (`Handling::Wait` until `Request::Measured` arrives) before querying `gpu_granularity()`.
#[test]
fn restore_guards_disconnected_transfer_and_startup_measurement() {
    use ::storage::protocol::{Event, Location, Request as ServerRequest, TaskStatus};

    let (server, handoff, mut transfer_1, peer_1) = crate::server::with_transfer_handoff(1);
    let deadline = || std::time::Instant::now() + std::time::Duration::from_secs(5);
    let meas_1 = transfer_1
        .submit(
            &ServerRequest::Measured {
                bandwidths: ::storage::protocol::Bandwidths::default(),
                contexts: Vec::new(),
                platform: None,
                granularities: vec![(GPU, 10)],
            },
            &[],
        )
        .unwrap();
    transfer_1
        .wait_response(meas_1, None, Some(deadline()))
        .unwrap();

    let mut daemon = head(&server.socket);
    let claim = daemon
        .claim(Claimant::Head, 1, vec![scope("text", 0)], Vec::new())
        .unwrap();
    daemon.publish(vec![1]).unwrap();
    let mut worker_1 = epoch_worker(&server.socket, scope("text", 0), 1, claim);

    // Publish one 10 B GPU weight on epoch 1, then offload it to host storage.
    let gpu_loc = Location::Device { gpu: GPU };
    let alloc_thread = std::thread::spawn(move || {
        let (storage, record, fd) = worker_1.allocate(gpu_loc, 10, None).unwrap();
        assert_eq!(record.bytes, 10);
        let mut t = tensor(key(1), "w0", 0, 0, Sharing::Shared);
        t.bytes = 10;
        t.shape = vec![10];
        worker_1.put(vec![storage], vec![t]).unwrap();
        (worker_1, fd)
    });
    match transfer_1.wait_next_event(None, Some(deadline())).unwrap() {
        ::storage::client::Wait::Done((Event::Allocate { request, bytes, .. }, _)) => {
            assert_eq!(bytes, 10);
            let fd = memfd(&[0u8; 10]);
            let id = transfer_1
                .submit(
                    &ServerRequest::Allocated {
                        request,
                        bytes: 10,
                        fabric: None,
                        failure: None,
                    },
                    &[fd.as_fd()],
                )
                .unwrap();
            transfer_1
                .wait_response(id, None, Some(deadline()))
                .unwrap();
        }
        other => panic!("expected Event::Allocate(10) for initial weight, got {other:?}"),
    }
    let (mut worker_1, _weight_fd) = alloc_thread.join().unwrap();

    let offload_thread = std::thread::spawn(move || {
        let moved = daemon.offload(1).unwrap();
        assert_eq!(moved, (1, 10));
        daemon
    });
    let mut offload_copied = false;
    loop {
        match transfer_1.wait_next_event(None, Some(deadline())).unwrap() {
            ::storage::client::Wait::Done((Event::Task { task, .. }, _)) => {
                let id = transfer_1
                    .submit(
                        &ServerRequest::Copied {
                            task,
                            bytes: 10,
                            status: Some(TaskStatus::Complete),
                        },
                        &[],
                    )
                    .unwrap();
                transfer_1
                    .wait_response(id, None, Some(deadline()))
                    .unwrap();
                offload_copied = true;
            }
            ::storage::client::Wait::Done((Event::StoragesReleased { storages }, _)) => {
                let id = transfer_1
                    .submit(&ServerRequest::Released { storages }, &[])
                    .unwrap();
                transfer_1
                    .wait_response(id, None, Some(deadline()))
                    .unwrap();
                if offload_copied {
                    break;
                }
            }
            ::storage::client::Wait::Done(_) => {}
            other => panic!("expected offload Event::Task/StoragesReleased, got {other:?}"),
        }
    }
    let mut daemon = offload_thread.join().unwrap();

    // Epoch 2 occupies 995/1000 on GPU (5 B free) so a live Restore triggers `Event::Reclaim(5)`.
    daemon
        .claim(Claimant::Head, 2, vec![scope("text", 0)], Vec::new())
        .unwrap();
    let mut epoch2_head = pass_head(
        &server.socket,
        Role::Head {
            deployment: "model".to_owned(),
            epoch: 2,
            generation: 1,
            claim: Some(claim),
        },
    )
    .unwrap();
    let mut epoch2_worker = epoch_worker(&server.socket, scope("text", 0), 2, claim);
    epoch2_worker
        .reserve(GPU, 2000, Some(1000), vec![(StorageTag::Private, 995)])
        .unwrap();

    // 1) Disconnect Transfer Server: `calibration.granularities` still caches `(GPU, 10)`, yet
    //    `Restore` must fail fast with `Unavailable` BEFORE entering `ReclaimQueue` (no reclaim).
    drop(transfer_1);
    drop(peer_1);
    let wait_disconnect = std::time::Instant::now() + std::time::Duration::from_secs(2);
    loop {
        match worker_1.allocate(gpu_loc, 10, None) {
            Err(::storage::Error::Server {
                kind: ErrorKind::Unavailable,
                ..
            }) => break,
            other => {
                assert!(
                    std::time::Instant::now() < wait_disconnect,
                    "Transfer Server disconnect not observed in time; last allocate: {other:?}"
                );
                std::thread::sleep(std::time::Duration::from_millis(5));
            }
        }
    }
    assert_eq!(server_error(daemon.restore(1)), ErrorKind::Unavailable);
    let quiet = std::time::Instant::now() + std::time::Duration::from_millis(50);
    assert!(
        matches!(
            epoch2_head.wait_next_event(None, Some(quiet)).unwrap(),
            ::storage::client::Wait::TimedOut
        ),
        "Restore with disconnected Transfer Server must not trigger Event::Reclaim"
    );

    // 2) Reconnect Transfer Server (`awaiting_measurement() == true`): `Restore` must wait via
    //    `Handling::Wait` rather than failing or reclaiming prematurely, then proceed after
    //    `Request::Measured` arrives.
    let (mut transfer_2, _peer_2) = handoff.accept();
    let restore_thread = std::thread::spawn(move || {
        let moved = daemon.restore(1).unwrap();
        assert_eq!(moved, (1, 10));
        daemon
    });
    let quiet = std::time::Instant::now() + std::time::Duration::from_millis(50);
    assert!(
        matches!(
            epoch2_head.wait_next_event(None, Some(quiet)).unwrap(),
            ::storage::client::Wait::TimedOut
        ),
        "Restore must wait while Transfer Server awaits startup measurement"
    );

    let meas_2 = transfer_2
        .submit(
            &ServerRequest::Measured {
                bandwidths: ::storage::protocol::Bandwidths::default(),
                contexts: Vec::new(),
                platform: None,
                granularities: vec![(GPU, 10)],
            },
            &[],
        )
        .unwrap();
    transfer_2
        .wait_response(meas_2, None, Some(deadline()))
        .unwrap();

    match epoch2_head.wait_next_event(None, Some(deadline())).unwrap() {
        ::storage::client::Wait::Done((Event::Reclaim { gpu, bytes }, _)) => {
            assert_eq!(gpu, GPU);
            assert_eq!(bytes, 5);
        }
        other => panic!("expected Event::Reclaim(5) for Restore after Measured, got {other:?}"),
    }
    epoch2_worker
        .reserve(GPU, 2000, Some(1000), vec![(StorageTag::Private, 990)])
        .unwrap();
    epoch2_head.reclaimed(GPU, false).unwrap();

    let mut restored_alloc = false;
    let mut restored_copied = false;
    loop {
        match transfer_2.wait_next_event(None, Some(deadline())).unwrap() {
            ::storage::client::Wait::Done((
                Event::Allocate {
                    request,
                    gpu,
                    bytes,
                },
                _,
            )) => {
                assert_eq!(gpu, GPU);
                assert_eq!(bytes, 10);
                let fd = memfd(&[0u8; 10]);
                let id = transfer_2
                    .submit(
                        &ServerRequest::Allocated {
                            request,
                            bytes: 10,
                            fabric: None,
                            failure: None,
                        },
                        &[fd.as_fd()],
                    )
                    .unwrap();
                transfer_2
                    .wait_response(id, None, Some(deadline()))
                    .unwrap();
                restored_alloc = true;
            }
            ::storage::client::Wait::Done((Event::Task { task, .. }, _)) if restored_alloc => {
                let id = transfer_2
                    .submit(
                        &ServerRequest::Copied {
                            task,
                            bytes: 10,
                            status: Some(TaskStatus::Complete),
                        },
                        &[],
                    )
                    .unwrap();
                transfer_2
                    .wait_response(id, None, Some(deadline()))
                    .unwrap();
                restored_copied = true;
            }
            ::storage::client::Wait::Done((Event::StoragesReleased { storages }, _)) => {
                let id = transfer_2
                    .submit(&ServerRequest::Released { storages }, &[])
                    .unwrap();
                transfer_2
                    .wait_response(id, None, Some(deadline()))
                    .unwrap();
                if restored_copied {
                    break;
                }
            }
            ::storage::client::Wait::Done(_) => {}
            other => panic!("expected Restore Allocate+Task+StoragesReleased, got {other:?}"),
        }
    }

    let _daemon = restore_thread.join().unwrap();
}

/// The Transfer Server learns that a device storage it was given is freed through the storage's
/// release alone, while it still holds the storage's allocation: it reports the release only once
/// the mappings of the allocations it takes back in that release are torn down, so the server
/// keeps the bytes among those still leaving the GPU until they have left it, and admits no new
/// device storage into them before.
#[test]
fn a_freed_storage_reaches_the_transfer_server_while_it_holds_the_allocation() {
    use ::storage::protocol::{Allocation, Event, Location, Request as ServerRequest, TaskStatus};

    let (server, _handoff, mut transfer, _peer) = crate::server::with_transfer_handoff(1);
    let deadline = || std::time::Instant::now() + std::time::Duration::from_secs(5);
    let measured = transfer
        .submit(
            &ServerRequest::Measured {
                bandwidths: ::storage::protocol::Bandwidths::default(),
                contexts: Vec::new(),
                platform: None,
                granularities: vec![(GPU, 10)],
            },
            &[],
        )
        .unwrap();
    transfer
        .wait_response(measured, None, Some(deadline()))
        .unwrap();

    let mut daemon = head(&server.socket);
    let claim = daemon
        .claim(Claimant::Head, 1, vec![scope("text", 0)], Vec::new())
        .unwrap();
    daemon.publish(vec![1]).unwrap();
    let mut worker_1 = epoch_worker(&server.socket, scope("text", 0), 1, claim);

    // Epoch 1 publishes one 10-byte weight on the GPU.
    let allocating = std::thread::spawn(move || {
        let (storage, _, fd) = worker_1
            .allocate(Location::Device { gpu: GPU }, 10, None)
            .unwrap();
        let mut weight = tensor(key(1), "w0", 0, 0, Sharing::Shared);
        weight.bytes = 10;
        weight.shape = vec![10];
        worker_1.put(vec![storage], vec![weight]).unwrap();
        (worker_1, storage, fd)
    });
    match transfer.wait_next_event(None, Some(deadline())).unwrap() {
        ::storage::client::Wait::Done((Event::Allocate { request, bytes, .. }, _)) => {
            let fd = memfd(&[0u8; 10]);
            let id = transfer
                .submit(
                    &ServerRequest::Allocated {
                        request,
                        bytes,
                        fabric: None,
                        failure: None,
                    },
                    &[fd.as_fd()],
                )
                .unwrap();
            transfer.wait_response(id, None, Some(deadline())).unwrap();
        }
        other => panic!("expected Event::Allocate for the weight, got {other:?}"),
    }
    let (_worker_1, weight_storage, _weight_fd) = allocating.join().unwrap();
    let weight_allocation = Allocation::Storage {
        storage: weight_storage,
    };

    // Moving the weight to host storage gives the Transfer Server the GPU storage's allocation
    // for the copy and frees the GPU storage once the copy ended.
    let offloading = std::thread::spawn(move || {
        assert_eq!(daemon.offload(1).unwrap(), (1, 10));
        daemon
    });
    let mut holds_weight = false;
    loop {
        match transfer.wait_next_event(None, Some(deadline())).unwrap() {
            ::storage::client::Wait::Done((Event::Allocation { allocation, .. }, _)) => {
                if allocation == weight_allocation {
                    holds_weight = true;
                }
            }
            ::storage::client::Wait::Done((Event::AllocationReleased { allocation }, _)) => {
                assert_ne!(
                    allocation, weight_allocation,
                    "the freed GPU storage's allocation was taken back ahead of its release"
                );
            }
            ::storage::client::Wait::Done((Event::Task { task, .. }, _)) => {
                let id = transfer
                    .submit(
                        &ServerRequest::Copied {
                            task,
                            bytes: 10,
                            status: Some(TaskStatus::Complete),
                        },
                        &[],
                    )
                    .unwrap();
                transfer.wait_response(id, None, Some(deadline())).unwrap();
            }
            ::storage::client::Wait::Done((Event::StoragesReleased { storages }, _)) => {
                let released_weight = storages.contains(&weight_storage);
                let id = transfer
                    .submit(&ServerRequest::Released { storages }, &[])
                    .unwrap();
                transfer.wait_response(id, None, Some(deadline())).unwrap();
                if released_weight {
                    break;
                }
            }
            ::storage::client::Wait::Done(_) => {}
            other => panic!("expected the offload's events, got {other:?}"),
        }
    }
    assert!(
        holds_weight,
        "the Transfer Server was given the weight's allocation for the copy"
    );
    offloading.join().unwrap();
}

/// Regression test (`#2174`/`#2175` Defect A):
/// 1. When `window_end` encounters `Refusal::OutsideExceeded`, it MUST still execute
///    `ReclaimInput::ExitWindow` unconditionally so the GPU's exclusive `MeasuredWindow` never
///    leaks permanently and subsequent `window_begin` / `reserve` callers proceed cleanly.
/// 2. When `Request::Quota` (`reserve_with_outside_limit`) already violates `OutsideBound`, it
///    MUST fail immediately with `ErrorKind::Quota` even while another process holds an active
///    `MeasuredWindow`, rather than queuing in `Waiter::Quota`.
#[test]
fn window_end_outside_exceeded_releases_window_and_reserve_fails_fast_on_outside_bound() {
    use ::storage::protocol::ErrorKind;

    let server = crate::server::with_stand_in();
    let mut daemon = head(&server.socket);
    let claim = daemon
        .claim(Claimant::Head, 1, vec![scope("text", 0)], Vec::new())
        .unwrap();
    let mut worker_win = epoch_worker(&server.socket, scope("text", 0), 1, claim);
    let mut worker_main = epoch_worker(&server.socket, scope("text", 0), 1, claim);

    // Establish a 1000-byte outside-quota cap (`StorageTag::Sanitizer`) on `GPU`.
    worker_main
        .reserve_with_outside_limit(
            GPU,
            2000,
            Some(1000),
            Some(1000),
            vec![(StorageTag::Sanitizer, 200)],
        )
        .unwrap();

    // 1. `worker_win` enters the GPU measurement window and settles 1500 B (`> 1000` outside cap):
    //    `window_end` must refuse with `ErrorKind::Quota` AND unconditionally exit the window.
    worker_win.window_begin(GPU).unwrap();
    let err = worker_win
        .window_end(GPU, 2000, StorageTag::Sanitizer, 1500)
        .expect_err("window_end past outside_limit must be refused");
    assert!(
        matches!(
            err,
            ::storage::Error::Server {
                kind: ErrorKind::Quota,
                ..
            }
        ),
        "expected ErrorKind::Quota on OutsideExceeded window_end, got {err:?}"
    );

    // Because `window_end` exited the exclusive window on error, `worker_main` immediately enters
    // and exits a new window (previously this deadlocked forever on the leaked `window_holder`).
    worker_main.window_begin(GPU).unwrap();
    worker_main
        .window_end(GPU, 2000, StorageTag::Sanitizer, 300)
        .unwrap();

    // 2. While `worker_win` actively holds the exclusive `MeasuredWindow`, a `reserve` on
    //    `worker_main` that exceeds `OutsideBound` (1500 > 1000) MUST fail fast without blocking
    //    behind `worker_win`'s window in `Waiter::Quota`.
    worker_win.window_begin(GPU).unwrap();
    let fast_err = worker_main
        .reserve_with_outside_limit(
            GPU,
            2000,
            Some(1000),
            Some(1000),
            vec![(StorageTag::Sanitizer, 1500)],
        )
        .expect_err("reserve exceeding OutsideBound must fail fast while another window is held");
    assert!(
        matches!(
            fast_err,
            ::storage::Error::Server {
                kind: ErrorKind::Quota,
                ..
            }
        ),
        "expected immediate ErrorKind::Quota on OutsideBound violation, got {fast_err:?}"
    );

    // Closing `worker_win`'s window lets a valid in-bounds `reserve` succeed cleanly.
    worker_win
        .window_end(GPU, 2000, StorageTag::Sanitizer, 400)
        .unwrap();
    worker_main
        .reserve_with_outside_limit(
            GPU,
            2000,
            Some(1000),
            Some(1000),
            vec![(StorageTag::Sanitizer, 800)],
        )
        .unwrap();
}

/// Regression test: when the Transfer Server retains its CUDA context during an epoch switch
/// (`WindowEnd(StorageTag::TransferContext)` creating an overrun while epoch 1 holds `CacheSegment`s and
/// starting epoch 2 holds only non-segment storage), `ReclaimQueue`'s overrun demand must target
/// ONLY
/// epoch 1 (never epoch 2), so epoch 2's subsequent `Reserve(StorageTag::Private)` suspends cleanly on
/// `ReclaimQueue` instead of failing immediately with `Quota`, and `ReclaimQueue`'s standing overrun demand clears once
/// pending entries resolve.
#[test]
fn transfer_server_overrun_does_not_poison_starting_successor_private_reserve() {
    use ::storage::protocol::{
        Event, Link, LinkBandwidth, LinkEnd, Location, Request as ServerRequest, Segment,
    };

    let (server, mut transfer, _transfer_keepalive, _handoff_dir) =
        crate::server::with_transfer_client();
    let host_link = Link {
        source: LinkEnd::Host,
        destination: LinkEnd::Host,
    };
    let meas_id = transfer
        .submit(
            &ServerRequest::Measured {
                bandwidths: ::storage::protocol::Bandwidths {
                    links: vec![LinkBandwidth {
                        link: host_link,
                        bytes_per_second: 1 << 30,
                    }],
                    ..::storage::protocol::Bandwidths::default()
                },
                contexts: Vec::new(),
                platform: None,
                granularities: vec![(GPU, 10)],
            },
            &[],
        )
        .unwrap();
    transfer.wait_response(meas_id, None, None).unwrap();

    let mut daemon = head(&server.socket);
    let claim = daemon
        .claim(Claimant::Head, 1, vec![scope("text", 0)], Vec::new())
        .unwrap();
    daemon.publish(vec![1]).unwrap();
    daemon
        .claim(Claimant::Head, 2, vec![scope("text", 0)], Vec::new())
        .unwrap();

    // Predecessor epoch 1 head + worker holding a 900-byte CacheSegment (filling 950 / 1000 quota).
    let mut pred_head = pass_head(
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
        .reserve(GPU, 2000, Some(1000), vec![(StorageTag::Process, 50)])
        .unwrap();

    let alloc_thread = std::thread::spawn(move || {
        let mut w = pred_worker;
        let (sid, record, _) = w
            .allocate(
                Location::Device { gpu: GPU },
                900,
                Some(Segment {
                    epoch: 1,
                    ordinal: 0,
                }),
            )
            .unwrap();
        assert_eq!(record.bytes, 900);
        (w, sid)
    });
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    loop {
        match transfer.wait_next_event(None, Some(deadline)).unwrap() {
            ::storage::client::Wait::Done((Event::Allocate { request, .. }, _)) => {
                let fd = memfd(&[0u8; 900]);
                let id = transfer
                    .submit(
                        &ServerRequest::Allocated {
                            request,
                            bytes: 900,
                            fabric: None,
                            failure: None,
                        },
                        &[fd.as_fd()],
                    )
                    .unwrap();
                assert!(matches!(
                    transfer.wait_response(id, None, Some(deadline)).unwrap(),
                    ::storage::client::Wait::Done(_)
                ));
                break;
            }
            ::storage::client::Wait::Done(_) => {}
            other => panic!("unexpected event allocating epoch 1 cache segment: {other:?}"),
        }
    }
    let (mut pred_worker, seg_id) = alloc_thread.join().unwrap();
    pred_worker
        .put(
            vec![seg_id],
            vec![tensor(key(0x55), "arena", 0, 0, Sharing::Private)],
        )
        .unwrap();

    // Starting successor epoch 2 head + worker holding only 50 B of process storage (0 CacheSegments,
    // bringing GPU usage to 1000 / 1000).
    let mut succ_head = pass_head(
        &server.socket,
        Role::Head {
            deployment: "model".to_owned(),
            epoch: 2,
            generation: 2,
            claim: Some(claim),
        },
    )
    .unwrap();
    let mut succ_worker = epoch_worker(&server.socket, scope("text", 0), 2, claim);
    succ_worker
        .reserve(GPU, 2000, Some(1000), vec![(StorageTag::Process, 50)])
        .unwrap();

    // Transfer Server retains its CUDA context (200 B overrun on the full GPU).
    let wb = transfer
        .submit(&ServerRequest::WindowBegin { gpu: GPU }, &[])
        .unwrap();
    transfer.wait_response(wb, None, Some(deadline)).unwrap();
    let we = transfer
        .submit(
            &ServerRequest::WindowEnd {
                gpu: GPU,
                total: 2000,
                tag: StorageTag::TransferContext,
                bytes: 200,
            },
            &[],
        )
        .unwrap();
    transfer.wait_response(we, None, Some(deadline)).unwrap();

    // ONLY epoch 1 must receive `Event::Reclaim(200)`; epoch 2 must NOT be poisoned as a target.
    match pred_head.wait_next_event(None, Some(deadline)).unwrap() {
        ::storage::client::Wait::Done((Event::Reclaim { gpu, bytes }, _)) => {
            assert_eq!(gpu, GPU);
            assert_eq!(bytes, 200);
        }
        other => panic!("expected Event::Reclaim(200) on epoch 1, got {other:?}"),
    }
    assert!(
        matches!(
            succ_head
                .wait_next_event(
                    None,
                    Some(std::time::Instant::now() + std::time::Duration::from_millis(50))
                )
                .unwrap(),
            ::storage::client::Wait::TimedOut
        ),
        "starting successor epoch 2 must not receive overrun Event::Reclaim"
    );

    // While the Transfer Server overrun is still active, epoch 2 reserves `StorageTag::Private` (150 B):
    // it must suspend and wait for epoch 1 to reclaim, NEVER fail immediately with `Quota`.
    let succ_thread = std::thread::spawn(move || {
        succ_worker
            .reserve(GPU, 2000, None, vec![(StorageTag::Private, 150)])
            .expect(
                "successor StorageTag::Private reserve must suspend behind overrun, not fail Quota",
            );
        // After pending resolves, a follow-up `StorageTag::Private` reserve must also succeed cleanly.
        succ_worker
            .reserve(GPU, 2000, None, vec![(StorageTag::Private, 250)])
            .expect("follow-up StorageTag::Private reserve must not see stale overrun demand");
        succ_worker
    });

    // Give epoch 2's reserve a moment to reach the server while the overrun is still unabsorbed.
    std::thread::sleep(std::time::Duration::from_millis(50));

    // Predecessor releases its 900-byte CacheSegment and reports `Reclaimed` -> overrun absorbs,
    // epoch 2's held `StorageTag::Private` reserves succeed, and `Event::LiftReclaim` reaches epoch 1.
    pred_worker.retain(Vec::new(), Vec::new()).unwrap();
    pred_head.reclaimed(GPU, false).unwrap();

    let _succ_worker = succ_thread.join().unwrap();
}

/// Regression test for `#442` #1 (same-deployment epoch monotonicity): when older epoch 1 triggers
/// a `WindowEnd` overrun (or a guarded raise) while starting successor epoch 2 already holds
/// `CacheSegment`s and has a pending admission in `ReclaimQueue`, epoch 1 must NEVER target epoch 2
/// or evict epoch 2's pending admission. Instead, epoch 1 self-absorbs its own overrun, and once
/// epoch 1 releases KV cache, epoch 2's pending admission succeeds cleanly.
#[test]
fn older_epoch_overrun_and_raise_never_target_newer_same_deployment_epoch() {
    use ::storage::protocol::{
        Event, Link, LinkBandwidth, LinkEnd, Location, Request as ServerRequest, Segment,
    };

    let (server, mut transfer, _transfer_keepalive, _handoff_dir) =
        crate::server::with_transfer_client();
    let host_link = Link {
        source: LinkEnd::Host,
        destination: LinkEnd::Host,
    };
    let meas_id = transfer
        .submit(
            &ServerRequest::Measured {
                bandwidths: ::storage::protocol::Bandwidths {
                    links: vec![LinkBandwidth {
                        link: host_link,
                        bytes_per_second: 1 << 30,
                    }],
                    ..::storage::protocol::Bandwidths::default()
                },
                contexts: Vec::new(),
                platform: None,
                granularities: vec![(GPU, 10)],
            },
            &[],
        )
        .unwrap();
    transfer.wait_response(meas_id, None, None).unwrap();

    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
    let mut daemon = head(&server.socket);
    let claim = daemon
        .claim(Claimant::Head, 1, vec![scope("text", 0)], Vec::new())
        .unwrap();
    daemon.publish(vec![1]).unwrap();
    daemon
        .claim(Claimant::Head, 2, vec![scope("text", 0)], Vec::new())
        .unwrap();

    // Epoch 1 head + worker: 50 B process + 700 B CacheSegment = 750 B.
    let mut pred_head = pass_head(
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
        .reserve(GPU, 2000, Some(1000), vec![(StorageTag::Process, 50)])
        .unwrap();

    let pred_alloc = std::thread::spawn(move || {
        let (sid, record, _) = pred_worker
            .allocate(
                Location::Device { gpu: GPU },
                700,
                Some(Segment {
                    epoch: 1,
                    ordinal: 0,
                }),
            )
            .unwrap();
        assert_eq!(record.bytes, 700);
        (pred_worker, sid)
    });
    loop {
        match transfer.wait_next_event(None, Some(deadline)).unwrap() {
            ::storage::client::Wait::Done((Event::Allocate { request, .. }, _)) => {
                let fd = memfd(&[0u8; 700]);
                let id = transfer
                    .submit(
                        &ServerRequest::Allocated {
                            request,
                            bytes: 700,
                            fabric: None,
                            failure: None,
                        },
                        &[fd.as_fd()],
                    )
                    .unwrap();
                assert!(matches!(
                    transfer.wait_response(id, None, Some(deadline)).unwrap(),
                    ::storage::client::Wait::Done(_)
                ));
                break;
            }
            ::storage::client::Wait::Done(_) => {}
            other => panic!("unexpected event allocating epoch 1 cache segment: {other:?}"),
        }
    }
    let (mut pred_worker, pred_seg_id) = pred_alloc.join().unwrap();
    pred_worker
        .put(
            vec![pred_seg_id],
            vec![tensor(key(0x61), "arena", 0, 0, Sharing::Private)],
        )
        .unwrap();

    // Epoch 2 head + worker: 50 B process + 200 B CacheSegment = 250 B (total 1000 / 1000).
    let mut succ_head = pass_head(
        &server.socket,
        Role::Head {
            deployment: "model".to_owned(),
            epoch: 2,
            generation: 2,
            claim: Some(claim),
        },
    )
    .unwrap();
    let mut succ_worker = epoch_worker(&server.socket, scope("text", 0), 2, claim);
    succ_worker
        .reserve(GPU, 2000, Some(1000), vec![(StorageTag::Process, 50)])
        .unwrap();
    let succ_alloc = std::thread::spawn(move || {
        let (sid, record, _) = succ_worker
            .allocate(
                Location::Device { gpu: GPU },
                200,
                Some(Segment {
                    epoch: 2,
                    ordinal: 0,
                }),
            )
            .unwrap();
        assert_eq!(record.bytes, 200);
        (succ_worker, sid)
    });
    loop {
        match transfer.wait_next_event(None, Some(deadline)).unwrap() {
            ::storage::client::Wait::Done((Event::Allocate { request, .. }, _)) => {
                let fd = memfd(&[0u8; 200]);
                let id = transfer
                    .submit(
                        &ServerRequest::Allocated {
                            request,
                            bytes: 200,
                            fabric: None,
                            failure: None,
                        },
                        &[fd.as_fd()],
                    )
                    .unwrap();
                assert!(matches!(
                    transfer.wait_response(id, None, Some(deadline)).unwrap(),
                    ::storage::client::Wait::Done(_)
                ));
                break;
            }
            ::storage::client::Wait::Done(_) => {}
            other => panic!("unexpected event allocating epoch 2 cache segment: {other:?}"),
        }
    }
    let (mut succ_worker, succ_seg_id) = succ_alloc.join().unwrap();
    succ_worker
        .put(
            vec![succ_seg_id],
            vec![tensor(key(0x62), "arena", 0, 0, Sharing::Private)],
        )
        .unwrap();

    // Epoch 2 queues a 150 B admission; epoch 1 receives `Event::Reclaim(150)`.
    let succ_thread = std::thread::spawn(move || {
        succ_worker
            .reserve(GPU, 2000, None, vec![(StorageTag::Private, 150)])
            .expect("epoch 2 pending reserve must not be evicted by epoch 1 overrun");
        succ_worker
    });
    match pred_head.wait_next_event(None, Some(deadline)).unwrap() {
        ::storage::client::Wait::Done((Event::Reclaim { gpu, bytes }, _)) => {
            assert_eq!(gpu, GPU);
            assert_eq!(bytes, 150);
        }
        other => panic!("expected Event::Reclaim(150) on epoch 1, got {other:?}"),
    }

    // While epoch 2 is queued in `ReclaimQueue` AND holds `cache_segment 2/0`, older epoch 1
    // settles a 200 B `WindowEnd` overrun: epoch 1 must self-absorb and must NOT target epoch 2
    // or evict epoch 2's pending reserve. Epoch 1 is told the waiting reserve's whole gap: its
    // 150 B shortfall plus the 200 B overrun (`Event::Reclaim(350)`).
    let wb = pred_worker
        .submit(&ServerRequest::WindowBegin { gpu: GPU }, &[])
        .unwrap();
    pred_worker.wait_response(wb, None, Some(deadline)).unwrap();
    let we = pred_worker
        .submit(
            &ServerRequest::WindowEnd {
                gpu: GPU,
                total: 2000,
                tag: StorageTag::Private,
                bytes: 200,
            },
            &[],
        )
        .unwrap();
    pred_worker.wait_response(we, None, Some(deadline)).unwrap();

    match pred_head.wait_next_event(None, Some(deadline)).unwrap() {
        ::storage::client::Wait::Done((Event::Reclaim { gpu, bytes }, _)) => {
            assert_eq!(gpu, GPU);
            assert_eq!(bytes, 350);
        }
        other => panic!("expected self-absorption Event::Reclaim(350) on epoch 1, got {other:?}"),
    }
    assert!(
        matches!(
            succ_head
                .wait_next_event(
                    None,
                    Some(std::time::Instant::now() + std::time::Duration::from_millis(50))
                )
                .unwrap(),
            ::storage::client::Wait::TimedOut
        ),
        "newer epoch 2 must NEVER receive Event::Reclaim from older epoch 1's overrun"
    );

    // Epoch 1 releases its 700 B segment -> overrun absorbs and epoch 2's reserve succeeds!
    pred_worker.retain(Vec::new(), Vec::new()).unwrap();
    pred_head.reclaimed(GPU, false).unwrap();
    let _succ_worker = succ_thread.join().unwrap();

    // Now epoch 1 tries a guarded raise past the 1000 B quota while epoch 2 still holds
    // `cache_segment 2/0` (200 B): epoch 1 must be refused immediately (`Quota`) without
    // targeting epoch 2.
    let err = pred_worker
        .reserve(GPU, 2000, None, vec![(StorageTag::Private, 600)])
        .expect_err("older epoch 1 guarded raise must not target newer epoch 2");
    assert!(
        format!("{err:#}").contains("Quota") || format!("{err:#}").contains("quota"),
        "expected quota refusal, got {err:#}"
    );
    assert!(
        matches!(
            succ_head
                .wait_next_event(
                    None,
                    Some(std::time::Instant::now() + std::time::Duration::from_millis(50))
                )
                .unwrap(),
            ::storage::client::Wait::TimedOut
        ),
        "newer epoch 2 must NEVER receive Event::Reclaim from older epoch 1's raise"
    );
}

/// Regression test (Defect U): when two sibling engine replicas of the same `(deployment, epoch)`
/// run on the same host on distinct GPUs (for example, prefill `generation=1` on `GPU_0` and
/// decode `generation=2` on `GPU_1`), a reclaim on `GPU_1` must:
/// 1. dispatch `Event::Reclaim` and `Event::LiftReclaim` ONLY to the `GPU_1`-resident head,
/// 2. ignore any spurious `Request::Reclaimed(GPU_1, exhausted = true)` from the `GPU_0`-only head
///    so the pending epoch-2 admission on `GPU_1` is not prematurely failed with `exhausted`,
/// 3. re-notify remaining shortfall ONLY to the `GPU_1`-resident head, and
/// 4. still honor a genuine `exhausted = true` report from the `GPU_1`-resident head itself.
#[test]
fn same_epoch_multi_replica_reclaim_targets_only_resident_gpu_head_and_ignores_foreign_exhausted() {
    use ::storage::protocol::Event;

    let server = with_stand_in();
    let mut daemon = head(&server.socket);
    let gpu0 = [0x10_u8; 16];
    let gpu1 = [0x20_u8; 16];
    let prefill_scope = scope("model-0", 0);
    let decode_scope = scope("model-1", 0);

    let claim1 = daemon
        .claim(
            Claimant::Head,
            1,
            vec![prefill_scope.clone(), decode_scope.clone()],
            Vec::new(),
        )
        .unwrap();
    daemon.publish(vec![1]).unwrap();
    let claim2 = daemon
        .claim(Claimant::Head, 2, vec![decode_scope.clone()], Vec::new())
        .unwrap();

    // Prefill replica (epoch 1, generation 1) lives exclusively on GPU 0.
    let mut prefill_head = pass_head(
        &server.socket,
        Role::Head {
            deployment: "model".to_owned(),
            epoch: 1,
            generation: 1,
            claim: Some(claim1),
        },
    )
    .unwrap();
    let mut prefill_worker = Client::connect(
        &server.socket,
        Role::Worker {
            scope: prefill_scope,
            generation: 1,
            claim: claim1,
            epoch: 1,
        },
    )
    .unwrap();
    prefill_worker
        .reserve(gpu0, 2000, Some(1000), vec![(StorageTag::Private, 800)])
        .unwrap();

    // Decode replica (epoch 1, generation 2) lives exclusively on GPU 1 and holds a retained KV
    // cache segment (verifying storage-only + reservation residency via `Tally::scope_locations`).
    let mut decode_head = pass_head(
        &server.socket,
        Role::Head {
            deployment: "model".to_owned(),
            epoch: 1,
            generation: 2,
            claim: Some(claim1),
        },
    )
    .unwrap();
    let mut decode_worker = Client::connect(
        &server.socket,
        Role::Worker {
            scope: decode_scope.clone(),
            generation: 2,
            claim: claim1,
            epoch: 1,
        },
    )
    .unwrap();
    decode_worker
        .reserve(gpu1, 2000, Some(1000), vec![(StorageTag::Private, 800)])
        .unwrap();

    // Epoch 2 asks for 400 bytes on GPU 1 (shortfall = 200 against 1000 limit).
    let socket = server.socket.clone();
    let decode_scope_bg = decode_scope.clone();
    let target_thread = std::thread::spawn(move || {
        let mut target_worker = Client::connect(
            &socket,
            Role::Worker {
                scope: decode_scope_bg,
                generation: 3,
                claim: claim2,
                epoch: 2,
            },
        )
        .unwrap();
        let usage = target_worker
            .reserve(gpu1, 2000, Some(1000), vec![(StorageTag::Private, 400)])
            .unwrap();
        (target_worker, usage)
    });

    let next_event =
        |client: &mut Client, deadline| match client.wait_next_event(None, Some(deadline)).unwrap()
        {
            ::storage::client::Wait::Done((event, _)) => event,
            other => panic!("expected event before deadline, got {other:?}"),
        };

    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    assert_eq!(
        next_event(&mut decode_head, deadline),
        Event::Reclaim {
            gpu: gpu1,
            bytes: 200,
        }
    );
    assert!(
        matches!(
            prefill_head
                .wait_next_event(
                    None,
                    Some(std::time::Instant::now() + std::time::Duration::from_millis(80))
                )
                .unwrap(),
            ::storage::client::Wait::TimedOut
        ),
        "GPU-0-only prefill head must NOT receive Event::Reclaim for GPU 1"
    );

    // Even if the GPU-0-only prefill head explicitly reports `exhausted = true` for GPU 1,
    // Storage Server must ignore it and keep epoch 2 queued until the GPU-1 decode head responds.
    prefill_head.reclaimed(gpu1, true).unwrap();
    std::thread::sleep(std::time::Duration::from_millis(40));
    assert!(
        !target_thread.is_finished(),
        "foreign GPU-0 head's exhausted=true must not fail epoch 2 on GPU 1"
    );

    // Partial free on GPU 1 mid-pass (800 -> 700, remaining shortfall = 100 <= 200) suppresses
    // mid-pass spam on both heads; reporting `reclaimed(gpu1, false)` immediately re-notifies ONLY
    // the resident GPU-1 decode head with the exact remaining 100 bytes.
    decode_worker
        .reserve(gpu1, 2000, Some(1000), vec![(StorageTag::Private, 700)])
        .unwrap();
    assert!(
        matches!(
            decode_head
                .wait_next_event(
                    None,
                    Some(std::time::Instant::now() + std::time::Duration::from_millis(50))
                )
                .unwrap(),
            ::storage::client::Wait::TimedOut
        ),
        "mid-pass partial free must not emit duplicate Event::Reclaim before reclaimed()"
    );
    decode_head.reclaimed(gpu1, false).unwrap();
    assert_eq!(
        next_event(&mut decode_head, deadline),
        Event::Reclaim {
            gpu: gpu1,
            bytes: 100,
        }
    );
    assert!(
        matches!(
            prefill_head
                .wait_next_event(
                    None,
                    Some(std::time::Instant::now() + std::time::Duration::from_millis(80))
                )
                .unwrap(),
            ::storage::client::Wait::TimedOut
        ),
        "GPU-0-only prefill head must NOT receive remaining shortfall for GPU 1"
    );

    // Freeing the remaining 100 bytes on GPU 1 completes epoch 2 and delivers LiftReclaim ONLY to
    // the GPU-1 decode head.
    decode_worker
        .reserve(gpu1, 2000, Some(1000), vec![(StorageTag::Private, 600)])
        .unwrap();
    let (_target_worker, _usage) = target_thread.join().unwrap();
    assert_eq!(
        next_event(&mut decode_head, deadline),
        Event::LiftReclaim { gpu: gpu1 }
    );
    assert!(
        matches!(
            prefill_head
                .wait_next_event(
                    None,
                    Some(std::time::Instant::now() + std::time::Duration::from_millis(80))
                )
                .unwrap(),
            ::storage::client::Wait::TimedOut
        ),
        "GPU-0-only prefill head must NOT receive Event::LiftReclaim for GPU 1"
    );

    // Genuine exhaustion reported by the GPU-1-resident decode head must still fail epoch 2 cleanly.
    let socket2 = server.socket.clone();
    let target2 = std::thread::spawn(move || {
        let mut w = Client::connect(
            &socket2,
            Role::Worker {
                scope: decode_scope,
                generation: 4,
                claim: claim2,
                epoch: 2,
            },
        )
        .unwrap();
        w.reserve(gpu1, 2000, Some(1000), vec![(StorageTag::Private, 500)])
    });
    assert_eq!(
        next_event(&mut decode_head, deadline),
        Event::Reclaim {
            gpu: gpu1,
            bytes: 500,
        }
    );
    decode_head.reclaimed(gpu1, true).unwrap();
    assert_eq!(server_error(target2.join().unwrap()), ErrorKind::Quota);
    assert_eq!(
        next_event(&mut decode_head, deadline),
        Event::LiftReclaim { gpu: gpu1 }
    );
}

#[test]
fn retain_drops_subset_of_segments_with_exact_quota_accounting() {
    use ::storage::protocol::Location;

    let server = with_stand_in();
    let mut daemon = head(&server.socket);
    let claim = daemon
        .claim(Claimant::Head, 1, vec![scope("text", 0)], Vec::new())
        .unwrap();
    daemon.publish(vec![1]).unwrap();
    daemon
        .claim(Claimant::Head, 2, vec![scope("text", 0)], Vec::new())
        .unwrap();

    let mut ep1 = epoch_worker(&server.socket, scope("text", 0), 1, claim);
    let mut ep2 = epoch_worker(&server.socket, scope("text", 0), 2, claim);
    ep1.reserve(GPU, 1 << 30, Some(1 << 29), Vec::new())
        .unwrap();

    let n = 64u32;
    let seg_bytes = 4000u64;
    let mut keys = Vec::with_capacity(n as usize);
    for i in 0..n {
        let k = key((i + 1) as u8);
        let fd = memfd(&[1; 4]);
        publish(
            &mut ep1,
            vec![tensor(k, &format!("kv#{i}"), 0, 0, Sharing::Private)],
            &[(device(seg_bytes, segment(1, i)), fd.as_fd())],
        )
        .unwrap();
        keys.push(k);
    }

    // Epoch 2 maps the first half in standby (shared between epoch 1 and epoch 2).
    let half = (n / 2) as usize;
    ep2.get(keys[..half].to_vec(), Mode::Standby, Vec::new())
        .unwrap();

    let q = quota_of(&mut daemon);
    let initial_usage = q.usage();
    assert_eq!(
        reserved(&q, StorageTag::CacheSegment, &[1, 2]),
        (half as u64) * seg_bytes
    );
    assert_eq!(
        reserved(&q, StorageTag::CacheSegment, &[1]),
        (half as u64) * seg_bytes
    );

    // Epoch 1 drops 1 unshared tail segment (exercising the unchanged fast path on 63 segments).
    ep1.retain(
        keys[..(n as usize - 1)].to_vec(),
        vec![Location::Device { gpu: GPU }],
    )
    .unwrap();
    let q = quota_of(&mut daemon);
    assert_eq!(q.usage(), initial_usage - seg_bytes);
    assert_eq!(
        reserved(&q, StorageTag::CacheSegment, &[1, 2]),
        (half as u64) * seg_bytes
    );
    assert_eq!(
        reserved(&q, StorageTag::CacheSegment, &[1]),
        ((half - 1) as u64) * seg_bytes
    );

    // Epoch 1 drops all remaining segments: epoch 2's shared half transitions to epoch 2 alone.
    ep1.retain(Vec::new(), vec![Location::Device { gpu: GPU }])
        .unwrap();
    let q = quota_of(&mut daemon);
    assert_eq!(q.usage(), initial_usage - (half as u64) * seg_bytes);
    assert_eq!(
        reserved(&q, StorageTag::CacheSegment, &[2]),
        (half as u64) * seg_bytes
    );
    assert_eq!(reserved(&q, StorageTag::CacheSegment, &[1]), 0);
    assert_eq!(reserved(&q, StorageTag::CacheSegment, &[1, 2]), 0);

    // Epoch 2 drops its retained half: all cache segment usage drops cleanly to 0.
    ep2.retain(Vec::new(), vec![Location::Device { gpu: GPU }])
        .unwrap();
    let q = quota_of(&mut daemon);
    assert_eq!(q.usage(), initial_usage - u64::from(n) * seg_bytes);
    assert_eq!(reserved(&q, StorageTag::CacheSegment, &[2]), 0);
}

#[test]
fn unretain_drops_subset_of_segments_with_exact_quota_accounting() {
    use ::storage::protocol::{Location, StorageTag};

    let server = with_stand_in();
    let mut daemon = head(&server.socket);
    let claim = daemon
        .claim(Claimant::Head, 1, vec![scope("text", 0)], Vec::new())
        .unwrap();
    daemon.publish(vec![1]).unwrap();
    daemon
        .claim(Claimant::Head, 2, vec![scope("text", 0)], Vec::new())
        .unwrap();

    let mut ep1 = epoch_worker(&server.socket, scope("text", 0), 1, claim);
    let mut ep2 = epoch_worker(&server.socket, scope("text", 0), 2, claim);
    assert!(ep1.version() >= 56);
    ep1.reserve(GPU, 1 << 30, Some(1 << 29), Vec::new())
        .unwrap();

    let n = 16u32;
    let seg_bytes = 4000u64;
    let mut keys = Vec::with_capacity(n as usize);
    for i in 0..n {
        let k = key((i + 1) as u8);
        let fd = memfd(&[1; 4]);
        publish(
            &mut ep1,
            vec![tensor(k, &format!("kv#{i}"), 0, 0, Sharing::Private)],
            &[(device(seg_bytes, segment(1, i)), fd.as_fd())],
        )
        .unwrap();
        keys.push(k);
    }

    // Epoch 2 maps the first half in standby (shared between epoch 1 and epoch 2).
    let half = (n / 2) as usize;
    ep2.get(keys[..half].to_vec(), Mode::Standby, Vec::new())
        .unwrap();

    let q = quota_of(&mut daemon);
    let initial_usage = q.usage();

    // Epoch 1 unretains 2 unshared tail segments by naming only the 2 dropped keys.
    let released = ep1
        .unretain(
            vec![keys[n as usize - 1], keys[n as usize - 2]],
            vec![Location::Device { gpu: GPU }],
        )
        .unwrap();
    assert_eq!(released, 2);
    let q = quota_of(&mut daemon);
    assert_eq!(q.usage(), initial_usage - 2 * seg_bytes);
    assert_eq!(
        reserved(&q, StorageTag::CacheSegment, &[1, 2]),
        (half as u64) * seg_bytes
    );
    assert_eq!(
        reserved(&q, StorageTag::CacheSegment, &[1]),
        ((half - 2) as u64) * seg_bytes
    );

    // Repeating unretain on already-dropped keys is an exact no-op.
    let noop = ep1
        .unretain(
            vec![keys[n as usize - 1]],
            vec![Location::Device { gpu: GPU }],
        )
        .unwrap();
    assert_eq!(noop, 0);

    // Epoch 1 unretains 1 shared segment: memory stays live under epoch 2 alone.
    let shared_rel = ep1
        .unretain(vec![keys[0]], vec![Location::Device { gpu: GPU }])
        .unwrap();
    assert_eq!(shared_rel, 0);
    let q = quota_of(&mut daemon);
    assert_eq!(q.usage(), initial_usage - 2 * seg_bytes);
    assert_eq!(
        reserved(&q, StorageTag::CacheSegment, &[1, 2]),
        ((half - 1) as u64) * seg_bytes
    );
    assert_eq!(reserved(&q, StorageTag::CacheSegment, &[2]), seg_bytes);

    // Epoch 2 unretains keys[0]: now neither epoch retains it and its storage frees cleanly.
    let freed = ep2
        .unretain(vec![keys[0]], vec![Location::Device { gpu: GPU }])
        .unwrap();
    assert_eq!(freed, 1);
    let q = quota_of(&mut daemon);
    assert_eq!(q.usage(), initial_usage - 3 * seg_bytes);
    assert_eq!(reserved(&q, StorageTag::CacheSegment, &[2]), 0);
}

/// Regression test: multi-GPU `Request::Derive` enqueues ALL target GPUs simultaneously in
/// ascending `LocationId` order, emitting `Event::Reclaim` for every
/// shortfall GPU in parallel on submission, holding an early-cleared GPU's standing reclaim until
/// all sibling GPUs clear (preventing predecessor KV regrow oscillation), and lifting every GPU
/// together once the derive fires.
#[test]
fn multi_gpu_derive_reclaims_all_gpus_in_parallel_and_holds_cleared_gpu_until_siblings_ready() {
    use std::collections::BTreeSet;
    use std::time::{Duration, Instant};

    use ::storage::protocol::{Event, Location, Region, Rounds, Span, StorageRecord, TensorRecord};

    const GPU_0: [u8; 16] = GPU;
    const GPU_1: [u8; 16] = [0x42; 16];

    let server = crate::server::with_stand_in_gpus(&[GPU_0, GPU_1]);
    let mut daemon = head(&server.socket);
    let claim = daemon
        .claim(Claimant::Head, 1, vec![scope("text", 0)], Vec::new())
        .unwrap();
    daemon.publish(vec![1]).unwrap();
    daemon
        .claim(Claimant::Head, 2, vec![scope("text", 0)], Vec::new())
        .unwrap();

    let mut pred_head = pass_head(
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

    // Epoch 1 publishes one 10-byte source weight on GPU_0 and fills 970 B on GPU_0 (980/1000,
    // 20 B free) and 980 B on GPU_1 (980/1000, 20 B free).
    pred_worker
        .reserve(GPU_0, 2000, Some(1000), vec![(StorageTag::Private, 970)])
        .unwrap();
    pred_worker
        .reserve(GPU_1, 2000, Some(1000), vec![(StorageTag::Private, 980)])
        .unwrap();
    let src_fd = memfd(&[0x5a; 10]);
    let mut src_tensor = tensor(key(1), "src", 0, 0, Sharing::Shared);
    src_tensor.bytes = 10;
    src_tensor.shape = vec![10];
    let _ = publish(
        &mut pred_worker,
        vec![src_tensor],
        &[(
            StorageRecord {
                location: Location::Device { gpu: GPU_0 },
                bytes: 10,
                segment: None,
                fabric: None,
            },
            src_fd.as_fd(),
        )],
    );

    // Epoch 2 submits ONE multi-GPU Derive requesting 30 B (3 * 10 B) on GPU_0 and 30 B on GPU_1
    // -> exact shortfall = 10 B on BOTH GPU_0 and GPU_1 simultaneously.
    let loc_0 = Location::Device { gpu: GPU_0 };
    let loc_1 = Location::Device { gpu: GPU_1 };
    let socket = server.socket.clone();
    let target_thread = std::thread::spawn(move || {
        let mut target_worker = epoch_worker(&socket, scope("text", 0), 2, claim);
        let (found, _) = target_worker
            .get(vec![key(1)], Mode::Read, vec![loc_0])
            .unwrap();
        assert_eq!(found.tensors.len(), 1);

        let mut derived_tensors = Vec::new();
        let mut spans = Vec::new();
        for (gpu_idx, loc) in [loc_0, loc_1].into_iter().enumerate() {
            for idx in 0..3u8 {
                let k = key(20 + (gpu_idx as u8) * 10 + idx);
                derived_tensors.push((
                    loc,
                    TensorRecord {
                        key: k,
                        name: format!("derived_{gpu_idx}_{idx}"),
                        storage: 0,
                        offset: 0,
                        bytes: 7,
                        dtype: "uint8".to_owned(),
                        shape: vec![7],
                        strides: vec![1],
                        access: Sharing::Shared,
                    },
                ));
                spans.push(Span {
                    source: Region::Tensor {
                        key: key(1),
                        at: Some(loc_0),
                    },
                    source_offset: 0,
                    source_pitch: 7,
                    destination: Region::Tensor {
                        key: k,
                        at: Some(loc),
                    },
                    destination_offset: 0,
                    destination_pitch: 7,
                    bytes: 7,
                    rows: 1,
                });
            }
        }
        let observed_bytes = target_worker
            .derive(derived_tensors, spans, Rounds::default())
            .unwrap();
        assert_eq!(observed_bytes, 60);
        target_worker
    });

    // Both GPUs must emit `Event::Reclaim { bytes: 10 }` immediately in parallel BEFORE either
    // GPU frees any memory.
    let deadline = Instant::now() + Duration::from_secs(5);
    let mut reclaimed_gpus = BTreeSet::new();
    while reclaimed_gpus.len() < 2 {
        match pred_head.wait_next_event(None, Some(deadline)).unwrap() {
            ::storage::client::Wait::Done((Event::Reclaim { gpu, bytes }, _)) => {
                assert_eq!(bytes, 10);
                reclaimed_gpus.insert(gpu);
            }
            other => panic!("expected parallel Event::Reclaim(10), got {other:?}"),
        }
    }
    assert_eq!(reclaimed_gpus, BTreeSet::from([GPU_0, GPU_1]));

    // Predecessor frees 10 B on GPU_0 ONLY and reports `Reclaimed(GPU_0, false)`. Because GPU_1
    // still has a 10 B shortfall, GPU_0 MUST NOT receive `Event::LiftReclaim` prematurely.
    pred_worker
        .reserve(GPU_0, 2000, Some(1000), vec![(StorageTag::Private, 960)])
        .unwrap();
    pred_head.reclaimed(GPU_0, false).unwrap();
    match pred_head
        .wait_next_event(None, Some(Instant::now() + Duration::from_millis(100)))
        .unwrap()
    {
        ::storage::client::Wait::TimedOut => {}
        other => panic!("GPU_0 must stay held while GPU_1 still reclaims, got {other:?}"),
    }

    // Now predecessor frees 10 B on GPU_1 and reports `Reclaimed(GPU_1, false)`. Both GPUs lift
    // together and the multi-GPU Derive completes atomically.
    pred_worker
        .reserve(GPU_1, 2000, Some(1000), vec![(StorageTag::Private, 970)])
        .unwrap();
    pred_head.reclaimed(GPU_1, false).unwrap();

    let mut lifted_gpus = BTreeSet::new();
    let lift_deadline = Instant::now() + Duration::from_secs(5);
    while lifted_gpus.len() < 2 {
        match pred_head
            .wait_next_event(None, Some(lift_deadline))
            .unwrap()
        {
            ::storage::client::Wait::Done((Event::LiftReclaim { gpu }, _)) => {
                lifted_gpus.insert(gpu);
            }
            other => panic!("expected Event::LiftReclaim for both GPUs, got {other:?}"),
        }
    }
    assert_eq!(lifted_gpus, BTreeSet::from([GPU_0, GPU_1]));

    let _target_worker = target_thread.join().unwrap();
}

/// Regression test: if one GPU in a multi-GPU `Request::Derive` reports `exhausted = true`,
/// Storage Server immediately cancels all sibling GPU entries in the group (emitting
/// `Event::LiftReclaim` for sibling GPUs) and sends exactly one error reply to the client.
#[test]
fn multi_gpu_derive_exhaustion_on_one_gpu_cancels_siblings_and_replies_once() {
    use std::collections::BTreeSet;
    use std::time::{Duration, Instant};

    use ::storage::protocol::{Event, Location, Region, Rounds, Span, StorageRecord, TensorRecord};

    const GPU_0: [u8; 16] = GPU;
    const GPU_1: [u8; 16] = [0x43; 16];

    let server = crate::server::with_stand_in_gpus(&[GPU_0, GPU_1]);
    let mut daemon = head(&server.socket);
    let claim = daemon
        .claim(Claimant::Head, 1, vec![scope("text", 0)], Vec::new())
        .unwrap();
    daemon.publish(vec![1]).unwrap();
    daemon
        .claim(Claimant::Head, 2, vec![scope("text", 0)], Vec::new())
        .unwrap();

    let mut pred_head = pass_head(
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
        .reserve(GPU_0, 2000, Some(1000), vec![(StorageTag::Private, 970)])
        .unwrap();
    pred_worker
        .reserve(GPU_1, 2000, Some(1000), vec![(StorageTag::Private, 980)])
        .unwrap();
    let src_fd = memfd(&[0x5a; 10]);
    let mut src_tensor = tensor(key(1), "src", 0, 0, Sharing::Shared);
    src_tensor.bytes = 10;
    src_tensor.shape = vec![10];
    let _ = publish(
        &mut pred_worker,
        vec![src_tensor],
        &[(
            StorageRecord {
                location: Location::Device { gpu: GPU_0 },
                bytes: 10,
                segment: None,
                fabric: None,
            },
            src_fd.as_fd(),
        )],
    );

    let loc_0 = Location::Device { gpu: GPU_0 };
    let loc_1 = Location::Device { gpu: GPU_1 };
    let socket = server.socket.clone();
    let target_thread = std::thread::spawn(move || {
        let mut target_worker = epoch_worker(&socket, scope("text", 0), 2, claim);
        let (found, _) = target_worker
            .get(vec![key(1)], Mode::Read, vec![loc_0])
            .unwrap();
        assert_eq!(found.tensors.len(), 1);

        let mut derived_tensors = Vec::new();
        let mut spans = Vec::new();
        for (gpu_idx, loc) in [loc_0, loc_1].into_iter().enumerate() {
            for idx in 0..3u8 {
                let k = key(40 + (gpu_idx as u8) * 10 + idx);
                derived_tensors.push((
                    loc,
                    TensorRecord {
                        key: k,
                        name: format!("derived_ex_{gpu_idx}_{idx}"),
                        storage: 0,
                        offset: 0,
                        bytes: 7,
                        dtype: "uint8".to_owned(),
                        shape: vec![7],
                        strides: vec![1],
                        access: Sharing::Shared,
                    },
                ));
                spans.push(Span {
                    source: Region::Tensor {
                        key: key(1),
                        at: Some(loc_0),
                    },
                    source_offset: 0,
                    source_pitch: 7,
                    destination: Region::Tensor {
                        key: k,
                        at: Some(loc),
                    },
                    destination_offset: 0,
                    destination_pitch: 7,
                    bytes: 7,
                    rows: 1,
                });
            }
        }
        let err = target_worker
            .derive(derived_tensors, spans, Rounds::default())
            .expect_err("exhausted GPU_1 must refuse the multi-GPU Derive");
        match err {
            Error::Server { kind, message } => {
                assert_eq!(kind, ErrorKind::Quota);
                assert!(
                    message.contains("all reclaimable epochs exhausted"),
                    "unexpected refusal message: {message}"
                );
            }
            other => panic!("expected Error::Server refusal, got {other:?}"),
        }
        // Verify client connection remains synchronized after single group error reply.
        let (found_again, _) = target_worker
            .get(vec![key(1)], Mode::Read, vec![loc_0])
            .unwrap();
        assert_eq!(found_again.tensors.len(), 1);
    });

    let deadline = Instant::now() + Duration::from_secs(5);
    let mut reclaimed_gpus = BTreeSet::new();
    while reclaimed_gpus.len() < 2 {
        match pred_head.wait_next_event(None, Some(deadline)).unwrap() {
            ::storage::client::Wait::Done((Event::Reclaim { gpu, bytes }, _)) => {
                assert_eq!(bytes, 10);
                reclaimed_gpus.insert(gpu);
            }
            other => panic!("expected parallel Event::Reclaim(10), got {other:?}"),
        }
    }

    // Exhaust GPU_1 -> sibling GPU_0 must also lift immediately and client fails cleanly once.
    pred_head.reclaimed(GPU_1, true).unwrap();
    let mut lifted_gpus = BTreeSet::new();
    let lift_deadline = Instant::now() + Duration::from_secs(5);
    while lifted_gpus.len() < 2 {
        match pred_head
            .wait_next_event(None, Some(lift_deadline))
            .unwrap()
        {
            ::storage::client::Wait::Done((Event::LiftReclaim { gpu }, _)) => {
                lifted_gpus.insert(gpu);
            }
            other => panic!("expected Event::LiftReclaim for both GPUs, got {other:?}"),
        }
    }
    assert_eq!(lifted_gpus, BTreeSet::from([GPU_0, GPU_1]));

    target_thread.join().unwrap();
}

/// Regression test (`#1722`): when an idle Transfer Server holds `StorageTag::TransferContext`
/// on a GPU with no older reclaimable engine epoch, quota pressure from a worker reservation or
/// explicit `Request::RequestReclaim` emits `Event::Reclaim` to the Transfer Server, holds the
/// caller until the Transfer Server settles `WindowEnd(StorageTag::TransferContext, 0)`, and
/// admits/settles the caller immediately once the context yields.
#[test]
fn quota_pressure_emits_reclaim_to_transfer_server_and_admits_once_context_releases() {
    use std::time::{Duration, Instant};

    use ::storage::protocol::{
        ContextBytes, Event, Link, LinkBandwidth, LinkEnd, Request as ServerRequest,
    };

    let (server, mut transfer, _transfer_keepalive, _handoff_dir) =
        crate::server::with_transfer_client();
    let deadline = Instant::now() + Duration::from_secs(5);
    let meas_id = transfer
        .submit(
            &ServerRequest::Measured {
                bandwidths: ::storage::protocol::Bandwidths {
                    links: vec![LinkBandwidth {
                        link: Link {
                            source: LinkEnd::Host,
                            destination: LinkEnd::Host,
                        },
                        bytes_per_second: 1 << 30,
                    }],
                    ..::storage::protocol::Bandwidths::default()
                },
                contexts: vec![ContextBytes {
                    gpu: GPU,
                    bytes: 400,
                }],
                platform: None,
                granularities: vec![(GPU, 1)],
            },
            &[],
        )
        .unwrap();
    assert!(matches!(
        transfer
            .wait_response(meas_id, None, Some(deadline))
            .unwrap(),
        ::storage::client::Wait::Done(_)
    ));

    let mut head = head(&server.socket);
    let claim = head
        .claim(Claimant::Head, 1, vec![scope("text", 0)], Vec::new())
        .unwrap();
    head.publish(vec![1]).unwrap();
    let mut worker = epoch_worker(&server.socket, scope("text", 0), 1, claim);
    worker
        .reserve(GPU, 2000, Some(1000), vec![(StorageTag::Process, 400)])
        .unwrap();

    // Transfer Server retains its primary context (400 B -> total usage 800 / 1000).
    let settle_transfer_ctx = |transfer: &mut ::storage::Client, bytes: u64| {
        let wb = transfer
            .submit(&ServerRequest::WindowBegin { gpu: GPU }, &[])
            .unwrap();
        assert!(matches!(
            transfer.wait_response(wb, None, Some(deadline)).unwrap(),
            ::storage::client::Wait::Done(_)
        ));
        let we = transfer
            .submit(
                &ServerRequest::WindowEnd {
                    gpu: GPU,
                    total: 2000,
                    tag: StorageTag::TransferContext,
                    bytes,
                },
                &[],
            )
            .unwrap();
        assert!(matches!(
            transfer.wait_response(we, None, Some(deadline)).unwrap(),
            ::storage::client::Wait::Done(_)
        ));
    };
    settle_transfer_ctx(&mut transfer, 400);

    let await_reclaim = |transfer: &mut ::storage::Client| loop {
        match transfer.wait_next_event(None, Some(deadline)).unwrap() {
            ::storage::client::Wait::Done((Event::Reclaim { gpu, bytes }, _)) => {
                break (gpu, bytes);
            }
            ::storage::client::Wait::Done(_) => {}
            other => panic!("expected Event::Reclaim on Transfer Server, got {other:?}"),
        }
    };

    // 1) Worker requests 500 B (`400 + 400 + 500 = 1300 > 1000`, shortfall `300 <= 400`).
    //    No older epoch exists, so Storage Server asks Transfer Server to yield its context.
    let worker_thread = std::thread::spawn(move || {
        worker
            .reserve(GPU, 2000, None, vec![(StorageTag::Private, 500)])
            .expect("reservation must succeed once Transfer Server yields its idle context");
        worker
    });
    assert_eq!(await_reclaim(&mut transfer), (GPU, 300));

    // Transfer Server releases its context -> settles `TransferContext = 0` -> worker unblocks.
    settle_transfer_ctx(&mut transfer, 0);
    let mut worker = worker_thread.join().unwrap();
    let quota = quota_of(&mut worker);
    assert_eq!(quota.usage(), 900);

    // 2) Shrink `Private` to 100 B (usage 500 / 1000), let Transfer Server re-retain its context
    //    cleanly (usage 900 / 1000, no overrun), then issue explicit `RequestReclaim(600)`:
    //    Storage Server emits `Event::Reclaim(600)` to Transfer Server, waits for `WindowEnd(0)`,
    //    and reports the exact 400 B freed even though `600 > 400`.
    worker
        .reserve(GPU, 2000, None, vec![(StorageTag::Private, 100)])
        .unwrap();
    settle_transfer_ctx(&mut transfer, 400);
    let reclaim_thread = std::thread::spawn(move || {
        let freed = worker.request_reclaim(GPU, 600).unwrap();
        (worker, freed)
    });
    assert_eq!(await_reclaim(&mut transfer), (GPU, 600));
    settle_transfer_ctx(&mut transfer, 0);
    let (mut worker, freed) = reclaim_thread.join().unwrap();
    assert_eq!(freed, 400);

    // 3) Regression for `#1726` (P1): tightening `limit` WITHOUT raising any reservation
    //    (`raises_bytes == 0`, `limit: Some(500)`) while an idle Transfer Server holds 400 B of
    //    `TransferContext` (`400 + 100 + 400 = 900 > 500`, shortfall `400 <= 400`) must suspend,
    //    emit `Event::Reclaim(400)` to Transfer Server, and succeed on the first try once
    //    Transfer Server settles `WindowEnd(TransferContext, 0)`.
    settle_transfer_ctx(&mut transfer, 400);
    let tighten_thread = std::thread::spawn(move || {
        worker
            .reserve(GPU, 2000, Some(500), vec![(StorageTag::Process, 400)])
            .expect("tightening limit with raises_bytes==0 must wait for idle TransferContext");
        worker
    });
    assert_eq!(await_reclaim(&mut transfer), (GPU, 400));
    settle_transfer_ctx(&mut transfer, 0);
    let mut worker = tighten_thread.join().unwrap();
    let tightened = quota_of(&mut worker);
    assert_eq!((tightened.limit, tightened.usage()), (Some(500), 500));
}

/// Regression test (`#1726` P0): on a non-Fabric GPU (`fabric: None` on every `Allocated` /
/// `AllocatedBatch`), sequential `Allocate` and `AllocateBatch` calls must keep `TransferContext`
/// warm (zero `Event::Reclaim` while storages remain on the GPU), and once all storages and
/// reservations retire (`device_total_usage == TransferContext`), Storage Server must immediately
/// emit `Event::Reclaim` so the GPU settles back to `0 MiB`.
#[test]
fn non_fabric_sequential_allocations_keep_context_warm_and_release_when_gpu_empties() {
    use std::os::fd::AsFd as _;
    use std::time::{Duration, Instant};

    use ::storage::protocol::{
        ContextBytes, Event, Link, LinkBandwidth, LinkEnd, Location, Request as ServerRequest,
    };

    let (server, mut transfer, _transfer_keepalive, _handoff_dir) =
        crate::server::with_transfer_client();
    let deadline = Instant::now() + Duration::from_secs(5);
    let meas_id = transfer
        .submit(
            &ServerRequest::Measured {
                bandwidths: ::storage::protocol::Bandwidths {
                    links: vec![LinkBandwidth {
                        link: Link {
                            source: LinkEnd::Host,
                            destination: LinkEnd::Host,
                        },
                        bytes_per_second: 1 << 30,
                    }],
                    ..::storage::protocol::Bandwidths::default()
                },
                contexts: vec![ContextBytes {
                    gpu: GPU,
                    bytes: 400,
                }],
                platform: None,
                granularities: vec![(GPU, 1)],
            },
            &[],
        )
        .unwrap();
    assert!(matches!(
        transfer
            .wait_response(meas_id, None, Some(deadline))
            .unwrap(),
        ::storage::client::Wait::Done(_)
    ));

    let settle_transfer_ctx = |transfer: &mut ::storage::Client, bytes: u64| {
        let wb = transfer
            .submit(&ServerRequest::WindowBegin { gpu: GPU }, &[])
            .unwrap();
        assert!(matches!(
            transfer.wait_response(wb, None, Some(deadline)).unwrap(),
            ::storage::client::Wait::Done(_)
        ));
        let we = transfer
            .submit(
                &ServerRequest::WindowEnd {
                    gpu: GPU,
                    total: 4096,
                    tag: StorageTag::TransferContext,
                    bytes,
                },
                &[],
            )
            .unwrap();
        assert!(matches!(
            transfer.wait_response(we, None, Some(deadline)).unwrap(),
            ::storage::client::Wait::Done(_)
        ));
    };

    let mut head = head(&server.socket);
    let claim = head
        .claim(Claimant::Head, 1, vec![scope("text", 0)], Vec::new())
        .unwrap();
    head.publish(vec![1]).unwrap();
    let mut worker = epoch_worker(&server.socket, scope("text", 0), 1, claim);

    // Run 3 sequential non-Fabric allocations (`Allocate` -> `AllocateBatch` -> `Allocate`) on a
    // worker thread while the mock Transfer Server retains `TransferContext = 400` on the first
    // allocation and returns `fabric: None` on every reply.
    let alloc_thread = std::thread::spawn(move || {
        let (s1, _r1, _fd1) = worker
            .allocate(Location::Device { gpu: GPU }, 128, None)
            .unwrap();
        let batch = worker
            .allocate_batch(Location::Device { gpu: GPU }, vec![128, 128])
            .unwrap();
        let (s4, _r4, _fd4) = worker
            .allocate(Location::Device { gpu: GPU }, 128, None)
            .unwrap();
        assert_eq!(batch.len(), 2);
        (worker, s1, batch, s4)
    });

    let mut retained = false;
    let mut answered = 0usize;
    while answered < 3 {
        match transfer.wait_next_event(None, Some(deadline)).unwrap() {
            ::storage::client::Wait::Done((
                Event::Allocate {
                    request,
                    gpu,
                    bytes,
                },
                _,
            )) => {
                assert_eq!(gpu, GPU);
                if !retained {
                    settle_transfer_ctx(&mut transfer, 400);
                    retained = true;
                }
                let fd = memfd(&vec![0u8; bytes as usize]);
                let id = transfer
                    .submit(
                        &ServerRequest::Allocated {
                            request,
                            bytes,
                            fabric: None,
                            failure: None,
                        },
                        &[fd.as_fd()],
                    )
                    .unwrap();
                assert!(matches!(
                    transfer.wait_response(id, None, Some(deadline)).unwrap(),
                    ::storage::client::Wait::Done(_)
                ));
                answered += 1;
            }
            ::storage::client::Wait::Done((
                Event::AllocateBatch {
                    request,
                    gpu,
                    storages,
                },
                _,
            )) => {
                assert_eq!(gpu, GPU);
                let fds: Vec<_> = storages
                    .iter()
                    .map(|&(_, bytes)| memfd(&vec![0u8; bytes as usize]))
                    .collect();
                let borrowed: Vec<_> = fds.iter().map(AsFd::as_fd).collect();
                let entries: Vec<_> = storages
                    .into_iter()
                    .map(|(sid, bytes)| (sid, bytes, None))
                    .collect();
                let id = transfer
                    .submit(
                        &ServerRequest::AllocatedBatch {
                            request,
                            storages: entries,
                            failure: None,
                        },
                        &borrowed,
                    )
                    .unwrap();
                assert!(matches!(
                    transfer.wait_response(id, None, Some(deadline)).unwrap(),
                    ::storage::client::Wait::Done(_)
                ));
                answered += 1;
            }
            ::storage::client::Wait::Done((Event::Reclaim { .. }, _)) => {
                panic!(
                    "Storage Server must not emit Event::Reclaim while non-Fabric storages live"
                );
            }
            ::storage::client::Wait::Done(_) => {}
            other => panic!("unexpected wait while serving non-Fabric allocations: {other:?}"),
        }
    }
    let (worker, _s1, _batch, _s4) = alloc_thread.join().unwrap();

    // Confirm no spurious `Event::Reclaim` arrives while the 4 non-Fabric storages remain live.
    assert!(
        matches!(
            transfer
                .wait_next_event(None, Some(Instant::now() + Duration::from_millis(50)))
                .unwrap(),
            ::storage::client::Wait::TimedOut
        ),
        "TransferContext must remain warm while non-Fabric storages live on the GPU"
    );

    // Retire the worker and unclaim the epoch so every non-Fabric storage leaves the GPU;
    // Storage Server must immediately emit `Event::Reclaim(400)` to drop the GPU to `0 MiB`.
    drop(worker);
    head.unclaim(1, vec![scope("text", 0)]).unwrap();
    loop {
        match transfer.wait_next_event(None, Some(deadline)).unwrap() {
            ::storage::client::Wait::Done((Event::Reclaim { gpu, bytes }, _)) => {
                assert_eq!((gpu, bytes), (GPU, 400));
                break;
            }
            ::storage::client::Wait::Done(_) => {}
            other => panic!("expected empty-GPU Event::Reclaim(400), got {other:?}"),
        }
    }
    settle_transfer_ctx(&mut transfer, 0);
    let quotas = head.usage(vec![GPU]).unwrap().quotas;
    assert_eq!(quotas.iter().map(::storage::Quota::usage).sum::<u64>(), 0);
}

/// Regression test (`W3` `TransferServer cuMemCreate OOM` after `peer_return`): when a freed
/// fabric-backed device storage leaves the ledger before the Transfer Server finishes
/// `cuMemRelease` (`Request::Released`), a subsequent `AllocateBatch` whose `raw_shortfall == 0`
/// but `physical_shortfall > 0` must wait as a zero-shortfall FIFO waiter without dispatching
/// `Event::AllocateBatch` or spurious `Event::Reclaim`, and resume immediately once
/// `Request::Released` arrives.
#[test]
fn physical_release_barrier_holds_allocate_batch_until_transfer_reports_released() {
    use std::os::fd::AsFd as _;
    use std::time::{Duration, Instant};

    use ::storage::protocol::{
        Event, FabricHandle, Link, LinkBandwidth, LinkEnd, Location, Request as ServerRequest,
        Response as ServerResponse,
    };

    let (server, mut transfer, _transfer_keepalive, _handoff_dir) =
        crate::server::with_transfer_client();
    let deadline = Instant::now() + Duration::from_secs(5);
    let meas_id = transfer
        .submit(
            &ServerRequest::Measured {
                bandwidths: ::storage::protocol::Bandwidths {
                    links: vec![LinkBandwidth {
                        link: Link {
                            source: LinkEnd::Host,
                            destination: LinkEnd::Host,
                        },
                        bytes_per_second: 1 << 30,
                    }],
                    ..::storage::protocol::Bandwidths::default()
                },
                contexts: Vec::new(),
                platform: None,
                granularities: vec![(GPU, 1)],
            },
            &[],
        )
        .unwrap();
    assert!(matches!(
        transfer
            .wait_response(meas_id, None, Some(deadline))
            .unwrap(),
        ::storage::client::Wait::Done(_)
    ));

    let mut daemon = head(&server.socket);
    let claim = daemon
        .claim(Claimant::Head, 1, vec![scope("text", 0)], Vec::new())
        .unwrap();
    daemon.publish(vec![1]).unwrap();
    daemon
        .claim(Claimant::Head, 2, vec![scope("text", 0)], Vec::new())
        .unwrap();

    let mut pred_head = pass_head(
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
    w1.reserve(GPU, 1000, Some(1000), vec![(StorageTag::Private, 0)])
        .unwrap();

    // Epoch 1 allocates a 600-byte fabric-backed storage and publishes a private tensor on it.
    let alloc_req = w1
        .submit(
            &ServerRequest::Allocate {
                location: Location::Device { gpu: GPU },
                bytes: 600,
                segment: None,
            },
            &[],
        )
        .unwrap();
    let s1 = loop {
        match transfer.wait_next_event(None, Some(deadline)).unwrap() {
            ::storage::client::Wait::Done((
                Event::Allocate {
                    request,
                    gpu,
                    bytes,
                },
                _,
            )) => {
                assert_eq!((gpu, bytes), (GPU, 600));
                let fd = memfd(&vec![0u8; bytes as usize]);
                let ack = transfer
                    .submit(
                        &ServerRequest::Allocated {
                            request,
                            bytes,
                            fabric: Some(FabricHandle([7u8; 64])),
                            failure: None,
                        },
                        &[fd.as_fd()],
                    )
                    .unwrap();
                assert!(matches!(
                    transfer.wait_response(ack, None, Some(deadline)).unwrap(),
                    ::storage::client::Wait::Done(_)
                ));
                break request;
            }
            ::storage::client::Wait::Done(_) => {}
            other => panic!("expected Event::Allocate(600), got {other:?}"),
        }
    };
    let (s1_id, _) = match w1.wait_response(alloc_req, None, Some(deadline)).unwrap() {
        ::storage::client::Wait::Done((ServerResponse::Allocated { storage, record }, _)) => {
            assert_eq!(storage, s1);
            assert!(record.fabric.is_some());
            (storage, record)
        }
        other => panic!("expected Response::Allocated, got {other:?}"),
    };
    w1.put(
        vec![s1_id],
        vec![tensor(key(1), "weights_ep1", 0, 0, Sharing::Private)],
    )
    .unwrap();
    assert_eq!(quota_of(&mut daemon).usage(), 600);

    // Epoch 1 drops `key(1)` via `Retain(empty)`: Storage Server removes `s1` from the ledger
    // immediately and emits `Event::StoragesReleased`, while physical HBM remains occupied until
    // the Transfer Server replies `Request::Released`.
    let retain_req = w1
        .submit(
            &ServerRequest::Retain {
                keys: Vec::new(),
                at: Vec::new(),
            },
            &[],
        )
        .unwrap();
    loop {
        match transfer.wait_next_event(None, Some(deadline)).unwrap() {
            ::storage::client::Wait::Done((Event::StoragesReleased { storages }, _)) => {
                assert_eq!(storages, vec![s1_id]);
                break;
            }
            ::storage::client::Wait::Done(_) => {}
            other => panic!("expected Event::StoragesReleased([s1]), got {other:?}"),
        }
    }
    assert_eq!(quota_of(&mut daemon).usage(), 0);

    // Before `Request::Released` arrives, epoch 2 submits `AllocateBatch([300, 300])` (600 bytes):
    // ledger usage is 0 (`raw_shortfall == 0`), but `releasing_bytes_on(GPU) == 600` puts physical
    // usage + 600 = 1200 > 1000 (`physical_shortfall == 200 > 0`).
    let mut w2 = epoch_worker(&server.socket, scope("text", 0), 2, claim);
    let batch_req = w2
        .submit(
            &ServerRequest::AllocateBatch {
                location: Location::Device { gpu: GPU },
                sizes: vec![300, 300],
                segments: Vec::new(),
            },
            &[],
        )
        .unwrap();
    // Issue a second RPC on the same multiplexed `w2` connection so its reply proves Storage Server
    // has already processed and parked `batch_req` in `ReclaimQueue`.
    let barrier_req = w2
        .submit(&ServerRequest::Usage { gpus: vec![GPU] }, &[])
        .unwrap();
    assert!(matches!(
        w2.wait_response(barrier_req, None, Some(deadline)).unwrap(),
        ::storage::client::Wait::Done((ServerResponse::Usage(_), _))
    ));

    // Neither `Event::AllocateBatch` (Transfer Server) nor spurious `Event::Reclaim` (epoch 1)
    // may fire while `s1` is still physically unreleased.
    let quiet_until = Instant::now() + Duration::from_millis(50);
    loop {
        match transfer.wait_next_event(None, Some(quiet_until)).unwrap() {
            ::storage::client::Wait::TimedOut => break,
            ::storage::client::Wait::Done((Event::AllocateBatch { .. }, _)) => {
                panic!(
                    "Storage Server must not dispatch Event::AllocateBatch ahead of Request::Released"
                );
            }
            ::storage::client::Wait::Done(_) => {}
            other => panic!("unexpected wait while verifying physical release barrier: {other:?}"),
        }
    }
    assert!(
        matches!(
            pred_head
                .wait_next_event(None, Some(Instant::now() + Duration::from_millis(20)))
                .unwrap(),
            ::storage::client::Wait::TimedOut
        ),
        "Storage Server must not emit spurious Event::Reclaim while waiting for Request::Released"
    );

    // Transfer Server finishes `cuMemRelease` and sends `Request::Released`: `w1`'s `Retain`
    // completes AND `Event::AllocateBatch([300, 300])` is immediately dispatched.
    let rel_ack = transfer
        .submit(
            &ServerRequest::Released {
                storages: vec![s1_id],
            },
            &[],
        )
        .unwrap();
    assert!(matches!(
        transfer
            .wait_response(rel_ack, None, Some(deadline))
            .unwrap(),
        ::storage::client::Wait::Done(_)
    ));
    assert!(matches!(
        w1.wait_response(retain_req, None, Some(deadline)).unwrap(),
        ::storage::client::Wait::Done(_)
    ));

    loop {
        match transfer.wait_next_event(None, Some(deadline)).unwrap() {
            ::storage::client::Wait::Done((
                Event::AllocateBatch {
                    request,
                    gpu,
                    storages,
                },
                _,
            )) => {
                assert_eq!(gpu, GPU);
                let sizes: Vec<u64> = storages.iter().map(|&(_, b)| b).collect();
                assert_eq!(sizes, vec![300, 300]);
                let fds: Vec<_> = storages
                    .iter()
                    .map(|&(_, b)| memfd(&vec![0u8; b as usize]))
                    .collect();
                let borrowed: Vec<_> = fds.iter().map(AsFd::as_fd).collect();
                let entries: Vec<_> = storages
                    .into_iter()
                    .map(|(sid, b)| (sid, b, Some(FabricHandle([9u8; 64]))))
                    .collect();
                let ack = transfer
                    .submit(
                        &ServerRequest::AllocatedBatch {
                            request,
                            storages: entries,
                            failure: None,
                        },
                        &borrowed,
                    )
                    .unwrap();
                assert!(matches!(
                    transfer.wait_response(ack, None, Some(deadline)).unwrap(),
                    ::storage::client::Wait::Done(_)
                ));
                break;
            }
            ::storage::client::Wait::Done(_) => {}
            other => panic!("expected Event::AllocateBatch after Request::Released, got {other:?}"),
        }
    }

    match w2.wait_response(batch_req, None, Some(deadline)).unwrap() {
        ::storage::client::Wait::Done((ServerResponse::AllocatedBatch { storages }, fds)) => {
            assert_eq!(storages.len(), 2);
            assert_eq!(fds.len(), 2);
        }
        other => panic!("expected Response::AllocatedBatch, got {other:?}"),
    }
    assert_eq!(quota_of(&mut daemon).usage(), 600);
}

/// Regression test (`PD S7` `open.rs:809 = 32,400 ms` stall): when an active
/// `Request::RequestReclaim` receives partial progress (`Request::Reclaimed { exhausted: false }`
/// after freeing fewer bytes than requested), Storage Server must immediately emit a follow-up
/// `Event::Reclaim` for the exact remaining shortfall without stalling.
#[test]
fn request_reclaim_partial_progress_immediately_renotifies_remaining_shortfall() {
    use std::time::{Duration, Instant};

    use ::storage::protocol::{Event, Location};

    let server = crate::server::with_stand_in_gpus(&[GPU]);
    let deadline = Instant::now() + Duration::from_secs(5);
    let mut daemon = head(&server.socket);
    let claim = daemon
        .claim(Claimant::Head, 1, vec![scope("text", 0)], Vec::new())
        .unwrap();
    daemon.publish(vec![1]).unwrap();
    daemon
        .claim(Claimant::Head, 2, vec![scope("text", 0)], Vec::new())
        .unwrap();

    let mut pred_head = pass_head(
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
        .reserve(GPU, 1000, Some(1000), vec![(StorageTag::Private, 0)])
        .unwrap();

    // Epoch 1 publishes 6 cache segments of 100 bytes each (600 bytes total).
    let segs: Vec<Option<::storage::Segment>> = (0..6).map(|ord| segment(1, ord)).collect();
    let batch = pred_worker
        .allocate_batch_segments(Location::Device { gpu: GPU }, vec![100; 6], segs)
        .unwrap();
    let storage_ids: Vec<u64> = batch.iter().map(|(id, _, _)| *id).collect();
    let tensors: Vec<_> = (0..6_u8)
        .map(|i| {
            tensor(
                key(10 + i),
                &format!("values#0/{i}"),
                u32::from(i),
                0,
                Sharing::Private,
            )
        })
        .collect();
    pred_worker.put(storage_ids, tensors).unwrap();
    assert_eq!(quota_of(&mut daemon).usage(), 600);

    // Epoch 2 issues `RequestReclaim(500)`.
    let socket = server.socket.clone();
    let reclaim_thread = std::thread::spawn(move || {
        let mut succ_worker = epoch_worker(&socket, scope("text", 0), 2, claim);
        succ_worker.request_reclaim(GPU, 500).unwrap()
    });

    match pred_head.wait_next_event(None, Some(deadline)).unwrap() {
        ::storage::client::Wait::Done((Event::Reclaim { gpu, bytes }, _)) => {
            assert_eq!((gpu, bytes), (GPU, 500));
        }
        other => panic!("expected initial Event::Reclaim(500), got {other:?}"),
    }

    // Epoch 1 frees only 200 bytes (2 of 6 segments) and reports `Reclaimed { exhausted: false }`.
    pred_worker
        .retain(vec![key(12), key(13), key(14), key(15)], Vec::new())
        .unwrap();
    pred_head.reclaimed(GPU, false).unwrap();

    // Storage Server must immediately emit a follow-up `Event::Reclaim(300)` for the remaining
    // shortfall.
    match pred_head.wait_next_event(None, Some(deadline)).unwrap() {
        ::storage::client::Wait::Done((Event::Reclaim { gpu, bytes }, _)) => {
            assert_eq!((gpu, bytes), (GPU, 300));
        }
        other => panic!("expected immediate follow-up Event::Reclaim(300), got {other:?}"),
    }

    // Epoch 1 frees the remaining 300 bytes and reports `Reclaimed { exhausted: false }`.
    pred_worker.retain(vec![key(15)], Vec::new()).unwrap();
    pred_head.reclaimed(GPU, false).unwrap();

    let freed = reclaim_thread.join().unwrap();
    assert_eq!(freed, 500);
    assert_eq!(quota_of(&mut daemon).usage(), 100);
}

/// Regression test (`W5`/`W8` `kv_rw` `StorageTag` split): `Request::AllocateBatch` with
/// per-storage `segments` tags every batched storage as `StorageTag::CacheSegment` identically to
/// single `Request::Allocate`, rejects mismatched `segments.len() != sizes.len()` with
/// `ErrorKind::Invalid`, and applies the same anti-deadlock guard as single `Allocate` when a
/// targeted predecessor tries to grow batched cache segments.
#[test]
fn allocate_batch_segments_tags_cache_segments_and_enforces_anti_deadlock_guard() {
    use std::time::{Duration, Instant};

    use ::storage::protocol::{Event, Location};

    let server = crate::server::with_stand_in_gpus(&[GPU]);
    let deadline = Instant::now() + Duration::from_secs(5);
    let mut daemon = head(&server.socket);
    let claim = daemon
        .claim(Claimant::Head, 1, vec![scope("text", 0)], Vec::new())
        .unwrap();
    daemon.publish(vec![1]).unwrap();
    daemon
        .claim(Claimant::Head, 2, vec![scope("text", 0)], Vec::new())
        .unwrap();

    let mut pred_head = pass_head(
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
        .reserve(GPU, 1000, Some(500), vec![(StorageTag::Private, 0)])
        .unwrap();

    // Mismatched `segments.len() != sizes.len()` is rejected as `ErrorKind::Invalid`.
    let mismatch = pred_worker.allocate_batch_segments(
        Location::Device { gpu: GPU },
        vec![100, 100],
        vec![segment(1, 0)],
    );
    assert_eq!(server_error(mismatch), ErrorKind::Invalid);

    // Batched `kv_rw` segments carry authoritative `Segment` tags on every storage.
    let segs = vec![segment(1, 0), segment(1, 1), segment(1, 2)];
    let batch = pred_worker
        .allocate_batch_segments(Location::Device { gpu: GPU }, vec![100, 100, 100], segs)
        .unwrap();
    assert_eq!(batch.len(), 3);
    for (ord, (_, record, _)) in batch.iter().enumerate() {
        assert_eq!(record.segment, segment(1, ord as u32));
    }
    let storage_ids: Vec<u64> = batch.iter().map(|(id, _, _)| *id).collect();
    let tensors: Vec<_> = (0..3_u8)
        .map(|i| {
            tensor(
                key(30 + i),
                &format!("kv_rw#3/{i}"),
                u32::from(i),
                0,
                Sharing::Private,
            )
        })
        .collect();
    pred_worker.put(storage_ids, tensors).unwrap();

    let quota = quota_of(&mut daemon);
    assert_eq!(reserved(&quota, StorageTag::CacheSegment, &[1]), 300);
    assert_eq!(reserved(&quota, StorageTag::Exclusive, &[1]), 0);

    // Epoch 2 requests 300 bytes (shortfall 100 against limit 500), targeting epoch 1.
    let socket = server.socket.clone();
    let succ_thread = std::thread::spawn(move || {
        let mut succ_worker = epoch_worker(&socket, scope("text", 0), 2, claim);
        let batch = succ_worker
            .allocate_batch(Location::Device { gpu: GPU }, vec![150, 150])
            .unwrap();
        (succ_worker, batch)
    });
    match pred_head.wait_next_event(None, Some(deadline)).unwrap() {
        ::storage::client::Wait::Done((Event::Reclaim { gpu, bytes }, _)) => {
            assert_eq!((gpu, bytes), (GPU, 100));
        }
        other => panic!("expected Event::Reclaim(100), got {other:?}"),
    }

    // While epoch 1 is targeted by reclaim, batched cache-segment growth on epoch 1 must return
    // `ErrorKind::Quota` immediately instead of suspending in `ReclaimQueue` and self-deadlocking.
    let self_grow = pred_worker.allocate_batch_segments(
        Location::Device { gpu: GPU },
        vec![100, 100],
        vec![segment(1, 3), segment(1, 4)],
    );
    assert_eq!(server_error(self_grow), ErrorKind::Quota);

    // Releasing one 100-byte segment unblocks epoch 2 cleanly.
    pred_worker
        .retain(vec![key(31), key(32)], Vec::new())
        .unwrap();
    pred_head.reclaimed(GPU, false).unwrap();
    let (_succ_worker, succ_batch) = succ_thread.join().unwrap();
    assert_eq!(succ_batch.len(), 2);
    assert_eq!(quota_of(&mut daemon).usage(), 500);
}

/// Regression test: when a control-plane caller (`Caller::Host`, e.g. Transfer Server overrun)
/// triggers reclaim while two epochs of the same deployment coexist on a GPU, Storage Server must
/// restrict to each deployment's oldest epoch BEFORE preferring `CacheSegment` holders so a
/// starting successor carrying a cache segment is never targeted ahead of its predecessor.
#[test]
fn control_plane_reclaim_targets_oldest_epoch_before_cache_segment_preference() {
    use std::time::{Duration, Instant};

    use ::storage::protocol::{
        Event, Link, LinkBandwidth, LinkEnd, Location, Request as ServerRequest,
        Response as ServerResponse,
    };

    let (server, mut transfer, _transfer_keepalive, _handoff_dir) =
        crate::server::with_transfer_client();
    let deadline = Instant::now() + Duration::from_secs(5);
    let meas_id = transfer
        .submit(
            &ServerRequest::Measured {
                bandwidths: ::storage::protocol::Bandwidths {
                    links: vec![LinkBandwidth {
                        link: Link {
                            source: LinkEnd::Host,
                            destination: LinkEnd::Host,
                        },
                        bytes_per_second: 1 << 30,
                    }],
                    ..::storage::protocol::Bandwidths::default()
                },
                contexts: Vec::new(),
                platform: None,
                granularities: vec![(GPU, 1)],
            },
            &[],
        )
        .unwrap();
    assert!(matches!(
        transfer
            .wait_response(meas_id, None, Some(deadline))
            .unwrap(),
        ::storage::client::Wait::Done(_)
    ));

    let mut daemon = head(&server.socket);
    let claim = daemon
        .claim(Claimant::Head, 1, vec![scope("text", 0)], Vec::new())
        .unwrap();
    daemon.publish(vec![1]).unwrap();
    daemon
        .claim(Claimant::Head, 2, vec![scope("text", 0)], Vec::new())
        .unwrap();

    let mut pred_head = pass_head(
        &server.socket,
        Role::Head {
            deployment: "model".to_owned(),
            epoch: 1,
            generation: 1,
            claim: Some(claim),
        },
    )
    .unwrap();
    let mut succ_head = pass_head(
        &server.socket,
        Role::Head {
            deployment: "model".to_owned(),
            epoch: 2,
            generation: 2,
            claim: Some(claim),
        },
    )
    .unwrap();

    // Epoch 1 holds 600 bytes of non-`CacheSegment` storage; epoch 2 holds a 100-byte
    // `CacheSegment` plus 300 bytes of private reservation (total 1000 / 1000).
    let mut pred_worker = epoch_worker(&server.socket, scope("text", 0), 1, claim);
    pred_worker
        .reserve(GPU, 1000, Some(1000), vec![(StorageTag::Private, 600)])
        .unwrap();
    let mut succ_worker = epoch_worker(&server.socket, scope("text", 0), 2, claim);
    let seg_alloc_req = succ_worker
        .submit(
            &ServerRequest::Allocate {
                location: Location::Device { gpu: GPU },
                bytes: 100,
                segment: segment(2, 0),
            },
            &[],
        )
        .unwrap();
    loop {
        match transfer.wait_next_event(None, Some(deadline)).unwrap() {
            ::storage::client::Wait::Done((
                Event::Allocate {
                    request,
                    gpu,
                    bytes,
                },
                _,
            )) => {
                assert_eq!((gpu, bytes), (GPU, 100));
                let fd = memfd(&vec![0u8; bytes as usize]);
                let ack = transfer
                    .submit(
                        &ServerRequest::Allocated {
                            request,
                            bytes,
                            fabric: None,
                            failure: None,
                        },
                        &[fd.as_fd()],
                    )
                    .unwrap();
                assert!(matches!(
                    transfer.wait_response(ack, None, Some(deadline)).unwrap(),
                    ::storage::client::Wait::Done(_)
                ));
                break;
            }
            ::storage::client::Wait::Done(_) => {}
            other => panic!("expected Event::Allocate(100), got {other:?}"),
        }
    }
    let seg_storage = match succ_worker
        .wait_response(seg_alloc_req, None, Some(deadline))
        .unwrap()
    {
        ::storage::client::Wait::Done((ServerResponse::Allocated { storage, .. }, _)) => storage,
        other => panic!("expected Response::Allocated for epoch 2 segment, got {other:?}"),
    };
    succ_worker
        .put(
            vec![seg_storage],
            vec![tensor(key(50), "values#0/0", 0, 0, Sharing::Private)],
        )
        .unwrap();
    succ_worker
        .reserve(GPU, 1000, Some(1000), vec![(StorageTag::Private, 300)])
        .unwrap();
    assert_eq!(quota_of(&mut daemon).usage(), 1000);

    // Transfer Server opens a measurement window and settles a 100-byte overrun (`TransferContext`).
    let wb = transfer
        .submit(&ServerRequest::WindowBegin { gpu: GPU }, &[])
        .unwrap();
    assert!(matches!(
        transfer.wait_response(wb, None, Some(deadline)).unwrap(),
        ::storage::client::Wait::Done(_)
    ));
    let we = transfer
        .submit(
            &ServerRequest::WindowEnd {
                gpu: GPU,
                total: 1000,
                tag: StorageTag::TransferContext,
                bytes: 100,
            },
            &[],
        )
        .unwrap();
    assert!(matches!(
        transfer.wait_response(we, None, Some(deadline)).unwrap(),
        ::storage::client::Wait::Done(_)
    ));

    // Epoch 1 (oldest!) must receive `Event::Reclaim(100)`; epoch 2 must NOT be targeted.
    match pred_head.wait_next_event(None, Some(deadline)).unwrap() {
        ::storage::client::Wait::Done((Event::Reclaim { gpu, bytes }, _)) => {
            assert_eq!((gpu, bytes), (GPU, 100));
        }
        other => panic!("expected Event::Reclaim(100) on oldest epoch 1, got {other:?}"),
    }
    assert!(
        matches!(
            succ_head
                .wait_next_event(None, Some(Instant::now() + Duration::from_millis(50)))
                .unwrap(),
            ::storage::client::Wait::TimedOut
        ),
        "starting successor epoch 2 must not be targeted ahead of predecessor epoch 1"
    );
}

/// Regression test (`P0-1`): `physical_shortfall` applies `releasing_bytes_on(location)` ONLY
/// against whole-GPU physical room (`device.room`), never against a single deployment's logical
/// `quota.limit` or `proposed_limit`. When `device_total > quota_limit`:
/// - tightening a deployment's logical quota (`add_bytes == 0`) succeeds immediately while another
///   deployment's fabric storage is in `releasing_bytes`;
/// - an allocation that fits BOTH the deployment's logical quota AND whole-GPU physical room
///   (`dev.usage + releasing + add <= dev.room`, even when `usage + releasing + add > quota.limit`)
///   dispatches immediately without blocking on `Request::Released`;
/// - an allocation that fits logical quota (`raw_shortfall == 0`) but would exceed `dev.room`
///   (`dev.usage + releasing + add > dev.room`) waits cleanly until `Request::Released` and then
///   dispatches immediately.
#[test]
fn physical_release_barrier_bounds_only_device_room_not_deployment_quota_limit() {
    use std::os::fd::AsFd as _;
    use std::time::{Duration, Instant};

    use ::storage::protocol::{
        Event, FabricHandle, Link, LinkBandwidth, LinkEnd, Location, Request as ServerRequest,
        Response as ServerResponse,
    };

    let (server, mut transfer, _transfer_keepalive, _handoff_dir) =
        crate::server::with_transfer_client();
    let deadline = Instant::now() + Duration::from_secs(5);
    let meas_id = transfer
        .submit(
            &ServerRequest::Measured {
                bandwidths: ::storage::protocol::Bandwidths {
                    links: vec![LinkBandwidth {
                        link: Link {
                            source: LinkEnd::Host,
                            destination: LinkEnd::Host,
                        },
                        bytes_per_second: 1 << 30,
                    }],
                    ..::storage::protocol::Bandwidths::default()
                },
                contexts: Vec::new(),
                platform: None,
                granularities: vec![(GPU, 1)],
            },
            &[],
        )
        .unwrap();
    assert!(matches!(
        transfer
            .wait_response(meas_id, None, Some(deadline))
            .unwrap(),
        ::storage::client::Wait::Done(_)
    ));

    // Deployment A (`model`) has `quota.limit = 1000` on a `1200`-byte physical GPU (`total > limit`).
    let mut head_a = head(&server.socket);
    let claim_a = head_a
        .claim(Claimant::Head, 1, vec![scope("text", 0)], Vec::new())
        .unwrap();
    head_a.publish(vec![1]).unwrap();
    let mut worker_a = epoch_worker(&server.socket, scope("text", 0), 1, claim_a);
    worker_a
        .reserve(GPU, 1200, Some(1000), vec![(StorageTag::Private, 400)])
        .unwrap();

    // Deployment B (`other`) holds a 400-byte fabric-backed storage on the same GPU.
    let scope_b = Scope {
        deployment: "other".into(),
        group: "text".into(),
        rank: 0,
    };
    let mut head_b = pass_head(
        &server.socket,
        Role::Head {
            deployment: "other".into(),
            epoch: 0,
            generation: 0,
            claim: None,
        },
    )
    .unwrap();
    let claim_b = head_b
        .claim(Claimant::Head, 1, vec![scope_b.clone()], Vec::new())
        .unwrap();
    head_b.publish(vec![1]).unwrap();
    let mut worker_b = Client::connect(
        &server.socket,
        Role::Worker {
            scope: scope_b,
            generation: 1,
            claim: claim_b,
            epoch: 1,
        },
    )
    .unwrap();
    worker_b
        .reserve(GPU, 1200, Some(1000), vec![(StorageTag::Private, 0)])
        .unwrap();
    let b_alloc_req = worker_b
        .submit(
            &ServerRequest::Allocate {
                location: Location::Device { gpu: GPU },
                bytes: 400,
                segment: None,
            },
            &[],
        )
        .unwrap();
    let b_storage = loop {
        match transfer.wait_next_event(None, Some(deadline)).unwrap() {
            ::storage::client::Wait::Done((
                Event::Allocate {
                    request,
                    gpu,
                    bytes,
                },
                _,
            )) => {
                assert_eq!((gpu, bytes), (GPU, 400));
                let fd = memfd(&vec![0u8; bytes as usize]);
                let ack = transfer
                    .submit(
                        &ServerRequest::Allocated {
                            request,
                            bytes,
                            fabric: Some(FabricHandle([5u8; 64])),
                            failure: None,
                        },
                        &[fd.as_fd()],
                    )
                    .unwrap();
                assert!(matches!(
                    transfer.wait_response(ack, None, Some(deadline)).unwrap(),
                    ::storage::client::Wait::Done(_)
                ));
                break request;
            }
            ::storage::client::Wait::Done(_) => {}
            other => panic!("expected Event::Allocate(400) for dep B, got {other:?}"),
        }
    };
    assert!(matches!(
        worker_b
            .wait_response(b_alloc_req, None, Some(deadline))
            .unwrap(),
        ::storage::client::Wait::Done((ServerResponse::Allocated { .. }, _))
    ));
    worker_b
        .put(
            vec![b_storage],
            vec![tensor(key(71), "dep_b_weight", 0, 0, Sharing::Private)],
        )
        .unwrap();

    // Deployment B frees its 400-byte fabric storage: ledger usage drops to 400 while
    // `releasing_bytes_on(GPU) == 400` until Transfer Server replies `Request::Released`.
    let b_retain_req = worker_b
        .submit(
            &ServerRequest::Retain {
                keys: Vec::new(),
                at: Vec::new(),
            },
            &[],
        )
        .unwrap();
    loop {
        match transfer.wait_next_event(None, Some(deadline)).unwrap() {
            ::storage::client::Wait::Done((Event::StoragesReleased { storages }, _)) => {
                assert_eq!(storages, vec![b_storage]);
                break;
            }
            ::storage::client::Wait::Done(_) => {}
            other => panic!("expected Event::StoragesReleased([b_storage]), got {other:?}"),
        }
    }

    // 1. Tightening Deployment A's logical quota (`1000 -> 950`, `add_bytes == 0`) succeeds
    //    immediately even while Deployment B's 400 bytes are physically releasing.
    worker_a
        .reserve(GPU, 1200, Some(950), vec![(StorageTag::Private, 400)])
        .unwrap();

    // 2. Deployment A allocates 300 bytes (`[150, 150]`):
    //    - logical: 400 + 300 = 700 <= 950 (`compute_shortfall == 0`);
    //    - physical: 400 + 400 (releasing) + 300 = 1100 <= 1200 (`dev.room`), EVEN THOUGH
    //      400 + 400 + 300 = 1100 > Deployment A's quota limit 950!
    //    Must dispatch `Event::AllocateBatch` IMMEDIATELY without waiting for `Request::Released`.
    let fit_req = worker_a
        .submit(
            &ServerRequest::AllocateBatch {
                location: Location::Device { gpu: GPU },
                sizes: vec![150, 150],
                segments: Vec::new(),
            },
            &[],
        )
        .unwrap();
    loop {
        match transfer.wait_next_event(None, Some(deadline)).unwrap() {
            ::storage::client::Wait::Done((
                Event::AllocateBatch {
                    request,
                    gpu,
                    storages,
                },
                _,
            )) => {
                assert_eq!(gpu, GPU);
                let sizes: Vec<u64> = storages.iter().map(|&(_, b)| b).collect();
                assert_eq!(sizes, vec![150, 150]);
                let fds: Vec<_> = storages
                    .iter()
                    .map(|&(_, b)| memfd(&vec![0u8; b as usize]))
                    .collect();
                let borrowed: Vec<_> = fds.iter().map(AsFd::as_fd).collect();
                let entries: Vec<_> = storages
                    .into_iter()
                    .map(|(sid, b)| (sid, b, None))
                    .collect();
                let ack = transfer
                    .submit(
                        &ServerRequest::AllocatedBatch {
                            request,
                            storages: entries,
                            failure: None,
                        },
                        &borrowed,
                    )
                    .unwrap();
                assert!(matches!(
                    transfer.wait_response(ack, None, Some(deadline)).unwrap(),
                    ::storage::client::Wait::Done(_)
                ));
                break;
            }
            ::storage::client::Wait::Done(_) => {}
            other => {
                panic!("expected immediate Event::AllocateBatch([150, 150]), got {other:?}")
            }
        }
    }
    assert!(matches!(
        worker_a
            .wait_response(fit_req, None, Some(deadline))
            .unwrap(),
        ::storage::client::Wait::Done((ServerResponse::AllocatedBatch { .. }, _))
    ));

    // 3. Deployment A now allocates 200 more bytes (`[100, 100]`):
    //    - logical: 700 + 200 = 900 <= 950 (`compute_shortfall == 0`);
    //    - physical: 700 + 400 (releasing) + 200 = 1300 > 1200 (`physical_shortfall == 100 > 0`).
    //    Must wait until Deployment B's `Request::Released` clears physical HBM.
    let blocked_req = worker_a
        .submit(
            &ServerRequest::AllocateBatch {
                location: Location::Device { gpu: GPU },
                sizes: vec![100, 100],
                segments: Vec::new(),
            },
            &[],
        )
        .unwrap();
    let barrier_req = worker_a
        .submit(&ServerRequest::Usage { gpus: vec![GPU] }, &[])
        .unwrap();
    assert!(matches!(
        worker_a
            .wait_response(barrier_req, None, Some(deadline))
            .unwrap(),
        ::storage::client::Wait::Done((ServerResponse::Usage(_), _))
    ));
    let quiet_until = Instant::now() + Duration::from_millis(50);
    loop {
        match transfer.wait_next_event(None, Some(quiet_until)).unwrap() {
            ::storage::client::Wait::TimedOut => break,
            ::storage::client::Wait::Done((Event::AllocateBatch { .. }, _)) => {
                panic!("Event::AllocateBatch([100, 100]) must wait for dep B Request::Released");
            }
            ::storage::client::Wait::Done(_) => {}
            other => panic!("unexpected wait during physical room barrier: {other:?}"),
        }
    }

    // Transfer Server finishes releasing Deployment B's storage -> Deployment A proceeds immediately.
    let rel_ack = transfer
        .submit(
            &ServerRequest::Released {
                storages: vec![b_storage],
            },
            &[],
        )
        .unwrap();
    assert!(matches!(
        transfer
            .wait_response(rel_ack, None, Some(deadline))
            .unwrap(),
        ::storage::client::Wait::Done(_)
    ));
    assert!(matches!(
        worker_b
            .wait_response(b_retain_req, None, Some(deadline))
            .unwrap(),
        ::storage::client::Wait::Done(_)
    ));
    loop {
        match transfer.wait_next_event(None, Some(deadline)).unwrap() {
            ::storage::client::Wait::Done((
                Event::AllocateBatch {
                    request,
                    gpu,
                    storages,
                },
                _,
            )) => {
                assert_eq!(gpu, GPU);
                let sizes: Vec<u64> = storages.iter().map(|&(_, b)| b).collect();
                assert_eq!(sizes, vec![100, 100]);
                let fds: Vec<_> = storages
                    .iter()
                    .map(|&(_, b)| memfd(&vec![0u8; b as usize]))
                    .collect();
                let borrowed: Vec<_> = fds.iter().map(AsFd::as_fd).collect();
                let entries: Vec<_> = storages
                    .into_iter()
                    .map(|(sid, b)| (sid, b, None))
                    .collect();
                let ack = transfer
                    .submit(
                        &ServerRequest::AllocatedBatch {
                            request,
                            storages: entries,
                            failure: None,
                        },
                        &borrowed,
                    )
                    .unwrap();
                assert!(matches!(
                    transfer.wait_response(ack, None, Some(deadline)).unwrap(),
                    ::storage::client::Wait::Done(_)
                ));
                break;
            }
            ::storage::client::Wait::Done(_) => {}
            other => panic!("expected Event::AllocateBatch([100, 100]), got {other:?}"),
        }
    }
    assert!(matches!(
        worker_a
            .wait_response(blocked_req, None, Some(deadline))
            .unwrap(),
        ::storage::client::Wait::Done((ServerResponse::AllocatedBatch { .. }, _))
    ));
}

/// Regression test (`P0-3`): when a reclaiming waiter's logical shortfall has already reached `0`
/// in the ledger via an in-flight fabric release (`releasing_bytes > 0`, `physical_shortfall > 0`),
/// receiving `Request::Reclaimed { exhausted: true }` before Transfer Server sends
/// `Request::Released` must NOT prematurely refuse the ledger-satisfied waiter with
/// `ErrorKind::Quota`. It must wait in FIFO order until `Request::Released` completes it, and only
/// then replay `exhausted: true` so any truly unsatisfied waiter behind it fails cleanly.
#[test]
fn exhausted_reclaim_report_during_in_flight_physical_release_waits_for_released_and_succeeds() {
    use std::os::fd::AsFd as _;
    use std::time::{Duration, Instant};

    use ::storage::protocol::{
        Event, FabricHandle, Link, LinkBandwidth, LinkEnd, Location, Request as ServerRequest,
        Response as ServerResponse,
    };

    let (server, mut transfer, _transfer_keepalive, _handoff_dir) =
        crate::server::with_transfer_client();
    let deadline = Instant::now() + Duration::from_secs(5);
    let meas_id = transfer
        .submit(
            &ServerRequest::Measured {
                bandwidths: ::storage::protocol::Bandwidths {
                    links: vec![LinkBandwidth {
                        link: Link {
                            source: LinkEnd::Host,
                            destination: LinkEnd::Host,
                        },
                        bytes_per_second: 1 << 30,
                    }],
                    ..::storage::protocol::Bandwidths::default()
                },
                contexts: Vec::new(),
                platform: None,
                granularities: vec![(GPU, 1)],
            },
            &[],
        )
        .unwrap();
    assert!(matches!(
        transfer
            .wait_response(meas_id, None, Some(deadline))
            .unwrap(),
        ::storage::client::Wait::Done(_)
    ));

    let mut daemon = head(&server.socket);
    let claim = daemon
        .claim(Claimant::Head, 1, vec![scope("text", 0)], Vec::new())
        .unwrap();
    daemon.publish(vec![1]).unwrap();
    daemon
        .claim(
            Claimant::Head,
            2,
            vec![scope("text", 0), scope("text", 1)],
            Vec::new(),
        )
        .unwrap();

    let mut pred_head = pass_head(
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
        .reserve(GPU, 1000, Some(1000), vec![(StorageTag::Private, 200)])
        .unwrap();

    // Epoch 1 allocates a 600-byte fabric-backed segment (total 800 / 1000).
    let alloc_req = pred_worker
        .submit(
            &ServerRequest::Allocate {
                location: Location::Device { gpu: GPU },
                bytes: 600,
                segment: segment(1, 0),
            },
            &[],
        )
        .unwrap();
    let s1 = loop {
        match transfer.wait_next_event(None, Some(deadline)).unwrap() {
            ::storage::client::Wait::Done((
                Event::Allocate {
                    request,
                    gpu,
                    bytes,
                },
                _,
            )) => {
                assert_eq!((gpu, bytes), (GPU, 600));
                let fd = memfd(&vec![0u8; bytes as usize]);
                let ack = transfer
                    .submit(
                        &ServerRequest::Allocated {
                            request,
                            bytes,
                            fabric: Some(FabricHandle([3u8; 64])),
                            failure: None,
                        },
                        &[fd.as_fd()],
                    )
                    .unwrap();
                assert!(matches!(
                    transfer.wait_response(ack, None, Some(deadline)).unwrap(),
                    ::storage::client::Wait::Done(_)
                ));
                break request;
            }
            ::storage::client::Wait::Done(_) => {}
            other => panic!("expected Event::Allocate(600), got {other:?}"),
        }
    };
    assert!(matches!(
        pred_worker
            .wait_response(alloc_req, None, Some(deadline))
            .unwrap(),
        ::storage::client::Wait::Done((ServerResponse::Allocated { .. }, _))
    ));
    pred_worker
        .put(
            vec![s1],
            vec![tensor(key(81), "values#0/0", 0, 0, Sharing::Private)],
        )
        .unwrap();

    // First Epoch 2 worker asks for 600 bytes (`shortfall = 400`, enqueued with `bytes = 400`
    // targeting Epoch 1). Second Epoch 2 worker asks for 500 more bytes (`shortfall = 300`, truly
    // impossible once Epoch 1 is left with only its 200-byte private reservation + worker 1's 600).
    let mut succ1 = epoch_worker(&server.socket, scope("text", 0), 2, claim);
    let req1 = succ1
        .submit(
            &ServerRequest::AllocateBatch {
                location: Location::Device { gpu: GPU },
                sizes: vec![300, 300],
                segments: Vec::new(),
            },
            &[],
        )
        .unwrap();
    match pred_head.wait_next_event(None, Some(deadline)).unwrap() {
        ::storage::client::Wait::Done((Event::Reclaim { gpu, bytes }, _)) => {
            assert_eq!((gpu, bytes), (GPU, 400));
        }
        other => panic!("expected Event::Reclaim(400), got {other:?}"),
    }

    let mut succ2 = epoch_worker(&server.socket, scope("text", 1), 2, claim);
    let req2 = succ2
        .submit(
            &ServerRequest::AllocateBatch {
                location: Location::Device { gpu: GPU },
                sizes: vec![500],
                segments: Vec::new(),
            },
            &[],
        )
        .unwrap();
    let barrier = succ2
        .submit(&ServerRequest::Usage { gpus: vec![GPU] }, &[])
        .unwrap();
    assert!(matches!(
        succ2.wait_response(barrier, None, Some(deadline)).unwrap(),
        ::storage::client::Wait::Done((ServerResponse::Usage(_), _))
    ));

    // Epoch 1 frees its ONLY 600-byte fabric segment (`ledger_usage` drops 800 -> 200 so `req1`'s
    // logical shortfall is NOW 0 while `releasing_bytes == 600` puts `physical_shortfall == 400`),
    // and immediately reports `Reclaimed { exhausted: true }` BEFORE `Request::Released` arrives.
    let retain_req = pred_worker
        .submit(
            &ServerRequest::Retain {
                keys: Vec::new(),
                at: Vec::new(),
            },
            &[],
        )
        .unwrap();
    loop {
        match transfer.wait_next_event(None, Some(deadline)).unwrap() {
            ::storage::client::Wait::Done((Event::StoragesReleased { storages }, _)) => {
                assert_eq!(storages, vec![s1]);
                break;
            }
            ::storage::client::Wait::Done(_) => {}
            other => panic!("expected Event::StoragesReleased([s1]), got {other:?}"),
        }
    }
    pred_head.reclaimed(GPU, true).unwrap();

    // `req1` must remain held in `ReclaimQueue` (neither refused with `ErrorKind::Quota` nor
    // dispatched as `Event::AllocateBatch` ahead of `Request::Released`).
    let quiet_until = Instant::now() + Duration::from_millis(50);
    loop {
        match transfer.wait_next_event(None, Some(quiet_until)).unwrap() {
            ::storage::client::Wait::TimedOut => break,
            ::storage::client::Wait::Done((Event::AllocateBatch { .. }, _)) => {
                panic!("Event::AllocateBatch must not dispatch before Request::Released");
            }
            ::storage::client::Wait::Done(_) => {}
            other => panic!("unexpected wait while verifying deferred exhausted: {other:?}"),
        }
    }
    assert!(
        matches!(
            succ1
                .wait_response(req1, None, Some(Instant::now() + Duration::from_millis(20)))
                .unwrap(),
            ::storage::client::Wait::TimedOut
        ),
        "ledger-satisfied waiter awaiting Request::Released must not be failed by exhausted=true"
    );

    // Transfer Server completes `cuMemRelease` (`Request::Released`): `req1` dispatches and
    // succeeds immediately, then deferred `exhausted: true` replays so `req2` fails cleanly.
    let rel_ack = transfer
        .submit(&ServerRequest::Released { storages: vec![s1] }, &[])
        .unwrap();
    assert!(matches!(
        transfer
            .wait_response(rel_ack, None, Some(deadline))
            .unwrap(),
        ::storage::client::Wait::Done(_)
    ));
    assert!(matches!(
        pred_worker
            .wait_response(retain_req, None, Some(deadline))
            .unwrap(),
        ::storage::client::Wait::Done(_)
    ));

    loop {
        match transfer.wait_next_event(None, Some(deadline)).unwrap() {
            ::storage::client::Wait::Done((
                Event::AllocateBatch {
                    request,
                    gpu,
                    storages,
                },
                _,
            )) => {
                assert_eq!(gpu, GPU);
                let sizes: Vec<u64> = storages.iter().map(|&(_, b)| b).collect();
                assert_eq!(sizes, vec![300, 300]);
                let fds: Vec<_> = storages
                    .iter()
                    .map(|&(_, b)| memfd(&vec![0u8; b as usize]))
                    .collect();
                let borrowed: Vec<_> = fds.iter().map(AsFd::as_fd).collect();
                let entries: Vec<_> = storages
                    .into_iter()
                    .map(|(sid, b)| (sid, b, None))
                    .collect();
                let ack = transfer
                    .submit(
                        &ServerRequest::AllocatedBatch {
                            request,
                            storages: entries,
                            failure: None,
                        },
                        &borrowed,
                    )
                    .unwrap();
                assert!(matches!(
                    transfer.wait_response(ack, None, Some(deadline)).unwrap(),
                    ::storage::client::Wait::Done(_)
                ));
                break;
            }
            ::storage::client::Wait::Done(_) => {}
            other => panic!("expected Event::AllocateBatch([300, 300]), got {other:?}"),
        }
    }

    assert!(matches!(
        succ1.wait_response(req1, None, Some(deadline)).unwrap(),
        ::storage::client::Wait::Done((ServerResponse::AllocatedBatch { .. }, _))
    ));
    assert!(matches!(
        succ2.wait_response(req2, None, Some(deadline)).unwrap(),
        ::storage::client::Wait::Done((
            ServerResponse::Error {
                kind: ErrorKind::Quota,
                ..
            },
            _
        ))
    ));
}

/// Regression test (`P0-4`):
/// 1. Mid-pass shrinking partial frees suppress redundant `Event::Reclaim` storms while a covering
///    reclaim pass is already in flight, whereas a strictly larger new demand immediately wakes
///    with `Event::Reclaim(larger)`.
/// 2. Under an active driver overrun paired with a larger `Waiter::Reclaim` shortfall, reporting
///    `Request::Reclaimed { exhausted: false }` emits exactly ONE coalesced `Event::Reclaim` in
///    that turn (never two back-to-back events).
#[test]
fn mid_pass_partial_free_suppresses_storm_and_overrun_reclaimed_emits_single_event() {
    use std::time::{Duration, Instant};

    use ::storage::protocol::{Event, Link, LinkBandwidth, LinkEnd, Request as ServerRequest};

    let (server, mut transfer, _transfer_keepalive, _handoff_dir) =
        crate::server::with_transfer_client();
    let deadline = Instant::now() + Duration::from_secs(5);
    let meas_id = transfer
        .submit(
            &ServerRequest::Measured {
                bandwidths: ::storage::protocol::Bandwidths {
                    links: vec![LinkBandwidth {
                        link: Link {
                            source: LinkEnd::Host,
                            destination: LinkEnd::Host,
                        },
                        bytes_per_second: 1 << 30,
                    }],
                    ..::storage::protocol::Bandwidths::default()
                },
                contexts: Vec::new(),
                platform: None,
                granularities: vec![(GPU, 1)],
            },
            &[],
        )
        .unwrap();
    assert!(matches!(
        transfer
            .wait_response(meas_id, None, Some(deadline))
            .unwrap(),
        ::storage::client::Wait::Done(_)
    ));

    let mut daemon = head(&server.socket);
    let claim = daemon
        .claim(Claimant::Head, 1, vec![scope("text", 0)], Vec::new())
        .unwrap();
    daemon.publish(vec![1]).unwrap();
    daemon
        .claim(
            Claimant::Head,
            2,
            vec![scope("text", 0), scope("text", 1)],
            Vec::new(),
        )
        .unwrap();

    let mut pred_head = pass_head(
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
        .reserve(GPU, 1000, Some(1000), vec![(StorageTag::Private, 900)])
        .unwrap();

    // 1. Epoch 2 submits `RequestReclaim(400)` -> Epoch 1 receives `Event::Reclaim(400)`.
    let mut succ1 = epoch_worker(&server.socket, scope("text", 0), 2, claim);
    let _req1 = succ1
        .submit(
            &ServerRequest::RequestReclaim {
                gpu: GPU,
                bytes: 400,
            },
            &[],
        )
        .unwrap();
    match pred_head.wait_next_event(None, Some(deadline)).unwrap() {
        ::storage::client::Wait::Done((Event::Reclaim { gpu, bytes }, _)) => {
            assert_eq!((gpu, bytes), (GPU, 400));
        }
        other => panic!("expected initial Event::Reclaim(400), got {other:?}"),
    }

    // Multiple mid-pass partial frees (900 -> 800 -> 700, remaining 300 -> 200 <= 400) before
    // `reclaimed()` must emit ZERO mid-pass `Event::Reclaim` events.
    pred_worker
        .reserve(GPU, 1000, Some(1000), vec![(StorageTag::Private, 800)])
        .unwrap();
    pred_worker
        .reserve(GPU, 1000, Some(1000), vec![(StorageTag::Private, 700)])
        .unwrap();
    assert!(
        matches!(
            pred_head
                .wait_next_event(None, Some(Instant::now() + Duration::from_millis(50)))
                .unwrap(),
            ::storage::client::Wait::TimedOut
        ),
        "mid-pass decreasing partial frees must not cause an Event::Reclaim storm"
    );

    // A strictly larger new demand (`600 > 400`) immediately emits `Event::Reclaim(600)`.
    let mut succ2 = epoch_worker(&server.socket, scope("text", 1), 2, claim);
    let _req2 = succ2
        .submit(
            &ServerRequest::RequestReclaim {
                gpu: GPU,
                bytes: 600,
            },
            &[],
        )
        .unwrap();
    match pred_head.wait_next_event(None, Some(deadline)).unwrap() {
        ::storage::client::Wait::Done((Event::Reclaim { gpu, bytes }, _)) => {
            assert_eq!((gpu, bytes), (GPU, 600));
        }
        other => panic!("expected Event::Reclaim(600) on strictly larger demand, got {other:?}"),
    }

    // 2. Introduce a 100-byte driver overrun while `succ1` (remaining 200) and `succ2` (demand 600)
    //    are queued (`total = 700 + 400 = 1100`, 100-byte overrun). When Epoch 1 reports
    //    `reclaimed(GPU, false)`, `ReclaimQueue::do_reclaimed` emits both `RetryPending` and
    //    `SendReclaim`; Storage Server must coalesce them into ONE `Event::Reclaim` in that turn.
    let wb = transfer
        .submit(&ServerRequest::WindowBegin { gpu: GPU }, &[])
        .unwrap();
    assert!(matches!(
        transfer.wait_response(wb, None, Some(deadline)).unwrap(),
        ::storage::client::Wait::Done(_)
    ));
    let we = transfer
        .submit(
            &ServerRequest::WindowEnd {
                gpu: GPU,
                total: 1000,
                tag: StorageTag::TransferContext,
                bytes: 400,
            },
            &[],
        )
        .unwrap();
    assert!(matches!(
        transfer.wait_response(we, None, Some(deadline)).unwrap(),
        ::storage::client::Wait::Done(_)
    ));

    pred_head.reclaimed(GPU, false).unwrap();
    match pred_head.wait_next_event(None, Some(deadline)).unwrap() {
        ::storage::client::Wait::Done((Event::Reclaim { gpu, bytes }, _)) => {
            assert_eq!(gpu, GPU);
            assert!(
                bytes >= 300,
                "expected coalesced Event::Reclaim >= 300, got {bytes}"
            );
        }
        other => panic!(
            "expected single coalesced Event::Reclaim after overrun reclaimed, got {other:?}"
        ),
    }
    assert!(
        matches!(
            pred_head
                .wait_next_event(None, Some(Instant::now() + Duration::from_millis(50)))
                .unwrap(),
            ::storage::client::Wait::TimedOut
        ),
        "must not emit a second duplicate Event::Reclaim in the same turn under active overrun"
    );
}

/// Reproduces `HANDOFF.md:186-187`: when a queued `ReclaimQueue` admission fails after reclaim is
/// exhausted because the deployment's logical `quota.limit` (e.g. `1000`) was exceeded while the
/// whole GPU's calibrated `device.room` (e.g. `2000`) still has headroom, the error message must
/// report the breached deployment quota limit (`1000`), NEVER the unbreached calibrated device
/// room (`2000`). Conversely, when `device.room` is the breached bound, it must report the
/// calibrated device room.
#[test]
fn reclaim_refusal_reports_breached_deployment_quota_limit_not_device_room() {
    use std::time::{Duration, Instant};

    use ::storage::protocol::{
        Event, Location, Request as ServerRequest, Response as ServerResponse,
    };

    let server = crate::server::with_stand_in_configured(|server| {
        server.calibrate_gpu(GPU, 2000).unwrap();
    });
    let deadline = Instant::now() + Duration::from_secs(5);

    let mut daemon = head(&server.socket);
    let claim = daemon
        .claim(Claimant::Head, 1, vec![scope("text", 0)], Vec::new())
        .unwrap();
    daemon.publish(vec![1]).unwrap();
    daemon
        .claim(Claimant::Head, 2, vec![scope("text", 0)], Vec::new())
        .unwrap();

    let mut pred_head = pass_head(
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
    // Calibrated device room = 2000, deployment quota limit = 1000, usage = 800.
    pred_worker
        .reserve(GPU, 2000, Some(1000), vec![(StorageTag::Private, 800)])
        .unwrap();

    // Epoch 2 requests 300 bytes (800 + 300 = 1100 > quota limit 1000, but 1100 <= device room 2000).
    let mut succ_worker = epoch_worker(&server.socket, scope("text", 0), 2, claim);
    let req_id = succ_worker
        .submit(
            &ServerRequest::AllocateBatch {
                location: Location::Device { gpu: GPU },
                sizes: vec![150, 150],
                segments: Vec::new(),
            },
            &[],
        )
        .unwrap();
    match pred_head.wait_next_event(None, Some(deadline)).unwrap() {
        ::storage::client::Wait::Done((Event::Reclaim { gpu, bytes }, _)) => {
            assert_eq!((gpu, bytes), (GPU, 100));
        }
        other => panic!("expected Event::Reclaim(100), got {other:?}"),
    }
    pred_head.reclaimed(GPU, true).unwrap();

    match succ_worker
        .wait_response(req_id, None, Some(deadline))
        .unwrap()
    {
        ::storage::client::Wait::Done((
            ServerResponse::Error {
                kind: ErrorKind::Quota,
                message,
            },
            _,
        )) => {
            assert!(
                message.contains("past its quota of 1000 bytes"),
                "expected deployment quota limit 1000 in refusal, got: {message}"
            );
            assert!(
                !message.contains("calibrated room of 2000 bytes"),
                "must not blame unbreached calibrated device room 2000, got: {message}"
            );
        }
        other => panic!("expected ErrorKind::Quota refusal, got {other:?}"),
    }

    // Sub-case B: `Waiter::Quota` tightening limit to `700` while usage = 800 and device room = 2000
    // must report the proposed tighter quota limit `700 bytes` (not `calibrated room of 2000`).
    let tighten_id = succ_worker
        .submit(
            &ServerRequest::Quota {
                gpu: GPU,
                total: 2000,
                limit: Some(700),
                outside_limit: None,
                reservations: vec![(StorageTag::Private, 0)],
            },
            &[],
        )
        .unwrap();
    loop {
        match pred_head.wait_next_event(None, Some(deadline)).unwrap() {
            ::storage::client::Wait::Done((Event::Reclaim { gpu, bytes }, _)) => {
                assert_eq!((gpu, bytes), (GPU, 100));
                break;
            }
            ::storage::client::Wait::Done((Event::LiftReclaim { .. }, _)) => {}
            other => panic!("expected Event::Reclaim(100) for limit tightening, got {other:?}"),
        }
    }
    pred_head.reclaimed(GPU, true).unwrap();
    match succ_worker
        .wait_response(tighten_id, None, Some(deadline))
        .unwrap()
    {
        ::storage::client::Wait::Done((
            ServerResponse::Error {
                kind: ErrorKind::Quota,
                message,
            },
            _,
        )) => {
            assert!(
                message.contains("past its quota of 700 bytes"),
                "expected proposed tighter quota limit 700 in refusal, got: {message}"
            );
            assert!(
                !message.contains("calibrated room of 2000 bytes"),
                "must not blame unbreached device room 2000, got: {message}"
            );
        }
        other => panic!("expected ErrorKind::Quota refusal for limit tightening, got {other:?}"),
    }

    // Sub-case C: When calibrated device room (`1000`) IS tighter than deployment quota (`2000`),
    // the refusal must name `calibrated room of 1000 bytes` rather than the unbreached quota.
    let room_server = crate::server::with_stand_in_configured(|server| {
        server.calibrate_gpu(GPU, 1000).unwrap();
    });
    let mut room_daemon = head(&room_server.socket);
    let room_claim = room_daemon
        .claim(Claimant::Head, 1, vec![scope("text", 0)], Vec::new())
        .unwrap();
    room_daemon.publish(vec![1]).unwrap();
    room_daemon
        .claim(Claimant::Head, 2, vec![scope("text", 0)], Vec::new())
        .unwrap();
    let mut room_pred_head = pass_head(
        &room_server.socket,
        Role::Head {
            deployment: "model".to_owned(),
            epoch: 1,
            generation: 1,
            claim: Some(room_claim),
        },
    )
    .unwrap();
    let mut room_pred_worker = epoch_worker(&room_server.socket, scope("text", 0), 1, room_claim);
    room_pred_worker
        .reserve(GPU, 2000, Some(2000), vec![(StorageTag::Private, 800)])
        .unwrap();
    let mut room_succ_worker = epoch_worker(&room_server.socket, scope("text", 0), 2, room_claim);
    let room_req_id = room_succ_worker
        .submit(
            &ServerRequest::AllocateBatch {
                location: Location::Device { gpu: GPU },
                sizes: vec![150, 150],
                segments: Vec::new(),
            },
            &[],
        )
        .unwrap();
    match room_pred_head
        .wait_next_event(None, Some(deadline))
        .unwrap()
    {
        ::storage::client::Wait::Done((Event::Reclaim { gpu, bytes }, _)) => {
            assert_eq!((gpu, bytes), (GPU, 100));
        }
        other => panic!("expected Event::Reclaim(100) on room-bounded GPU, got {other:?}"),
    }
    room_pred_head.reclaimed(GPU, true).unwrap();
    match room_succ_worker
        .wait_response(room_req_id, None, Some(deadline))
        .unwrap()
    {
        ::storage::client::Wait::Done((
            ServerResponse::Error {
                kind: ErrorKind::Quota,
                message,
            },
            _,
        )) => {
            assert!(
                message.contains("calibrated room of 1000 bytes"),
                "expected breached calibrated device room 1000 in refusal, got: {message}"
            );
            assert!(
                !message.contains("past its quota of 2000 bytes"),
                "must not blame unbreached deployment quota 2000, got: {message}"
            );
        }
        other => panic!("expected ErrorKind::Quota device room refusal, got {other:?}"),
    }
}

/// Reproduces `HANDOFF.md:44, 1087-1092`: without a 30-second magic wall-clock pending deadline
/// timer, pending waits must converge immediately on terminal events rather than hanging:
/// 1. When the last reclaim target empties its GPU (`TargetReleased`) yet an impossible request
///    (`1200 > 1000`) still cannot fit, Storage Server must immediately refuse with
///    `ErrorKind::Quota` naming the breached quota limit.
/// 2. When `Request::RequestReclaim` waits solely on Transfer Server `TransferContext` release and
///    releasing `TransferContext` frees fewer bytes than requested (`400 < 600`), Storage Server
///    must immediately settle `Response::ReclaimSettled { freed: 400 }`.
/// 3. When the sole targeted epoch is retired (`Claim { retire: [1] }`) without ever reporting
///    `Request::Reclaimed { exhausted: true }`, an impossible pending wait converges immediately.
#[test]
fn pending_reclaim_converges_immediately_without_deadline_on_target_release_and_context_yield() {
    use std::time::{Duration, Instant};

    use ::storage::protocol::{
        ContextBytes, Event, Link, LinkBandwidth, LinkEnd, Location, Request as ServerRequest,
        Response as ServerResponse,
    };

    let (server, mut transfer, _transfer_keepalive, _handoff_dir) =
        crate::server::with_transfer_client();
    let deadline = Instant::now() + Duration::from_secs(2);
    let meas_id = transfer
        .submit(
            &ServerRequest::Measured {
                bandwidths: ::storage::protocol::Bandwidths {
                    links: vec![LinkBandwidth {
                        link: Link {
                            source: LinkEnd::Host,
                            destination: LinkEnd::Host,
                        },
                        bytes_per_second: 1 << 30,
                    }],
                    ..::storage::protocol::Bandwidths::default()
                },
                contexts: vec![ContextBytes {
                    gpu: GPU,
                    bytes: 400,
                }],
                platform: None,
                granularities: vec![(GPU, 1)],
            },
            &[],
        )
        .unwrap();
    assert!(matches!(
        transfer
            .wait_response(meas_id, None, Some(deadline))
            .unwrap(),
        ::storage::client::Wait::Done(_)
    ));

    let mut daemon = head(&server.socket);
    let claim = daemon
        .claim(Claimant::Head, 1, vec![scope("text", 0)], Vec::new())
        .unwrap();
    daemon.publish(vec![1]).unwrap();
    daemon
        .claim(Claimant::Head, 2, vec![scope("text", 0)], Vec::new())
        .unwrap();

    let mut pred_head = pass_head(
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
        .reserve(GPU, 2000, Some(1000), vec![(StorageTag::Private, 100)])
        .unwrap();

    // Case 1: Epoch 2 requests 1200 bytes (> 1000 quota limit) -> targets Epoch 1.
    let mut succ_worker = epoch_worker(&server.socket, scope("text", 0), 2, claim);
    let impossible_req = succ_worker
        .submit(
            &ServerRequest::AllocateBatch {
                location: Location::Device { gpu: GPU },
                sizes: vec![600, 600],
                segments: Vec::new(),
            },
            &[],
        )
        .unwrap();
    match pred_head.wait_next_event(None, Some(deadline)).unwrap() {
        ::storage::client::Wait::Done((Event::Reclaim { gpu, bytes }, _)) => {
            assert_eq!((gpu, bytes), (GPU, 300));
        }
        other => panic!("expected Event::Reclaim(300), got {other:?}"),
    }

    // Epoch 1 empties GPU completely (triggering `TargetReleased` without sending `reclaimed()`).
    // Even without a 30s deadline timer, Epoch 2 must immediately receive `ErrorKind::Quota`.
    pred_worker
        .reserve(GPU, 2000, Some(1000), vec![(StorageTag::Private, 0)])
        .unwrap();
    match succ_worker
        .wait_response(impossible_req, None, Some(deadline))
        .unwrap()
    {
        ::storage::client::Wait::Done((
            ServerResponse::Error {
                kind: ErrorKind::Quota,
                message,
            },
            _,
        )) => {
            assert!(
                message.contains("past its quota of 1000 bytes"),
                "expected deployment quota limit 1000 in refusal, got: {message}"
            );
        }
        other => panic!(
            "expected immediate ErrorKind::Quota after last target released GPU, got {other:?}"
        ),
    }

    // Case 2: No reclaimable engine epoch holds GPU memory (`succ_worker` holds 100 bytes so the
    // GPU is active rather than idle-releasing `TransferContext` before `RequestReclaim`, while
    // Epoch 2 has no connected engine head); Transfer Server holds `TransferContext = 400`.
    // Worker issues `RequestReclaim(600)`. When Transfer Server drops `TransferContext` to 0
    // (freeing only 400 < 600), `RequestReclaim` must immediately settle `ReclaimSettled { freed: 400 }`.
    succ_worker
        .reserve(GPU, 2000, Some(1000), vec![(StorageTag::Private, 100)])
        .unwrap();
    let settle_transfer_ctx = |transfer: &mut ::storage::Client, bytes: u64| {
        let wb = transfer
            .submit(&ServerRequest::WindowBegin { gpu: GPU }, &[])
            .unwrap();
        assert!(matches!(
            transfer.wait_response(wb, None, Some(deadline)).unwrap(),
            ::storage::client::Wait::Done(_)
        ));
        let we = transfer
            .submit(
                &ServerRequest::WindowEnd {
                    gpu: GPU,
                    total: 2000,
                    tag: StorageTag::TransferContext,
                    bytes,
                },
                &[],
            )
            .unwrap();
        assert!(matches!(
            transfer.wait_response(we, None, Some(deadline)).unwrap(),
            ::storage::client::Wait::Done(_)
        ));
    };
    settle_transfer_ctx(&mut transfer, 400);
    let reclaim_req = succ_worker
        .submit(
            &ServerRequest::RequestReclaim {
                gpu: GPU,
                bytes: 600,
            },
            &[],
        )
        .unwrap();
    loop {
        match transfer.wait_next_event(None, Some(deadline)).unwrap() {
            ::storage::client::Wait::Done((Event::Reclaim { gpu, bytes }, _)) => {
                assert_eq!((gpu, bytes), (GPU, 600));
                break;
            }
            ::storage::client::Wait::Done(_) => {}
            other => panic!("expected Event::Reclaim(600) to Transfer Server, got {other:?}"),
        }
    }
    settle_transfer_ctx(&mut transfer, 0);
    match succ_worker
        .wait_response(reclaim_req, None, Some(deadline))
        .unwrap()
    {
        ::storage::client::Wait::Done((ServerResponse::ReclaimSettled { freed }, _)) => {
            assert_eq!(freed, 400);
        }
        other => panic!(
            "expected immediate ReclaimSettled(400) once TransferContext yielded, got {other:?}"
        ),
    }

    // Case 3: Epoch 1 retains a 100-byte device tensor (and its worker closes cleanly so no
    // in-process client gets shot down); Epoch 2 requests an impossible 1200 bytes targeting
    // Epoch 1. Retiring Epoch 1 via `Claim { retire: [1] }` (without Epoch 1's head ever calling
    // `reclaimed(exhausted: true)`) must immediately refuse Epoch 2 instead of hanging.
    let retire_server = with_stand_in();
    let mut retire_daemon = head(&retire_server.socket);
    let retire_claim = retire_daemon
        .claim(Claimant::Head, 1, vec![scope("text", 0)], Vec::new())
        .unwrap();
    retire_daemon.publish(vec![1]).unwrap();
    retire_daemon
        .claim(Claimant::Head, 2, vec![scope("text", 0)], Vec::new())
        .unwrap();
    let mut retire_pred_head = pass_head(
        &retire_server.socket,
        Role::Head {
            deployment: "model".to_owned(),
            epoch: 1,
            generation: 1,
            claim: Some(retire_claim),
        },
    )
    .unwrap();
    let mut retire_pred_worker =
        epoch_worker(&retire_server.socket, scope("text", 0), 1, retire_claim);
    retire_pred_worker
        .reserve(GPU, 2000, Some(1000), vec![(StorageTag::Private, 0)])
        .unwrap();
    let weight_fd = memfd(&[9; 4]);
    publish(
        &mut retire_pred_worker,
        vec![tensor(key(99), "ep1_weight", 0, 0, Sharing::Private)],
        &[(device(100, None), weight_fd.as_fd())],
    )
    .unwrap();
    retire_pred_worker.close().unwrap();
    let mut retire_succ_worker =
        epoch_worker(&retire_server.socket, scope("text", 0), 2, retire_claim);
    retire_succ_worker
        .reserve(GPU, 2000, Some(1000), vec![(StorageTag::Private, 0)])
        .unwrap();
    let retire_req = retire_succ_worker
        .submit(
            &ServerRequest::AllocateBatch {
                location: Location::Device { gpu: GPU },
                sizes: vec![600, 600],
                segments: Vec::new(),
            },
            &[],
        )
        .unwrap();
    match retire_pred_head
        .wait_next_event(None, Some(deadline))
        .unwrap()
    {
        ::storage::client::Wait::Done((Event::Reclaim { gpu, bytes }, _)) => {
            assert_eq!((gpu, bytes), (GPU, 300));
        }
        other => panic!("expected Event::Reclaim(300) before epoch retirement, got {other:?}"),
    }
    retire_daemon
        .claim(Claimant::Head, 2, vec![scope("text", 0)], vec![1])
        .unwrap();
    match retire_succ_worker
        .wait_response(retire_req, None, Some(deadline))
        .unwrap()
    {
        ::storage::client::Wait::Done((
            ServerResponse::Error {
                kind: ErrorKind::Quota,
                message,
            },
            _,
        )) => {
            assert!(
                message.contains("past its quota of 1000 bytes"),
                "expected quota refusal after target epoch retired, got: {message}"
            );
        }
        other => panic!(
            "expected immediate ErrorKind::Quota after targeted epoch retired, got {other:?}"
        ),
    }
}

/// Regression for `#1909` (P0-1): without a 30s wall-clock pending deadline, any waiter waiting on
/// `StorageTag::TransferContext` release must converge immediately whenever `TransferContext` is
/// pinned (or becomes pinned) by peer `StorageTag::Staging > 0` or `Request::OpenSession`,
/// including when `Waiter::Reclaim` (`bytes == 0`) sits at the FIFO head with a coexisting
/// unabsorbed `overrun > 0`.
#[test]
fn pinned_transfer_context_converges_immediately_without_hanging() {
    use std::time::{Duration, Instant};

    use ::storage::protocol::{
        ContextBytes, Event, Link, LinkBandwidth, LinkEnd, Location, Request as ServerRequest,
        Response as ServerResponse,
    };

    let (server, mut transfer, _transfer_keepalive, _handoff_dir) =
        crate::server::with_transfer_client();
    let deadline = || Instant::now() + Duration::from_secs(2);
    let meas_id = transfer
        .submit(
            &ServerRequest::Measured {
                bandwidths: ::storage::protocol::Bandwidths {
                    links: vec![LinkBandwidth {
                        link: Link {
                            source: LinkEnd::Host,
                            destination: LinkEnd::Host,
                        },
                        bytes_per_second: 1 << 30,
                    }],
                    ..::storage::protocol::Bandwidths::default()
                },
                contexts: vec![ContextBytes {
                    gpu: GPU,
                    bytes: 400,
                }],
                platform: None,
                granularities: vec![(GPU, 1)],
            },
            &[],
        )
        .unwrap();
    assert!(matches!(
        transfer
            .wait_response(meas_id, None, Some(deadline()))
            .unwrap(),
        ::storage::client::Wait::Done(_)
    ));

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
    // Note: no engine head (`epoch > 0`) is connected, so no engine epoch is reclaimable.
    let mut worker = epoch_worker(&server.socket, scope("text", 0), 1, claim);
    worker
        .reserve(GPU, 2000, Some(1000), vec![(StorageTag::Private, 400)])
        .unwrap();

    let settle_transfer_tag = |transfer: &mut ::storage::Client, tag: StorageTag, bytes: u64| {
        let wb = transfer
            .submit(&ServerRequest::WindowBegin { gpu: GPU }, &[])
            .unwrap();
        assert!(matches!(
            transfer.wait_response(wb, None, Some(deadline())).unwrap(),
            ::storage::client::Wait::Done(_)
        ));
        let we = transfer
            .submit(
                &ServerRequest::WindowEnd {
                    gpu: GPU,
                    total: 2000,
                    tag,
                    bytes,
                },
                &[],
            )
            .unwrap();
        assert!(matches!(
            transfer.wait_response(we, None, Some(deadline())).unwrap(),
            ::storage::client::Wait::Done(_)
        ));
    };
    let reserve_transfer_staging = |transfer: &mut ::storage::Client, bytes: u64| {
        let id = transfer
            .submit(
                &ServerRequest::Quota {
                    gpu: GPU,
                    total: 2000,
                    limit: None,
                    outside_limit: None,
                    reservations: vec![(StorageTag::Staging, bytes)],
                },
                &[],
            )
            .unwrap();
        assert!(matches!(
            transfer.wait_response(id, None, Some(deadline())).unwrap(),
            ::storage::client::Wait::Done((ServerResponse::Usage(_), _))
        ));
    };
    let expect_transfer_reclaim = |transfer: &mut ::storage::Client, expected: u64| loop {
        match transfer.wait_next_event(None, Some(deadline())).unwrap() {
            ::storage::client::Wait::Done((Event::Reclaim { gpu, bytes }, _)) => {
                assert_eq!((gpu, bytes), (GPU, expected));
                break;
            }
            ::storage::client::Wait::Done(_) => {}
            other => {
                panic!("expected Event::Reclaim({expected}) on Transfer Server, got {other:?}")
            }
        }
    };

    // Sub-case A: Transfer Server holds both `TransferContext = 400` and peer `Staging = 100`
    // (total 900 / 1000). Because live peer staging holds a GPU `Hold`, `TransferContext` cannot
    // be released; both `AllocateBatch(200)` (`shortfall = 100 <= 400`) and `RequestReclaim(300)`
    // must converge immediately without hanging.
    settle_transfer_tag(&mut transfer, StorageTag::TransferContext, 400);
    reserve_transfer_staging(&mut transfer, 100);

    let alloc_a = worker
        .submit(
            &ServerRequest::AllocateBatch {
                location: Location::Device { gpu: GPU },
                sizes: vec![200],
                segments: Vec::new(),
            },
            &[],
        )
        .unwrap();
    match worker
        .wait_response(alloc_a, None, Some(deadline()))
        .unwrap()
    {
        ::storage::client::Wait::Done((
            ServerResponse::Error {
                kind: ErrorKind::Quota,
                message,
            },
            _,
        )) => {
            assert!(
                message.contains("past its quota of 1000 bytes"),
                "expected deployment quota limit 1000, got: {message}"
            );
        }
        other => panic!(
            "AllocateBatch must refuse immediately when Staging > 0 pins TransferContext, got {other:?}"
        ),
    }

    let reclaim_a = worker
        .submit(
            &ServerRequest::RequestReclaim {
                gpu: GPU,
                bytes: 300,
            },
            &[],
        )
        .unwrap();
    match worker
        .wait_response(reclaim_a, None, Some(deadline()))
        .unwrap()
    {
        ::storage::client::Wait::Done((ServerResponse::ReclaimSettled { freed: 0 }, _)) => {}
        other => panic!(
            "RequestReclaim must settle immediately with 0 when Staging > 0 pins TransferContext, got {other:?}"
        ),
    }

    // Sub-case B1: Release `Staging` to 0 so `TransferContext = 400` is releasable (`800 / 1000`).
    // `AllocateBatch(300)` (`shortfall = 100 <= 400`) suspends waiting on `TransferContext`, then
    // `OpenSession` pins the GPU -> `AllocateBatch` must refuse immediately.
    reserve_transfer_staging(&mut transfer, 0);
    let alloc_b = worker
        .submit(
            &ServerRequest::AllocateBatch {
                location: Location::Device { gpu: GPU },
                sizes: vec![300],
                segments: Vec::new(),
            },
            &[],
        )
        .unwrap();
    expect_transfer_reclaim(&mut transfer, 100);
    let session_b1 = daemon.open_session(vec![GPU]).unwrap();
    match worker
        .wait_response(alloc_b, None, Some(deadline()))
        .unwrap()
    {
        ::storage::client::Wait::Done((
            ServerResponse::Error {
                kind: ErrorKind::Quota,
                message,
            },
            _,
        )) => {
            assert!(
                message.contains("past its quota of 1000 bytes"),
                "expected deployment quota limit 1000, got: {message}"
            );
        }
        other => panic!(
            "suspended AllocateBatch must refuse immediately once OpenSession pins TransferContext, got {other:?}"
        ),
    }
    daemon.close_session(session_b1).unwrap();

    // Sub-case B2: `RequestReclaim(600)` suspends with `bytes = 0` awaiting `TransferContext`,
    // then `OpenSession` pins the GPU -> `RequestReclaim` must settle `ReclaimSettled(0)` at once.
    let reclaim_b = worker
        .submit(
            &ServerRequest::RequestReclaim {
                gpu: GPU,
                bytes: 600,
            },
            &[],
        )
        .unwrap();
    expect_transfer_reclaim(&mut transfer, 600);
    let session_b2 = daemon.open_session(vec![GPU]).unwrap();
    match worker
        .wait_response(reclaim_b, None, Some(deadline()))
        .unwrap()
    {
        ::storage::client::Wait::Done((ServerResponse::ReclaimSettled { freed: 0 }, _)) => {}
        other => panic!(
            "suspended RequestReclaim must settle immediately once OpenSession pins TransferContext, got {other:?}"
        ),
    }
    daemon.close_session(session_b2).unwrap();

    // Sub-case C: Coexisting `overrun > 0` while `Waiter::Reclaim` (`bytes == 0`) sits at the FIFO
    // head awaiting `TransferContext`. Once `OpenSession` pins `TransferContext` (making it
    // unreleasable), `Waiter::Reclaim` must settle immediately instead of stalling in the overrun
    // branch of `try_resolve_pending`.
    let mut worker2 = epoch_worker(&server.socket, scope("text", 1), 1, claim);
    worker2.window_begin(GPU).unwrap();
    worker2
        .window_end(GPU, 2000, StorageTag::Process, 300)
        .unwrap(); // 400 + 400 + 300 = 1100 > 1000 -> overrun = 100!
    expect_transfer_reclaim(&mut transfer, 100);
    let reclaim_c = worker
        .submit(
            &ServerRequest::RequestReclaim {
                gpu: GPU,
                bytes: 600,
            },
            &[],
        )
        .unwrap();
    let session_c = daemon.open_session(vec![GPU]).unwrap();
    match worker
        .wait_response(reclaim_c, None, Some(deadline()))
        .unwrap()
    {
        ::storage::client::Wait::Done((ServerResponse::ReclaimSettled { freed: 0 }, _)) => {}
        other => panic!(
            "Waiter::Reclaim (bytes=0) with coexisting overrun must settle immediately once pinned, got {other:?}"
        ),
    }
    // Clear the Process overrun before closing `session_c` so closing the session does not
    // re-arm an overrun `Event::Reclaim` on our mock Transfer Server before Sub-case D.
    worker2
        .reserve(GPU, 2000, Some(1000), vec![(StorageTag::Process, 0)])
        .unwrap();
    daemon.close_session(session_c).unwrap();

    // Sub-case D: `RequestReclaim(600)` suspends awaiting `TransferContext`, then Transfer Server
    // books `Staging = 50` (pinning the GPU's `Session` via a peer staging `Hold`) ->
    // `RequestReclaim` must settle immediately with `freed: 0`.
    let reclaim_d = worker
        .submit(
            &ServerRequest::RequestReclaim {
                gpu: GPU,
                bytes: 600,
            },
            &[],
        )
        .unwrap();
    expect_transfer_reclaim(&mut transfer, 600);
    reserve_transfer_staging(&mut transfer, 50);
    match worker
        .wait_response(reclaim_d, None, Some(deadline()))
        .unwrap()
    {
        ::storage::client::Wait::Done((ServerResponse::ReclaimSettled { freed: 0 }, _)) => {}
        other => panic!(
            "suspended RequestReclaim must settle immediately once Transfer Server raises Staging > 0, got {other:?}"
        ),
    }

    // Sub-case E: `AllocateBatch(300)` suspends awaiting `TransferContext` (`800 / 1000`), then
    // Transfer Server raises `Staging = 50` (simulating `Hold::reserve_staging` while holding a
    // GPU `Hold`): must NOT AB-BA deadlock — `AllocateBatch` refuses immediately and Transfer
    // Server's `Quota(Staging=50)` succeeds cleanly.
    reserve_transfer_staging(&mut transfer, 0);
    let alloc_e = worker
        .submit(
            &ServerRequest::AllocateBatch {
                location: Location::Device { gpu: GPU },
                sizes: vec![300],
                segments: Vec::new(),
            },
            &[],
        )
        .unwrap();
    expect_transfer_reclaim(&mut transfer, 100);
    reserve_transfer_staging(&mut transfer, 50);
    match worker
        .wait_response(alloc_e, None, Some(deadline()))
        .unwrap()
    {
        ::storage::client::Wait::Done((
            ServerResponse::Error {
                kind: ErrorKind::Quota,
                message,
            },
            _,
        )) => {
            assert!(
                message.contains("past its quota of 1000 bytes"),
                "expected deployment quota limit 1000, got: {message}"
            );
        }
        other => panic!(
            "suspended AllocateBatch must refuse immediately once Transfer Server raises Staging > 0, got {other:?}"
        ),
    }
    reserve_transfer_staging(&mut transfer, 0);

    // Sub-case F: `Waiter::Reclaim` (`bytes == 0`) with coexisting `Process` overrun (`overrun =
    // 500 > 0` so releasing `TransferContext = 400` still leaves `100` bytes of `Process` overrun)
    // must settle immediately with `freed: 400` as soon as Transfer Server drops `TransferContext`
    // to `0`, without stalling on the remaining `Process` overrun.
    worker2.window_begin(GPU).unwrap();
    worker2
        .window_end(GPU, 2000, StorageTag::Process, 700)
        .unwrap(); // 400 (Private) + 400 (TransferContext) + 700 (Process) = 1500 -> overrun = 500
    expect_transfer_reclaim(&mut transfer, 500);
    let reclaim_f = worker
        .submit(
            &ServerRequest::RequestReclaim {
                gpu: GPU,
                bytes: 600,
            },
            &[],
        )
        .unwrap();
    settle_transfer_tag(&mut transfer, StorageTag::TransferContext, 0);
    match worker
        .wait_response(reclaim_f, None, Some(deadline()))
        .unwrap()
    {
        ::storage::client::Wait::Done((ServerResponse::ReclaimSettled { freed }, _)) => {
            assert_eq!(freed, 400);
        }
        other => panic!(
            "Waiter::Reclaim (bytes=0) with coexisting Process overrun must settle with 400 once TransferContext yields, got {other:?}"
        ),
    }
}

/// Regression test (`#1726` / `remote::device` contract): when a live fabric-exported device
/// storage resides on a GPU with no explicit quota limit and no pressure, `TransferContext` stays
/// warm (zero spurious `Event::Reclaim`). When the worker issues explicit `Request::RequestReclaim`,
/// Storage Server emits `Event::Reclaim` to the Transfer Server and settles `ReclaimSettled` once
/// `TransferContext` drops to `0`, while the live fabric storage remains intact in the ledger.
#[test]
fn request_reclaim_releases_transfer_context_while_fabric_storage_remains_live() {
    use std::os::fd::AsFd as _;
    use std::time::{Duration, Instant};

    use ::storage::protocol::{
        ContextBytes, Event, FabricHandle, Link, LinkBandwidth, LinkEnd, Location,
        Request as ServerRequest,
    };

    let (server, mut transfer, _transfer_keepalive, _handoff_dir) =
        crate::server::with_transfer_client();
    let deadline = Instant::now() + Duration::from_secs(5);
    let meas_id = transfer
        .submit(
            &ServerRequest::Measured {
                bandwidths: storage::protocol::Bandwidths {
                    links: vec![LinkBandwidth {
                        link: Link {
                            source: LinkEnd::Host,
                            destination: LinkEnd::Host,
                        },
                        bytes_per_second: 1 << 30,
                    }],
                    ends: Vec::new(),
                    reads: Vec::new(),
                    pools: Vec::new(),
                    rows: Vec::new(),
                },
                contexts: vec![ContextBytes {
                    gpu: GPU,
                    bytes: 400,
                }],
                platform: None,
                granularities: vec![(GPU, 1)],
            },
            &[],
        )
        .unwrap();
    assert!(matches!(
        transfer
            .wait_response(meas_id, None, Some(deadline))
            .unwrap(),
        ::storage::client::Wait::Done(_)
    ));

    let settle_transfer_ctx = |transfer: &mut ::storage::Client, bytes: u64| {
        let wb = transfer
            .submit(&ServerRequest::WindowBegin { gpu: GPU }, &[])
            .unwrap();
        assert!(matches!(
            transfer.wait_response(wb, None, Some(deadline)).unwrap(),
            ::storage::client::Wait::Done(_)
        ));
        let we = transfer
            .submit(
                &ServerRequest::WindowEnd {
                    gpu: GPU,
                    total: 4096,
                    tag: StorageTag::TransferContext,
                    bytes,
                },
                &[],
            )
            .unwrap();
        assert!(matches!(
            transfer.wait_response(we, None, Some(deadline)).unwrap(),
            ::storage::client::Wait::Done(_)
        ));
    };

    let mut head = head(&server.socket);
    let claim = head
        .claim(Claimant::Head, 1, vec![scope("text", 0)], Vec::new())
        .unwrap();
    head.publish(vec![1]).unwrap();
    let mut worker = epoch_worker(&server.socket, scope("text", 0), 1, claim);

    // Allocate one fabric-exported device storage with no explicit quota limit while the Transfer
    // Server retains `TransferContext = 400`.
    let alloc_thread = std::thread::spawn(move || {
        let (storage_id, record, fd) = worker
            .allocate(Location::Device { gpu: GPU }, 256, None)
            .unwrap();
        (worker, storage_id, record, fd)
    });
    loop {
        match transfer.wait_next_event(None, Some(deadline)).unwrap() {
            ::storage::client::Wait::Done((
                Event::Allocate {
                    request,
                    gpu,
                    bytes,
                },
                _,
            )) => {
                assert_eq!((gpu, bytes), (GPU, 256));
                settle_transfer_ctx(&mut transfer, 400);
                let fd = memfd(&vec![0u8; bytes as usize]);
                let id = transfer
                    .submit(
                        &ServerRequest::Allocated {
                            request,
                            bytes,
                            fabric: Some(FabricHandle([0x5A; 64])),
                            failure: None,
                        },
                        &[fd.as_fd()],
                    )
                    .unwrap();
                assert!(matches!(
                    transfer.wait_response(id, None, Some(deadline)).unwrap(),
                    ::storage::client::Wait::Done(_)
                ));
                break;
            }
            ::storage::client::Wait::Done(_) => {}
            other => panic!("expected Event::Allocate for fabric storage, got {other:?}"),
        }
    }
    let (mut worker, _storage_id, _record, _fd) = alloc_thread.join().unwrap();

    // Without pressure, `TransferContext` remains warm while the fabric storage lives on the GPU.
    assert!(
        matches!(
            transfer
                .wait_next_event(None, Some(Instant::now() + Duration::from_millis(50)))
                .unwrap(),
            ::storage::client::Wait::TimedOut
        ),
        "TransferContext must stay warm without pressure while live fabric storage remains"
    );

    // Explicit `RequestReclaim` emits `Event::Reclaim` and settles once `TransferContext` drops to
    // 0, while the 256-byte live fabric storage remains accounted in the GPU ledger.
    let reclaim_thread = std::thread::spawn(move || {
        let freed = worker.request_reclaim(GPU, 1).unwrap();
        (worker, freed)
    });
    loop {
        match transfer.wait_next_event(None, Some(deadline)).unwrap() {
            ::storage::client::Wait::Done((Event::Reclaim { gpu, bytes }, _)) => {
                assert_eq!((gpu, bytes), (GPU, 1));
                break;
            }
            ::storage::client::Wait::Done(_) => {}
            other => {
                panic!("expected pressure Event::Reclaim(1) to Transfer Server, got {other:?}")
            }
        }
    }
    settle_transfer_ctx(&mut transfer, 0);
    let (_worker, freed) = reclaim_thread.join().unwrap();
    assert_eq!(freed, 400);

    let quotas = head.usage(vec![GPU]).unwrap().quotas;
    assert_eq!(
        quotas
            .iter()
            .flat_map(|quota| &quota.reservations)
            .filter(|entry| entry.tag == StorageTag::TransferContext)
            .map(|entry| entry.bytes)
            .sum::<u64>(),
        0,
        "TransferContext reservation must be 0 after pressure reclaim"
    );
    assert_eq!(
        quotas.iter().map(::storage::Quota::usage).sum::<u64>(),
        256,
        "live fabric storage must remain accounted after TransferContext release"
    );
}

/// A worker lowers an item while its own raise of that item waits for memory: an epoch that
/// drains releases private storage beside the epoch that raises, on one connection. The raise
/// stays the bytes it asked for above the worker's reservation, so the bytes the worker gave back
/// admit it: it is answered without the predecessor giving anything back, and the worker ends
/// with its lowered reservation plus the raise.
#[test]
fn a_workers_lowering_admits_its_own_waiting_raise() {
    use ::storage::client::Wait;
    use ::storage::protocol::{Event, Request, Response};

    let server = with_stand_in();
    let mut daemon = head(&server.socket);
    let claim = daemon
        .claim(Claimant::Head, 1, vec![scope("text", 0)], Vec::new())
        .unwrap();
    daemon.publish(vec![1]).unwrap();
    daemon
        .claim(Claimant::Head, 2, vec![scope("text", 0)], Vec::new())
        .unwrap();

    // The predecessor holds 100 bytes and the successor's worker 800 of the quota of 1000.
    let mut predecessor_head = pass_head(
        &server.socket,
        Role::Head {
            deployment: "model".to_owned(),
            epoch: 1,
            generation: 1,
            claim: Some(claim),
        },
    )
    .unwrap();
    let mut predecessor = epoch_worker(&server.socket, scope("text", 0), 1, claim);
    predecessor
        .reserve(GPU, 2000, Some(1000), vec![(StorageTag::Private, 100)])
        .unwrap();
    let mut successor = epoch_worker(&server.socket, scope("text", 0), 2, claim);
    successor
        .reserve(GPU, 2000, Some(1000), vec![(StorageTag::Private, 800)])
        .unwrap();

    // The successor's worker raises its 800 bytes by 200, which is 100 more than the quota
    // holds: the raise waits, and the predecessor is asked for the 100 bytes.
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    let quota = |bytes| Request::Quota {
        gpu: GPU,
        total: 2000,
        limit: Some(1000),
        outside_limit: None,
        reservations: vec![(StorageTag::Private, bytes)],
    };
    let raise = successor.submit(&quota(1000), &[]).unwrap();
    match predecessor_head
        .wait_next_event(None, Some(deadline))
        .unwrap()
    {
        Wait::Done((event, _)) => assert_eq!(
            event,
            Event::Reclaim {
                gpu: GPU,
                bytes: 100
            }
        ),
        other => panic!("expected the predecessor to be asked for 100 bytes, got {other:?}"),
    }

    // The same worker lowers its reservation by 300 bytes while its raise waits. The lowering
    // is answered at once, and the raise, now 200 bytes above 500, fits.
    let lowering = successor.submit(&quota(500), &[]).unwrap();
    assert!(matches!(
        successor
            .wait_response(lowering, None, Some(deadline))
            .unwrap(),
        Wait::Done((Response::Usage(_), _))
    ));
    assert!(
        matches!(
            successor
                .wait_response(raise, None, Some(deadline))
                .unwrap(),
            Wait::Done((Response::Usage(_), _))
        ),
        "the worker's own lowering admits its waiting raise"
    );

    // The worker holds its lowered reservation plus the raise, and the predecessor, which gave
    // nothing back, is told that nothing is asked of it any more.
    let quota = quota_of(&mut daemon);
    assert_eq!(reserved(&quota, StorageTag::Private, &[2]), 700);
    assert_eq!(reserved(&quota, StorageTag::Private, &[1]), 100);
    match predecessor_head
        .wait_next_event(None, Some(deadline))
        .unwrap()
    {
        Wait::Done((event, _)) => assert_eq!(event, Event::LiftReclaim { gpu: GPU }),
        other => panic!("expected the demand on the predecessor to be lifted, got {other:?}"),
    }
}

/// An update prepares epoch 2 beside the serving epoch 1 within a quota of 1000 bytes that
/// epoch 1 fills to 900. Returns the daemon's head, epoch 1's head and worker, and the claim.
fn serving_epoch_beside_a_prepared_one(
    server: &Running,
) -> (Client, Client, Client, ::storage::protocol::Claim) {
    let mut daemon = head(&server.socket);
    let claim = daemon
        .claim(Claimant::Head, 1, vec![scope("text", 0)], Vec::new())
        .unwrap();
    daemon.publish(vec![1]).unwrap();
    daemon
        .claim(Claimant::Head, 2, vec![scope("text", 0)], Vec::new())
        .unwrap();
    let predecessor_head = pass_head(
        &server.socket,
        Role::Head {
            deployment: "model".to_owned(),
            epoch: 1,
            generation: 1,
            claim: Some(claim),
        },
    )
    .unwrap();
    let mut predecessor = epoch_worker(&server.socket, scope("text", 0), 1, claim);
    predecessor
        .reserve(GPU, 2000, Some(1000), vec![(StorageTag::Private, 900)])
        .unwrap();
    (daemon, predecessor_head, predecessor, claim)
}

/// The demand the Storage Server sends `head` next: the bytes it asks the head's epoch to
/// release on the GPU.
fn demanded(head: &mut Client) -> u64 {
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    match head.wait_next_event(None, Some(deadline)).unwrap() {
        ::storage::client::Wait::Done((::storage::protocol::Event::Reclaim { gpu, bytes }, _)) => {
            assert_eq!(gpu, GPU);
            bytes
        }
        other => panic!("expected a reclaim demand, got {other:?}"),
    }
}

/// The message of the quota refusal `result` is.
fn quota_refusal<T: std::fmt::Debug>(result: Result<T, Error>) -> String {
    match result {
        Err(Error::Server {
            kind: ErrorKind::Quota,
            message,
        }) => message,
        other => panic!("expected a quota refusal, got {other:?}"),
    }
}

/// The bytes a serving epoch releases at the server's demand are booked to the epoch that
/// succeeds it, the bytes released beyond the demand included: the predecessor's reservations,
/// single allocations and batches are admitted only beside what is booked and refused with the
/// bytes they lack, while the successor's own allocations and reservations draw on the booking.
/// A reservation the successor withdraws returns to the booking, not to the predecessor.
#[test]
fn a_predecessor_takes_back_nothing_it_released_for_its_successor() {
    let server = with_stand_in();
    let (mut daemon, mut predecessor_head, mut predecessor, claim) =
        serving_epoch_beside_a_prepared_one(&server);
    let device = ::storage::protocol::Location::Device { gpu: GPU };

    // The successor's 300-byte cache segment lacks 200 bytes, which the predecessor is asked for.
    let socket = server.socket.clone();
    let successor = std::thread::spawn(move || {
        let mut successor = epoch_worker(&socket, scope("text", 0), 2, claim);
        let (_, record, _) = successor.allocate(device, 300, segment(2, 0)).unwrap();
        assert_eq!(record.bytes, 300);
        successor
    });
    assert_eq!(demanded(&mut predecessor_head), 200);

    // The predecessor releases 500 bytes, 300 more than asked. The segment draws 300 of them,
    // and the other 200 stay booked to the successor: 300 bytes of the quota are free.
    predecessor
        .reserve(GPU, 2000, Some(1000), vec![(StorageTag::Private, 400)])
        .unwrap();
    predecessor_head.reclaimed(GPU, false).unwrap();
    let mut successor = successor.join().unwrap();
    assert_eq!(quota_of(&mut daemon).usage(), 700);

    // The predecessor's raise of 100 bytes fits beside the 200 booked, and a second one does
    // not: it lacks the 100 bytes it would take of them.
    predecessor
        .reserve(GPU, 2000, Some(1000), vec![(StorageTag::Private, 500)])
        .unwrap();
    let refused =
        quota_refusal(predecessor.reserve(GPU, 2000, Some(1000), vec![(StorageTag::Private, 600)]));
    assert!(refused.contains("epoch 1 lacks 100 bytes"), "{refused}");
    assert!(
        refused.contains("200 bytes it released are booked"),
        "{refused}"
    );

    // Its allocations are refused alike, one storage or a batch, and leave nothing behind.
    let refused = quota_refusal(predecessor.allocate(device, 50, None));
    assert!(refused.contains("epoch 1 lacks 50 bytes"), "{refused}");
    let refused = quota_refusal(predecessor.allocate_batch(device, vec![30, 30]));
    assert!(refused.contains("epoch 1 lacks 60 bytes"), "{refused}");
    let quota = quota_of(&mut daemon);
    assert_eq!(quota.usage(), 800);
    assert_eq!(reserved(&quota, StorageTag::Private, &[1]), 500);

    // The successor's private reservation of 150 bytes draws on the booking, which leaves 50
    // booked of the 50 bytes free: the predecessor's lowering changes nothing booked, and its
    // raise back is admitted only up to what it lowered.
    successor
        .reserve(GPU, 2000, Some(1000), vec![(StorageTag::Private, 150)])
        .unwrap();
    assert_eq!(quota_of(&mut daemon).usage(), 950);
    quota_refusal(predecessor.reserve(GPU, 2000, Some(1000), vec![(StorageTag::Private, 501)]));

    // The successor withdraws its reservation: the 150 bytes return to its booking, so the
    // predecessor is refused the same raise as before.
    successor
        .reserve(GPU, 2000, Some(1000), vec![(StorageTag::Private, 0)])
        .unwrap();
    assert_eq!(quota_of(&mut daemon).usage(), 800);
    let refused =
        quota_refusal(predecessor.reserve(GPU, 2000, Some(1000), vec![(StorageTag::Private, 600)]));
    assert!(
        refused.contains("200 bytes it released are booked"),
        "{refused}"
    );
    let quota = quota_of(&mut daemon);
    assert_eq!(reserved(&quota, StorageTag::Private, &[1]), 500);
    assert_eq!(reserved(&quota, StorageTag::CacheSegment, &[2]), 300);
}

/// A booking lasts as long as the update prepares. Once the successor is published it owns the
/// quota like any serving epoch, and the predecessor, which serves until it is retired, is
/// admitted again against what the quota holds.
#[test]
fn a_commit_ends_what_was_booked_to_the_successor() {
    let server = with_stand_in();
    let (mut daemon, mut predecessor_head, mut predecessor, claim) =
        serving_epoch_beside_a_prepared_one(&server);

    let socket = server.socket.clone();
    let successor = std::thread::spawn(move || {
        let mut successor = epoch_worker(&socket, scope("text", 0), 2, claim);
        successor
            .reserve(GPU, 2000, Some(1000), vec![(StorageTag::Private, 300)])
            .unwrap();
        successor
    });
    assert_eq!(demanded(&mut predecessor_head), 200);
    predecessor
        .reserve(GPU, 2000, Some(1000), vec![(StorageTag::Private, 400)])
        .unwrap();
    predecessor_head.reclaimed(GPU, false).unwrap();
    let _successor = successor.join().unwrap();

    // 300 bytes are free, 200 of them booked: the raise of 300 lacks them.
    let refused =
        quota_refusal(predecessor.reserve(GPU, 2000, Some(1000), vec![(StorageTag::Private, 700)]));
    assert!(refused.contains("epoch 1 lacks 200 bytes"), "{refused}");

    // The commit publishes the successor, and the same raise is admitted.
    daemon.publish(vec![1, 2]).unwrap();
    predecessor
        .reserve(GPU, 2000, Some(1000), vec![(StorageTag::Private, 700)])
        .unwrap();
    assert_eq!(quota_of(&mut daemon).usage(), 1000);
}

/// A rollback retires the successor: what it held is released, what was booked to it ends with
/// it, and the predecessor takes back all of the quota it released.
#[test]
fn a_rollback_returns_what_was_booked_to_the_predecessor() {
    let server = with_stand_in();
    let (mut daemon, mut predecessor_head, mut predecessor, claim) =
        serving_epoch_beside_a_prepared_one(&server);

    let socket = server.socket.clone();
    let successor = std::thread::spawn(move || {
        let mut successor = epoch_worker(&socket, scope("text", 0), 2, claim);
        successor
            .reserve(GPU, 2000, Some(1000), vec![(StorageTag::Private, 300)])
            .unwrap();
        successor
    });
    assert_eq!(demanded(&mut predecessor_head), 200);
    predecessor
        .reserve(GPU, 2000, Some(1000), vec![(StorageTag::Private, 400)])
        .unwrap();
    predecessor_head.reclaimed(GPU, false).unwrap();
    let successor = successor.join().unwrap();
    quota_refusal(predecessor.reserve(GPU, 2000, Some(1000), vec![(StorageTag::Private, 900)]));

    // The rollback: the successor's process ends and the claim retires its epoch.
    successor.close().unwrap();
    daemon
        .claim(Claimant::Head, 1, vec![scope("text", 0)], vec![2])
        .unwrap();
    predecessor
        .reserve(GPU, 2000, Some(1000), vec![(StorageTag::Private, 900)])
        .unwrap();
    let quota = quota_of(&mut daemon);
    assert_eq!(quota.usage(), 900);
    assert_eq!(reserved(&quota, StorageTag::Private, &[1]), 900);
}

/// A rollback is decided while the successor still runs: the head gives the successor up. What
/// was booked to it and is unused returns to the quota at once, so the predecessor, which serves
/// again, is admitted beside the successor's own storage; what the given-up successor releases
/// from then on is booked to the predecessor, and the successor takes none of it back. Only an
/// unpublished epoch the head holds is given up.
#[test]
fn a_given_up_successor_returns_its_booking_and_books_what_it_releases_to_the_predecessor() {
    let server = with_stand_in();
    let (mut daemon, mut predecessor_head, mut predecessor, claim) =
        serving_epoch_beside_a_prepared_one(&server);

    let socket = server.socket.clone();
    let successor = std::thread::spawn(move || {
        let mut successor = epoch_worker(&socket, scope("text", 0), 2, claim);
        successor
            .reserve(GPU, 2000, Some(1000), vec![(StorageTag::Private, 300)])
            .unwrap();
        successor
    });
    assert_eq!(demanded(&mut predecessor_head), 200);
    predecessor
        .reserve(GPU, 2000, Some(1000), vec![(StorageTag::Private, 400)])
        .unwrap();
    predecessor_head.reclaimed(GPU, false).unwrap();
    let mut successor = successor.join().unwrap();

    // 300 bytes are free, 200 of them booked to the successor: the predecessor's raise of 300
    // lacks them.
    let refused =
        quota_refusal(predecessor.reserve(GPU, 2000, Some(1000), vec![(StorageTag::Private, 700)]));
    assert!(refused.contains("epoch 1 lacks 200 bytes"), "{refused}");

    // A published epoch is not given up; the successor is, and its booking returns at once.
    assert!(daemon.give_up(vec![1]).is_err());
    assert!(daemon.give_up(vec![2]).unwrap());
    predecessor
        .reserve(GPU, 2000, Some(1000), vec![(StorageTag::Private, 700)])
        .unwrap();
    assert_eq!(quota_of(&mut daemon).usage(), 1000);

    // The successor releases its 300 bytes: they are booked to the predecessor, which takes 200
    // of them, and the successor is refused the 100 left.
    successor
        .reserve(GPU, 2000, Some(1000), vec![(StorageTag::Private, 0)])
        .unwrap();
    predecessor
        .reserve(GPU, 2000, Some(1000), vec![(StorageTag::Private, 900)])
        .unwrap();
    let refused =
        quota_refusal(successor.reserve(GPU, 2000, Some(1000), vec![(StorageTag::Private, 100)]));
    assert!(refused.contains("epoch 2 lacks 100 bytes"), "{refused}");
    assert!(
        refused.contains("100 bytes it released are booked"),
        "{refused}"
    );

    // The rollback ends: the successor's process ends and the claim retires its epoch, which
    // leaves the predecessor the whole quota.
    successor.close().unwrap();
    daemon
        .claim(Claimant::Head, 1, vec![scope("text", 0)], vec![2])
        .unwrap();
    predecessor
        .reserve(GPU, 2000, Some(1000), vec![(StorageTag::Private, 1000)])
        .unwrap();
    assert_eq!(quota_of(&mut daemon).usage(), 1000);
}

/// A given-up successor that holds no booking and no storage of its own on a GPU, only its
/// process's reservation there, books what it releases on that GPU to the predecessor as one
/// with storage does: the head gives an epoch up on every GPU the epoch is on.
#[test]
fn a_given_up_successor_with_only_a_reservation_books_what_it_releases_to_the_predecessor() {
    let server = with_stand_in();
    let (mut daemon, _predecessor_head, mut predecessor, claim) =
        serving_epoch_beside_a_prepared_one(&server);
    // The 100 bytes left beside the predecessor's 900 fit the successor without a demand.
    let mut successor = epoch_worker(&server.socket, scope("text", 0), 2, claim);
    successor
        .reserve(GPU, 2000, Some(1000), vec![(StorageTag::Private, 100)])
        .unwrap();

    assert!(daemon.give_up(vec![2]).unwrap());
    successor
        .reserve(GPU, 2000, Some(1000), vec![(StorageTag::Private, 0)])
        .unwrap();
    let refused =
        quota_refusal(successor.reserve(GPU, 2000, Some(1000), vec![(StorageTag::Private, 100)]));
    assert!(refused.contains("epoch 2 lacks 100 bytes"), "{refused}");
    assert!(
        refused.contains("100 bytes it released are booked"),
        "{refused}"
    );
    predecessor
        .reserve(GPU, 2000, Some(1000), vec![(StorageTag::Private, 1000)])
        .unwrap();
}

/// Only what the predecessor releases while it is asked to is booked: bytes it gives back
/// once no demand stands against it are free to it again.
#[test]
fn bytes_released_without_a_demand_are_booked_to_no_one() {
    let server = with_stand_in();
    let (mut daemon, mut predecessor_head, mut predecessor, claim) =
        serving_epoch_beside_a_prepared_one(&server);

    let socket = server.socket.clone();
    let successor = std::thread::spawn(move || {
        let mut successor = epoch_worker(&socket, scope("text", 0), 2, claim);
        successor
            .reserve(GPU, 2000, Some(1000), vec![(StorageTag::Private, 300)])
            .unwrap();
        successor
    });
    assert_eq!(demanded(&mut predecessor_head), 200);
    predecessor
        .reserve(GPU, 2000, Some(1000), vec![(StorageTag::Private, 700)])
        .unwrap();
    predecessor_head.reclaimed(GPU, false).unwrap();
    let _successor = successor.join().unwrap();

    // The demand was met exactly and is lifted: nothing is booked. The predecessor lowers its
    // reservation by 100 bytes of its own accord and raises it back.
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    match predecessor_head
        .wait_next_event(None, Some(deadline))
        .unwrap()
    {
        ::storage::client::Wait::Done((event, _)) => {
            assert_eq!(event, ::storage::protocol::Event::LiftReclaim { gpu: GPU });
        }
        other => panic!("expected the demand to be lifted, got {other:?}"),
    }
    predecessor
        .reserve(GPU, 2000, Some(1000), vec![(StorageTag::Private, 600)])
        .unwrap();
    predecessor
        .reserve(GPU, 2000, Some(1000), vec![(StorageTag::Private, 700)])
        .unwrap();
    assert_eq!(quota_of(&mut daemon).usage(), 1000);
}

/// What is booked to a successor crosses the Storage Server's own handover while the update
/// prepares: the server that takes over refuses the predecessor the same bytes.
#[test]
fn a_booking_survives_a_server_handover() {
    use crate::server::stand_in_program;

    let mut server = with_stand_in();
    let (mut daemon, mut predecessor_head, mut predecessor, claim) =
        serving_epoch_beside_a_prepared_one(&server);

    let socket = server.socket.clone();
    let successor = std::thread::spawn(move || {
        let mut successor = epoch_worker(&socket, scope("text", 0), 2, claim);
        successor
            .reserve(GPU, 2000, Some(1000), vec![(StorageTag::Private, 300)])
            .unwrap();
        successor
    });
    assert_eq!(demanded(&mut predecessor_head), 200);
    predecessor
        .reserve(GPU, 2000, Some(1000), vec![(StorageTag::Private, 400)])
        .unwrap();
    predecessor_head.reclaimed(GPU, false).unwrap();
    let _successor = successor.join().unwrap();

    server.hand_over(Some(stand_in_program()));
    let refused =
        quota_refusal(predecessor.reserve(GPU, 2000, Some(1000), vec![(StorageTag::Private, 700)]));
    assert!(refused.contains("epoch 1 lacks 200 bytes"), "{refused}");
    predecessor
        .reserve(GPU, 2000, Some(1000), vec![(StorageTag::Private, 500)])
        .unwrap();
    assert_eq!(quota_of(&mut daemon).usage(), 800);
}

/// An epoch given up stays given up across a server handover: what it releases after the
/// handover is booked to the predecessor, and it takes none of it back.
#[test]
fn a_given_up_epoch_survives_a_server_handover() {
    use crate::server::stand_in_program;

    let mut server = with_stand_in();
    let (mut daemon, mut predecessor_head, mut predecessor, claim) =
        serving_epoch_beside_a_prepared_one(&server);

    let socket = server.socket.clone();
    let successor = std::thread::spawn(move || {
        let mut successor = epoch_worker(&socket, scope("text", 0), 2, claim);
        successor
            .reserve(GPU, 2000, Some(1000), vec![(StorageTag::Private, 300)])
            .unwrap();
        successor
    });
    assert_eq!(demanded(&mut predecessor_head), 200);
    predecessor
        .reserve(GPU, 2000, Some(1000), vec![(StorageTag::Private, 400)])
        .unwrap();
    predecessor_head.reclaimed(GPU, false).unwrap();
    let mut successor = successor.join().unwrap();
    assert!(daemon.give_up(vec![2]).unwrap());

    // After the handover the successor releases its 300 bytes, all booked to the predecessor:
    // 600 bytes are free, and a raise of 400 lacks the 100 it would take of the booking.
    server.hand_over(Some(stand_in_program()));
    successor
        .reserve(GPU, 2000, Some(1000), vec![(StorageTag::Private, 0)])
        .unwrap();
    let refused =
        quota_refusal(successor.reserve(GPU, 2000, Some(1000), vec![(StorageTag::Private, 400)]));
    assert!(refused.contains("epoch 2 lacks 100 bytes"), "{refused}");
    assert!(
        refused.contains("300 bytes it released are booked"),
        "{refused}"
    );
    predecessor
        .reserve(GPU, 2000, Some(1000), vec![(StorageTag::Private, 1000)])
        .unwrap();
    assert_eq!(quota_of(&mut daemon).usage(), 1000);
}

/// An epoch that raises its own reservation past its quota is refused at once with the bytes it
/// lacks when no holder can give them: the earlier epoch of its deployment is kept only as the
/// weights both epochs map, which it cannot give back while the raising epoch maps them. The
/// refusal leaves the GPU's queue free, so a request after it that fits is admitted.
#[test]
fn a_raise_no_holder_can_cover_is_refused_with_its_shortfall() {
    use std::time::{Duration, Instant};

    let server = with_stand_in();

    // Epoch 1 published the weights; epoch 2 maps them, and epoch 1 is kept as them once its
    // processes exited.
    let mut daemon = head(&server.socket);
    let claim = daemon
        .claim(Claimant::Head, 1, vec![scope("text", 0)], Vec::new())
        .unwrap();
    daemon.publish(vec![1]).unwrap();
    let mut first = epoch_worker(&server.socket, scope("text", 0), 1, claim);
    first
        .reserve(GPU, 2000, Some(1000), vec![(StorageTag::Process, 100)])
        .unwrap();
    let weights = memfd(&[1; 4]);
    publish(
        &mut first,
        vec![tensor(key(1), "weights", 0, 0, Sharing::Shared)],
        &[(device(200, None), weights.as_fd())],
    )
    .unwrap();
    daemon
        .claim(Claimant::Head, 2, vec![scope("text", 0)], Vec::new())
        .unwrap();
    let mut worker = epoch_worker(&server.socket, scope("text", 0), 2, claim);
    worker.get(vec![key(1)], Mode::Read, Vec::new()).unwrap();
    first
        .reserve(GPU, 2000, Some(1000), vec![(StorageTag::Process, 0)])
        .unwrap();
    first.close().unwrap();
    daemon.keep_weights(vec![1], Vec::new()).unwrap();
    // The kept epoch's head stays connected, as the head of an epoch kept as its weights does.
    let _kept_head = Client::connect(
        &server.socket,
        Role::Head {
            deployment: "model".to_owned(),
            epoch: 1,
            generation: 1,
            claim: Some(claim),
        },
    )
    .unwrap();
    assert_eq!(
        reserved(&quota_of(&mut daemon), StorageTag::Weights, &[1, 2]),
        200
    );
    daemon.publish(vec![2]).unwrap();
    let _serving_head = Client::connect(
        &server.socket,
        Role::Head {
            deployment: "model".to_owned(),
            epoch: 2,
            generation: 1,
            claim: Some(claim),
        },
    )
    .unwrap();

    // The serving epoch's worker holds 700 bytes beside the 200 of the weights, of the quota of
    // 1000; a raise of 400 bytes lacks 300.
    worker
        .reserve(GPU, 2000, Some(1000), vec![(StorageTag::Private, 700)])
        .unwrap();
    assert_eq!(quota_of(&mut worker).usage(), 900);
    let refused = std::thread::spawn(move || {
        let result = worker.reserve(GPU, 2000, Some(1000), vec![(StorageTag::Private, 1100)]);
        (worker, result)
    });
    let started = Instant::now();
    while !refused.is_finished() {
        assert!(
            started.elapsed() < Duration::from_secs(5),
            "the raise no holder can cover is held instead of refused"
        );
        std::thread::sleep(Duration::from_millis(10));
    }
    let (mut worker, result) = refused.join().unwrap();
    let message = quota_refusal(result);
    assert!(message.contains("past its quota"), "{message}");

    // Nothing of the refused raise stays queued: a raise that fits is admitted.
    worker
        .reserve(GPU, 2000, Some(1000), vec![(StorageTag::Private, 750)])
        .unwrap();
    assert_eq!(quota_of(&mut worker).usage(), 950);
}

/// Verifies end-to-end Storage Server exposure and staging lifecycle across normal completion
/// (both `Quota(Staging, 0)`-first and `Deregistered`-first orderings), aborted/failed
/// registration, and abrupt peer disconnect: in every case `StorageTag::Staging` returns to 0 and
/// an idle `StorageTag::TransferContext` converges to `Event::Reclaim` -> 0 without hanging.
#[test]
fn peer_exposure_staging_and_context_release_converge_across_completion_abort_and_disconnect() {
    use std::time::{Duration, Instant};

    use ::storage::protocol::{
        ContextBytes, Event, Extent, Link, LinkBandwidth, LinkEnd, Location, Registration,
        Request as ServerRequest, Response as ServerResponse,
    };

    use crate::server::{PEER_SECRET, peer_head, whole};
    use crate::transfer::tensor_region;

    let (server, mut transfer, _transfer_keepalive, _handoff_dir) =
        crate::server::with_transfer_client();
    let deadline = || Instant::now() + Duration::from_secs(3);

    let meas_id = transfer
        .submit(
            &ServerRequest::Measured {
                bandwidths: ::storage::protocol::Bandwidths {
                    links: vec![LinkBandwidth {
                        link: Link {
                            source: LinkEnd::Host,
                            destination: LinkEnd::Host,
                        },
                        bytes_per_second: 1 << 30,
                    }],
                    ..::storage::protocol::Bandwidths::default()
                },
                contexts: vec![ContextBytes {
                    gpu: GPU,
                    bytes: 400,
                }],
                platform: None,
                granularities: vec![(GPU, 1)],
            },
            &[],
        )
        .unwrap();
    assert!(matches!(
        transfer
            .wait_response(meas_id, None, Some(deadline()))
            .unwrap(),
        ::storage::client::Wait::Done(_)
    ));

    let settle_transfer_ctx = |transfer: &mut ::storage::Client, bytes: u64| {
        let wb = transfer
            .submit(&ServerRequest::WindowBegin { gpu: GPU }, &[])
            .unwrap();
        assert!(matches!(
            transfer.wait_response(wb, None, Some(deadline())).unwrap(),
            ::storage::client::Wait::Done(_)
        ));
        let we = transfer
            .submit(
                &ServerRequest::WindowEnd {
                    gpu: GPU,
                    total: 2000,
                    tag: StorageTag::TransferContext,
                    bytes,
                },
                &[],
            )
            .unwrap();
        assert!(matches!(
            transfer.wait_response(we, None, Some(deadline())).unwrap(),
            ::storage::client::Wait::Done(_)
        ));
    };
    let set_staging = |transfer: &mut ::storage::Client, bytes: u64| {
        let id = transfer
            .submit(
                &ServerRequest::Quota {
                    gpu: GPU,
                    total: 2000,
                    limit: None,
                    outside_limit: None,
                    reservations: vec![(StorageTag::Staging, bytes)],
                },
                &[],
            )
            .unwrap();
        assert!(matches!(
            transfer.wait_response(id, None, Some(deadline())).unwrap(),
            ::storage::client::Wait::Done((ServerResponse::Usage(_), _))
        ));
    };
    let wait_register = |transfer: &mut ::storage::Client| -> u64 {
        loop {
            match transfer.wait_next_event(None, Some(deadline())).unwrap() {
                ::storage::client::Wait::Done((Event::Register { request, .. }, _)) => {
                    return request;
                }
                ::storage::client::Wait::Done(_) => {}
                other => panic!("expected Event::Register, got {other:?}"),
            }
        }
    };
    let wait_deregister = |transfer: &mut ::storage::Client, expected: u64| loop {
        match transfer.wait_next_event(None, Some(deadline())).unwrap() {
            ::storage::client::Wait::Done((Event::Deregister { request }, _)) => {
                assert_eq!(request, expected);
                return;
            }
            ::storage::client::Wait::Done(_) => {}
            other => panic!("expected Event::Deregister({expected}), got {other:?}"),
        }
    };
    let wait_reclaim = |transfer: &mut ::storage::Client, expected: u64| loop {
        match transfer.wait_next_event(None, Some(deadline())).unwrap() {
            ::storage::client::Wait::Done((Event::Reclaim { gpu, bytes }, _)) => {
                assert_eq!((gpu, bytes), (GPU, expected));
                return;
            }
            ::storage::client::Wait::Done(_) => {}
            other => panic!("expected Event::Reclaim({expected}), got {other:?}"),
        }
    };
    let report_registered =
        |transfer: &mut ::storage::Client, request: u64, failure: Option<String>| {
            let ranges = if failure.is_some() {
                Vec::new()
            } else {
                vec![Registration {
                    end: LinkEnd::Device { gpu: GPU },
                    address: 0x1000,
                    bytes: 64,
                    key: 1,
                    fabric: None,
                }]
            };
            let id = transfer
                .submit(
                    &ServerRequest::Registered {
                        request,
                        metadata: if failure.is_some() {
                            Vec::new()
                        } else {
                            vec![1, 2, 3]
                        },
                        ranges,
                        failure,
                    },
                    &[],
                )
                .unwrap();
            assert!(matches!(
                transfer.wait_response(id, None, Some(deadline())).unwrap(),
                ::storage::client::Wait::Done((ServerResponse::Noted, _))
            ));
        };
    let report_deregistered = |transfer: &mut ::storage::Client, request: u64| {
        let id = transfer
            .submit(
                &ServerRequest::Deregistered {
                    request,
                    failure: None,
                },
                &[],
            )
            .unwrap();
        assert!(matches!(
            transfer.wait_response(id, None, Some(deadline())).unwrap(),
            ::storage::client::Wait::Done((ServerResponse::Noted, _))
        ));
    };

    let mut daemon = peer_head(&server.socket);

    // Helper: publish one 64-byte device tensor for an epoch so the peer can expose it, then
    // retire the epoch immediately after exposure begins so only `Staging` + `TransferContext`
    // keep the GPU busy.
    let publish_ephemeral = |daemon: &mut crate::server::PeerHead,
                             transfer: &mut ::storage::Client,
                             epoch: u64|
     -> (Client, std::fs::File) {
        let claim = daemon
            .claim(Claimant::Head, epoch, vec![scope("text", 0)], Vec::new())
            .unwrap();
        daemon.publish(vec![epoch]).unwrap();
        let mut w = epoch_worker(&server.socket, scope("text", 0), epoch, claim);
        let fd = memfd(&[9; 64]);
        let alloc_req = w
            .submit(
                &ServerRequest::Allocate {
                    location: Location::Device { gpu: GPU },
                    bytes: 64,
                    segment: None,
                },
                &[],
            )
            .unwrap();
        loop {
            match transfer.wait_next_event(None, Some(deadline())).unwrap() {
                ::storage::client::Wait::Done((Event::Allocate { request, bytes, .. }, _)) => {
                    let reply_id = transfer
                        .submit(
                            &ServerRequest::Allocated {
                                request,
                                bytes,
                                fabric: None,
                                failure: None,
                            },
                            &[fd.as_fd()],
                        )
                        .unwrap();
                    assert!(matches!(
                        transfer
                            .wait_response(reply_id, None, Some(deadline()))
                            .unwrap(),
                        ::storage::client::Wait::Done((ServerResponse::Noted, _))
                    ));
                    break;
                }
                ::storage::client::Wait::Done(_) => {}
                other => panic!("expected Event::Allocate during publish, got {other:?}"),
            }
        }
        let (storage, descriptor) =
            match w.wait_response(alloc_req, None, Some(deadline())).unwrap() {
                ::storage::client::Wait::Done((ServerResponse::Allocated { storage, .. }, fds)) => {
                    (storage, fds.into_iter().next().unwrap())
                }
                other => panic!("expected Allocated, got {other:?}"),
            };
        w.put(
            vec![storage],
            vec![whole(tensor(key(1), "weights", 0, 0, Sharing::Shared), 64)],
        )
        .unwrap();
        (w, std::fs::File::from(descriptor))
    };
    let retire_ephemeral = |daemon: &mut crate::server::PeerHead,
                            transfer: &mut ::storage::Client,
                            epoch: u64,
                            w: Client,
                            file: std::fs::File| {
        drop(file);
        drop(w);
        let unclaim_id = daemon
            .submit(
                &ServerRequest::Unclaim {
                    epoch,
                    scopes: vec![scope("text", 0)],
                },
                &[],
            )
            .unwrap();
        loop {
            match transfer.wait_next_event(None, Some(deadline())).unwrap() {
                ::storage::client::Wait::Done((Event::StoragesReleased { storages }, _)) => {
                    let rel_id = transfer
                        .submit(&ServerRequest::Released { storages }, &[])
                        .unwrap();
                    assert!(matches!(
                        transfer
                            .wait_response(rel_id, None, Some(deadline()))
                            .unwrap(),
                        ::storage::client::Wait::Done((ServerResponse::Noted, _))
                    ));
                    break;
                }
                ::storage::client::Wait::Done(_) => {}
                other => panic!("expected Event::StoragesReleased during unclaim, got {other:?}"),
            }
        }
        assert!(matches!(
            daemon
                .wait_response(unclaim_id, None, Some(deadline()))
                .unwrap(),
            ::storage::client::Wait::Done((ServerResponse::Unclaimed { .. }, _))
        ));
    };
    let transfer_tag_bytes = |daemon: &mut crate::server::PeerHead, tag: StorageTag| -> u64 {
        daemon
            .usage(vec![GPU])
            .unwrap()
            .quotas
            .iter()
            .flat_map(|q| &q.reservations)
            .filter(|r| r.tag == tag && r.scope.is_none())
            .map(|r| r.bytes)
            .sum()
    };
    let extent = Extent {
        region: tensor_region(1),
        offset: 0,
        bytes: 64,
    };

    // Case 1 (Ordering A): `Quota(Staging, 0)` arrives BEFORE `Request::Deregistered`.
    let mut peer = {
        let (w, files) = publish_ephemeral(&mut daemon, &mut transfer, 1);
        let mut peer = Client::connect_peer(&server.tcp, "model", &PEER_SECRET).unwrap();
        settle_transfer_ctx(&mut transfer, 400);
        let req_id = peer
            .submit(
                &ServerRequest::Expose {
                    deployment: "model".to_owned(),
                    ranges: vec![extent.clone()],
                    transport: hlse::kv::Transport::Nixl,
                    reader: None,
                    fabric_only: false,
                },
                &[],
            )
            .unwrap();
        let reg_num = wait_register(&mut transfer);
        set_staging(&mut transfer, 300);
        report_registered(&mut transfer, reg_num, None);
        let exposure = match peer.wait_response(req_id, None, Some(deadline())).unwrap() {
            ::storage::client::Wait::Done((ServerResponse::Exposed { exposure, .. }, _)) => {
                exposure
            }
            other => panic!("expected Exposed, got {other:?}"),
        };
        assert_eq!(transfer_tag_bytes(&mut daemon, StorageTag::Staging), 300);

        peer.unexpose(exposure).unwrap();
        wait_deregister(&mut transfer, reg_num);
        retire_ephemeral(&mut daemon, &mut transfer, 1, w, files);

        // `Quota(Staging, 0)` arrives while `exposure_gpus` still holds `reg_num`, then
        // `Request::Deregistered` clears `exposure_gpus` and must trigger `Event::Reclaim`.
        set_staging(&mut transfer, 0);
        assert_eq!(transfer_tag_bytes(&mut daemon, StorageTag::Staging), 0);
        report_deregistered(&mut transfer, reg_num);
        wait_reclaim(&mut transfer, 400);
        settle_transfer_ctx(&mut transfer, 0);
        assert_eq!(
            transfer_tag_bytes(&mut daemon, StorageTag::TransferContext),
            0
        );
        peer
    };

    // Case 2 (Ordering B): `Request::Deregistered` arrives BEFORE `Quota(Staging, 0)`.
    {
        let (w, files) = publish_ephemeral(&mut daemon, &mut transfer, 2);
        settle_transfer_ctx(&mut transfer, 400);
        let req_id = peer
            .submit(
                &ServerRequest::Expose {
                    deployment: "model".to_owned(),
                    ranges: vec![extent.clone()],
                    transport: hlse::kv::Transport::Nixl,
                    reader: None,
                    fabric_only: false,
                },
                &[],
            )
            .unwrap();
        let reg_num = wait_register(&mut transfer);
        set_staging(&mut transfer, 300);
        report_registered(&mut transfer, reg_num, None);
        let exposure = match peer.wait_response(req_id, None, Some(deadline())).unwrap() {
            ::storage::client::Wait::Done((ServerResponse::Exposed { exposure, .. }, _)) => {
                exposure
            }
            other => panic!("expected Exposed, got {other:?}"),
        };
        peer.unexpose(exposure).unwrap();
        wait_deregister(&mut transfer, reg_num);
        retire_ephemeral(&mut daemon, &mut transfer, 2, w, files);

        report_deregistered(&mut transfer, reg_num);
        set_staging(&mut transfer, 0);
        assert_eq!(transfer_tag_bytes(&mut daemon, StorageTag::Staging), 0);
        wait_reclaim(&mut transfer, 400);
        settle_transfer_ctx(&mut transfer, 0);
        assert_eq!(
            transfer_tag_bytes(&mut daemon, StorageTag::TransferContext),
            0
        );
    }

    // Case 3 (Aborted/failed registration): Transfer Server rolls back `Staging` to 0 and reports
    // `Request::Registered { failure: Some(...) }`; idle `TransferContext` must still release.
    {
        let (w, files) = publish_ephemeral(&mut daemon, &mut transfer, 3);
        settle_transfer_ctx(&mut transfer, 400);
        let req_id = peer
            .submit(
                &ServerRequest::Expose {
                    deployment: "model".to_owned(),
                    ranges: vec![extent.clone()],
                    transport: hlse::kv::Transport::Nixl,
                    reader: None,
                    fabric_only: false,
                },
                &[],
            )
            .unwrap();
        let reg_num = wait_register(&mut transfer);
        set_staging(&mut transfer, 300);
        retire_ephemeral(&mut daemon, &mut transfer, 3, w, files);
        // Simulate Transfer Server chunk creation rollback (`Staging -> 0`) followed by error
        // report.
        set_staging(&mut transfer, 0);
        report_registered(
            &mut transfer,
            reg_num,
            Some("aborted registration".to_owned()),
        );
        assert!(matches!(
            peer.wait_response(req_id, None, Some(deadline())).unwrap(),
            ::storage::client::Wait::Done((ServerResponse::Error { .. }, _))
        ));
        assert_eq!(transfer_tag_bytes(&mut daemon, StorageTag::Staging), 0);
        wait_reclaim(&mut transfer, 400);
        settle_transfer_ctx(&mut transfer, 0);
        assert_eq!(
            transfer_tag_bytes(&mut daemon, StorageTag::TransferContext),
            0
        );
    }

    // Case 4 (Abrupt peer disconnect while exposure is live): Storage Server emits
    // `Event::Deregister` and `Event::PeerEnded`; both `Staging` and idle `TransferContext`
    // settle to 0.
    {
        let (w, files) = publish_ephemeral(&mut daemon, &mut transfer, 4);
        settle_transfer_ctx(&mut transfer, 400);
        let req_id = peer
            .submit(
                &ServerRequest::Expose {
                    deployment: "model".to_owned(),
                    ranges: vec![extent],
                    transport: hlse::kv::Transport::Nixl,
                    reader: None,
                    fabric_only: false,
                },
                &[],
            )
            .unwrap();
        let reg_num = wait_register(&mut transfer);
        set_staging(&mut transfer, 300);
        report_registered(&mut transfer, reg_num, None);
        let _exposure = match peer.wait_response(req_id, None, Some(deadline())).unwrap() {
            ::storage::client::Wait::Done((ServerResponse::Exposed { exposure, .. }, _)) => {
                exposure
            }
            other => panic!("expected Exposed, got {other:?}"),
        };
        // Drop peer without calling `Unexpose`.
        drop(peer);
        let (mut saw_deregister, mut saw_peer_ended) = (false, false);
        while !saw_deregister || !saw_peer_ended {
            match transfer.wait_next_event(None, Some(deadline())).unwrap() {
                ::storage::client::Wait::Done((Event::Deregister { request }, _)) => {
                    assert_eq!(request, reg_num);
                    saw_deregister = true;
                }
                ::storage::client::Wait::Done((Event::PeerEnded { .. }, _)) => {
                    saw_peer_ended = true;
                }
                ::storage::client::Wait::Done(_) => {}
                other => panic!("expected Deregister + PeerEnded on disconnect, got {other:?}"),
            }
        }
        retire_ephemeral(&mut daemon, &mut transfer, 4, w, files);
        set_staging(&mut transfer, 0);
        report_deregistered(&mut transfer, reg_num);
        assert_eq!(transfer_tag_bytes(&mut daemon, StorageTag::Staging), 0);
        wait_reclaim(&mut transfer, 400);
        settle_transfer_ctx(&mut transfer, 0);
        assert_eq!(
            transfer_tag_bytes(&mut daemon, StorageTag::TransferContext),
            0
        );
    }
}

/// Regression for `#913` (`stall-05-dp4tep2` 32.24s three-way AB-BA deadlock):
/// - Immediate path: when a successor epoch waits at the head of `ReclaimQueue::pending_on(gpu)`
///   for predecessor reclaim while free quota headroom already covers a transient Transfer Server
///   `StorageTag::Staging` reservation (`!window_busy && overrun == 0 && physical_shortfall == 0`),
///   Transfer Server staging must be admitted immediately instead of head-of-line blocking behind
///   the waiting epoch.
/// - Reclaim wakeup path: when Transfer Server staging DOES have `physical_shortfall > 0`, it must
///   still enqueue cleanly, and as soon as the predecessor frees enough room for staging (even
///   before the FIFO-head epoch's larger request fits), `try_resolve_pending` must resolve the
///   staging waiter via `ReclaimQueue::Resolve` while keeping the epoch waiter queued.
#[test]
fn transfer_staging_bypasses_pending_epoch_reclaim_head_when_headroom_exists() {
    use std::time::{Duration, Instant};

    use ::storage::protocol::{Event, Request as ServerRequest, Response as ServerResponse};

    let (server, mut transfer, _transfer_keepalive, _handoff_dir) =
        crate::server::with_transfer_client();
    let deadline = || Instant::now() + Duration::from_secs(5);

    let mut daemon = head(&server.socket);
    let claim = daemon
        .claim(Claimant::Head, 1, vec![scope("text", 0)], Vec::new())
        .unwrap();
    daemon.publish(vec![1]).unwrap();
    daemon
        .claim(Claimant::Head, 2, vec![scope("text", 0)], Vec::new())
        .unwrap();

    let mut pred_head = pass_head(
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
    // Epoch 1 holds 700 B out of 1000 B quota -> 300 B free headroom.
    pred_worker
        .reserve(GPU, 2000, Some(1000), vec![(StorageTag::Private, 700)])
        .unwrap();

    // Epoch 2 requests 600 B (shortfall 300 B) -> parks at FIFO head of `pending_on(GPU)` and
    // emits `Event::Reclaim(300)` to Epoch 1.
    let socket = server.socket.clone();
    let ep2_thread = std::thread::spawn(move || {
        let mut w2 = epoch_worker(&socket, scope("text", 0), 2, claim);
        w2.reserve(GPU, 2000, None, vec![(StorageTag::Private, 600)])
            .expect("epoch 2 must complete once predecessor frees 600 B");
        w2
    });
    match pred_head.wait_next_event(None, Some(deadline())).unwrap() {
        ::storage::client::Wait::Done((Event::Reclaim { gpu, bytes }, _)) => {
            assert_eq!((gpu, bytes), (GPU, 300));
        }
        other => panic!("expected Event::Reclaim(300) for epoch 2, got {other:?}"),
    }

    // 1) Immediate path: 200 B transient Transfer Server Staging fits in the 300 B free headroom
    //    (`physical_shortfall == 0`, `!window_busy`, `overrun == 0`) and MUST succeed immediately
    //    without waiting behind epoch 2.
    let staging_200 = transfer
        .submit(
            &ServerRequest::Quota {
                gpu: GPU,
                total: 2000,
                limit: None,
                outside_limit: None,
                reservations: vec![(StorageTag::Staging, 200)],
            },
            &[],
        )
        .unwrap();
    assert!(
        matches!(
            transfer
                .wait_response(staging_200, None, Some(deadline()))
                .unwrap(),
            ::storage::client::Wait::Done((ServerResponse::Usage(_), _))
        ),
        "transient Transfer Server staging with zero shortfall must not head-of-line block behind a waiting epoch"
    );

    // Release Staging -> 0 (still 300 B free).
    let release_0 = transfer
        .submit(
            &ServerRequest::Quota {
                gpu: GPU,
                total: 2000,
                limit: None,
                outside_limit: None,
                reservations: vec![(StorageTag::Staging, 0)],
            },
            &[],
        )
        .unwrap();
    assert!(matches!(
        transfer
            .wait_response(release_0, None, Some(deadline()))
            .unwrap(),
        ::storage::client::Wait::Done((ServerResponse::Usage(_), _))
    ));

    // 2) Shortfall path: 400 B Staging exceeds the 300 B free headroom (`physical_shortfall == 100`)
    //    and MUST enqueue cleanly in ReclaimQueue.
    let staging_400 = transfer
        .submit(
            &ServerRequest::Quota {
                gpu: GPU,
                total: 2000,
                limit: None,
                outside_limit: None,
                reservations: vec![(StorageTag::Staging, 400)],
            },
            &[],
        )
        .unwrap();
    assert!(
        matches!(
            transfer
                .wait_response(
                    staging_400,
                    None,
                    Some(Instant::now() + Duration::from_millis(80))
                )
                .unwrap(),
            ::storage::client::Wait::TimedOut
        ),
        "staging with physical_shortfall > 0 must wait in ReclaimQueue"
    );

    // Epoch 1 frees 100 B (700 -> 600, so 400 B is free — enough for Transfer Server's 400 B
    // staging, NOT yet enough for epoch 2's 600 B at the FIFO head). `try_resolve_pending` must
    // resolve Transfer Server's staging waiter via `ReclaimQueue::Resolve` while epoch 2 waits.
    pred_worker
        .reserve(GPU, 2000, None, vec![(StorageTag::Private, 600)])
        .unwrap();
    assert!(
        matches!(
            transfer
                .wait_response(staging_400, None, Some(deadline()))
                .unwrap(),
            ::storage::client::Wait::Done((ServerResponse::Usage(_), _))
        ),
        "queued staging waiter must wake as soon as its own shortfall reaches 0 even while FIFO-head epoch still waits"
    );
    assert!(
        !ep2_thread.is_finished(),
        "epoch 2 must remain queued until 600 B is free"
    );

    // Transfer Server releases staging -> 0, and Epoch 1 frees 200 B more (600 -> 400, 600 B free)
    // -> epoch 2 completes cleanly.
    let release_final = transfer
        .submit(
            &ServerRequest::Quota {
                gpu: GPU,
                total: 2000,
                limit: None,
                outside_limit: None,
                reservations: vec![(StorageTag::Staging, 0)],
            },
            &[],
        )
        .unwrap();
    assert!(matches!(
        transfer
            .wait_response(release_final, None, Some(deadline()))
            .unwrap(),
        ::storage::client::Wait::Done((ServerResponse::Usage(_), _))
    ));
    pred_worker
        .reserve(GPU, 2000, None, vec![(StorageTag::Private, 400)])
        .unwrap();
    let _ep2_worker = ep2_thread.join().unwrap();
}

/// Regression for `#913` window wakeup path: if a transient Transfer Server `StorageTag::Staging`
/// reservation (`physical_shortfall == 0`) arrives while another process holds the GPU's device
/// measurement window, it MUST queue in `ReclaimQueue` rather than bypassing the window; once the
/// window exits, `try_resolve_pending` must resolve the staging waiter via `ReclaimQueue::Resolve`
/// ahead of a still-blocked FIFO-head epoch waiter.
#[test]
fn transfer_staging_waits_for_active_window_then_wakes_ahead_of_blocked_epoch() {
    use std::time::{Duration, Instant};

    use ::storage::protocol::{Event, Request as ServerRequest, Response as ServerResponse};

    let (server, mut transfer, _transfer_keepalive, _handoff_dir) =
        crate::server::with_transfer_client();
    let deadline = || Instant::now() + Duration::from_secs(5);

    let mut daemon = head(&server.socket);
    let claim = daemon
        .claim(Claimant::Head, 1, vec![scope("text", 0)], Vec::new())
        .unwrap();
    daemon.publish(vec![1]).unwrap();
    daemon
        .claim(Claimant::Head, 2, vec![scope("text", 0)], Vec::new())
        .unwrap();

    let mut pred_head = pass_head(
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
    // Epoch 1 holds 700 B out of 1000 B quota -> 300 B free headroom.
    pred_worker
        .reserve(GPU, 2000, Some(1000), vec![(StorageTag::Private, 700)])
        .unwrap();

    // Epoch 2 requests 600 B (shortfall 300 B) -> parks at FIFO head of `pending_on(GPU)`.
    let socket = server.socket.clone();
    let ep2_thread = std::thread::spawn(move || {
        let mut w2 = epoch_worker(&socket, scope("text", 0), 2, claim);
        w2.reserve(GPU, 2000, None, vec![(StorageTag::Private, 600)])
            .expect("epoch 2 must complete once predecessor frees 600 B");
        w2
    });
    match pred_head.wait_next_event(None, Some(deadline())).unwrap() {
        ::storage::client::Wait::Done((Event::Reclaim { gpu, bytes }, _)) => {
            assert_eq!((gpu, bytes), (GPU, 300));
        }
        other => panic!("expected Event::Reclaim(300) for epoch 2, got {other:?}"),
    }

    // Epoch 1's worker enters the serial device measurement window on GPU.
    let wb = pred_worker
        .submit(&ServerRequest::WindowBegin { gpu: GPU }, &[])
        .unwrap();
    assert!(matches!(
        pred_worker
            .wait_response(wb, None, Some(deadline()))
            .unwrap(),
        ::storage::client::Wait::Done((ServerResponse::WindowEntered, _))
    ));

    // Transfer Server submits 200 B Staging while `window_busy == true` (despite 300 B free):
    // MUST queue in ReclaimQueue behind the active measurement window.
    let staging_200 = transfer
        .submit(
            &ServerRequest::Quota {
                gpu: GPU,
                total: 2000,
                limit: None,
                outside_limit: None,
                reservations: vec![(StorageTag::Staging, 200)],
            },
            &[],
        )
        .unwrap();
    assert!(
        matches!(
            transfer
                .wait_response(
                    staging_200,
                    None,
                    Some(Instant::now() + Duration::from_millis(80))
                )
                .unwrap(),
            ::storage::client::Wait::TimedOut
        ),
        "staging must still respect an active device measurement window"
    );

    // Epoch 1 exits the measurement window leaving usage unchanged at 700 B (300 B free — still
    // insufficient for FIFO-head epoch 2's 600 B). `ExitWindow` -> `try_resolve_pending` must
    // immediately resolve Transfer Server's 200 B staging waiter via `ReclaimQueue::Resolve`.
    let we = pred_worker
        .submit(
            &ServerRequest::WindowEnd {
                gpu: GPU,
                total: 2000,
                tag: StorageTag::Private,
                bytes: 700,
            },
            &[],
        )
        .unwrap();
    assert!(matches!(
        pred_worker
            .wait_response(we, None, Some(deadline()))
            .unwrap(),
        ::storage::client::Wait::Done((ServerResponse::WindowSettled(_), _))
    ));
    assert!(
        matches!(
            transfer
                .wait_response(staging_200, None, Some(deadline()))
                .unwrap(),
            ::storage::client::Wait::Done((ServerResponse::Usage(_), _))
        ),
        "WindowEnd must wake queued zero-shortfall Transfer Server staging ahead of a still-blocked epoch waiter"
    );
    assert!(
        !ep2_thread.is_finished(),
        "epoch 2 must remain queued until 600 B is free"
    );

    // Cleanup: Transfer Server drops Staging -> 0, Epoch 1 frees to 400 B -> epoch 2 finishes.
    let release_0 = transfer
        .submit(
            &ServerRequest::Quota {
                gpu: GPU,
                total: 2000,
                limit: None,
                outside_limit: None,
                reservations: vec![(StorageTag::Staging, 0)],
            },
            &[],
        )
        .unwrap();
    assert!(matches!(
        transfer
            .wait_response(release_0, None, Some(deadline()))
            .unwrap(),
        ::storage::client::Wait::Done((ServerResponse::Usage(_), _))
    ));
    pred_worker
        .reserve(GPU, 2000, None, vec![(StorageTag::Private, 400)])
        .unwrap();
    let _ep2_worker = ep2_thread.join().unwrap();
}

/// Regression for `#1070`/`#1071`: when a peer requests `Request::Expose { fabric_only: true }`
/// and every exposed range carries a `FabricHandle`, the Storage Server answers synchronously with
/// empty `metadata` and fabric-bearing `Registration` entries without issuing `Event::Register` or
/// allocating `StorageTag::Staging` on the Transfer Server, and `Unexpose` emits no
/// `Event::Deregister`. When any range lacks a `FabricHandle`, the server transparently falls back
/// to standard staged `Event::Register`.
#[test]
fn fabric_only_expose_skips_staging_and_falls_back_when_fabric_absent() {
    use std::os::fd::AsFd;
    use std::time::{Duration, Instant};

    use ::storage::protocol::{
        Bandwidths, ContextBytes, Event, Extent, FabricExport, FabricHandle, Link, LinkBandwidth,
        LinkEnd, Location, Registration, Request as ServerRequest, Response as ServerResponse,
    };

    use crate::server::{PEER_SECRET, memfd, peer_head, whole};
    use crate::transfer::tensor_region;

    let (server, mut transfer, _transfer_keepalive, _handoff_dir) =
        crate::server::with_transfer_client();
    let deadline = || Instant::now() + Duration::from_secs(5);

    let meas_id = transfer
        .submit(
            &ServerRequest::Measured {
                bandwidths: Bandwidths {
                    links: vec![LinkBandwidth {
                        link: Link {
                            source: LinkEnd::Host,
                            destination: LinkEnd::Host,
                        },
                        bytes_per_second: 1 << 30,
                    }],
                    ..Bandwidths::default()
                },
                contexts: vec![ContextBytes {
                    gpu: GPU,
                    bytes: 400,
                }],
                platform: None,
                granularities: vec![(GPU, 1)],
            },
            &[],
        )
        .unwrap();
    assert!(matches!(
        transfer
            .wait_response(meas_id, None, Some(deadline()))
            .unwrap(),
        ::storage::client::Wait::Done(_)
    ));

    let mut daemon = peer_head(&server.socket);
    let claim = daemon
        .claim(Claimant::Head, 1, vec![scope("text", 0)], Vec::new())
        .unwrap();
    daemon.publish(vec![1]).unwrap();
    let mut worker = epoch_worker(&server.socket, scope("text", 0), 1, claim);
    worker
        .reserve(GPU, 10_000, Some(8_000), Vec::new())
        .unwrap();

    let alloc_and_put = |worker: &mut Client,
                         transfer: &mut Client,
                         tensor_key: u8,
                         fabric: Option<FabricHandle>| {
        let fd = memfd(&[7; 64]);
        let req = worker
            .submit(
                &ServerRequest::Allocate {
                    location: Location::Device { gpu: GPU },
                    bytes: 64,
                    segment: None,
                },
                &[],
            )
            .unwrap();
        loop {
            match transfer.wait_next_event(None, Some(deadline())).unwrap() {
                ::storage::client::Wait::Done((Event::Allocate { request, bytes, .. }, _)) => {
                    let reply = transfer
                        .submit(
                            &ServerRequest::Allocated {
                                request,
                                bytes,
                                fabric,
                                failure: None,
                            },
                            &[fd.as_fd()],
                        )
                        .unwrap();
                    assert!(matches!(
                        transfer
                            .wait_response(reply, None, Some(deadline()))
                            .unwrap(),
                        ::storage::client::Wait::Done((ServerResponse::Noted, _))
                    ));
                    break;
                }
                ::storage::client::Wait::Done(_) => {}
                other => panic!("expected Event::Allocate, got {other:?}"),
            }
        }
        let (storage, descriptor) = match worker.wait_response(req, None, Some(deadline())).unwrap()
        {
            ::storage::client::Wait::Done((ServerResponse::Allocated { storage, .. }, fds)) => {
                (storage, fds.into_iter().next().unwrap())
            }
            other => panic!("expected Allocated, got {other:?}"),
        };
        worker
            .put(
                vec![storage],
                vec![whole(
                    tensor(key(tensor_key), "weights", 0, 0, Sharing::Shared),
                    64,
                )],
            )
            .unwrap();
        std::fs::File::from(descriptor)
    };

    let fabric_handle = FabricHandle([0xAB; 64]);
    let _f1 = alloc_and_put(&mut worker, &mut transfer, 1, Some(fabric_handle));
    let _f2 = alloc_and_put(&mut worker, &mut transfer, 2, None);

    let mut peer = Client::connect_peer(&server.tcp, "model", &PEER_SECRET).unwrap();

    // 1. Fabric-bearing tensor with `fabric_only: true`: answered immediately with zero staging.
    let (exposure, metadata, regions) = peer
        .expose_with(
            "model".to_owned(),
            vec![Extent {
                region: tensor_region(1),
                offset: 0,
                bytes: 64,
            }],
            hlse::kv::Transport::Nixl,
            None,
            true,
        )
        .unwrap();
    assert!(metadata.is_empty());
    assert_eq!(
        regions,
        vec![Registration {
            end: LinkEnd::Device { gpu: GPU },
            key: 0,
            address: 0,
            bytes: 64,
            fabric: Some(FabricExport {
                handle: fabric_handle,
                bytes: 64,
                offset: 0,
            }),
        }]
    );
    assert!(
        matches!(
            transfer
                .wait_next_event(None, Some(Instant::now() + Duration::from_millis(80)))
                .unwrap(),
            ::storage::client::Wait::TimedOut
        ),
        "fabric-only exposure must not send Event::Register to the Transfer Server"
    );

    peer.unexpose(exposure).unwrap();
    assert!(
        matches!(
            transfer
                .wait_next_event(None, Some(Instant::now() + Duration::from_millis(80)))
                .unwrap(),
            ::storage::client::Wait::TimedOut
        ),
        "unexposing a fabric-only exposure must not send Event::Deregister"
    );

    // 2. Non-fabric tensor with `fabric_only: true`: transparently falls back to Event::Register.
    let req_id = peer
        .submit(
            &ServerRequest::Expose {
                deployment: "model".to_owned(),
                ranges: vec![Extent {
                    region: tensor_region(2),
                    offset: 0,
                    bytes: 64,
                }],
                transport: hlse::kv::Transport::Nixl,
                reader: None,
                fabric_only: true,
            },
            &[],
        )
        .unwrap();
    let reg_num = loop {
        match transfer.wait_next_event(None, Some(deadline())).unwrap() {
            ::storage::client::Wait::Done((Event::Register { request, .. }, _)) => break request,
            ::storage::client::Wait::Done(_) => {}
            other => panic!("expected Event::Register fallback, got {other:?}"),
        }
    };
    let reply = transfer
        .submit(
            &ServerRequest::Registered {
                request: reg_num,
                metadata: b"nixl-meta".to_vec(),
                ranges: vec![Registration {
                    end: LinkEnd::Device { gpu: GPU },
                    key: 7,
                    address: 0x2000,
                    bytes: 64,
                    fabric: None,
                }],
                failure: None,
            },
            &[],
        )
        .unwrap();
    assert!(matches!(
        transfer
            .wait_response(reply, None, Some(deadline()))
            .unwrap(),
        ::storage::client::Wait::Done((ServerResponse::Noted, _))
    ));
    let (staged_exposure, staged_meta) =
        match peer.wait_response(req_id, None, Some(deadline())).unwrap() {
            ::storage::client::Wait::Done((
                ServerResponse::Exposed {
                    exposure, metadata, ..
                },
                _,
            )) => (exposure, metadata),
            other => panic!("expected Exposed after staged fallback, got {other:?}"),
        };
    assert_eq!(staged_meta, b"nixl-meta");
    peer.unexpose(staged_exposure).unwrap();
    loop {
        match transfer.wait_next_event(None, Some(deadline())).unwrap() {
            ::storage::client::Wait::Done((Event::Deregister { request }, _)) => {
                assert_eq!(request, reg_num);
                break;
            }
            ::storage::client::Wait::Done(_) => {}
            other => panic!("expected Event::Deregister for staged exposure, got {other:?}"),
        }
    }
}

/// Regression for `#1070`/`#1071`: when `Request::Derive` pulls remote tensors without a fixed
/// `peer_staging_bytes` cap and the peer refuses the full-size exposure with
/// `TaskFailure::Refused { kind: ErrorKind::Resource }`, the Storage Server adaptively halves the
/// remote wave budget down to `rustix::param::page_size()` and completes the derivation cleanly;
/// if even a single page is refused with `Resource`, it terminates with `ErrorKind::Resource`.
#[test]
fn derive_adaptively_halves_remote_waves_on_peer_resource_refusal() {
    use std::os::fd::AsFd;
    use std::time::{Duration, Instant};

    use ::storage::protocol::{
        Allocation, Bandwidths, ContextBytes, ErrorKind, Event, Link, LinkBandwidth, LinkEnd,
        Location, Region, Request as ServerRequest, Response as ServerResponse, Rounds, Span,
        TaskFailure, TaskStatus,
    };

    use crate::server::{memfd, whole};

    let align = rustix::param::page_size() as u64;
    let (server, mut transfer, _transfer_keepalive, _handoff_dir) =
        crate::server::with_transfer_client();
    let deadline = || Instant::now() + Duration::from_secs(5);

    let meas_id = transfer
        .submit(
            &ServerRequest::Measured {
                bandwidths: Bandwidths {
                    links: vec![LinkBandwidth {
                        link: Link {
                            source: LinkEnd::Host,
                            destination: LinkEnd::Host,
                        },
                        bytes_per_second: 1 << 30,
                    }],
                    ..Bandwidths::default()
                },
                contexts: vec![ContextBytes {
                    gpu: GPU,
                    bytes: 400,
                }],
                platform: None,
                granularities: vec![(GPU, 1)],
            },
            &[],
        )
        .unwrap();
    assert!(matches!(
        transfer
            .wait_response(meas_id, None, Some(deadline()))
            .unwrap(),
        ::storage::client::Wait::Done(_)
    ));

    let mut daemon = head(&server.socket);
    let claim = daemon
        .claim(Claimant::Head, 1, vec![scope("text", 0)], Vec::new())
        .unwrap();
    let mut worker = epoch_worker(&server.socket, scope("text", 0), 1, claim);
    worker
        .reserve(GPU, align * 64, Some(align * 64), Vec::new())
        .unwrap();

    let remote_src = Region::Remote {
        endpoint: "10.0.0.1:41001".to_owned(),
        region: Box::new(Region::Tensor {
            key: key(9),
            at: Some(Location::Device { gpu: [9; 16] }),
        }),
        transport: hlse::kv::Transport::Nixl,
    };

    // Case 1: 4-page remote derivation; peer refuses any wave > 2 pages with `ErrorKind::Resource`,
    // then succeeds once halved to two 2-page waves.
    let target_bytes = align * 4;
    let target_region = Region::Tensor {
        key: key(1),
        at: Some(Location::Device { gpu: GPU }),
    };
    let derive_req = worker
        .submit(
            &ServerRequest::Derive {
                tensors: vec![(
                    Location::Device { gpu: GPU },
                    whole(tensor(key(1), "w1", 0, 0, Sharing::Shared), target_bytes),
                )],
                spans: vec![Span {
                    source: remote_src.clone(),
                    source_offset: 0,
                    destination: target_region,
                    destination_offset: 0,
                    bytes: target_bytes,
                    rows: 1,
                    source_pitch: target_bytes,
                    destination_pitch: target_bytes,
                }],
                rounds: std::iter::once(0).collect::<Rounds>(),
            },
            &[],
        )
        .unwrap();

    let fd1 = memfd(&vec![0u8; target_bytes as usize]);
    let mut seen_wave_bytes = Vec::new();
    let mut completed_bytes = 0_u64;
    loop {
        match transfer.wait_next_event(None, Some(deadline())).unwrap() {
            ::storage::client::Wait::Done((Event::Allocate { request, bytes, .. }, _)) => {
                let ack = transfer
                    .submit(
                        &ServerRequest::Allocated {
                            request,
                            bytes,
                            fabric: None,
                            failure: None,
                        },
                        &[fd1.as_fd()],
                    )
                    .unwrap();
                assert!(matches!(
                    transfer.wait_response(ack, None, Some(deadline())).unwrap(),
                    ::storage::client::Wait::Done((ServerResponse::Noted, _))
                ));
            }
            ::storage::client::Wait::Done((Event::Task { task, moves, .. }, _)) => {
                let wave_bytes: u64 = moves.iter().map(|s| s.bytes * s.rows).sum();
                let is_remote = moves
                    .iter()
                    .any(|s| matches!(s.source, Allocation::Remote { .. }));
                let status = if !is_remote {
                    TaskStatus::Complete
                } else {
                    seen_wave_bytes.push(wave_bytes);
                    if wave_bytes > align * 2 {
                        TaskStatus::Failed {
                            failure: TaskFailure::Refused {
                                kind: ErrorKind::Resource,
                            },
                            message: "peer staging quota exhausted".to_owned(),
                        }
                    } else {
                        completed_bytes += wave_bytes;
                        TaskStatus::Complete
                    }
                };
                let ack = transfer
                    .submit(
                        &ServerRequest::Copied {
                            task,
                            bytes: if matches!(status, TaskStatus::Complete) {
                                wave_bytes
                            } else {
                                0
                            },
                            status: Some(status),
                        },
                        &[],
                    )
                    .unwrap();
                assert!(matches!(
                    transfer.wait_response(ack, None, Some(deadline())).unwrap(),
                    ::storage::client::Wait::Done((ServerResponse::Noted, _))
                ));
                if completed_bytes == target_bytes {
                    break;
                }
            }
            ::storage::client::Wait::Done(_) => {}
            other => panic!("unexpected event during adaptive wave derivation: {other:?}"),
        }
    }
    assert_eq!(seen_wave_bytes, vec![align * 4, align * 2, align * 2]);
    assert!(matches!(
        worker
            .wait_response(derive_req, None, Some(deadline()))
            .unwrap(),
        ::storage::client::Wait::Done((ServerResponse::Derived { bytes }, _)) if bytes == target_bytes
    ));

    // Case 2: 2-page remote derivation where the peer refuses even a 1-page exposure with
    // `ErrorKind::Resource` -> halves once to 1 page, then fails cleanly with `ErrorKind::Resource`.
    let fail_bytes = align * 2;
    let target2 = Region::Tensor {
        key: key(2),
        at: Some(Location::Device { gpu: GPU }),
    };
    let derive_fail_req = worker
        .submit(
            &ServerRequest::Derive {
                tensors: vec![(
                    Location::Device { gpu: GPU },
                    whole(tensor(key(2), "w2", 0, 0, Sharing::Shared), fail_bytes),
                )],
                spans: vec![Span {
                    source: remote_src,
                    source_offset: 0,
                    destination: target2,
                    destination_offset: 0,
                    bytes: fail_bytes,
                    rows: 1,
                    source_pitch: fail_bytes,
                    destination_pitch: fail_bytes,
                }],
                rounds: std::iter::once(0).collect::<Rounds>(),
            },
            &[],
        )
        .unwrap();

    let fd2 = memfd(&vec![0u8; fail_bytes as usize]);
    let mut failed_waves = Vec::new();
    loop {
        match transfer.wait_next_event(None, Some(deadline())).unwrap() {
            ::storage::client::Wait::Done((Event::Allocate { request, bytes, .. }, _)) => {
                let ack = transfer
                    .submit(
                        &ServerRequest::Allocated {
                            request,
                            bytes,
                            fabric: None,
                            failure: None,
                        },
                        &[fd2.as_fd()],
                    )
                    .unwrap();
                assert!(matches!(
                    transfer.wait_response(ack, None, Some(deadline())).unwrap(),
                    ::storage::client::Wait::Done((ServerResponse::Noted, _))
                ));
            }
            ::storage::client::Wait::Done((Event::Task { task, moves, .. }, _)) => {
                let wave_bytes: u64 = moves.iter().map(|s| s.bytes * s.rows).sum();
                failed_waves.push(wave_bytes);
                let ack = transfer
                    .submit(
                        &ServerRequest::Copied {
                            task,
                            bytes: 0,
                            status: Some(TaskStatus::Failed {
                                failure: TaskFailure::Refused {
                                    kind: ErrorKind::Resource,
                                },
                                message: "peer GPU has zero free bytes".to_owned(),
                            }),
                        },
                        &[],
                    )
                    .unwrap();
                assert!(matches!(
                    transfer.wait_response(ack, None, Some(deadline())).unwrap(),
                    ::storage::client::Wait::Done((ServerResponse::Noted, _))
                ));
            }
            ::storage::client::Wait::Done((Event::StoragesReleased { storages }, _)) => {
                let ack = transfer
                    .submit(&ServerRequest::Released { storages }, &[])
                    .unwrap();
                assert!(matches!(
                    transfer.wait_response(ack, None, Some(deadline())).unwrap(),
                    ::storage::client::Wait::Done((ServerResponse::Noted, _))
                ));
                break;
            }
            ::storage::client::Wait::Done(_) => {}
            other => panic!("unexpected event during terminal resource refusal: {other:?}"),
        }
    }
    assert_eq!(failed_waves, vec![align * 2, align]);
    assert!(matches!(
        worker
            .wait_response(derive_fail_req, None, Some(deadline()))
            .unwrap(),
        ::storage::client::Wait::Done((
            ServerResponse::Error {
                kind: ErrorKind::Resource,
                ..
            },
            _
        ))
    ));
}
