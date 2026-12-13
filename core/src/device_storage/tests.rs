//! Behavior of the device storage at the machine's boundary: the inputs a Storage Server feeds
//! it and the outputs it gives back.

use super::*;
use crate::key::Key;
use crate::machine::{self, Machine};

/// The token of deployment 1's claim.
const SECRET: u128 = 0x5ec7e7;
/// A host location the GPUs' weights are offloaded to.
const HOST: LocationId = 1000;

fn key(i: u64) -> TensorKey {
    let mut bytes = [0u8; 32];
    bytes[..8].copy_from_slice(&i.to_le_bytes());
    Key(bytes)
}

fn outputs(m: &mut DeviceStorage) -> Vec<Output> {
    machine::drain(m)
}

/// Process `proc_id` of deployment 1, scope 1, launched under the claim's token and connected.
fn launch(m: &mut DeviceStorage, proc_id: ProcId, generation: u64) {
    m.take(Input::LaunchProc {
        proc_id,
        identity: ProcIdentity {
            deployment: 1,
            scope: 1,
            generation,
        },
        epoch: 1,
        token: Some(SECRET),
    });
    m.take(Input::ConnectProc { proc_id });
    assert_eq!(outputs(m), vec![]);
}

/// A machine over GPUs 0 and 1 where head 1 claimed deployment 1 for epoch 1 (scope 1), and
/// process 10 (generation 1) connected under the claim.
fn claimed() -> DeviceStorage {
    let mut m = DeviceStorage::new(vec![0, 1]);
    m.take(Input::HeadConnect {
        head: 1,
        deployment: 1,
    });
    m.take(Input::Claim {
        head: 1,
        claimant: 0,
        scopes: vec![1],
        epoch: 1,
        retire: vec![],
        secret: SECRET,
    });
    assert!(matches!(
        outputs(&mut m)[..],
        [Output::Done(Done::Claimed {
            deployment: 1,
            secret: SECRET,
            ..
        })]
    ));
    launch(&mut m, 10, 1);
    m
}

/// Sets process 10's limit on GPU 0 to `limit` bytes, with a 20-byte reservation.
fn limit(m: &mut DeviceStorage, limit: u64) {
    m.take(Input::Reserve {
        proc_id: 10,
        gpu: 0,
        limit: Some(limit),
        items: vec![(1, 20)],
    });
    assert_eq!(
        outputs(m),
        vec![Output::Done(Done::Reserved {
            gpu: 0,
            deployment: Some(1)
        })]
    );
}

/// Asks for `bytes` at `location` for `proc_id` and answers the allocation with `observed`
/// bytes: the storage granted, or the outputs of the refusal.
fn allocate(
    m: &mut DeviceStorage,
    proc_id: ProcId,
    location: LocationId,
    bytes: u64,
    observed: u64,
) -> Result<StorageId, Vec<Output>> {
    m.take(Input::Allocate {
        proc_id,
        location,
        bytes,
        tag: 9,
    });
    let mut out = outputs(m);
    let allocate = match (out.pop(), out.is_empty()) {
        (Some(Output::Allocate(a)), true) => a,
        (last, _) => {
            out.extend(last);
            return Err(out);
        }
    };
    assert_eq!(
        (allocate.location(), allocate.bytes(), allocate.tag()),
        (location, bytes, 9)
    );
    let storage = allocate.storage();
    m.take(allocate.done(observed));
    let out = outputs(m);
    match &out[..] {
        [Output::Granting(g)] if g.storage() == storage && g.bytes() == observed => Ok(storage),
        _ => Err(out),
    }
}

fn put(key: TensorKey, access: TensorAccess, storage: StorageId, offset: u64, len: u64) -> Put {
    Put {
        key,
        access,
        storage,
        offset,
        len,
        meta: vec![7; 4],
    }
}

/// Puts one read-only tensor per key, each in a storage of its own of `size` bytes on GPU 0.
fn put_shared(m: &mut DeviceStorage, keys: std::ops::Range<u64>, size: u64) -> Vec<StorageId> {
    keys.map(|i| {
        let s = allocate(m, 10, 0, size, size).expect("granted");
        m.take(Input::Put {
            proc_id: 10,
            tensors: vec![put(key(i), TensorAccess::Shared, s, 0, size)],
            storages: Vec::new(),
        });
        assert_eq!(outputs(m), vec![Output::Done(Done::Put)]);
        s
    })
    .collect()
}

#[test]
fn quota_counts_the_size_the_allocator_observed() {
    let mut m = claimed();
    limit(&mut m, 100);

    // Asking for 10 bytes and observing 90 is past the quota (20 reserved): refused, and the
    // storage the allocator made is released.
    m.take(Input::Allocate {
        proc_id: 10,
        location: 0,
        bytes: 10,
        tag: 1,
    });
    let Some(Output::Allocate(a)) = outputs(&mut m).pop() else {
        panic!("an allocation")
    };
    let s = a.storage();
    m.take(a.done(90));
    assert_eq!(
        outputs(&mut m),
        vec![
            Output::Refused {
                reason: Refusal::QuotaExceeded
            },
            Output::Release(Release { storages: vec![s] }),
        ]
    );
    assert_eq!(m.storage(s), None);
    assert_eq!(m.quota(1, 0).storages, 0);

    // An allocation smaller than asked is no allocation.
    assert_eq!(
        allocate(&mut m, 10, 0, 50, 40),
        Err(vec![
            Output::Refused {
                reason: Refusal::NotAllocated
            },
            Output::Release(Release {
                storages: vec![s + 1]
            }),
        ])
    );

    // Asking for 10 bytes gains nothing over the 70 the allocator observed: the quota counts 70.
    let s = allocate(&mut m, 10, 0, 10, 70).expect("granted");
    let quota = m.quota(1, 0);
    assert_eq!(
        quota,
        QuotaUsage {
            limit: Some(100),
            storages: 70,
            reservations: Some(20),
            transfer: Some(0)
        }
    );
    assert_eq!(quota.usage(), Some(90));
    assert_eq!(m.storage(s).map(|st| st.size), Some(70));

    // A put of a 10-byte tensor in it still counts the whole storage.
    m.take(Input::Put {
        proc_id: 10,
        tensors: vec![put(key(1), TensorAccess::Shared, s, 0, 10)],
        storages: Vec::new(),
    });
    assert_eq!(outputs(&mut m), vec![Output::Done(Done::Put)]);
    assert_eq!(m.quota(1, 0).storages, 70);
    // Only 10 bytes are left.
    m.take(Input::Allocate {
        proc_id: 10,
        location: 0,
        bytes: 11,
        tag: 2,
    });
    assert_eq!(
        outputs(&mut m),
        vec![Output::Refused {
            reason: Refusal::QuotaExceeded
        }]
    );
}

#[test]
fn a_put_frees_an_allocation_it_names_and_puts_nothing_in() {
    let mut m = claimed();
    limit(&mut m, 1000);
    let scratch = allocate(&mut m, 10, 0, 64, 64).expect("granted");
    let weight = allocate(&mut m, 10, 0, 100, 100).expect("granted");
    assert_eq!(m.quota(1, 0).storages, 164);

    // A put that names a storage and places no tensor in it frees it: its descriptor closes and
    // the quota stops counting it.
    m.take(Input::Put {
        proc_id: 10,
        tensors: Vec::new(),
        storages: vec![scratch],
    });
    assert_eq!(
        outputs(&mut m),
        vec![
            Output::Done(Done::Put),
            Output::Release(Release {
                storages: vec![scratch]
            }),
        ]
    );
    assert_eq!(m.quota(1, 0).storages, 100);
    assert!(m.storage(scratch).is_none());

    // Beside a tensor's storage, a named storage without a tensor goes and the other stays.
    let spare = allocate(&mut m, 10, 0, 32, 32).expect("granted");
    m.take(Input::Put {
        proc_id: 10,
        tensors: vec![put(key(1), TensorAccess::Shared, weight, 0, 100)],
        storages: vec![weight, spare],
    });
    assert_eq!(
        outputs(&mut m),
        vec![
            Output::Done(Done::Put),
            Output::Release(Release {
                storages: vec![spare]
            }),
        ]
    );
    assert_eq!(m.quota(1, 0).storages, 100);
    assert_eq!(m.storage(weight).map(|st| st.size), Some(100));
}

#[test]
fn a_put_naming_storage_its_process_does_not_hold_pending_is_refused() {
    let mut m = claimed();
    limit(&mut m, 1000);
    launch(&mut m, 11, 2);
    let own = allocate(&mut m, 10, 0, 50, 50).expect("granted");
    let other = allocate(&mut m, 11, 0, 30, 30).expect("granted");
    let put_already = allocate(&mut m, 10, 0, 20, 20).expect("granted");
    m.take(Input::Put {
        proc_id: 10,
        tensors: vec![put(key(1), TensorAccess::Shared, put_already, 0, 20)],
        storages: Vec::new(),
    });
    assert_eq!(outputs(&mut m), vec![Output::Done(Done::Put)]);
    let before = m.image();

    // Another process's allocation, a storage put already, and one the ledger does not hold:
    // each refuses the whole put, which frees nothing, its own allocation among it.
    for named in [other, put_already, 12345] {
        m.take(Input::Put {
            proc_id: 10,
            tensors: Vec::new(),
            storages: vec![own, named],
        });
        assert_eq!(
            outputs(&mut m),
            vec![Output::Refused {
                reason: Refusal::NotAllocated
            }]
        );
        assert_eq!(m.image(), before);
    }
    assert_eq!(m.quota(1, 0).storages, 100);
}

#[test]
fn a_refused_input_changes_nothing() {
    let mut m = claimed();
    limit(&mut m, 1000);
    let s = allocate(&mut m, 10, 0, 100, 100).expect("granted");
    m.take(Input::Put {
        proc_id: 10,
        tensors: vec![put(key(1), TensorAccess::Private, s, 0, 100)],
        storages: Vec::new(),
    });
    assert_eq!(outputs(&mut m), vec![Output::Done(Done::Put)]);
    let before = m.image();

    let refused = [
        (
            Input::Allocate {
                proc_id: 99,
                location: 0,
                bytes: 1,
                tag: 0,
            },
            Refusal::UnknownProcess,
        ),
        (
            Input::Allocate {
                proc_id: 10,
                location: 0,
                bytes: 2000,
                tag: 0,
            },
            Refusal::QuotaExceeded,
        ),
        (
            Input::Get {
                proc_id: 10,
                keys: vec![key(1)],
                at: vec![],
                mode: GetMode::Read,
            },
            Refusal::ExclusiveReadForbidden,
        ),
        (
            Input::Put {
                proc_id: 10,
                tensors: vec![put(key(2), TensorAccess::Shared, s, 0, 10)],
                storages: Vec::new(),
            },
            Refusal::NotAllocated,
        ),
        (
            Input::Offload {
                head: 2,
                epoch: 1,
                host: HOST,
                tag: 0,
            },
            Refusal::NotHead,
        ),
        (
            Input::Allocated(Allocated::forge(12345, Some(1))),
            Refusal::Unanswered,
        ),
        (
            Input::Moved(Moved::forge(s, 12345, Some(1), 0)),
            Refusal::Unanswered,
        ),
        (Input::Fenced(Fenced::forge(10, true)), Refusal::Unanswered),
        (
            Input::Reserve {
                proc_id: 10,
                gpu: 0,
                limit: Some(10),
                items: vec![(1, 20)],
            },
            Refusal::QuotaExceeded,
        ),
    ];
    for (input, reason) in refused {
        m.take(input);
        assert_eq!(outputs(&mut m), vec![Output::Refused { reason }]);
        assert_eq!(m.image(), before);
    }
}

#[test]
fn a_writer_is_admitted_only_after_the_previous_writers_fence() {
    let mut m = claimed();
    let s = allocate(&mut m, 10, 0, 64, 64).expect("granted");
    m.take(Input::Put {
        proc_id: 10,
        tensors: vec![put(key(1), TensorAccess::Private, s, 0, 64)],
        storages: Vec::new(),
    });
    assert_eq!(outputs(&mut m), vec![Output::Done(Done::Put)]);
    assert_eq!(m.tensor(key(1), 0).map(|t| t.writer), Some(Some(10)));

    // The relaunched process (a later generation of the scope) asks to write: the previous
    // writer is fenced first.
    launch(&mut m, 11, 2);
    let write = || Input::Get {
        proc_id: 11,
        keys: vec![key(1)],
        at: vec![],
        mode: GetMode::Write,
    };
    m.take(write());
    let mut out = outputs(&mut m);
    assert_eq!(out.pop(), Some(Output::Wait));
    let Some(Output::Kill(kill)) = out.pop() else {
        panic!("a fence")
    };
    assert!(out.is_empty());
    assert_eq!(kill.proc_id(), 10);

    // Until the fence ends, the writer stays and the request waits.
    m.take(write());
    assert_eq!(outputs(&mut m), vec![Output::Wait]);
    assert_eq!(m.tensor(key(1), 0).map(|t| t.writer), Some(Some(10)));

    // Once the process exited, the new writer is admitted.
    m.take(kill.exited());
    assert!(
        outputs(&mut m)
            .iter()
            .all(|o| !matches!(o, Output::Refused { .. }))
    );
    m.take(write());
    let out = outputs(&mut m);
    let [Output::Grant(grant)] = &out[..] else {
        panic!("a grant, got {out:?}")
    };
    assert_eq!(grant.tensors().len(), 1);
    assert_eq!(grant.tensors()[0].storage, s);
    assert_eq!(m.tensor(key(1), 0).map(|t| t.writer), Some(Some(11)));
}

#[test]
fn a_failed_fence_refuses_the_writer() {
    let mut m = claimed();
    let s = allocate(&mut m, 10, 0, 64, 64).expect("granted");
    m.take(Input::Put {
        proc_id: 10,
        tensors: vec![put(key(1), TensorAccess::Private, s, 0, 64)],
        storages: Vec::new(),
    });
    assert_eq!(outputs(&mut m), vec![Output::Done(Done::Put)]);
    launch(&mut m, 11, 2);
    let write = || Input::Get {
        proc_id: 11,
        keys: vec![key(1)],
        at: vec![],
        mode: GetMode::Write,
    };
    m.take(write());
    let Some(Output::Kill(kill)) = outputs(&mut m).into_iter().next() else {
        panic!("a fence")
    };
    m.take(kill.failed());
    m.take(write());
    assert_eq!(
        outputs(&mut m),
        vec![Output::Refused {
            reason: Refusal::ShootDownFailed
        }]
    );
}

#[test]
fn storage_survives_a_head_handover() {
    let mut m = claimed();
    let storages = put_shared(&mut m, 0..3, 32);
    let before: Vec<_> = (0..3)
        .map(|i| m.tensor(key(i), 0).map(|t| t.storage))
        .collect();

    // The head's connection closes; a new head claims the deployment: its processes are fenced
    // first.
    m.take(Input::HeadDisconnect { head: 1 });
    assert_eq!(outputs(&mut m), vec![]);
    m.take(Input::HeadConnect {
        head: 2,
        deployment: 1,
    });
    let claim = || Input::Claim {
        head: 2,
        claimant: 0,
        scopes: vec![1],
        epoch: 1,
        retire: vec![],
        secret: SECRET + 1,
    };
    m.take(claim());
    let mut out = outputs(&mut m);
    assert_eq!(out.pop(), Some(Output::Wait));
    let Some(Output::Kill(kill)) = out.pop() else {
        panic!("a fence")
    };
    assert_eq!(kill.proc_id(), 10);
    m.take(kill.exited());
    let _ = outputs(&mut m);
    m.take(claim());
    assert!(matches!(
        outputs(&mut m)[..],
        [Output::Done(Done::Claimed { deployment: 1, secret, .. })] if secret == SECRET + 1
    ));

    // The epoch's tensors and their storages stay.
    let after: Vec<_> = (0..3)
        .map(|i| m.tensor(key(i), 0).map(|t| t.storage))
        .collect();
    assert_eq!(after, before);
    assert!(storages.iter().all(|&s| m.storage(s).is_some()));
    assert_eq!(m.quota(1, 0).storages, 96);

    // The old token no longer reaches the deployment; the new one does.
    m.take(Input::LaunchProc {
        proc_id: 20,
        identity: ProcIdentity {
            deployment: 1,
            scope: 1,
            generation: 2,
        },
        epoch: 1,
        token: Some(SECRET),
    });
    m.take(Input::ConnectProc { proc_id: 20 });
    m.take(Input::Get {
        proc_id: 20,
        keys: vec![key(0)],
        at: vec![],
        mode: GetMode::Read,
    });
    assert_eq!(
        outputs(&mut m),
        vec![Output::Refused {
            reason: Refusal::UnheldEpoch
        }]
    );
    m.take(Input::LaunchProc {
        proc_id: 21,
        identity: ProcIdentity {
            deployment: 1,
            scope: 1,
            generation: 3,
        },
        epoch: 1,
        token: Some(SECRET + 1),
    });
    m.take(Input::ConnectProc { proc_id: 21 });
    m.take(Input::Get {
        proc_id: 21,
        keys: vec![key(0)],
        at: vec![],
        mode: GetMode::Read,
    });
    assert!(matches!(outputs(&mut m)[..], [Output::Grant(_)]));
}

#[test]
fn image_restores_the_machine() {
    let mut m = claimed();
    limit(&mut m, 10_000);
    put_shared(&mut m, 0..4, 16);
    let s = allocate(&mut m, 10, 1, 64, 64).expect("granted");
    m.take(Input::Put {
        proc_id: 10,
        tensors: vec![put(key(9), TensorAccess::Private, s, 0, 64)],
        storages: Vec::new(),
    });
    assert_eq!(outputs(&mut m), vec![Output::Done(Done::Put)]);
    // A pending allocation, a session and the Transfer Server's reservation are carried too.
    let _ = allocate(&mut m, 10, 0, 8, 8).expect("granted");
    m.take(Input::OpenSession {
        head: 1,
        epoch: 1,
        generation: 1,
        token: Some(SECRET),
    });
    m.take(Input::TransferServerReserve {
        gpu: 1,
        items: vec![(3, 5)],
    });
    let _ = outputs(&mut m);

    let image = m.image();
    let restored = DeviceStorage::restore(m.image()).expect("a valid image");
    assert_eq!(restored.image(), image);
    assert_eq!(restored.tensor(key(9), 1).map(|t| t.writer), Some(Some(10)));
    assert_eq!(restored.quota(1, 0), m.quota(1, 0));
    assert_eq!(restored.session((1, 1, 1)), Some((1, false)));

    // The restored machine takes the next input as the original does.
    let mut a = m.duplicate();
    let mut b = restored;
    for input in [
        Input::Get {
            proc_id: 10,
            keys: vec![key(0), key(1)],
            at: vec![],
            mode: GetMode::Read,
        },
        Input::Allocate {
            proc_id: 10,
            location: 0,
            bytes: 32,
            tag: 4,
        },
        Input::Prune,
    ] {
        let again = match &input {
            Input::Get {
                proc_id,
                keys,
                at,
                mode,
            } => Input::Get {
                proc_id: *proc_id,
                keys: keys.clone(),
                at: at.clone(),
                mode: *mode,
            },
            Input::Allocate {
                proc_id,
                location,
                bytes,
                tag,
            } => Input::Allocate {
                proc_id: *proc_id,
                location: *location,
                bytes: *bytes,
                tag: *tag,
            },
            _ => Input::Prune,
        };
        a.take(input);
        b.take(again);
        assert_eq!(outputs(&mut a), outputs(&mut b));
        assert_eq!(a.image(), b.image());
    }
}

#[test]
fn restore_refuses_an_image_that_breaks_the_invariant() {
    let mut m = claimed();
    limit(&mut m, 1000);
    let s = put_shared(&mut m, 0..2, 100)[0];

    // A tensor in a storage the image does not hold.
    let mut image = m.image();
    image.storages.retain(|(id, _)| *id != s);
    assert!(DeviceStorage::restore(image).is_none());

    // Storages past the quota.
    let mut image = m.image();
    for (_, st) in image.storages.iter_mut() {
        st.size = 600;
    }
    assert!(DeviceStorage::restore(image).is_none());

    // A tensor past the end of its storage.
    let mut image = m.image();
    image.tensors[0].1.len = 101;
    assert!(DeviceStorage::restore(image).is_none());

    // A storage numbered past the next number.
    let mut image = m.image();
    image.next_storage = 0;
    assert!(DeviceStorage::restore(image).is_none());

    // The image as taken restores.
    assert!(DeviceStorage::restore(m.image()).is_some());
}

#[test]
fn pruning_forgets_what_nothing_refers_to() {
    let mut m = claimed();
    for p in 100..140 {
        launch(&mut m, p, 1);
        m.take(Input::DisconnectProc { proc_id: p });
        assert_eq!(outputs(&mut m), vec![Output::Done(Done::Released)]);
    }
    // A process that wrote a tensor and was never fenced stays referred to.
    let s = allocate(&mut m, 10, 0, 8, 8).expect("granted");
    m.take(Input::Put {
        proc_id: 10,
        tensors: vec![put(key(1), TensorAccess::Private, s, 0, 8)],
        storages: Vec::new(),
    });
    m.take(Input::DisconnectProc { proc_id: 10 });
    let _ = outputs(&mut m);
    assert_eq!(m.image().procs.len(), 41);

    m.take(Input::Prune);
    assert_eq!(outputs(&mut m), vec![]);
    let procs: Vec<ProcId> = m.image().procs.iter().map(|(p, _)| *p).collect();
    assert_eq!(procs, vec![10]);
    assert!(m.proc(100).is_none());
    assert!(m.tensor(key(1), 0).is_some());

    // A head is forgotten once it closed and heads nothing.
    m.take(Input::HeadDisconnect { head: 1 });
    m.take(Input::HeadConnect {
        head: 2,
        deployment: 1,
    });
    m.take(Input::Claim {
        head: 2,
        claimant: 0,
        scopes: vec![1],
        epoch: 1,
        retire: vec![],
        secret: 5,
    });
    let _ = outputs(&mut m);
    m.take(Input::Prune);
    let heads: Vec<HeadId> = m.image().heads.iter().map(|(h, _)| *h).collect();
    assert_eq!(heads, vec![2]);
}

#[test]
fn packed_puts_lie_at_their_offsets_and_an_exclusive_tensor_lies_alone() {
    let mut m = claimed();
    let s = allocate(&mut m, 10, 0, 100, 100).expect("granted");

    // An exclusive tensor beside another in one allocation is refused, as is a range past the
    // end; the allocation stays the caller's.
    for tensors in [
        vec![
            put(key(1), TensorAccess::Private, s, 0, 50),
            put(key(2), TensorAccess::Shared, s, 50, 50),
        ],
        vec![put(key(1), TensorAccess::Shared, s, 60, 50)],
        vec![
            put(key(1), TensorAccess::Shared, s, 0, 10),
            put(key(1), TensorAccess::Shared, s, 10, 10),
        ],
    ] {
        let before = m.image();
        m.take(Input::Put {
            proc_id: 10,
            tensors,
            storages: Vec::new(),
        });
        assert!(matches!(outputs(&mut m)[..], [Output::Refused { .. }]));
        assert_eq!(m.image(), before);
    }

    // Read-only tensors pack one allocation at their offsets.
    m.take(Input::Put {
        proc_id: 10,
        tensors: vec![
            put(key(1), TensorAccess::Shared, s, 0, 40),
            put(key(2), TensorAccess::Shared, s, 40, 60),
        ],
        storages: Vec::new(),
    });
    assert_eq!(outputs(&mut m), vec![Output::Done(Done::Put)]);
    m.take(Input::Get {
        proc_id: 10,
        keys: vec![key(1), key(2), key(3)],
        at: vec![],
        mode: GetMode::Read,
    });
    let out = outputs(&mut m);
    let [Output::Grant(grant)] = &out[..] else {
        panic!("a grant, got {out:?}")
    };
    let mut ranges: Vec<_> = grant
        .tensors()
        .iter()
        .map(|t| (t.key, t.storage, t.offset, t.len))
        .collect();
    ranges.sort_by_key(|r| r.2);
    assert_eq!(ranges, vec![(key(1), s, 0, 40), (key(2), s, 40, 60)]);
    assert_eq!(grant.storages(), &vec![(s, 0, 100)]);
    assert_eq!(grant.missing(), &vec![key(3)]);

    // An exclusive tensor alone in its allocation is accepted.
    let x = allocate(&mut m, 10, 0, 100, 100).expect("granted");
    m.take(Input::Put {
        proc_id: 10,
        tensors: vec![put(key(4), TensorAccess::Private, x, 0, 100)],
        storages: Vec::new(),
    });
    assert_eq!(outputs(&mut m), vec![Output::Done(Done::Put)]);
    assert_eq!(
        m.tensor(key(4), 0).map(|t| (t.storage, t.offset, t.len)),
        Some((x, 0, 100))
    );
}

#[test]
fn weights_move_to_host_and_back() {
    let mut m = claimed();
    limit(&mut m, 1000);
    let storages = put_shared(&mut m, 0..2, 100);
    assert_eq!(m.quota(1, 0).storages, 200);

    // Offload: one copy per storage the epoch alone retains, created at once.
    m.take(Input::Offload {
        head: 1,
        epoch: 1,
        host: HOST,
        tag: 5,
    });
    let moves: Vec<Move> = outputs(&mut m)
        .into_iter()
        .map(|o| match o {
            Output::Move(mv) => mv,
            other => panic!("a copy, got {other:?}"),
        })
        .collect();
    assert_eq!(moves.len(), 2);
    for mv in moves {
        assert_eq!((mv.location(), mv.bytes(), mv.tag()), (HOST, 100, 5));
        let (source, target) = (mv.source(), mv.target());
        m.take(mv.done(100));
        assert_eq!(
            outputs(&mut m),
            vec![
                Output::Done(Done::Moved { tag: 5 }),
                Output::Release(Release {
                    storages: vec![source]
                }),
            ]
        );
        assert_eq!(
            m.storage(target).map(|st| (st.location, st.origin)),
            Some((HOST, Some(0)))
        );
    }
    assert!(storages.iter().all(|&s| m.storage(s).is_none()));
    assert_eq!(m.copies(key(0)), vec![HOST]);
    assert_eq!(m.quota(1, 0).storages, 0);

    // A restore past the quota is refused whole, and changes nothing.
    limit(&mut m, 150);
    let before = m.image();
    m.take(Input::Restore {
        head: 1,
        epoch: 1,
        tag: 6,
    });
    assert_eq!(
        outputs(&mut m),
        vec![Output::Refused {
            reason: Refusal::QuotaExceeded
        }]
    );
    assert_eq!(m.image(), before);

    // Within the quota, the copies return to the GPU they came from.
    limit(&mut m, 1000);
    m.take(Input::Restore {
        head: 1,
        epoch: 1,
        tag: 6,
    });
    let out = outputs(&mut m);
    assert_eq!(out.len(), 2);
    for o in out {
        let Output::Move(mv) = o else {
            panic!("a copy")
        };
        assert_eq!(mv.location(), 0);
        m.take(mv.done(128));
        assert!(matches!(
            outputs(&mut m)[..],
            [Output::Done(Done::Moved { tag: 6 }), Output::Release(_)]
        ));
    }
    assert_eq!(m.copies(key(1)), vec![0]);
    // The quota counts the size the copies' allocator observed.
    assert_eq!(m.quota(1, 0).storages, 256);

    // Nothing left to move.
    m.take(Input::Restore {
        head: 1,
        epoch: 1,
        tag: 7,
    });
    assert_eq!(outputs(&mut m), vec![Output::Done(Done::Moved { tag: 7 })]);
}

#[test]
fn a_failed_copy_frees_its_target() {
    let mut m = claimed();
    put_shared(&mut m, 0..1, 100);
    m.take(Input::Offload {
        head: 1,
        epoch: 1,
        host: HOST,
        tag: 1,
    });
    let Some(Output::Move(mv)) = outputs(&mut m).pop() else {
        panic!("a copy")
    };
    let target = mv.target();
    let before = m.copies(key(0));
    m.take(mv.failed());
    assert_eq!(
        outputs(&mut m),
        vec![
            Output::Refused {
                reason: Refusal::CopyFailed
            },
            Output::Release(Release {
                storages: vec![target]
            }),
        ]
    );
    assert_eq!(m.storage(target), None);
    assert_eq!(m.copies(key(0)), before);

    // A move copy reporting fewer bytes than the source also fails with `CopyFailed`.
    m.take(Input::Offload {
        head: 1,
        epoch: 1,
        host: HOST,
        tag: 2,
    });
    let Some(Output::Move(mv)) = outputs(&mut m).pop() else {
        panic!("a second copy")
    };
    let short_target = mv.target();
    m.take(mv.done(50));
    assert_eq!(
        outputs(&mut m),
        vec![
            Output::Refused {
                reason: Refusal::CopyFailed
            },
            Output::Release(Release {
                storages: vec![short_target]
            }),
        ]
    );
    assert_eq!(m.storage(short_target), None);
}

/// Process 10 derives `key(9)` on GPU 1, `bytes` long, from `sources`: the ledger's derivation.
fn derive(
    m: &mut DeviceStorage,
    sources: Vec<TensorId>,
    bytes: u64,
) -> Result<Derive, Vec<Output>> {
    m.take(Input::Derive {
        proc_id: 10,
        key: key(9),
        location: 1,
        bytes,
        len: bytes,
        sources,
        meta: vec![3; 4],
        tag: 5,
    });
    let mut out = outputs(m);
    match (out.pop(), out.is_empty()) {
        (Some(Output::Derive(derive)), true) => Ok(derive),
        (last, _) => {
            out.extend(last);
            Err(out)
        }
    }
}

#[test]
fn a_derived_tensor_is_published_only_once_its_copies_landed() {
    let mut m = claimed();
    put_shared(&mut m, 0..2, 100);
    let derive = derive(&mut m, vec![(key(0), 0), (key(1), 0)], 64).expect("admitted");
    assert_eq!(
        (derive.location(), derive.bytes(), derive.tag()),
        (1, 64, 5)
    );
    // While its copies run the storage counts on GPU 1's quota, and no copy of the key exists.
    assert_eq!(m.quota(1, 1).storages, 64);
    assert!(m.tensor(key(9), 1).is_none());
    m.take(Input::Get {
        proc_id: 10,
        keys: vec![key(9)],
        at: vec![1],
        mode: GetMode::Read,
    });
    let out = outputs(&mut m);
    assert!(
        matches!(&out[..], [Output::Grant(g)] if g.tensors().is_empty() && g.missing() == &vec![key(9)])
    );

    let storage = derive.storage();
    m.take(derive.done(80));
    assert_eq!(
        outputs(&mut m),
        vec![Output::Done(Done::Derived { tag: 5 })]
    );
    let tensor = m.tensor(key(9), 1).expect("published");
    assert_eq!(
        (
            tensor.access,
            tensor.storage,
            tensor.offset,
            tensor.len,
            tensor.writer
        ),
        (TensorAccess::Shared, storage, 0, 64, None)
    );
    assert_eq!(tensor.retainers, vec![(1, 1, 1)]);
    assert_eq!(tensor.meta, vec![3; 4]);
    // The quota counts the storage at the size its allocator observed.
    assert_eq!(m.quota(1, 1).storages, 80);
}

#[test]
fn a_derivation_whose_copy_failed_frees_its_storage_and_publishes_nothing() {
    let mut m = claimed();
    put_shared(&mut m, 0..1, 100);
    let derive = derive(&mut m, vec![(key(0), 0)], 64).expect("admitted");
    let storage = derive.storage();
    m.take(derive.failed());
    assert_eq!(
        outputs(&mut m),
        vec![
            Output::Refused {
                reason: Refusal::CopyFailed
            },
            Output::Release(Release {
                storages: vec![storage]
            }),
        ]
    );
    assert!(m.tensor(key(9), 1).is_none());
    assert_eq!(m.storage(storage), None);
    assert_eq!(m.quota(1, 1).storages, 0);
}

#[test]
fn a_derivation_whose_source_its_epoch_stopped_retaining_publishes_nothing() {
    let mut m = claimed();
    put_shared(&mut m, 0..2, 100);
    let derive = derive(&mut m, vec![(key(0), 0), (key(1), 0)], 64).expect("admitted");
    let storage = derive.storage();
    // The worker's epoch keeps key 1 alone: key 0, a source, is released while the copy runs.
    m.take(Input::Retain {
        proc_id: 10,
        keys: vec![key(1)],
        at: vec![],
    });
    outputs(&mut m);
    m.take(derive.done(64));
    assert_eq!(
        outputs(&mut m),
        vec![
            Output::Refused {
                reason: Refusal::NotDerivable
            },
            Output::Release(Release {
                storages: vec![storage]
            }),
        ]
    );
    assert!(m.tensor(key(9), 1).is_none());
}

#[test]
fn a_derivation_of_a_worker_that_left_publishes_nothing() {
    let mut m = claimed();
    put_shared(&mut m, 0..1, 100);
    let derive = derive(&mut m, vec![(key(0), 0)], 64).expect("admitted");
    m.take(Input::DisconnectProc { proc_id: 10 });
    outputs(&mut m);
    m.take(derive.done(64));
    assert!(matches!(
        outputs(&mut m)[..],
        [
            Output::Refused {
                reason: Refusal::UnknownProcess
            },
            Output::Release(_)
        ]
    ));
    assert!(m.tensor(key(9), 1).is_none());
}

#[test]
fn a_derivation_that_reads_another_host_alone_publishes_once_its_copies_landed() {
    let mut m = claimed();
    // Its spans read another host's storage, which this ledger keeps no record of: it names no
    // source here, and its copies' end decides it.
    let derive = derive(&mut m, vec![], 64).expect("admitted");
    assert!(m.tensor(key(9), 1).is_none());
    m.take(derive.done(64));
    assert_eq!(
        outputs(&mut m),
        vec![Output::Done(Done::Derived { tag: 5 })]
    );
    let tensor = m.tensor(key(9), 1).expect("published");
    assert_eq!(tensor.access, TensorAccess::Shared);
    assert_eq!(tensor.retainers, vec![(1, 1, 1)]);
}

#[test]
fn a_derivation_is_refused_without_a_retained_read_only_source() {
    let mut m = claimed();
    put_shared(&mut m, 0..1, 100);
    // A source of this host no epoch retains.
    assert_eq!(
        derive(&mut m, vec![(key(4), 0)], 64).unwrap_err(),
        vec![Output::Refused {
            reason: Refusal::NotDerivable
        }]
    );
    // A key with a copy at the location already.
    let s = allocate(&mut m, 10, 1, 64, 64).expect("granted");
    m.take(Input::Put {
        proc_id: 10,
        tensors: vec![put(key(9), TensorAccess::Shared, s, 0, 64)],
        storages: Vec::new(),
    });
    outputs(&mut m);
    assert_eq!(
        derive(&mut m, vec![(key(0), 0)], 64).unwrap_err(),
        vec![Output::Refused {
            reason: Refusal::StorageExists
        }]
    );
}

#[test]
fn a_discarded_epoch_cannot_be_reclaimed_under_the_same_claim_or_poison_published_visibility() {
    let mut m = DeviceStorage::new(vec![1]);
    m.take(Input::HeadConnect {
        head: 1,
        deployment: 1,
    });
    outputs(&mut m);
    m.take(Input::Claim {
        head: 1,
        claimant: 0,
        scopes: vec![1],
        epoch: 2,
        retire: vec![],
        secret: 77,
    });
    outputs(&mut m);
    m.take(Input::Publish {
        head: 1,
        epochs: vec![2],
    });
    outputs(&mut m);

    // Start trial epoch 3, then roll it back so epoch 3 is discarded under the current claim.
    m.take(Input::Claim {
        head: 1,
        claimant: 0,
        scopes: vec![1],
        epoch: 3,
        retire: vec![],
        secret: 77,
    });
    outputs(&mut m);
    m.take(Input::Claim {
        head: 1,
        claimant: 0,
        scopes: vec![1],
        epoch: 2,
        retire: vec![3],
        secret: 77,
    });
    outputs(&mut m);
    assert_eq!(m.deployment(1).expect("dep").discarded, vec![3]);

    // Reclaiming discarded epoch 3 under the same head/claim must be refused rather than letting
    // it commit while remaining in `discarded` (which would leave its tensors permanently private).
    m.take(Input::Claim {
        head: 1,
        claimant: 0,
        scopes: vec![1],
        epoch: 3,
        retire: vec![],
        secret: 77,
    });
    assert_eq!(
        outputs(&mut m),
        vec![Output::Refused {
            reason: Refusal::DiscardedEpoch
        }]
    );

    // Restoring a corrupted pre-fix image where an active/published epoch overlaps `discarded`
    // is rejected by the ledger invariant check.
    let mut poisoned = m.image();
    poisoned.deployments[0].1.discarded.push(2);
    assert!(DeviceStorage::restore(poisoned).is_none());

    // Claiming a fresh epoch 4 succeeds and its published tensors are readable by epoch 5.
    m.take(Input::Claim {
        head: 1,
        claimant: 0,
        scopes: vec![1],
        epoch: 4,
        retire: vec![],
        secret: 77,
    });
    outputs(&mut m);
    m.take(Input::Publish {
        head: 1,
        epochs: vec![4],
    });
    outputs(&mut m);
    assert!(m.deployment(1).expect("dep").published.contains(&4));
    assert!(!m.deployment(1).expect("dep").discarded.contains(&4));

    // A new head taking over the deployment increments the claim and clears `discarded`, so it
    // may use epoch 3 cleanly.
    m.take(Input::HeadDisconnect { head: 1 });
    outputs(&mut m);
    m.take(Input::HeadConnect {
        head: 2,
        deployment: 1,
    });
    outputs(&mut m);
    m.take(Input::Claim {
        head: 2,
        claimant: 0,
        scopes: vec![1],
        epoch: 3,
        retire: vec![],
        secret: 88,
    });
    assert!(matches!(
        outputs(&mut m).as_slice(),
        [Output::Done(Done::Claimed { claim: 2, .. })]
    ));
}

/// A successor epoch that publishes a key its deployment's serving epoch holds unpublished is
/// refused: the serving epoch's processes map that copy, which keeps its storage, its retainer,
/// and its count in the quota. The successor's own allocation stays its to free.
#[test]
fn a_put_that_meets_a_held_epochs_unpublished_copy_is_refused_and_frees_nothing() {
    // Epoch 1 serves unpublished: process 10 put key 0 and maps its storage.
    let mut m = claimed();
    let served = put_shared(&mut m, 0..1, 32)[0];

    // Its successor, epoch 2, is claimed beside it, and its process allocates a copy of key 0.
    m.take(Input::Claim {
        head: 1,
        claimant: 0,
        scopes: vec![1],
        epoch: 2,
        retire: vec![],
        secret: SECRET,
    });
    assert!(matches!(
        outputs(&mut m)[..],
        [Output::Done(Done::Claimed { deployment: 1, .. })]
    ));
    m.take(Input::LaunchProc {
        proc_id: 20,
        identity: ProcIdentity {
            deployment: 1,
            scope: 1,
            generation: 2,
        },
        epoch: 2,
        token: Some(SECRET),
    });
    m.take(Input::ConnectProc { proc_id: 20 });
    assert_eq!(outputs(&mut m), vec![]);
    let republished = allocate(&mut m, 20, 0, 32, 32).expect("granted");

    m.take(Input::Put {
        proc_id: 20,
        tensors: vec![put(key(0), TensorAccess::Shared, republished, 0, 32)],
        storages: Vec::new(),
    });

    assert_eq!(
        outputs(&mut m),
        vec![Output::Refused {
            reason: Refusal::HiddenCopy
        }]
    );
    assert_eq!(m.tensor(key(0), 0).map(|t| t.storage), Some(served));
    assert!(m.storage(served).is_some());
    assert_eq!(m.quota(1, 0).storages, 64);
}

/// A restore that meets, on the GPU, the copy of its key that an epoch held and not published put
/// merges nothing into it: the copy fails and its target is freed, the trial's copy keeps its
/// storage and retainers, and the restored epoch's copy stays in host storage.
#[test]
fn a_restore_that_meets_a_held_epochs_unpublished_copy_merges_nothing() {
    // Epoch 1 puts key 0 on GPU 0 and offloads it to host storage.
    let mut m = claimed();
    put_shared(&mut m, 0..1, 32);
    m.take(Input::Offload {
        head: 1,
        epoch: 1,
        host: HOST,
        tag: 5,
    });
    let Some(Output::Move(mv)) = outputs(&mut m).pop() else {
        panic!("one copy to host storage")
    };
    let host = mv.target();
    m.take(mv.done(32));
    outputs(&mut m);

    // Its successor, epoch 2, puts key 0 on GPU 0 while it is on trial.
    m.take(Input::Claim {
        head: 1,
        claimant: 0,
        scopes: vec![1],
        epoch: 2,
        retire: vec![],
        secret: SECRET,
    });
    outputs(&mut m);
    m.take(Input::LaunchProc {
        proc_id: 20,
        identity: ProcIdentity {
            deployment: 1,
            scope: 1,
            generation: 2,
        },
        epoch: 2,
        token: Some(SECRET),
    });
    m.take(Input::ConnectProc { proc_id: 20 });
    let trial = allocate(&mut m, 20, 0, 32, 32).expect("granted");
    m.take(Input::Put {
        proc_id: 20,
        tensors: vec![put(key(0), TensorAccess::Shared, trial, 0, 32)],
        storages: Vec::new(),
    });
    assert_eq!(outputs(&mut m), vec![Output::Done(Done::Put)]);
    let retainers = m.tensor(key(0), 0).map(|t| t.retainers.clone());

    m.take(Input::Restore {
        head: 1,
        epoch: 1,
        tag: 6,
    });
    let Some(Output::Move(mv)) = outputs(&mut m).pop() else {
        panic!("one copy back to the GPU")
    };
    let target = mv.target();
    m.take(mv.done(32));

    let out = outputs(&mut m);
    assert!(out.contains(&Output::Refused {
        reason: Refusal::HiddenCopy
    }));
    assert!(m.storage(target).is_none());
    assert_eq!(
        m.tensor(key(0), 0)
            .map(|t| (t.storage, t.retainers.clone())),
        Some((trial, retainers.unwrap()))
    );
    assert_eq!(m.tensor(key(0), HOST).map(|t| t.storage), Some(host));
}

/// Calibrating a GPU sets its whole-device room once, refuses a non-GPU, a second calibration,
/// or a room below current usage, and enforces the room across all deployments, outside-quota
/// items (`SANITIZER_ITEM`), and Transfer Server reservations while preserving deployment-quota
/// precedence (`QuotaExceeded` before `DeviceExceeded`).
#[test]
fn calibrate_enforces_whole_gpu_room_beside_deployment_quotas() {
    let mut m = claimed();

    // Non-GPU location is refused.
    m.take(Input::Calibrate {
        gpu: HOST,
        bytes: 100,
    });
    assert_eq!(
        outputs(&mut m),
        vec![Output::Refused {
            reason: Refusal::NotGpu
        }]
    );

    // Reserve 50 inside-quota bytes and 40 outside-quota shadow bytes under a 100-byte quota.
    m.take(Input::Reserve {
        proc_id: 10,
        gpu: 0,
        limit: Some(100),
        items: vec![(1, 50), (SANITIZER_ITEM, 40)],
    });
    assert_eq!(
        outputs(&mut m),
        vec![Output::Done(Done::Reserved {
            gpu: 0,
            deployment: Some(1)
        })]
    );
    assert_eq!(m.quota(1, 0).usage(), Some(50));
    assert_eq!(m.device(0).usage(), Some(90));

    // Calibrating below current whole-device usage (90) is refused.
    m.take(Input::Calibrate { gpu: 0, bytes: 80 });
    assert_eq!(
        outputs(&mut m),
        vec![Output::Refused {
            reason: Refusal::DeviceExceeded
        }]
    );
    assert_eq!(m.device(0).room, None);

    // Calibrating at 150 succeeds once; a second calibration is refused as `Repeated`.
    m.take(Input::Calibrate { gpu: 0, bytes: 150 });
    assert_eq!(outputs(&mut m), vec![Output::Done(Done::Calibrated)]);
    assert_eq!(m.device(0).room, Some(150));
    assert_eq!(m.image().device_room.as_slice(), &[(0, 150)]);
    m.take(Input::Calibrate { gpu: 0, bytes: 200 });
    assert_eq!(
        outputs(&mut m),
        vec![Output::Refused {
            reason: Refusal::Repeated
        }]
    );

    // Shadow bytes sit outside the deployment's 100-byte quota (deployment usage stays 50,
    // quota can reach 100 while total device usage reaches 140), yet cannot cross the 150-byte
    // GPU room.
    m.take(Input::Reserve {
        proc_id: 10,
        gpu: 0,
        limit: Some(100),
        items: vec![(1, 100), (SANITIZER_ITEM, 40)],
    });
    assert_eq!(
        outputs(&mut m),
        vec![Output::Done(Done::Reserved {
            gpu: 0,
            deployment: Some(1)
        })]
    );
    assert_eq!(m.quota(1, 0).usage(), Some(100));
    assert_eq!(m.device(0).usage(), Some(140));

    // A second deployment on the same GPU shares the 150-byte GPU room even with its own quota.
    m.take(Input::HeadConnect {
        head: 2,
        deployment: 2,
    });
    m.take(Input::Claim {
        head: 2,
        claimant: 0,
        scopes: vec![1],
        epoch: 1,
        retire: vec![],
        secret: 0xdead,
    });
    outputs(&mut m);
    m.take(Input::LaunchProc {
        proc_id: 20,
        identity: ProcIdentity {
            deployment: 2,
            scope: 1,
            generation: 1,
        },
        epoch: 1,
        token: Some(0xdead),
    });
    m.take(Input::ConnectProc { proc_id: 20 });
    outputs(&mut m);

    // Deployment 2 asking for 20 bytes fits its unlimited quota, but exceeds the 150-byte GPU room.
    let err = allocate(&mut m, 20, 0, 20, 20).expect_err("past device room");
    assert_eq!(
        err,
        vec![Output::Refused {
            reason: Refusal::DeviceExceeded
        }]
    );

    // Asking for 10 fits initially, but if the allocator observes 15 bytes it is refused with
    // `DeviceExceeded` and its storage is released.
    let err = allocate(&mut m, 20, 0, 10, 15).expect_err("observed past device room");
    assert!(matches!(
        err.as_slice(),
        [
            Output::Refused {
                reason: Refusal::DeviceExceeded
            },
            Output::Release(_)
        ]
    ));
    assert_eq!(m.device(0).usage(), Some(140));

    // QuotaUsage is checked before device room: deployment 1 asking for 10 bytes exceeds both its
    // 100-byte quota and (if larger) the GPU room, and gets `QuotaExceeded`.
    let err = allocate(&mut m, 10, 0, 20, 20).expect_err("past quota and device");
    assert_eq!(
        err,
        vec![Output::Refused {
            reason: Refusal::QuotaExceeded
        }]
    );

    // Transfer Server reservation past the remaining 10 bytes on GPU 0 fails with `DeviceExceeded`
    // once deployment 1's quota allows it.
    m.take(Input::Reserve {
        proc_id: 10,
        gpu: 0,
        limit: Some(100),
        items: vec![(1, 50), (SANITIZER_ITEM, 90)],
    });
    outputs(&mut m);
    m.take(Input::TransferServerReserve {
        gpu: 0,
        items: vec![(2, 20)],
    });
    assert_eq!(
        outputs(&mut m),
        vec![Output::Refused {
            reason: Refusal::DeviceExceeded
        }]
    );
    m.take(Input::TransferServerReserve {
        gpu: 0,
        items: vec![(2, 10)],
    });
    assert_eq!(
        outputs(&mut m),
        vec![Output::Done(Done::Reserved {
            gpu: 0,
            deployment: None
        })]
    );
    let dev = m.device(0);
    assert_eq!(dev.room, Some(150));
    assert_eq!(dev.storages, Some(0));
    assert_eq!(dev.reservations, Some(140));
    assert_eq!(dev.transfer, Some(10));
    assert_eq!(dev.usage(), Some(150));
}

/// Restoring an offloaded tensor to a calibrated GPU enforces the whole-GPU room at both
/// `Restore` (`MoveBegin`) and `Moved` (`Relocate`), and `image()`/`restore()` preserves
/// calibrated rooms while rejecting tampered rooms.
#[test]
fn restore_and_image_preserve_calibrated_device_room() {
    let mut m = claimed();
    put_shared(&mut m, 0..1, 40);
    m.take(Input::Offload {
        head: 1,
        epoch: 1,
        host: HOST,
        tag: 1,
    });
    let Some(Output::Move(mv)) = outputs(&mut m).pop() else {
        panic!("offload move")
    };
    m.take(mv.done(40));
    outputs(&mut m);

    // Calibrate GPU 0 to 50 bytes and hold 20 shadow bytes: restoring 40 bytes exceeds the 50-byte
    // room even though deployment 1 has no quota limit.
    m.take(Input::Calibrate { gpu: 0, bytes: 50 });
    outputs(&mut m);
    m.take(Input::Reserve {
        proc_id: 10,
        gpu: 0,
        limit: None,
        items: vec![(SANITIZER_ITEM, 20)],
    });
    outputs(&mut m);
    m.take(Input::Restore {
        head: 1,
        epoch: 1,
        tag: 2,
    });
    assert_eq!(
        outputs(&mut m),
        vec![Output::Refused {
            reason: Refusal::DeviceExceeded
        }]
    );

    // Lower shadow to 10 bytes: Restore admits 40 bytes, then an observed target of 45 bytes is
    // refused with `DeviceExceeded` and freed.
    m.take(Input::Reserve {
        proc_id: 10,
        gpu: 0,
        limit: None,
        items: vec![(SANITIZER_ITEM, 10)],
    });
    outputs(&mut m);
    m.take(Input::Restore {
        head: 1,
        epoch: 1,
        tag: 3,
    });
    let Some(Output::Move(mv)) = outputs(&mut m).pop() else {
        panic!("restore move")
    };
    m.take(mv.done(45));
    assert!(matches!(
        outputs(&mut m).as_slice(),
        [
            Output::Refused {
                reason: Refusal::DeviceExceeded
            },
            Output::Release(_)
        ]
    ));

    // Image round-trip preserves `device_room`, and tampered images are rejected.
    let img = m.image();
    assert_eq!(img.device_room, vec![(0, 50)]);
    let restored = DeviceStorage::restore(img).expect("valid image");
    assert_eq!(restored.device(0).room, Some(50));

    let mut non_gpu = m.image();
    non_gpu.device_room.push((HOST, 100));
    assert!(DeviceStorage::restore(non_gpu).is_none());

    let mut dup_gpu = m.image();
    dup_gpu.device_room.push((0, 50));
    assert!(DeviceStorage::restore(dup_gpu).is_none());

    let mut too_small = m.image();
    too_small.device_room = vec![(0, 5)];
    assert!(DeviceStorage::restore(too_small).is_none());
}

#[test]
fn gpu_epoch_holders_and_shortfall_report_live_lost_and_exact_deficit() {
    let mut m = claimed();
    m.take(Input::Calibrate { gpu: 0, bytes: 100 });
    outputs(&mut m);

    // Epoch 1 sets deployment quota limit 80 and reserves 60 bytes; then disconnects so its 60
    // bytes move to `lost`.
    m.take(Input::Reserve {
        proc_id: 10,
        gpu: 0,
        limit: Some(80),
        items: vec![(0, 60)],
    });
    outputs(&mut m);
    m.take(Input::DisconnectProc { proc_id: 10 });
    outputs(&mut m);

    // Dead predecessor's lost reservation still appears in `gpu_epoch_holders(0)`.
    assert_eq!(m.gpu_epoch_holders(0), vec![(1, 1)]);

    // Epoch 2 wants 35 bytes inside quota: 60 + 35 = 95 -> quota limit 80 gives deficit 15 (while
    // device room 100 has room).
    assert_eq!(m.shortfall(Some(1), 0, 35, true), 15);
    // Asking for 55 bytes inside quota: 60 + 55 = 115 -> max(115 - 80 = 35, 115 - 100 = 15) = 35.
    assert_eq!(m.shortfall(Some(1), 0, 55, true), 35);
    // Asking for 55 bytes outside quota (StorageTag::Sanitizer): only device room 100 binds -> 115 - 100 = 15.
    assert_eq!(m.shortfall(Some(1), 0, 55, false), 15);
    // Transfer Server (deployment = None) checks both device room and deployment 1's quota limit 80.
    assert_eq!(m.shortfall(None, 0, 35, true), 15);
}

/// Atomic batch allocation admits or refuses the entire batch against combined quota and
/// calibrated device room, grants all storages together at their observed sizes, and atomically
/// rolls back every storage on observed overflow, failure, or invalid length.
#[test]
fn atomic_batch_allocation_enforces_quota_device_room_and_rollback() {
    let mut m = claimed();
    m.take(Input::Calibrate { gpu: 0, bytes: 120 });
    outputs(&mut m);
    m.take(Input::Reserve {
        proc_id: 10,
        gpu: 0,
        limit: Some(100),
        items: vec![(0, 10)],
    });
    outputs(&mut m);

    // Empty batch is refused without allocating anything.
    m.take(Input::AllocateBatch {
        proc_id: 10,
        location: 0,
        sizes: vec![],
        tag: 1,
    });
    assert_eq!(
        outputs(&mut m),
        vec![Output::Refused {
            reason: Refusal::InvalidBatch
        }]
    );

    // Mismatched observed-size vector rolls back with `InvalidBatch`.
    m.take(Input::AllocateBatch {
        proc_id: 10,
        location: 0,
        sizes: vec![20, 20],
        tag: 101,
    });
    let Some(Output::AllocateBatch(tok)) = outputs(&mut m).pop() else {
        panic!("expected Output::AllocateBatch");
    };
    let mismatch_ids: Vec<StorageId> = tok.storages().iter().map(|&(s, _)| s).collect();
    m.take(tok.done(vec![20]));
    assert_eq!(
        outputs(&mut m),
        vec![
            Output::Refused {
                reason: Refusal::InvalidBatch
            },
            Output::Release(Release {
                storages: mismatch_ids
            })
        ]
    );

    // Observed-size sum overflowing u64 rolls back with `Overflow`.
    m.take(Input::AllocateBatch {
        proc_id: 10,
        location: 0,
        sizes: vec![20, 20],
        tag: 102,
    });
    let Some(Output::AllocateBatch(tok)) = outputs(&mut m).pop() else {
        panic!("expected Output::AllocateBatch");
    };
    let overflow_ids: Vec<StorageId> = tok.storages().iter().map(|&(s, _)| s).collect();
    m.take(tok.done(vec![u64::MAX, 20]));
    assert_eq!(
        outputs(&mut m),
        vec![
            Output::Refused {
                reason: Refusal::Overflow
            },
            Output::Release(Release {
                storages: overflow_ids
            })
        ]
    );

    // Combined size exceeding deployment quota (10 + 50 + 50 = 110 > 100) is refused atomically.
    m.take(Input::AllocateBatch {
        proc_id: 10,
        location: 0,
        sizes: vec![50, 50],
        tag: 2,
    });
    assert_eq!(
        outputs(&mut m),
        vec![Output::Refused {
            reason: Refusal::QuotaExceeded
        }]
    );
    assert_eq!(m.quota(1, 0).usage(), Some(10));
    assert_eq!(m.list_storages().count(), 0);

    // Fits quota at ask time (10 + 40 + 40 = 90 <= 100), but observed sizes (50 + 50 = 100 -> 110)
    // exceed quota: both storages are rolled back and released together.
    m.take(Input::AllocateBatch {
        proc_id: 10,
        location: 0,
        sizes: vec![40, 40],
        tag: 3,
    });
    let Some(Output::AllocateBatch(tok)) = outputs(&mut m).pop() else {
        panic!("expected Output::AllocateBatch");
    };
    let expected_ids: Vec<StorageId> = tok.storages().iter().map(|&(s, _)| s).collect();
    assert_eq!(m.quota(1, 0).usage(), Some(90));
    m.take(tok.done(vec![50, 50]));
    let settled = outputs(&mut m);
    assert_eq!(
        settled,
        vec![
            Output::Refused {
                reason: Refusal::QuotaExceeded
            },
            Output::Release(Release {
                storages: expected_ids
            })
        ]
    );
    assert_eq!(m.quota(1, 0).usage(), Some(10));
    assert_eq!(m.list_storages().count(), 0);

    // Allocator failure (`failed()`) rolls back every storage of the batch atomically.
    m.take(Input::AllocateBatch {
        proc_id: 10,
        location: 0,
        sizes: vec![20, 30],
        tag: 4,
    });
    let Some(Output::AllocateBatch(tok)) = outputs(&mut m).pop() else {
        panic!("expected Output::AllocateBatch");
    };
    let failed_ids: Vec<StorageId> = tok.storages().iter().map(|&(s, _)| s).collect();
    m.take(tok.failed());
    assert_eq!(
        outputs(&mut m),
        vec![
            Output::Refused {
                reason: Refusal::NotAllocated
            },
            Output::Release(Release {
                storages: failed_ids
            })
        ]
    );
    assert_eq!(m.quota(1, 0).usage(), Some(10));

    // Sanitizer bytes outside quota fill device room up to 10 + 90 = 100; combined batch
    // 15 + 15 = 30 fits quota (10 + 30 <= 100) yet exceeds calibrated device room 120 ->
    // DeviceExceeded.
    m.take(Input::Reserve {
        proc_id: 10,
        gpu: 0,
        limit: Some(100),
        items: vec![(0, 10), (SANITIZER_ITEM, 90)],
    });
    outputs(&mut m);
    m.take(Input::AllocateBatch {
        proc_id: 10,
        location: 0,
        sizes: vec![15, 15],
        tag: 5,
    });
    assert_eq!(
        outputs(&mut m),
        vec![Output::Refused {
            reason: Refusal::DeviceExceeded
        }]
    );

    // Lower sanitizer to 50 (device usage 60 <= 120): batch [20, 25] succeeds with observed
    // [24, 28], updates quota (10 + 52 = 62) and device usage (60 + 52 = 112), and supports `Put`.
    m.take(Input::Reserve {
        proc_id: 10,
        gpu: 0,
        limit: Some(100),
        items: vec![(0, 10), (SANITIZER_ITEM, 50)],
    });
    outputs(&mut m);
    m.take(Input::AllocateBatch {
        proc_id: 10,
        location: 0,
        sizes: vec![20, 25],
        tag: 6,
    });
    let Some(Output::AllocateBatch(tok)) = outputs(&mut m).pop() else {
        panic!("expected Output::AllocateBatch");
    };
    let ids: Vec<StorageId> = tok.storages().iter().map(|&(s, _)| s).collect();
    m.take(tok.done(vec![24, 28]));
    assert_eq!(
        outputs(&mut m),
        vec![Output::GrantingBatch(GrantingBatch {
            storages: vec![(ids[0], 24), (ids[1], 28)],
            location: 0,
        })]
    );
    assert_eq!(m.quota(1, 0).usage(), Some(62));
    assert_eq!(m.device(0).usage(), Some(112));

    m.take(Input::Put {
        proc_id: 10,
        storages: ids.clone(),
        tensors: vec![
            Put {
                key: key(100),
                access: TensorAccess::Shared,
                storage: ids[0],
                offset: 0,
                len: 24,
                meta: vec![],
            },
            Put {
                key: key(101),
                access: TensorAccess::Shared,
                storage: ids[1],
                offset: 0,
                len: 28,
                meta: vec![],
            },
        ],
    });
    assert_eq!(outputs(&mut m), vec![Output::Done(Done::Put)]);
}

#[test]
fn outside_limit_bounds_sanitizer_reservations_and_survives_image_round_trip() {
    let mut m = claimed();

    // Non-GPU location is refused.
    m.take(Input::SetOutsideLimit {
        deployment: 1,
        gpu: HOST,
        bytes: 100,
    });
    assert_eq!(
        outputs(&mut m),
        vec![Output::Refused {
            reason: Refusal::NotGpu
        }]
    );

    // Set a 30-byte sanitizer cap on GPU 0 and verify admission and refusal.
    m.take(Input::SetOutsideLimit {
        deployment: 1,
        gpu: 0,
        bytes: 30,
    });
    assert_eq!(outputs(&mut m), vec![Output::Done(Done::OutsideLimitSet)]);
    assert_eq!(m.outside_limit(1, 0), Some(30));

    m.take(Input::Reserve {
        proc_id: 10,
        gpu: 0,
        limit: Some(20),
        items: vec![(0, 15), (SANITIZER_ITEM, 30)],
    });
    assert_eq!(
        outputs(&mut m),
        vec![Output::Done(Done::Reserved {
            gpu: 0,
            deployment: Some(1)
        })]
    );
    assert_eq!(m.outside_usage(1, 0), Some(30));

    // Growing past the outside limit is refused with `OutsideExceeded`.
    m.take(Input::Reserve {
        proc_id: 10,
        gpu: 0,
        limit: None,
        items: vec![(SANITIZER_ITEM, 31)],
    });
    assert_eq!(
        outputs(&mut m),
        vec![Output::Refused {
            reason: Refusal::OutsideExceeded
        }]
    );
    assert_eq!(m.outside_usage(1, 0), Some(30));

    // Shrinking the cap below current usage is refused.
    m.take(Input::SetOutsideLimit {
        deployment: 1,
        gpu: 0,
        bytes: 29,
    });
    assert_eq!(
        outputs(&mut m),
        vec![Output::Refused {
            reason: Refusal::OutsideExceeded
        }]
    );

    // Image round-trip preserves `outside_limits` and rejects tampered images.
    let img = m.image();
    assert_eq!(img.outside_limits, vec![((1, 0), 30)]);
    let restored = DeviceStorage::restore(img).expect("valid outside_limits image");
    assert_eq!(restored.outside_limit(1, 0), Some(30));
    assert_eq!(restored.outside_usage(1, 0), Some(30));

    let mut non_gpu = m.image();
    non_gpu.outside_limits.push(((1, HOST), 50));
    assert!(DeviceStorage::restore(non_gpu).is_none());

    let mut zero_cap = m.image();
    zero_cap.outside_limits.push(((2, 0), 0));
    assert!(DeviceStorage::restore(zero_cap).is_none());

    let mut dup_cap = m.image();
    dup_cap.outside_limits.push(((1, 0), 30));
    assert!(DeviceStorage::restore(dup_cap).is_none());

    let mut too_small = m.image();
    too_small.outside_limits = vec![((1, 0), 20)];
    assert!(DeviceStorage::restore(too_small).is_none());

    // Clearing the cap with `0` removes the outside bound.
    m.take(Input::SetOutsideLimit {
        deployment: 1,
        gpu: 0,
        bytes: 0,
    });
    assert_eq!(outputs(&mut m), vec![Output::Done(Done::OutsideLimitSet)]);
    assert_eq!(m.outside_limit(1, 0), None);
    m.take(Input::Reserve {
        proc_id: 10,
        gpu: 0,
        limit: None,
        items: vec![(SANITIZER_ITEM, 50)],
    });
    assert_eq!(
        outputs(&mut m),
        vec![Output::Done(Done::Reserved {
            gpu: 0,
            deployment: Some(1)
        })]
    );
    assert_eq!(m.outside_usage(1, 0), Some(50));
}

#[test]
fn disconnect_drops_outside_reservations_without_entering_lost() {
    let mut m = claimed();
    m.take(Input::Reserve {
        proc_id: 10,
        gpu: 0,
        limit: Some(100),
        items: vec![(0, 40), (SANITIZER_ITEM, 25)],
    });
    outputs(&mut m);
    assert_eq!(m.outside_usage(1, 0), Some(25));
    assert_eq!(m.device(0).usage(), Some(65));

    // Disconnecting moves the inside-quota item to `lost`, never the sanitizer item (`NoLostOutside`).
    m.take(Input::DisconnectProc { proc_id: 10 });
    outputs(&mut m);
    assert_eq!(m.quota(1, 0).reservations, Some(40));
    assert_eq!(m.outside_usage(1, 0), Some(0));
    assert_eq!(m.device(0).usage(), Some(40));

    let img = m.image();
    for (_, slots) in &img.lost {
        assert!(slots.iter().all(|((_, item), _)| *item != SANITIZER_ITEM));
    }

    // Tampering a `lost` entry to hold `SANITIZER_ITEM` is rejected by `restore`.
    let mut tampered = img;
    tampered.lost[0].1.push(((0, SANITIZER_ITEM), 10));
    assert!(DeviceStorage::restore(tampered).is_none());
}

#[test]
fn unretain_drops_only_named_keys_and_marks_only_touched_storages() {
    let mut m = claimed();
    let storages = put_shared(&mut m, 0..3, 100);
    let (s0, s1, s2) = (storages[0], storages[1], storages[2]);
    m.track_changes();
    let _ = m.take_changed();

    // Unretaining key(1) alone drops only s1 and leaves s0 and s2 untouched in `changed`.
    m.take(Input::Unretain {
        proc_id: 10,
        keys: vec![key(1)],
        at: vec![0],
    });
    assert_eq!(
        outputs(&mut m),
        vec![
            Output::Done(Done::Retained { released: 1 }),
            Output::Release(Release { storages: vec![s1] }),
        ]
    );
    assert!(m.tensor(key(0), 0).is_some());
    assert!(m.tensor(key(1), 0).is_none());
    assert!(m.tensor(key(2), 0).is_some());
    assert_eq!(m.storage(s1), None);
    let changed = m.take_changed();
    assert!(!changed.contains(&s0));
    assert!(!changed.contains(&s2));

    // Repeating unretain on an absent key is a clean no-op with zero releases.
    m.take(Input::Unretain {
        proc_id: 10,
        keys: vec![key(1)],
        at: vec![0],
    });
    assert_eq!(
        outputs(&mut m),
        vec![Output::Done(Done::Retained { released: 0 })]
    );
    assert!(m.take_changed().is_empty());

    // Multiple mutations touching the same storage deduplicate in `take_changed` (S9-073).
    m.take(Input::Allocate {
        proc_id: 10,
        location: 0,
        bytes: 128,
        tag: 77,
    });
    let Some(Output::Allocate(alloc)) = outputs(&mut m).pop() else {
        panic!("expected Allocate");
    };
    let packed_s = alloc.storage();
    m.take(alloc.done(128));
    let _ = outputs(&mut m);
    m.take(Input::Put {
        proc_id: 10,
        storages: vec![packed_s],
        tensors: vec![
            Put {
                key: key(50),
                access: TensorAccess::Shared,
                storage: packed_s,
                offset: 0,
                len: 64,
                meta: vec![],
            },
            Put {
                key: key(51),
                access: TensorAccess::Shared,
                storage: packed_s,
                offset: 64,
                len: 64,
                meta: vec![],
            },
        ],
    });
    let _ = outputs(&mut m);
    let deduped = m.take_changed();
    assert_eq!(deduped, vec![packed_s]);
    assert!(m.take_changed().is_empty());
}

#[test]
fn quota_and_device_storage_bytes_return_to_zero_after_release() {
    assert_eq!(item_quota_class(SANITIZER_ITEM), QuotaClass::DeviceRoomOnly);
    assert_eq!(item_quota_class(0), QuotaClass::ProcessQuota);

    let mut m = claimed();
    assert_eq!(m.quota(1, 0).storages, 0);
    assert_eq!(m.device(0).storages, Some(0));

    let storages = put_shared(&mut m, 0..1, 128);
    let s0 = storages[0];
    assert_eq!(m.quota(1, 0).storages, 128);
    assert_eq!(m.device(0).storages, Some(128));

    // Releasing the last storage for `(1, 0)` drops both deployment and device storage bytes to 0.
    m.take(Input::Unretain {
        proc_id: 10,
        keys: vec![key(0)],
        at: vec![0],
    });
    assert_eq!(
        outputs(&mut m),
        vec![
            Output::Done(Done::Retained { released: 1 }),
            Output::Release(Release { storages: vec![s0] }),
        ]
    );
    assert_eq!(m.quota(1, 0).storages, 0);
    assert_eq!(m.device(0).storages, Some(0));
    assert!(m.image().storages.is_empty());
}

#[test]
fn release_write_noop_leaves_changed_clean() {
    let mut m = claimed();
    let _ = put_shared(&mut m, 0..2, 64);
    m.track_changes();
    let _ = m.take_changed();

    // Proc 10 is not writing any tensor: `ReleaseWrite` must be a clean no-op with empty `changed`.
    m.take(Input::ReleaseWrite {
        proc_id: 10,
        keys: vec![key(0), key(1)],
    });
    assert_eq!(outputs(&mut m), vec![Output::Done(Done::Released)]);
    assert!(m.take_changed().is_empty());
}

#[test]
fn refused_reserve_leaves_state_unchanged() {
    let mut m = claimed();
    m.take(Input::Calibrate { gpu: 0, bytes: 100 });
    outputs(&mut m);
    m.take(Input::SetOutsideLimit {
        deployment: 1,
        gpu: 0,
        bytes: 40,
    });
    outputs(&mut m);
    m.take(Input::Reserve {
        proc_id: 10,
        gpu: 0,
        limit: Some(60),
        items: vec![(0, 30), (SANITIZER_ITEM, 20)],
    });
    assert_eq!(
        outputs(&mut m),
        vec![Output::Done(Done::Reserved {
            gpu: 0,
            deployment: Some(1)
        })]
    );

    // Refused `Reserve` (quota and outside exceeded) leaves image unchanged.
    let before = m.image();
    m.take(Input::Reserve {
        proc_id: 10,
        gpu: 0,
        limit: Some(60),
        items: vec![(0, 61)],
    });
    assert_eq!(
        outputs(&mut m),
        vec![Output::Refused {
            reason: Refusal::QuotaExceeded
        }]
    );
    assert_eq!(m.image(), before);

    m.take(Input::Reserve {
        proc_id: 10,
        gpu: 0,
        limit: None,
        items: vec![(SANITIZER_ITEM, 41)],
    });
    assert_eq!(
        outputs(&mut m),
        vec![Output::Refused {
            reason: Refusal::OutsideExceeded
        }]
    );
    assert_eq!(m.image(), before);
}

#[test]
fn offload_scans_only_target_epoch_bucket_in_multi_epoch_retained_table() {
    let mut m = claimed();
    let s_e1 = put_shared(&mut m, 0..1, 64)[0];

    // Claim epoch 2 alongside epoch 1, launch proc 20, and put a distinct tensor for epoch 2.
    m.take(Input::Claim {
        head: 1,
        claimant: 0,
        scopes: vec![1],
        epoch: 2,
        retire: vec![],
        secret: SECRET,
    });
    assert!(matches!(
        outputs(&mut m)[..],
        [Output::Done(Done::Claimed { deployment: 1, .. })]
    ));
    m.take(Input::LaunchProc {
        proc_id: 20,
        identity: ProcIdentity {
            deployment: 1,
            scope: 1,
            generation: 2,
        },
        epoch: 2,
        token: Some(SECRET),
    });
    m.take(Input::ConnectProc { proc_id: 20 });
    outputs(&mut m);
    let s_e2 = allocate(&mut m, 20, 0, 64, 64).expect("granted");
    m.take(Input::Put {
        proc_id: 20,
        storages: Vec::new(),
        tensors: vec![put(key(1), TensorAccess::Shared, s_e2, 0, 64)],
    });
    assert_eq!(outputs(&mut m), vec![Output::Done(Done::Put)]);

    // Offload epoch 1 to HOST: only epoch 1's tensor key(0) moves; epoch 2's key(1) stays on GPU 0.
    m.take(Input::Offload {
        head: 1,
        epoch: 1,
        host: HOST,
        tag: 5,
    });
    let out = outputs(&mut m);
    assert_eq!(out.len(), 1);
    let Output::Move(mv) = &out[0] else {
        panic!("expected Output::Move, got {out:?}");
    };
    assert_eq!(
        (mv.source(), mv.location(), mv.bytes(), mv.tag()),
        (s_e1, HOST, 64, 5)
    );
    assert!(m.tensor(key(1), 0).is_some());
}

/// A connected head of the deployment takes the claim over from the head that holds it: it
/// claims further epochs under the same token, keeping the epochs and the processes that state
/// the token, and the head it took the claim from holds nothing of it. A head of no claim, or one
/// not connected, takes nothing over.
#[test]
fn a_head_takes_the_claim_over_with_its_epochs_and_token() {
    let mut m = DeviceStorage::new(vec![]);
    for head in [1, 2] {
        m.take(Input::HeadConnect {
            head,
            deployment: 1,
        });
    }
    // No claim yet: nothing to take over.
    m.take(Input::HeadMove { from: 1, to: 2 });
    assert_eq!(m.deployment(1).and_then(|d| d.head), None);

    m.take(Input::Claim {
        head: 1,
        claimant: 0,
        scopes: vec![1],
        epoch: 1,
        retire: vec![],
        secret: SECRET,
    });
    let _ = outputs(&mut m);
    let before = m.deployment(1).cloned().expect("the claimed deployment");

    // A head that does not hold the claim moves nothing.
    m.take(Input::HeadMove { from: 2, to: 1 });
    assert_eq!(m.deployment(1), Some(&before));

    m.take(Input::HeadMove { from: 1, to: 2 });
    assert_eq!(outputs(&mut m), vec![]);
    let after = m.deployment(1).cloned().expect("the claimed deployment");
    assert_eq!(after.head, Some(2));
    assert_eq!(
        (after.claim, after.secret, &after.epochs),
        (before.claim, before.secret, &before.epochs)
    );

    // The new head claims a further epoch under the same claim: no fence, the same token.
    m.take(Input::Claim {
        head: 2,
        claimant: 0,
        scopes: vec![1],
        epoch: 2,
        retire: vec![],
        secret: SECRET + 1,
    });
    let claimed = m.deployment(1).cloned().expect("the claimed deployment");
    assert_eq!(
        (claimed.claim, claimed.secret),
        (before.claim, before.secret)
    );
    assert!(claimed.epochs.contains(&1) && claimed.epochs.contains(&2));

    // The head the claim left closes: the deployment keeps its head.
    m.take(Input::HeadDisconnect { head: 1 });
    assert_eq!(m.deployment(1).and_then(|d| d.head), Some(2));
}
