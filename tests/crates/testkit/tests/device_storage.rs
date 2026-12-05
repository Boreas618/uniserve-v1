//! The device storage ledger's cost as the Storage Server pays it: each tensor allocated, put
//! and mapped visits only what it changes, so the time per tensor stays flat as the ledger
//! grows. The ledger reads no clock itself; the test times it from outside.

use std::time::{Duration, Instant};

use hlse_core::Key;
use hlse_core::Machine as _;
use hlse_core::device_storage::{
    DeviceStorage, Done, GetMode, Input, LocationId, Output, ProcIdentity, Put, TensorAccess,
};
use hlse_core::machine;

/// The token of deployment 1's claim.
const SECRET: u128 = 0x5ec7e7;

fn key(i: u64) -> Key {
    let mut bytes = [0u8; 32];
    bytes[..8].copy_from_slice(&i.to_le_bytes());
    Key(bytes)
}

/// A ledger over GPUs 0 and 1 where head 1 claimed deployment 1 for epoch 1 (scope 1), and
/// process 10 connected under the claim.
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
        machine::drain(&mut m)[..],
        [Output::Done(Done::Claimed { deployment: 1, .. })]
    ));
    m.take(Input::LaunchProc {
        proc_id: 10,
        identity: ProcIdentity {
            deployment: 1,
            scope: 1,
            generation: 1,
        },
        epoch: 1,
        token: Some(SECRET),
    });
    m.take(Input::ConnectProc { proc_id: 10 });
    assert_eq!(machine::drain(&mut m), vec![]);
    m
}

/// Allocates, puts and maps `n` tensors, one per storage, and returns the time it took.
fn run_tensors(n: u64) -> Duration {
    let mut m = claimed();
    let start = Instant::now();
    for i in 0..n {
        m.take(Input::Allocate {
            proc_id: 10,
            location: (i % 2) as LocationId,
            bytes: 4096,
            tag: i,
        });
        let Some(Output::Allocate(allocation)) = m.next() else {
            panic!("an allocation")
        };
        let storage = allocation.storage();
        m.take(allocation.done(4096));
        let Some(Output::Granting(_)) = m.next() else {
            panic!("a grant")
        };
        m.take(Input::Put {
            proc_id: 10,
            tensors: vec![Put {
                key: key(i),
                access: TensorAccess::Shared,
                storage,
                offset: 0,
                len: 4096,
                meta: Vec::new(),
            }],
            storages: Vec::new(),
        });
        let Some(Output::Done(Done::Put)) = m.next() else {
            panic!("a put")
        };
        m.take(Input::Get {
            proc_id: 10,
            keys: vec![key(i)],
            at: vec![],
            mode: GetMode::Read,
        });
        let Some(Output::Grant(_)) = m.next() else {
            panic!("a mapping")
        };
    }
    let elapsed = start.elapsed();
    assert_eq!(m.quota(1, 0).storages + m.quota(1, 1).storages, n * 4096);
    elapsed
}

/// 10⁴ tensors take less than a second in an optimized build (the replaced representation took
/// 1.32 s for 2,000 puts); the sizes are printed for the record.
#[test]
fn allocations_puts_and_gets_scale_linearly() {
    let sizes: &[u64] = if cfg!(debug_assertions) {
        &[1_000, 10_000]
    } else {
        &[1_000, 10_000, 100_000]
    };
    for &n in sizes {
        let elapsed = run_tensors(n);
        println!(
            "{n} tensors allocated, put and mapped in {:.3} s ({:.2} us per tensor)",
            elapsed.as_secs_f64(),
            elapsed.as_secs_f64() * 1e6 / n as f64
        );
        if n == 10_000 && !cfg!(debug_assertions) {
            assert!(
                elapsed < Duration::from_secs(1),
                "10^4 tensors took {elapsed:?}"
            );
        }
    }
}
