use std::collections::{BTreeMap, BTreeSet};

use crate::machine::Machine;
use super::*;
use crate::harness;

#[test]
fn claim_quota_fencing_and_enumeration_preserve_all_invariants() {
    let mut init = DeviceStorage::new([0]);
    init.take(Input::HeadConnect {
        head: 1,
        deployment: 1,
    });
    init.take(Input::Claim {
        head: 1,
        claimant: 0,
        scopes: BTreeSet::from([1]),
        epoch: 1,
        retire: BTreeSet::new(),
    });
    init.take(Input::LaunchProc {
        proc_id: 10,
        identity: ProcIdentity {
            deployment: 1,
            scope: 1,
            generation: 1,
        },
        epoch: 1,
        claim: 1,
    });
    init.take(Input::ConnectProc { proc_id: 10 });
    init.take(Input::Reserve {
        proc_id: 10,
        gpu: 0,
        limit: Some(100),
        items: BTreeMap::from([(1, 20)]),
    });
    while init.next().is_some() {}

    let report = harness::enumerate(
        init,
        4,
        |st| st.clone(),
        |st, _| st.clone(),
        |st| format!("{st:?}"),
        |st| {
            let mut actions = vec![
                Input::Put {
                    proc_id: 10,
                    key: 1,
                    access: TensorAccess::Shared,
                    storage: 1,
                    location: 0,
                    size: 50,
                },
                Input::Put {
                    proc_id: 10,
                    key: 2,
                    access: TensorAccess::Private,
                    storage: 2,
                    location: 0,
                    size: 50,
                },
                Input::Reserve {
                    proc_id: 10,
                    gpu: 0,
                    limit: Some(60),
                    items: BTreeMap::from([(1, 10)]),
                },
                Input::Publish {
                    head: 1,
                    epochs: BTreeSet::from([1]),
                },
                Input::KeepWeights {
                    head: 1,
                    epochs: BTreeSet::from([1]),
                    keep_exclusive: BTreeSet::new(),
                },
                Input::TransferServerReserve {
                    gpu: 0,
                    items: BTreeMap::from([(2, 30)]),
                },
                Input::TransferServerReset,
            ];
            if st.tensor(2, 0).is_some() {
                actions.push(Input::ReleaseWrite {
                    proc_id: 10,
                    keys: BTreeSet::from([2]),
                });
            }
            actions
        },
        |st| st.check().map_err(str::to_owned),
        |_| {},
    )
    .expect("all enumerated DeviceStorage states satisfy D1-D4");
    assert!(report.states > 10);
    assert!(report.transitions > 30);
}
