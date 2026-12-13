//! The buffer pool's trace: a server whose
//! pools are watched records every input its buffer pool acts on and every
//! completion it produces, and a new pool driven by the recorded inputs
//! produces the same completions.

use ::storage::Claimant;
use ::storage::runtime::{Completion, RequestId};
use storage_server::buffer_pool::replay::replay;
use storage_server::buffer_pool::trace::{files, node_directory};

use crate::handoff::device::import_on_one_host;
use crate::server::{Running, claimed, engine_head};
use crate::sessions::{grow_into_segments, layout, serve_a_session};
use crate::transfer::{Gpus, serving_configured};

/// The integration test of the buffer pool's sessions, recorded, replays with every completion
/// equal, and the replay catches a completion altered in the run's records.
#[test]
fn a_recorded_run_replays_with_every_completion_equal_and_an_altered_one_is_caught() {
    let directory = tempfile::tempdir().unwrap();
    let trace = directory.path().to_owned();
    {
        let recorded = trace.clone();
        let server = Running::configured(move |server| server.watch_pools(Some(recorded)));
        serve_a_session(&server);
    }
    let (inputs, completions) = files(&node_directory(&trace, crate::server::NODE), "model");

    // Every request the scenario submitted on its two schedulers' queue pairs is an input of the
    // trace: seven asked or submitted, one written to the queue pair by hand, and four allocator
    // answers. The prefill allocator answers three: the grow's `allocate`, and the `migrate` each
    // of the prefill group's two batch ends asks. The decode allocator answers the `migrate` the
    // first batch end asks of it too (every ledger takes each group's batch ends); its question
    // stays open, so the second end asks it nothing.
    let (replayed, requests) = replay(&inputs, None).unwrap();
    assert_eq!(requests, 12, "{replayed} inputs replayed");

    // The first scheduler's first response, its owner's slot row, altered.
    let record = |slot| {
        let mut record = Vec::new();
        Completion::Attached { slot }.encode(RequestId(1), &mut record);
        record
    };
    let (ran, altered) = (record(1), record(2));
    let mut bytes = std::fs::read(&completions).unwrap();
    let at = bytes
        .windows(ran.len())
        .position(|window| window == ran)
        .unwrap();
    bytes[at..at + ran.len()].copy_from_slice(&altered);
    std::fs::write(&completions, bytes).unwrap();

    let difference = replay(&inputs, None).unwrap_err();
    assert!(
        difference.contains("the run completed Attached { slot: 2 }")
            && difference.contains("the replay Attached { slot: 1 }"),
        "{difference}"
    );
}

/// A recorded run whose heads' grants and withdrawals the pool refused in part
/// replays with every response equal, the region condition holding after every
/// input; a refused withdrawal recorded as admitted is caught.
#[test]
fn a_run_with_refused_withdrawals_replays_with_every_response_equal() {
    let directory = tempfile::tempdir().unwrap();
    let trace = directory.path().to_owned();
    {
        let recorded = trace.clone();
        let server = Running::configured(move |server| server.watch_pools(Some(recorded)));
        grow_into_segments(&server);
    }
    let (inputs, _) = files(&node_directory(&trace, crate::server::NODE), "model");
    replay(&inputs, None).unwrap();

    // The refused withdrawal's record (kind 42: the segment's epoch and ordinal in twelve bytes,
    // the epoch the withdrawal was made on behalf of as a byte 0 for none or 1 followed by eight
    // bytes, the response as a byte 0 for admitted or 1 followed by the refusal's length in four
    // bytes and its text, and the region's name), its response made an admission.
    let bytes = std::fs::read(&inputs).unwrap();
    let (mut at, mut altered) = (0, None);
    while at < bytes.len() {
        let length = u32::from_le_bytes(bytes[at + 1..at + 5].try_into().unwrap()) as usize;
        let body = &bytes[at + 5..at + 5 + length];
        let response = 12 + if body.get(12) == Some(&1) { 9 } else { 1 };
        if bytes[at] == 42 && body[response] == 1 {
            let text = response + 5;
            let refusal = u32::from_le_bytes(body[response + 1..text].try_into().unwrap()) as usize;
            let mut admitted = body[..response].to_vec();
            admitted.push(0);
            admitted.extend_from_slice(&body[text + refusal..]);
            let mut record = vec![42];
            record.extend_from_slice(&u32::try_from(admitted.len()).unwrap().to_le_bytes());
            record.extend_from_slice(&admitted);
            altered = Some([&bytes[..at], &record[..], &bytes[at + 5 + length..]].concat());
            break;
        }
        at += 5 + length;
    }
    std::fs::write(&inputs, altered.expect("a withdrawal was refused")).unwrap();

    let difference = replay(&inputs, None).unwrap_err();
    assert!(
        difference.contains("withdraw ok=1")
            && difference.contains("the run's pool admitted it, the replay's refused it"),
        "{difference}"
    );
}

/// Engine epochs that each state arenas and slot rows of their own come and go, more of them than
/// a byte numbers spaces: every epoch's session is admitted, and the recorded run replays with the
/// region condition holding after every input. A pool that numbered a new space over a space in
/// use would grant both the same memory, which the replay finds ("bytes are in two places").
#[test]
fn epochs_past_a_byte_of_spaces_replay_with_their_spaces_apart() {
    let directory = tempfile::tempdir().unwrap();
    let trace = directory.path().to_owned();
    {
        let recorded = trace.clone();
        let server = Running::configured(move |server| server.watch_pools(Some(recorded)));
        let (mut daemon, mut claim) = claimed(&server.socket, &[0]);
        // Four device spaces of each epoch's own (its two arenas and two groups' slot rows).
        for epoch in 0..80 {
            // Each epoch's claim retires the epoch before it, as the daemon's update does.
            if epoch > 0 {
                claim = daemon
                    .claim(Claimant::Head, epoch, Vec::new(), vec![epoch - 1])
                    .unwrap();
            }
            let mut engine = engine_head(&server.socket, epoch, claim);
            engine
                .open_pool(layout(epoch))
                .unwrap_or_else(|refusal| panic!("epoch {epoch} is refused: {refusal}"));
            // The epoch's workers stop: its session closes before the next epoch opens.
            engine.close_pool().unwrap();
        }
    }
    let (inputs, _) = files(&node_directory(&trace, crate::server::NODE), "model");
    replay(&inputs, None).unwrap();
}

/// A handoff's lend ends only once the pool took its import's end (the architecture documentation,
/// the prefill hold): the trace states the import's task ended before the lend's end, as the
/// data plane's model steps them, the push's end before the prefill's release.
#[test]
#[ignore = "[hw:gpu4] requires three CUDA devices whose copy engines address each other"]
fn a_handoff_s_lend_ends_after_the_pool_took_its_import_s_end() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let directory = tempfile::tempdir().unwrap();
        let trace = directory.path().to_owned();
        {
            let recorded = trace.clone();
            let server = serving_configured(Gpus::Visible, move |server| {
                server.watch_pools(Some(recorded));
            });
            import_on_one_host(background, &server);
        }
        let (inputs, _) = files(&node_directory(&trace, crate::server::NODE), "model");
        let mut states = Vec::new();
        replay(&inputs, Some(&mut states)).unwrap();
        let states = String::from_utf8(states).unwrap();
        let steps: Vec<&str> = states
            .lines()
            .filter(|line| line.starts_with("step "))
            .collect();
        let ended = steps.iter().position(|line| line.contains(" ended ok=1"));
        let given = steps.iter().position(|line| line.contains(" give-back "));
        assert!(
            matches!((ended, given), (Some(ended), Some(given)) if ended < given),
            "{steps:#?}"
        );
    });
}
