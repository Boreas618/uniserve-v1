use super::*;
use crate::harness;
use crate::machine::drain;

#[test]
fn executor_stamps_max_across_ranks_and_advances_completed_word_by_min() {
    let mut exec = Executor::new(2);
    exec.take(ExecutorInput::Map {
        position: 0,
        unit: 7,
    });
    exec.take(ExecutorInput::HandBatch);
    exec.take(ExecutorInput::Release {
        position: 0,
        unit: 7,
    });
    // Rank 0 applies map, batch 1, stamp (stamp=1).
    for _ in 0..3 {
        exec.take(ExecutorInput::RankStep { rank: 0 });
    }
    assert!(drain(&mut exec).is_empty());
    // Rank 1 applies map, batch 1, stamp (stamp=1) -> submits stamped release with stamp 1.
    for _ in 0..3 {
        exec.take(ExecutorInput::RankStep { rank: 1 });
    }
    assert_eq!(
        drain(&mut exec),
        vec![ExecutorOutput::SubmitStamped {
            id: 1,
            position: 0,
            unit: 7,
            stamp: 1,
        }]
    );
    // Only rank 0 finishes -> completed word stays 0.
    exec.take(ExecutorInput::DeviceEnd { rank: 0 });
    exec.take(ExecutorInput::ReportEnded { rank: 0 });
    assert!(drain(&mut exec).is_empty());
    assert_eq!(exec.completed_word(), 0);
    // Rank 1 finishes -> completed word rises to 1.
    exec.take(ExecutorInput::DeviceEnd { rank: 1 });
    exec.take(ExecutorInput::ReportEnded { rank: 1 });
    assert_eq!(
        drain(&mut exec),
        vec![ExecutorOutput::WordAdvanced { word: 1 }]
    );
    assert_eq!(exec.completed_word(), 1);
    assert!(exec.check().is_ok());

    // Exhaustive small enumeration via shared harness.
    let mut start = Executor::new(2);
    start.take(ExecutorInput::Map {
        position: 0,
        unit: 1,
    });
    start.take(ExecutorInput::HandBatch);
    start.take(ExecutorInput::Release {
        position: 0,
        unit: 1,
    });
    let alphabet = vec![
        ExecutorInput::RankStep { rank: 0 },
        ExecutorInput::RankStep { rank: 1 },
        ExecutorInput::DeviceEnd { rank: 0 },
        ExecutorInput::DeviceEnd { rank: 1 },
        ExecutorInput::ReportEnded { rank: 0 },
        ExecutorInput::ReportEnded { rank: 1 },
    ];
    let report = harness::enumerate(
        start,
        6,
        Clone::clone,
        |s, _| s.clone(),
        |s| {
            format!(
                "{}|{:?}|{:?}|{:?}",
                s.word,
                s.ranks.iter().map(|r| r.at).collect::<Vec<_>>(),
                s.ranks.iter().map(|r| r.done).collect::<Vec<_>>(),
                s.ranks.iter().map(|r| r.ended).collect::<Vec<_>>()
            )
        },
        |_| alphabet.clone(),
        Executor::check,
        |_| {},
    )
    .unwrap();
    assert!(report.states > 10 && report.transitions > 60);
}
