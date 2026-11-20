//! The commit's kernel on the device: one step's rows of every mode leave the slots' state as the
//! CPU's computation of the same commit does, element for element.

// The checks unwrap; clippy's test detection needs the crate to say it is a test crate.
#![cfg(test)]

use crate::support;

use nn::{Device, Tensor};
use ops::commit::COMMIT_FIELDS;

/// The table's fields by row (`proto::module::commit::column`): the slot, the mode, the task, the
/// host cache length, the host logical and sampling positions, the verification's visible length
/// and whether the row counts penalties.
const SLOT: usize = 0;
const MODE: usize = 1;
const TASK: usize = 2;
const CACHE_LENGTH: usize = 3;
const LOGICAL: usize = 4;
const SAMPLING: usize = 5;
const VISIBLE: usize = 6;
const PENALTIES: usize = 7;

/// The modes (`proto::module::commit::mode`).
const DECODE: i32 = 0;
const EXPLICIT: i32 = 1;
const VERIFY: i32 = 2;
const CACHE: i32 = 3;
const COUNT: i32 = 4;

const SLOTS: usize = 8;
const VOCABULARY: usize = 1000;

/// The CPU tensor of `values` in `shape`.
fn host<T: tensor::WithDType>(values: &[T], shape: impl Into<nn::Shape>) -> Tensor {
    Tensor::from_slice(values, shape, &Device::Cpu).unwrap()
}

/// One row of the table: the fields a row does not state are zero.
fn row(slot: i32, mode: i32, task: i32, fields: &[(usize, i32)]) -> [i32; COMMIT_FIELDS] {
    let mut row = [0; COMMIT_FIELDS];
    row[SLOT] = slot;
    row[MODE] = mode;
    row[TASK] = task;
    for &(field, value) in fields {
        row[field] = value;
    }
    row
}

#[test]
fn a_step_of_every_mode_commits_as_the_cpu_does() {
    let Some(mut bench) = support::Bench::open() else {
        return;
    };

    // Rows of every mode, a row counting a verification's accepted draft, a token past the
    // vocabulary, and a padding row, in a table of twelve rows of which the step commits eight.
    let rows = [
        row(0, DECODE, 0, &[(PENALTIES, 1)]),
        row(
            1,
            EXPLICIT,
            1,
            &[
                (CACHE_LENGTH, 40),
                (LOGICAL, 41),
                (SAMPLING, 42),
                (PENALTIES, 1),
            ],
        ),
        row(
            2,
            VERIFY,
            2,
            &[(VISIBLE, 50), (LOGICAL, 51), (SAMPLING, 52), (PENALTIES, 1)],
        ),
        row(2, COUNT, 3, &[(PENALTIES, 1)]),
        row(3, CACHE, -1, &[(CACHE_LENGTH, 60)]),
        row(4, DECODE, 4, &[(PENALTIES, 1)]),
        row(5, DECODE, 5, &[]),
        row(-1, DECODE, -1, &[]),
    ];
    let capacity = 12;
    let mut table = vec![0_i32; COMMIT_FIELDS * capacity];
    for (index, fields) in rows.iter().enumerate() {
        for (field, value) in fields.iter().enumerate() {
            table[field * capacity + index] = *value;
        }
    }
    let tasks = 6;
    let inputs = [
        host(&table, (COMMIT_FIELDS, capacity)),
        host(&[5_u32, 17, 999, 3, 1000, 42], tasks),
        // The flags are I32: a task's flag is its own element, not a byte of another's.
        host(&[1_i32, 1, 1, 1, 1, 0], tasks),
        host(&[1_i32, 1, 1, 1, 0, 1], tasks),
        host(&[1_u8, 0, 1, 1, 1, 0], tasks),
        host(&[0_i32, 0, 3, 0, 0, 0], tasks),
    ];
    let state = || {
        [
            host(&[9_u32; SLOTS], (SLOTS, 1)),
            host(&[0_u8; SLOTS], SLOTS),
            host(&[10_i32, 20, 30, 40, 50, 60, 70, 80], SLOTS),
            host(&[1_i32, 2, 3, 4, 5, 6, 7, 8], SLOTS),
            host(&[10_i32, 20, 30, 40, 50, 60, 70, 80], SLOTS),
            host(&vec![2_i32; SLOTS * VOCABULARY], (SLOTS, VOCABULARY)),
        ]
    };
    let commit = |inputs: &[Tensor], state: &[Tensor]| {
        nn::functional::slot_commit_(
            &inputs[0].narrow(1, 0, rows.len())?,
            &inputs[1],
            &inputs[2],
            &inputs[3],
            &inputs[4],
            &inputs[5],
            &state[0],
            &state[1],
            &state[2],
            &state[3],
            &state[4],
            &state[5],
        )
    };

    let expected = state();
    commit(&inputs, &expected).unwrap();

    let device_inputs: Vec<Tensor> = inputs.iter().map(|input| bench.upload(input)).collect();
    let device_state: Vec<Tensor> = state().iter().map(|tensor| bench.upload(tensor)).collect();
    bench.run(|| commit(&device_inputs, &device_state));

    for (index, name) in [
        "future",
        "predicates",
        "logical",
        "sampling",
        "verified",
        "counts",
    ]
    .into_iter()
    .enumerate()
    {
        let got = bench.download(&device_state[index]);
        assert_eq!(
            support::max_difference(&got, &expected[index]),
            0.0,
            "the slots' {name}"
        );
    }
}
