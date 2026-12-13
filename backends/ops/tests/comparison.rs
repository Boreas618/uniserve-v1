//! An update's per-operator comparison of a call that writes part of a tensor, on a GPU: the call
//! is compared on the spans its arguments name and on nothing else, a wrong value in one of them
//! is caught, and the reference finds the tensor as the call found it.
//!
//! cargo test -p ops --test comparison

#![cfg(test)]

use std::sync::{Arc, Mutex};

use ops::{Argument, Comparison, Context, Generation, Operand, Packages, Span};
use platform::Background;
use platform::{DeviceAllocation, DeviceId, Lease, Stream};
use tensor::DType;

/// The tensor the call writes part of: six rows of four FP32 elements.
const ROWS: usize = 6;
const WIDTH: usize = 4;
const ROW_BYTES: u64 = (WIDTH * 4) as u64;

/// The rows the call's arguments name.
const WRITTEN: [usize; 2] = [1, 3];

/// The function the update changed.
const KEY: &str = "move_rows";

/// The serving side's `difference` kernel, computed on the host over the pair's elements read
/// from the device: the largest `|candidate − reference|` and the reference's largest magnitude,
/// written to the pair's FP32 `[2]` output.
struct HostDifference(Stream);

impl Packages for HostDifference {
    fn launch(
        &self,
        key: &str,
        arguments: &[Argument<'_>],
        _: Option<&dyn ops::Extents>,
    ) -> ops::Result<String> {
        assert_eq!(key.split('/').next(), Some("difference"));
        let [
            Argument::Read(reference),
            Argument::Read(candidate),
            Argument::Write(out),
        ] = arguments
        else {
            panic!("difference takes a reference, a candidate and an output");
        };
        let (reference, candidate) = (read(reference, &self.0), read(candidate, &self.0));
        let largest = reference
            .iter()
            .zip(&candidate)
            .map(|(reference, candidate)| (candidate - reference).abs())
            .fold(0.0_f32, f32::max);
        let peak = reference
            .iter()
            .map(|value| value.abs())
            .fold(0.0, f32::max);
        let bytes: Vec<u8> = [largest, peak]
            .iter()
            .flat_map(|value| value.to_ne_bytes())
            .collect();
        platform::copy_from_host_reserved(&lease(out), &bytes, &self.0)
            .unwrap()
            .wait()
            .unwrap();
        Ok("difference".to_owned())
    }
}

fn lease(operand: &Operand) -> Lease {
    let bytes = operand.byte_len().unwrap();
    operand
        .lease()
        .unwrap()
        .narrow(operand.address(), bytes)
        .unwrap()
}

/// The elements of `operand`, read through the page-locked staging the test reserved: what a
/// kernel's host emulation reads, on the thread that runs the forward.
fn read(operand: &Operand, stream: &Stream) -> Vec<f32> {
    let mut bytes = vec![0_u8; operand.byte_len().unwrap() as usize];
    platform::copy_to_host_reserved(&mut bytes, &lease(operand), stream).unwrap();
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|word| f32::from_ne_bytes(*word))
        .collect()
}

fn write_rows(
    background: &Background,
    tensor: &Operand,
    rows: &[(usize, [f32; WIDTH])],
    stream: &Stream,
) {
    let whole = lease(tensor);
    for (row, values) in rows {
        let bytes: Vec<u8> = values
            .iter()
            .flat_map(|value| value.to_ne_bytes())
            .collect();
        let at = whole.slice(*row as u64 * ROW_BYTES, ROW_BYTES).unwrap();
        platform::copy_from_host(background, &at, &bytes, stream)
            .unwrap()
            .wait()
            .unwrap();
    }
}

/// The tensor before the call: row `r` holds `10 r + c` in column `c`.
fn initial() -> Vec<f32> {
    (0..ROWS * WIDTH)
        .map(|index| (index / WIDTH * 10 + index % WIDTH) as f32)
        .collect()
}

/// What a correct call writes into each row it writes.
fn moved(row: usize) -> [f32; WIDTH] {
    [100.0 + row as f32, 1.0, 2.0, 3.0]
}

/// One compared call over the rows [`WRITTEN`] names: the candidate writes `candidate`'s rows and
/// the reference writes the correct rows and also scribbles over row 5, which the call's
/// arguments do not name. Returns what the diagnostic forward compared, and the tensor as the
/// reference found it.
fn compared(
    background: &Background,
    candidate: &[(usize, [f32; WIDTH])],
) -> (ops::Compared, Vec<f32>) {
    let id = DeviceId(0);
    let stream = Stream::with_least_priority(id).unwrap();
    let scratch = Arc::new(DeviceAllocation::linear(background, id, 1 << 20).unwrap());
    let context = Context::new(
        0,
        stream.clone(),
        Arc::new(Generation::new(1)),
        scratch.lease(),
    );
    let _guard = context.enter();

    let memory = Arc::new(DeviceAllocation::linear(background, id, ROWS * WIDTH * 4).unwrap());
    let tensor =
        Operand::leased(&memory.lease(), DType::F32, &[ROWS as u64, WIDTH as u64]).unwrap();
    let rows: Vec<(usize, [f32; WIDTH])> = (0..ROWS)
        .map(|row| {
            (
                row,
                std::array::from_fn(|column| initial()[row * WIDTH + column]),
            )
        })
        .collect();
    write_rows(background, &tensor, &rows, &stream);

    let region = Arc::new(DeviceAllocation::linear(background, id, 1 << 20).unwrap());
    // The diagnostic forward reads at most the comparison's region and the tensor back to the
    // host, through staging reserved before it runs.
    let reserved =
        platform::reserve_pinned(background, id, region.len() + ROWS * WIDTH * 4).unwrap();
    let _staging = reserved.enter();
    let comparison = Mutex::new(Comparison::new(region.lease()));
    let judge = Arc::new(HostDifference(stream.clone()));
    ops::comparison::lock(&comparison).begin(
        vec![KEY.to_owned()],
        Arc::new(Generation::new(0)),
        judge,
    );

    let spans: Vec<Span> = WRITTEN
        .iter()
        .map(|&row| Span {
            at: row as u64 * ROW_BYTES,
            bytes: ROW_BYTES,
        })
        .collect();
    let lent = ops::comparison::lock(&comparison)
        .lend(
            std::slice::from_ref(&tensor),
            &[Some(spans)],
            &[true],
            &stream,
        )
        .unwrap();
    assert_eq!(
        lent[0].address(),
        tensor.address(),
        "a tensor written in part is written in place"
    );

    write_rows(background, &tensor, candidate, &stream);
    ops::comparison::lock(&comparison)
        .candidate(std::slice::from_ref(&tensor), &stream)
        .unwrap();
    let found = read(&tensor, &stream);

    let reference: Vec<(usize, [f32; WIDTH])> = WRITTEN
        .iter()
        .map(|&row| (row, moved(row)))
        .chain([(5, [-1.0e6; WIDTH])])
        .collect();
    write_rows(background, &tensor, &reference, &stream);
    ops::comparison::compare(&comparison, KEY, "kept", &[tensor], &stream).unwrap();
    let compared = ops::comparison::lock(&comparison).finish(&stream).unwrap();
    (compared, found)
}

fn has_device() -> bool {
    let present = DeviceId::count().unwrap_or(0) > 0;
    if !present {
        eprintln!("skipped: a comparison's copies need a CUDA device");
    }
    present
}

/// A candidate that writes the named rows as the reference does matches it, although the
/// reference also changed a row the call's arguments do not name: only the named rows are
/// compared. The reference finds the tensor as the call found it.
#[test]
fn a_call_that_writes_some_rows_is_compared_on_those_rows_alone() {
    platform::background::run(platform::Admission::Immediate, |background| {
        if !has_device() {
            return;
        }
        let candidate: Vec<_> = WRITTEN.iter().map(|&row| (row, moved(row))).collect();
        let (compared, found) = compared(background, &candidate);

        assert_eq!(found, initial());
        assert_eq!(compared.calls, 1);
        assert_eq!(compared.largest, 0.0);
        assert_eq!(compared.worst.as_deref(), Some(KEY));
    })
}

/// A candidate that writes one wrong value in one of the named rows differs by that value,
/// relative to the reference's largest magnitude among the named rows.
#[test]
fn a_wrong_value_in_a_written_row_is_caught() {
    platform::background::run(platform::Admission::Immediate, |background| {
        if !has_device() {
            return;
        }
        let mut wrong = moved(3);
        wrong[2] += 7.0;
        let (compared, found) = compared(background, &[(1, moved(1)), (3, wrong)]);

        assert_eq!(found, initial());
        assert_eq!(compared.calls, 1);
        assert_eq!(compared.worst.as_deref(), Some(KEY));
        // The reference's largest magnitude among rows 1 and 3 is 103.
        assert!(
            (compared.largest - 7.0 / 103.0).abs() < 1e-6,
            "{compared:?}"
        );
    })
}
