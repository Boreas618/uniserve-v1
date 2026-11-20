//! The acceptance of a speculative verification as one Triton program (`accept.py`): a
//! deployment that registers it covers the base's acceptance (`uniserve::speculative::Accept`),
//! which the base calls once a verification chose its tokens. An update that changes it is
//! compared with the kernel it replaces on a verification's inputs while it prepares, so a
//! kernel that accepts other drafts than the verification found is refused there.

use uniserve::compute::{self, Arg, Constant, File, Grid, Source, Value};
use uniserve::kernel::Kernel;
use uniserve::speculative::{Accept, AcceptArgs};
use uniserve::tensor::DType;
use uniserve::{Error, Result, register};

/// The kernel's source: the Triton function `accept` of the module `accept`.
const SOURCE: Source = Source::Triton {
    files: &[File {
        path: "accept.py",
        text: include_str!("accept.py"),
    }],
    module: "accept",
    kernel: "accept",
};

/// The acceptance, one program a request.
pub struct TritonAccept;

/// Registers [`TritonAccept`] for every verification's acceptance.
pub fn register() {
    register::kernel::<Accept>("", TritonAccept);
}

/// A pointer to U32 elements: every operand of the acceptance is a column the base allocated.
const U32: Value = Value::Type {
    name: "*u32",
    aligned: true,
};

impl Kernel<Accept> for TritonAccept {
    fn launch(&self, arguments: AcceptArgs<'_>) -> Result<()> {
        let AcceptArgs {
            chosen,
            drafts,
            windows,
            firsts,
            agreed,
            last,
        } = arguments;

        let rows = firsts.len();
        let width = windows.width();
        let types = [
            chosen.dtype(),
            drafts.dtype(),
            windows.dtype(),
            firsts.dtype(),
            agreed.dtype(),
            last.dtype(),
        ];
        if types.iter().any(|dtype| *dtype != DType::U32)
            || windows.len() != rows
            || agreed.len() != rows
            || last.len() != rows
            || drafts.len() != chosen.len()
        {
            return Err(Error::new(format!(
                "accept takes U32 columns of [T] chosen and drafts, [R, D + 1] windows and [R] \
                 firsts, agreed and last, not {:?}, {:?}, {:?}, {:?}, {:?} and {:?}",
                chosen.shape(),
                drafts.shape(),
                windows.shape(),
                firsts.shape(),
                agreed.shape(),
                last.shape()
            )));
        }
        if rows == 0 {
            return Ok(());
        }

        let constants: [Constant; 10] = [
            ("chosen_ptr", U32),
            ("drafts_ptr", U32),
            ("windows_ptr", U32),
            ("firsts_ptr", U32),
            ("agreed_ptr", U32),
            ("last_ptr", U32),
            (
                "rows",
                Value::Type {
                    name: "i64",
                    aligned: false,
                },
            ),
            ("WIDTH", Value::from(width)),
            ("BLOCK", Value::from(width.next_power_of_two().max(2))),
            ("num_warps", Value::Integer(1)),
        ];
        let module = compute::module(SOURCE, &constants)?;

        compute::launch(
            &module,
            Grid::linear(rows),
            &mut [
                Arg::Read(chosen),
                Arg::Read(drafts),
                Arg::Read(windows),
                Arg::Read(firsts),
                Arg::Write(agreed),
                Arg::Write(last),
                Arg::Integer(rows),
            ],
        )
    }
}
