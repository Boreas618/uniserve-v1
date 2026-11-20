//! Built-in speculative decoding acceptance (`Accept`) compiled into `uniserve-builtins`.

use uniserve::compute::{Arg, Constant, File, Grid, Source, Value};
use uniserve::kernel::Kernel;
use uniserve::speculative::{Accept, AcceptArgs};
use uniserve::tensor::DType;
use uniserve::{Error, Result, compute, register};

use crate::triton::{I64_ARG, U32_PTR};

const ACCEPT_SOURCE: Source = Source::Triton {
    files: &[File {
        path: "accept.py",
        text: include_str!("../../../packages/accept/src/accept.py"),
    }],
    module: "accept",
    kernel: "accept",
};

struct BuiltinAccept;

impl Kernel<Accept> for BuiltinAccept {
    fn launch(&self, a: AcceptArgs<'_>) -> Result<()> {
        let rows = a.firsts.len();
        let width = a.windows.width();
        let types = [
            a.chosen.dtype(),
            a.drafts.dtype(),
            a.windows.dtype(),
            a.firsts.dtype(),
            a.agreed.dtype(),
            a.last.dtype(),
        ];
        if types.iter().any(|dtype| *dtype != DType::U32)
            || a.windows.len() != rows
            || a.agreed.len() != rows
            || a.last.len() != rows
            || a.drafts.len() != a.chosen.len()
        {
            return Err(Error::new(format!(
                "accept expects U32 columns of [T] chosen/drafts, [R, W] windows and [R] firsts/agreed/last, got {:?}, {:?}, {:?}, {:?}, {:?}, {:?}",
                a.chosen.shape(),
                a.drafts.shape(),
                a.windows.shape(),
                a.firsts.shape(),
                a.agreed.shape(),
                a.last.shape(),
            )));
        }
        if rows == 0 {
            return Ok(());
        }
        let constants: [Constant; 10] = [
            ("chosen_ptr", U32_PTR),
            ("drafts_ptr", U32_PTR),
            ("windows_ptr", U32_PTR),
            ("firsts_ptr", U32_PTR),
            ("agreed_ptr", U32_PTR),
            ("last_ptr", U32_PTR),
            ("rows", I64_ARG),
            ("WIDTH", Value::from(width)),
            ("BLOCK", Value::from(width.next_power_of_two().max(2))),
            ("num_warps", Value::Integer(1)),
        ];
        let program = compute::module(ACCEPT_SOURCE, &constants)?;
        compute::launch(
            &program,
            Grid::linear(rows),
            &mut [
                Arg::Read(a.chosen),
                Arg::Read(a.drafts),
                Arg::Read(a.windows),
                Arg::Read(a.firsts),
                Arg::Write(a.agreed),
                Arg::Write(a.last),
                Arg::Integer(rows),
            ],
        )
    }
}

pub(crate) fn register() {
    register::kernel::<Accept>("", BuiltinAccept);
}
