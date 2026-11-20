//! User-space speculative acceptance kernel (`Kernel<Accept>`).
//!
//! Supports both exact lossless verification (`SYNTHETIC_ACCEPT = false`, matching
//! `packages/accept`) and deterministic minimum-variance synthetic acceptance
//! (`SYNTHETIC_ACCEPT = true`, matching DeepInfer `nextn=3, a=0.75 -> tau=3.25` and
//! vLLM `SpeculativeConfig._acceptance_length_to_rates(3.25, 3) = [1.0, 1.0, 0.25]`).
//! Toggling between lossless and synthetic modes is a zero-downtime hot update.

use uniserve::compute::{self, Arg, Constant, File, Grid, Source, Value};
use uniserve::kernel::Kernel;
use uniserve::speculative::{Accept, AcceptArgs};
use uniserve::tensor::DType;
use uniserve::{Error, Result, register};

/// When `true`, enforce synthetic mean acceptance length `SYNTHETIC_TAU` (3.25 for `nextn=3`,
/// unconditional rates `[1.0, 1.0, 0.25]`). When `false`, perform exact lossless verification.
pub const SYNTHETIC_ACCEPT: bool = true;

/// Target mean committed tokens per verification step (`1 + nextn * a = 1 + 3 * 0.75 = 3.25`).
/// Minimum-variance schedule: accept `floor(tau - 1) = 2` drafts unconditionally, plus the next
/// draft with probability `frac(tau - 1) = 0.25` (16384 / 65536).
pub const SYNTHETIC_BASE_ACCEPTED: usize = 2;
pub const SYNTHETIC_EXTRA_PROB_U16: usize = 16384; // 0.25 * 65536

const SOURCE: Source = Source::Triton {
    files: &[File {
        path: "dsv41_accept.py",
        text: include_str!("deepseek_v41.py"),
    }],
    module: "dsv41_accept",
    kernel: "dsv41_accept",
};

const U32: Value = Value::Type {
    name: "*u32",
    aligned: true,
};

pub struct Dsv41Accept;

pub fn register() {
    register::kernel::<Accept>("", Dsv41Accept);
}

impl Kernel<Accept> for Dsv41Accept {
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
                "dsv41_accept invalid shapes: {:?}, {:?}, {:?}, {:?}, {:?}, {:?}",
                chosen.shape(),
                drafts.shape(),
                windows.shape(),
                firsts.shape(),
                agreed.shape(),
                last.shape(),
            )));
        }
        if rows == 0 {
            return Ok(());
        }

        let constants: [Constant; 13] = [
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
            ("SYNTHETIC", Value::Bool(SYNTHETIC_ACCEPT)),
            ("BASE_ACC", Value::from(SYNTHETIC_BASE_ACCEPTED)),
            ("EXTRA_PROB_U16", Value::from(SYNTHETIC_EXTRA_PROB_U16)),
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
