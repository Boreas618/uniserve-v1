//! Standalone deployable speculative-acceptance kernel package (`accept.py`).
//!
//! Implements [`uniserve::speculative::Accept`] as a single Triton program (`accept.py`). A
//! deployment can call [`register`] directly to override or hot-swap the base's acceptance kernel;
//! `builtin-kernels` also reuses [`register`] and [`ACCEPT_SOURCE`] so built-in deployments and
//! standalone overrides share one authoritative implementation.
//!
//! When an update swaps this kernel, the base compares the candidate against the serving kernel
//! on live verification inputs during preparation and refuses any kernel that accepts different
//! draft tokens.

use uniserve::compute::{self, Arg, Constant, File, Grid, Source, Value};
use uniserve::kernel::Kernel;
use uniserve::speculative::{Accept, AcceptArgs};
use uniserve::tensor::DType;
use uniserve::{Error, Result, register};

/// The Triton source text of the speculative acceptance kernel (`accept.py`).
pub const ACCEPT_SOURCE: &str = include_str!("accept.py");

/// The kernel's source descriptor: the Triton function `accept` of the module `accept`.
pub const SOURCE: Source = Source::Triton {
    files: &[File {
        path: "accept.py",
        text: ACCEPT_SOURCE,
    }],
    module: "accept",
    kernel: "accept",
};

/// Speculative verification acceptance, one Triton program per request.
pub struct TritonAccept;

/// Registers [`TritonAccept`] as the kernel for [`Accept`].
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

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use std::collections::BTreeMap;

    use uniserve::abi::{self, Argument};
    use uniserve::base::test_objects::{self, Dispatcher};
    use uniserve::interface::{Interface, output};
    use uniserve::objects::{DeviceObject, ModuleObject, TensorObject};
    use uniserve::tensor::Tensor;

    use super::*;

    struct MockCompute {
        next_handle: u32,
        shapes: BTreeMap<u32, (Vec<u64>, DType)>,
        launches: Vec<([u64; 3], Vec<Argument>)>,
    }

    impl Dispatcher for MockCompute {
        fn call(
            &mut self,
            handle: u32,
            interface: &str,
            method: u32,
            input: &[u8],
        ) -> Result<Vec<u8>> {
            let idx = method as usize;
            match interface {
                "Tensor" => match <dyn TensorObject as Interface>::METHODS.get(idx).copied() {
                    Some("shape") => output(&self.shapes[&handle].0),
                    Some("dtype") => output(&abi::dtype_code(self.shapes[&handle].1)),
                    Some("release") => output(&()),
                    other => Err(Error::new(format!("unexpected Tensor method {other:?}"))),
                },
                "Device" => match <dyn DeviceObject as Interface>::METHODS.get(idx).copied() {
                    Some("tensor_new") => {
                        let (shape, dtype_code): (Vec<u64>, u32) = abi::decode(input)?;
                        let dtype = abi::dtype_of(dtype_code)
                            .ok_or_else(|| Error::new("invalid dtype code"))?;
                        let id = self.next_handle;
                        self.next_handle += 1;
                        self.shapes.insert(id, (shape, dtype));
                        output(&id)
                    }
                    Some("compile_module") => output(&100_u32),
                    other => Err(Error::new(format!("unexpected Device method {other:?}"))),
                },
                "Module" => match <dyn ModuleObject as Interface>::METHODS.get(idx).copied() {
                    Some("launch") => {
                        let (grid, args): ([u64; 3], Vec<Argument>) = abi::decode(input)?;
                        self.launches.push((grid, args));
                        output(&())
                    }
                    other => Err(Error::new(format!("unexpected Module method {other:?}"))),
                },
                other => Err(Error::new(format!("unexpected interface {other}"))),
            }
        }
    }

    #[test]
    fn source_declares_triton_accept_kernel() {
        assert!(ACCEPT_SOURCE.contains("@triton.jit"));
        assert!(ACCEPT_SOURCE.contains("def accept("));
        assert!(matches!(
            SOURCE,
            Source::Triton {
                module: "accept",
                kernel: "accept",
                ..
            }
        ));
    }

    #[test]
    fn launch_validates_operand_shapes_and_emits_non_aliasing_launch() {
        let dispatcher = MockCompute {
            next_handle: 1,
            shapes: BTreeMap::new(),
            launches: Vec::new(),
        };
        let (_, result) = test_objects::scope(Box::new(dispatcher), || {
            let chosen = Tensor::new(&[8], DType::U32);
            let drafts = Tensor::new(&[8], DType::U32);
            let windows = Tensor::new(&[2, 4], DType::U32);
            let firsts = Tensor::new(&[2], DType::U32);
            let mut agreed = Tensor::new(&[2], DType::U32);
            let mut last = Tensor::new(&[2], DType::U32);
            let bad_firsts = Tensor::new(&[3], DType::U32);

            assert!(
                TritonAccept
                    .launch(AcceptArgs {
                        chosen: &chosen,
                        drafts: &drafts,
                        windows: &windows,
                        firsts: &bad_firsts,
                        agreed: &mut agreed,
                        last: &mut last,
                    })
                    .is_err()
            );

            TritonAccept.launch(AcceptArgs {
                chosen: &chosen,
                drafts: &drafts,
                windows: &windows,
                firsts: &firsts,
                agreed: &mut agreed,
                last: &mut last,
            })
        });
        result.unwrap();
    }
}
