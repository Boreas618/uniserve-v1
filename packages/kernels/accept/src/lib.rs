//! Standalone deployable speculative-acceptance kernel package (`accept.py`).
//!
//! Implements [`evoserve::progress::Accept`] as a single Triton program (`accept.py`): the
//! standard rule (a draft stands when the target's own sample at its parent equals it) or
//! vLLM 0.34.0's synthetic rule (it stands when its parent's acceptance draw is below its
//! depth's conditional rate), as `rates[0]` states. Works for both chains and trees via
//! `parents` and `offsets`, outputting per-token `commit` flags and `committed` tokens.

use evoserve::compute::{self, Arg, Constant, Grid, Source, Value};
use evoserve::kernel::Kernel;
use evoserve::progress::{Accept, AcceptArgs};
use evoserve::tensor::DType;
use evoserve::{Error, Result, register};

/// The kernel's source descriptor: the Triton function `accept` of the module `accept`, the
/// package's kernel source `accept.py`.
pub const SOURCE: Source = Source::Triton {
    files: &[evoserve::kernel_file!("accept.py", "accept.py")],
    module: "accept",
    kernel: "accept",
};

/// Speculative verification acceptance, one Triton program per request.
pub struct TritonAccept;

/// Registers [`TritonAccept`] as the kernel for [`Accept`].
pub fn register() {
    register::kernel::<Accept>("", TritonAccept);
}

const U32: Value = Value::Type {
    name: "*u32",
    aligned: true,
};

const I32: Value = Value::Type {
    name: "*i32",
    aligned: true,
};

const F32: Value = Value::Type {
    name: "*fp32",
    aligned: true,
};

const I64_ARG: Value = Value::Type {
    name: "i64",
    aligned: false,
};

impl Kernel<Accept> for TritonAccept {
    fn launch(&self, arguments: AcceptArgs<'_>) -> Result<()> {
        let AcceptArgs {
            chosen,
            ids,
            parents,
            offsets,
            rates,
            draws,
            commit,
            committed,
        } = arguments;

        let tokens = chosen.len();
        let rows = offsets.len().saturating_sub(1);
        let rates_len = rates.len();
        if chosen.dtype() != DType::U32
            || ids.dtype() != DType::U32
            || parents.dtype() != DType::I32
            || offsets.dtype() != DType::U32
            || rates.dtype() != DType::F32
            || draws.dtype() != DType::F32
            || commit.dtype() != DType::U32
            || committed.dtype() != DType::U32
            || ids.len() != tokens
            || parents.len() != tokens
            || commit.len() != tokens
            || committed.len() != tokens
            || offsets.len() < 1
            || rates_len == 0
            || draws.shape() != [2, tokens]
        {
            return Err(Error::new(format!(
                "accept expects U32 [T] chosen/ids/commit/committed, I32 [T] parents, U32 [R+1] \
                 offsets, F32 [D] rates and F32 [2, T] draws, got {:?}, {:?}, {:?}, {:?}, {:?}, \
                 {:?}, {:?} and {:?}",
                chosen.shape(),
                ids.shape(),
                parents.shape(),
                offsets.shape(),
                rates.shape(),
                draws.shape(),
                commit.shape(),
                committed.shape()
            )));
        }
        if rows == 0 || tokens == 0 {
            return Ok(());
        }

        let per_row = (tokens / rows).max(rates_len + 1);
        let block = per_row.next_power_of_two().max(2);

        let constants: [Constant; 13] = [
            ("chosen_ptr", U32),
            ("ids_ptr", U32),
            ("parents_ptr", I32),
            ("offsets_ptr", U32),
            ("rates_ptr", F32),
            ("draws_ptr", F32),
            ("commit_ptr", U32),
            ("committed_ptr", U32),
            ("rows", I64_ARG),
            ("tokens", I64_ARG),
            ("RATES_LEN", Value::from(rates_len)),
            ("BLOCK", Value::from(block)),
            ("num_warps", Value::Integer(1)),
        ];
        let module = compute::module(SOURCE, &constants)?;

        compute::launch(
            &module,
            Grid::linear(rows),
            &mut [
                Arg::Read(chosen),
                Arg::Read(ids),
                Arg::Read(parents),
                Arg::Read(offsets),
                Arg::Read(rates),
                Arg::Read(draws),
                Arg::Write(commit),
                Arg::Write(committed),
                Arg::from(rows),
                Arg::from(tokens),
            ],
        )
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use std::collections::BTreeMap;

    use evoserve::abi::{self, Argument};
    use evoserve::base::test_objects::{self, Dispatcher};
    use evoserve::interface::{Interface, output};
    use evoserve::objects::{DeviceObject, ModuleObject, TensorObject};
    use evoserve::tensor::Tensor;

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

        fn startup(&mut self, interface: &str) -> Result<u32> {
            // The device, the one service the kernel reaches, under a number no tensor has.
            match interface {
                "Device" => Ok(u32::MAX),
                other => Err(Error::new(format!("unexpected startup service {other}"))),
            }
        }
    }

    #[test]
    fn source_declares_triton_accept_kernel() {
        let source = std::fs::read_to_string(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/kernels/accept.py"
        ))
        .unwrap();
        assert!(source.contains("@triton.jit"));
        assert!(source.contains("def accept("));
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
    fn launch_validates_operand_shapes_and_emits_launch() {
        let dispatcher = MockCompute {
            next_handle: 1,
            shapes: BTreeMap::new(),
            launches: Vec::new(),
        };
        let (_, result) = test_objects::scope(Box::new(dispatcher), || {
            let chosen = Tensor::new(&[8], DType::U32);
            let ids = Tensor::new(&[8], DType::U32);
            let parents = Tensor::new(&[8], DType::I32);
            let offsets = Tensor::new(&[3], DType::U32);
            let rates = Tensor::new(&[3], DType::F32);
            let draws = Tensor::new(&[2, 8], DType::F32);
            let mut commit = Tensor::new(&[8], DType::U32);
            let mut committed = Tensor::new(&[8], DType::U32);
            let bad_draws = Tensor::new(&[8], DType::F32);
            let bad_parents = Tensor::new(&[7], DType::I32);

            for (parents_t, draws_t) in [(&bad_parents, &draws), (&parents, &bad_draws)] {
                assert!(
                    TritonAccept
                        .launch(AcceptArgs {
                            chosen: &chosen,
                            ids: &ids,
                            parents: parents_t,
                            offsets: &offsets,
                            rates: &rates,
                            draws: draws_t,
                            commit: &mut commit,
                            committed: &mut committed,
                        })
                        .is_err()
                );
            }

            TritonAccept.launch(AcceptArgs {
                chosen: &chosen,
                ids: &ids,
                parents: &parents,
                offsets: &offsets,
                rates: &rates,
                draws: &draws,
                commit: &mut commit,
                committed: &mut committed,
            })
        });
        result.unwrap();
    }
}
