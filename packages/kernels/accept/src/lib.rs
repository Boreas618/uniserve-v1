//! Standalone deployable speculative-acceptance kernel package (`accept.py`).
//!
//! Implements [`hlse::progress::Accept`] as a single Triton program (`accept.py`), by the
//! call's rule ([`Rule`]): the standard rule (a draft stands when the target's own sample at its
//! parent equals it, or, given the drafter's distributions, by speculative sampling), vLLM
//! 0.34.0's synthetic rule (it stands when its parent's acceptance draw is below its depth's
//! conditional rate), or block verification. The equality and synthetic rules work for chains
//! and trees via `parents` and `offsets`, the distribution rules over each row's chain; every
//! rule outputs per-token `commit` flags and `committed` tokens.

use hlse::compute::{self, Arg, Constant, Grid, Source, Value};
use hlse::kernel::Kernel;
use hlse::progress::{Accept, AcceptArgs, Rule};
use hlse::tensor::DType;
use hlse::{Error, Result, register};

/// The kernel's source descriptor: the Triton function `accept` of the module `accept`, the
/// package's kernel source `accept.py`.
const SOURCE: Source = Source::Triton {
    files: &[hlse::kernel_file!("accept.py", "accept.py")],
    module: "accept",
    kernel: "accept",
};

/// Speculative verification acceptance, one Triton program per request.
struct TritonAccept;

/// Registers the Triton speculative-acceptance kernel for [`Accept`].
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

/// The row tile a program traverses a request's tokens and trailing padding in.
const BLOCK: usize = 32;

/// The vocabulary tile a distribution rule's program traverses a row in.
const TILE: usize = 1024;

impl Kernel<Accept> for TritonAccept {
    fn launch(&self, arguments: AcceptArgs<'_>) -> Result<()> {
        let AcceptArgs {
            chosen,
            ids,
            parents,
            offsets,
            rule,
            rates,
            draws,
            target,
            draft,
            draft_rows,
            commit,
            committed,
        } = arguments;

        let tokens = ids.len();
        let rows = offsets.len().saturating_sub(1);
        let rates_len = rates.len();
        let drafted = draft.is_bound();
        let distributions = rule.reads_distributions(drafted);
        if ids.dtype() != DType::U32
            || parents.dtype() != DType::I32
            || offsets.dtype() != DType::U32
            || rates.dtype() != DType::F32
            || draws.dtype() != DType::F32
            || commit.dtype() != DType::U32
            || committed.dtype() != DType::U32
            || parents.len() != tokens
            || commit.len() != tokens
            || committed.len() != tokens
            || offsets.is_empty()
            || rates_len == 0
            // The step's draws: each token's sampling and acceptance draws, rows 0 and 1, which
            // the kernel reads; a deployment whose drafter draws its drafts has its draft draws
            // after them (`Batch::draws`).
            || !matches!(draws.shape()[..], [stages, held] if stages >= 2 && held == tokens)
        {
            return Err(Error::new(format!(
                "accept expects U32 [T] ids/commit/committed, I32 [T] parents, U32 [R+1] \
                 offsets, F32 [D] rates and F32 [2 + drafts, T] draws, got {:?}, {:?}, {:?}, \
                 {:?}, {:?}, {:?} and {:?}",
                ids.shape(),
                parents.shape(),
                offsets.shape(),
                rates.shape(),
                draws.shape(),
                commit.shape(),
                committed.shape()
            )));
        }

        // The equality and synthetic rules read the target's choices; the distribution rules
        // read the target's distribution at every position, `[T, V]` F32, and, from a drafter
        // that states them, the distributions its drafts were drawn from in place: `[E, V]` F32
        // rows of unit stride, each draft's row named by `draft_rows`, `[T]` I32.
        let vocabulary = match distributions {
            false => {
                if chosen.dtype() != DType::U32 || chosen.len() != tokens {
                    return Err(Error::new(format!(
                        "accept under {rule:?} expects U32 [T] chosen, got {:?} {}",
                        chosen.shape(),
                        chosen.dtype().name()
                    )));
                }
                0
            }
            true => {
                let vocabulary = distribution(target, Some(tokens), "target", rule)?;
                if drafted && distribution(draft, None, "draft", rule)? != vocabulary {
                    return Err(Error::new(format!(
                        "accept under {rule:?} expects the draft's distributions over the \
                         target's {vocabulary} tokens, got {:?}",
                        draft.shape()
                    )));
                }
                if drafted
                    && (!draft_rows.is_bound()
                        || draft_rows.dtype() != DType::I32
                        || draft_rows.shape() != [tokens])
                {
                    return Err(Error::new(format!(
                        "accept under {rule:?} reads each draft's row of the draft's \
                         distributions as I32 [{tokens}], got {}",
                        match draft_rows.is_bound() {
                            true =>
                                format!("{:?} {}", draft_rows.shape(), draft_rows.dtype().name()),
                            false => "none".to_owned(),
                        }
                    )));
                }
                vocabulary
            }
        };
        if rows == 0 || tokens == 0 {
            return Ok(());
        }

        let constants: [Constant; 20] = [
            ("chosen_ptr", U32),
            ("ids_ptr", U32),
            ("parents_ptr", I32),
            ("offsets_ptr", U32),
            ("rates_ptr", F32),
            ("draws_ptr", F32),
            ("target_ptr", F32),
            ("draft_ptr", F32),
            ("draft_rows_ptr", I32),
            ("commit_ptr", U32),
            ("committed_ptr", U32),
            ("rows", I64_ARG),
            ("tokens", I64_ARG),
            ("vocabulary", I64_ARG),
            ("RULE", Value::from(rule.code())),
            ("RATES_LEN", Value::from(rates_len)),
            ("BLOCK", Value::from(BLOCK)),
            ("TILE", Value::from(TILE)),
            (
                "HAS_DRAFT",
                Value::from(usize::from(drafted && distributions)),
            ),
            ("num_warps", Value::Integer(4)),
        ];
        let module = compute::module(SOURCE, &constants)?;

        // An operand a rule does not read is passed as one it does: the program never
        // dereferences it.
        let chosen = match distributions {
            true => ids,
            false => chosen,
        };
        let (target, draft, draft_rows) = match (distributions, drafted) {
            (false, _) => (rates, rates, parents),
            (true, false) => (target, target, parents),
            (true, true) => (target, draft, draft_rows),
        };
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
                Arg::Read(target),
                Arg::Read(draft),
                Arg::Read(draft_rows),
                Arg::Write(commit),
                Arg::Write(committed),
                Arg::from(rows),
                Arg::from(tokens),
                Arg::from(vocabulary),
            ],
        )
    }
}

/// The vocabulary of `tensor`, the `[rows, vocabulary]` F32 distributions a rule reads, named
/// `what` in a refusal: a row a token when `tokens` states their count, any rows otherwise.
fn distribution(
    tensor: &hlse::tensor::Tensor,
    tokens: Option<usize>,
    what: &str,
    rule: Rule,
) -> Result<usize> {
    if !tensor.is_bound() {
        return Err(Error::new(format!(
            "accept under {rule:?} reads the {what}'s distributions, and the call states none"
        )));
    }
    match (&tensor.shape()[..], tensor.dtype()) {
        (&[rows, vocabulary], DType::F32)
            if tokens.is_none_or(|tokens| rows == tokens) && vocabulary > 0 =>
        {
            Ok(vocabulary)
        }
        (shape, dtype) => Err(Error::new(format!(
            "accept under {rule:?} expects the {what}'s distributions as F32 [{}, V], got \
             {shape:?} {}",
            tokens.map_or_else(|| "E".to_owned(), |tokens| tokens.to_string()),
            dtype.name()
        ))),
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use std::collections::BTreeMap;
    use std::sync::{Arc, Mutex};

    use hlse::abi::{self, Argument};
    use hlse::base::test_objects::{self, Dispatcher};
    use hlse::interface::{Interface, output};
    use hlse::objects::{Device, Module, Tensor as TensorApi};
    use hlse::tensor::Tensor;

    use super::*;

    type RecordedLaunches = Arc<Mutex<Vec<([u64; 3], Vec<Argument>)>>>;

    struct MockCompute {
        next_handle: u32,
        shapes: BTreeMap<u32, (Vec<u64>, DType)>,
        launches: RecordedLaunches,
    }

    impl MockCompute {
        fn new() -> (Self, RecordedLaunches) {
            let launches = Arc::new(Mutex::new(Vec::new()));
            let dispatcher = Self {
                next_handle: 1,
                shapes: BTreeMap::new(),
                launches: Arc::clone(&launches),
            };
            (dispatcher, launches)
        }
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
                "Tensor" => match <dyn TensorApi as Interface>::METHODS.get(idx).copied() {
                    Some("shape") => output(&self.shapes[&handle].0),
                    Some("dtype") => output(&abi::dtype_code(self.shapes[&handle].1)),
                    Some("release") => output(&()),
                    other => Err(Error::new(format!("unexpected Tensor method {other:?}"))),
                },
                "Device" => match <dyn Device as Interface>::METHODS.get(idx).copied() {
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
                "Module" => match <dyn Module as Interface>::METHODS.get(idx).copied() {
                    Some("launch") => {
                        let (grid, args): ([u64; 3], Vec<Argument>) = abi::decode(input)?;
                        self.launches
                            .lock()
                            .map_err(|_| Error::new("mock launch log poisoned"))?
                            .push((grid, args));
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
    fn launch_refuses_mismatched_operands_and_launches_matching_ones() -> Result<()> {
        let (dispatcher, launches) = MockCompute::new();
        let (_, handles) = test_objects::scope(Box::new(dispatcher), || -> Result<_> {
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
            let target = Tensor::new(&[8, 32], DType::F32);
            let unbound = Tensor::unbound();

            for (parents_t, draws_t) in [(&bad_parents, &draws), (&parents, &bad_draws)] {
                assert!(
                    TritonAccept
                        .launch(AcceptArgs {
                            chosen: &chosen,
                            ids: &ids,
                            parents: parents_t,
                            offsets: &offsets,
                            rule: Rule::Standard,
                            rates: &rates,
                            draws: draws_t,
                            target: &unbound,
                            draft: &unbound,
                            draft_rows: &unbound,
                            commit: &mut commit,
                            committed: &mut committed,
                        })
                        .is_err()
                );
            }

            // Block verification reads the target's distribution, which it refuses without.
            assert!(
                TritonAccept
                    .launch(AcceptArgs {
                        chosen: &unbound,
                        ids: &ids,
                        parents: &parents,
                        offsets: &offsets,
                        rule: Rule::Block,
                        rates: &rates,
                        draws: &draws,
                        target: &unbound,
                        draft: &unbound,
                        draft_rows: &unbound,
                        commit: &mut commit,
                        committed: &mut committed,
                    })
                    .is_err()
            );
            TritonAccept.launch(AcceptArgs {
                chosen: &unbound,
                ids: &ids,
                parents: &parents,
                offsets: &offsets,
                rule: Rule::Block,
                rates: &rates,
                draws: &draws,
                target: &target,
                draft: &unbound,
                draft_rows: &unbound,
                commit: &mut commit,
                committed: &mut committed,
            })?;

            // Sampled drafts are read in place: the draft's distributions are any rows of the
            // target's vocabulary, each draft naming its row, which a call must state.
            let table = Tensor::new(&[5, 32], DType::F32);
            let draft_rows = Tensor::new(&[8], DType::I32);
            for rows in [&unbound, &bad_parents] {
                assert!(
                    TritonAccept
                        .launch(AcceptArgs {
                            chosen: &unbound,
                            ids: &ids,
                            parents: &parents,
                            offsets: &offsets,
                            rule: Rule::Standard,
                            rates: &rates,
                            draws: &draws,
                            target: &target,
                            draft: &table,
                            draft_rows: rows,
                            commit: &mut commit,
                            committed: &mut committed,
                        })
                        .is_err()
                );
            }
            // A drafter that draws its drafts lends its draft draws after the two a token reads.
            let drafted = Tensor::new(&[2 + 3, 8], DType::F32);
            TritonAccept.launch(AcceptArgs {
                chosen: &unbound,
                ids: &ids,
                parents: &parents,
                offsets: &offsets,
                rule: Rule::Standard,
                rates: &rates,
                draws: &drafted,
                target: &target,
                draft: &table,
                draft_rows: &draft_rows,
                commit: &mut commit,
                committed: &mut committed,
            })?;

            TritonAccept.launch(AcceptArgs {
                chosen: &chosen,
                ids: &ids,
                parents: &parents,
                offsets: &offsets,
                rule: Rule::Standard,
                rates: &rates,
                draws: &draws,
                target: &unbound,
                draft: &unbound,
                draft_rows: &unbound,
                commit: &mut commit,
                committed: &mut committed,
            })?;

            Ok((
                chosen.handle(),
                ids.handle(),
                parents.handle(),
                offsets.handle(),
                rates.handle(),
                draws.handle(),
                drafted.handle(),
                target.handle(),
                table.handle(),
                draft_rows.handle(),
                commit.handle(),
                committed.handle(),
            ))
        });

        let (
            chosen,
            ids,
            parents,
            offsets,
            rates,
            draws,
            drafted,
            target,
            table,
            draft_rows,
            commit,
            committed,
        ) = handles?;
        let recorded = launches
            .lock()
            .map_err(|_| Error::new("mock launch log poisoned"))?;
        assert_eq!(recorded.len(), 3);

        // Launch 0: Block rule with target distribution and no draft table.
        assert_eq!(recorded[0].0, [2, 1, 1]);
        assert_eq!(
            recorded[0].1,
            vec![
                Argument::Read(ids),
                Argument::Read(ids),
                Argument::Read(parents),
                Argument::Read(offsets),
                Argument::Read(rates),
                Argument::Read(draws),
                Argument::Read(target),
                Argument::Read(target),
                Argument::Read(parents),
                Argument::Write(commit),
                Argument::Write(committed),
                Argument::Integer(2),
                Argument::Integer(8),
                Argument::Integer(32),
            ]
        );

        // Launch 1: Standard rule with target + draft distributions and draft_rows.
        assert_eq!(recorded[1].0, [2, 1, 1]);
        assert_eq!(
            recorded[1].1,
            vec![
                Argument::Read(ids),
                Argument::Read(ids),
                Argument::Read(parents),
                Argument::Read(offsets),
                Argument::Read(rates),
                Argument::Read(drafted),
                Argument::Read(target),
                Argument::Read(table),
                Argument::Read(draft_rows),
                Argument::Write(commit),
                Argument::Write(committed),
                Argument::Integer(2),
                Argument::Integer(8),
                Argument::Integer(32),
            ]
        );

        // Launch 2: Standard equality rule without distributions.
        assert_eq!(recorded[2].0, [2, 1, 1]);
        assert_eq!(
            recorded[2].1,
            vec![
                Argument::Read(chosen),
                Argument::Read(ids),
                Argument::Read(parents),
                Argument::Read(offsets),
                Argument::Read(rates),
                Argument::Read(draws),
                Argument::Read(rates),
                Argument::Read(rates),
                Argument::Read(parents),
                Argument::Write(commit),
                Argument::Write(committed),
                Argument::Integer(2),
                Argument::Integer(8),
                Argument::Integer(0),
            ]
        );
        Ok(())
    }

    #[test]
    fn launch_handles_heterogeneous_batches_and_empty_inputs() -> Result<()> {
        let (dispatcher, launches) = MockCompute::new();
        let (_, result) = test_objects::scope(Box::new(dispatcher), || -> Result<()> {
            let unbound = Tensor::unbound();
            let rates = Tensor::new(&[3], DType::F32);

            // Empty batch (rows == 0) returns cleanly without launching.
            let empty_u32 = Tensor::new(&[0], DType::U32);
            let empty_i32 = Tensor::new(&[0], DType::I32);
            let empty_offsets = Tensor::new(&[1], DType::U32);
            let empty_draws = Tensor::new(&[2, 0], DType::F32);
            let mut empty_commit = Tensor::new(&[0], DType::U32);
            let mut empty_committed = Tensor::new(&[0], DType::U32);
            TritonAccept.launch(AcceptArgs {
                chosen: &empty_u32,
                ids: &empty_u32,
                parents: &empty_i32,
                offsets: &empty_offsets,
                rule: Rule::Standard,
                rates: &rates,
                draws: &empty_draws,
                target: &unbound,
                draft: &unbound,
                draft_rows: &unbound,
                commit: &mut empty_commit,
                committed: &mut empty_committed,
            })?;

            // Heterogeneous batch where one row can exceed both the mean `tokens / rows` (e.g.
            // rows = [1, 1, 1, 9] -> mean 3) and the tile width `BLOCK` (e.g. rows = [1, 79]).
            for (rows, tokens) in [(4_usize, 12_usize), (2_usize, 80_usize)] {
                let chosen = Tensor::new(&[tokens], DType::U32);
                let ids = Tensor::new(&[tokens], DType::U32);
                let parents = Tensor::new(&[tokens], DType::I32);
                let offsets = Tensor::new(&[rows + 1], DType::U32);
                let draws = Tensor::new(&[2, tokens], DType::F32);
                let mut commit = Tensor::new(&[tokens], DType::U32);
                let mut committed = Tensor::new(&[tokens], DType::U32);
                TritonAccept.launch(AcceptArgs {
                    chosen: &chosen,
                    ids: &ids,
                    parents: &parents,
                    offsets: &offsets,
                    rule: Rule::Synthetic,
                    rates: &rates,
                    draws: &draws,
                    target: &unbound,
                    draft: &unbound,
                    draft_rows: &unbound,
                    commit: &mut commit,
                    committed: &mut committed,
                })?;
            }
            Ok(())
        });
        result?;

        let recorded = launches
            .lock()
            .map_err(|_| Error::new("mock launch log poisoned"))?;
        assert_eq!(recorded.len(), 2);
        assert_eq!(recorded[0].0, [4, 1, 1]);
        assert_eq!(recorded[0].1.len(), 14);
        assert_eq!(
            &recorded[0].1[11..],
            &[
                Argument::Integer(4),
                Argument::Integer(12),
                Argument::Integer(0),
            ]
        );
        assert_eq!(recorded[1].0, [2, 1, 1]);
        assert_eq!(recorded[1].1.len(), 14);
        assert_eq!(
            &recorded[1].1[11..],
            &[
                Argument::Integer(2),
                Argument::Integer(80),
                Argument::Integer(0),
            ]
        );
        Ok(())
    }
}
