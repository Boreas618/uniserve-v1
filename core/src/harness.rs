//! One verification harness for every [`Machine`]: three operations over any [`Machine`].
//!
//! - [`enumerate`]: breadth-first exploration of small configurations with state deduplication,
//!   depth bounds, invariant checking after every step, and transition reporting;
//! - [`replay_checked`]: deterministic trace replay holding every step to recorded outputs and
//!   checking the machine's invariants after every input;
//! - [`mutate`]: rule-by-rule mutation testing verifying that every broken rule is caught by the
//!   machine's invariants or recorded reference trace.

use std::collections::{BTreeSet, VecDeque};

use crate::machine::{Machine, drain};

/// One transition observed during [`enumerate`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Transition<S, I, O> {
    pub pre: S,
    pub input: I,
    pub outputs: Vec<O>,
    pub post: S,
}

/// Summary of an [`enumerate`] run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EnumerationReport {
    /// Distinct canonical states reached (including the initial state).
    pub states: usize,
    /// Total transitions explored across all reached states.
    pub transitions: usize,
}

/// A failure raised by [`enumerate`], [`replay_checked`], or [`mutate`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum HarnessError {
    /// An invariant check failed at step `step` (`detail` describes the violation).
    Invariant { step: usize, detail: String },
    /// Replayed outputs differed from recorded outputs at step `step`.
    OutputMismatch { step: usize },
    /// A rule mutation escaped detection across the entire test workload.
    MutationSurvived { rule: String },
}

/// Callbacks driving breadth-first exploration in [`enumerate`].
///
/// Works for any machine, including non-`Clone` machines: `capture` records a canonical state
/// snapshot `S` (used for deduplication and transition reporting) and `rebuild` materializes a
/// fresh machine at any visited state (for `Clone` machines this can clone from `S`; otherwise it
/// can restore a snapshot or replay the shortest path from the initial state).
///
/// `check` validates invariants on the machine after every step; returning `Err(detail)` halts
/// exploration immediately with [`HarnessError::Invariant`].
pub struct Exploration<C, R, K, A, F, V> {
    pub capture: C,
    pub rebuild: R,
    pub state_key: K,
    pub alphabet: A,
    pub check: F,
    pub visit: V,
}

/// Breadth-first state-space exploration of a [`Machine`] up to `max_depth` steps.
///
/// # Errors
///
/// Returns [`HarnessError::Invariant`] if `exploration.check` rejects the initial state or any
/// successor.
pub fn enumerate<M, S, K, C, A, R, F, V>(
    initial: M,
    max_depth: usize,
    exploration: Exploration<C, R, K, A, F, V>,
) -> Result<EnumerationReport, HarnessError>
where
    M: Machine,
    S: Clone,
    K: FnMut(&S) -> String,
    C: FnMut(&M) -> S,
    R: FnMut(&S, &[M::Input]) -> M,
    A: FnMut(&M) -> Vec<M::Input>,
    F: FnMut(&M) -> Result<(), String>,
    V: FnMut(Transition<S, M::Input, M::Output>),
    M::Input: Clone,
{
    let Exploration {
        mut capture,
        mut rebuild,
        mut state_key,
        mut alphabet,
        mut check,
        mut visit,
    } = exploration;
    check(&initial).map_err(|detail| HarnessError::Invariant { step: 0, detail })?;
    let initial_snapshot = capture(&initial);
    let mut seen = BTreeSet::new();
    seen.insert(state_key(&initial_snapshot));

    let mut queue: VecDeque<(usize, S, Vec<M::Input>)> = VecDeque::new();
    queue.push_back((0, initial_snapshot, Vec::new()));

    let mut transitions = 0usize;

    while let Some((depth, pre, path)) = queue.pop_front() {
        if depth >= max_depth {
            continue;
        }
        let base_machine = rebuild(&pre, &path);
        let inputs = alphabet(&base_machine);
        let mut base_machine = Some(base_machine);
        let last_idx = inputs.len().saturating_sub(1);

        for (idx, input) in inputs.into_iter().enumerate() {
            let mut next_machine = if idx == last_idx {
                base_machine.take().unwrap_or_else(|| rebuild(&pre, &path))
            } else {
                rebuild(&pre, &path)
            };
            next_machine.take(input.clone());
            let outputs = drain(&mut next_machine);
            transitions += 1;

            check(&next_machine).map_err(|detail| HarnessError::Invariant {
                step: transitions,
                detail,
            })?;

            let post = capture(&next_machine);
            let key = state_key(&post);
            visit(Transition {
                pre: pre.clone(),
                input: input.clone(),
                outputs,
                post: post.clone(),
            });

            if seen.insert(key) {
                let mut next_path = path.clone();
                next_path.push(input);
                queue.push_back((depth + 1, post, next_path));
            }
        }
    }

    Ok(EnumerationReport {
        states: seen.len(),
        transitions,
    })
}

/// Replays `trace` on `machine`, checking both output equality and `invariant` after every input.
///
/// # Errors
///
/// Returns [`HarnessError::OutputMismatch`] if an input's outputs diverge from `trace`, or
/// [`HarnessError::Invariant`] if `invariant` fails after any input.
pub fn replay_checked<M, F>(
    machine: &mut M,
    trace: impl IntoIterator<Item = (M::Input, Vec<M::Output>)>,
    invariant: F,
) -> Result<usize, HarnessError>
where
    M: Machine,
    M::Output: PartialEq,
    F: FnMut(&M) -> Result<(), String>,
{
    let (inputs, expected): (Vec<M::Input>, Vec<Vec<M::Output>>) = trace.into_iter().unzip();
    replay_borrowed(machine, inputs.into_iter().zip(expected.iter()), invariant)
}

/// [`replay_checked`] over recorded outputs it borrows.
fn replay_borrowed<'a, M, F>(
    machine: &mut M,
    trace: impl IntoIterator<Item = (M::Input, &'a Vec<M::Output>)>,
    mut invariant: F,
) -> Result<usize, HarnessError>
where
    M: Machine,
    M::Output: PartialEq + 'a,
    F: FnMut(&M) -> Result<(), String>,
{
    invariant(machine).map_err(|detail| HarnessError::Invariant { step: 0, detail })?;

    let mut steps = 0usize;
    for (index, (input, expected)) in trace.into_iter().enumerate() {
        machine.take(input);
        let actual = drain(machine);
        if actual != *expected {
            return Err(HarnessError::OutputMismatch { step: index });
        }
        invariant(machine).map_err(|detail| HarnessError::Invariant {
            step: index + 1,
            detail,
        })?;
        steps += 1;
    }

    Ok(steps)
}

/// One named rule mutation run by [`mutate`].
pub struct Mutation<M> {
    pub rule: &'static str,
    pub make: Box<dyn Fn() -> M>,
}

/// Result of testing one mutation against a reference run.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MutationResult {
    pub rule: &'static str,
    pub caught_by: HarnessError,
}

/// Runs `inputs` on the unmutated `reference` machine (recording its outputs and checking
/// `invariant`), then replays the same inputs on each named [`Mutation`] and asserts that every
/// mutation is caught by either an invariant violation or an output divergence.
///
/// # Errors
///
/// Returns [`HarnessError::Invariant`] if the unmutated reference machine fails `invariant`, or
/// [`HarnessError::MutationSurvived`] if any mutation produces identical outputs and satisfies
/// `invariant` across the entire workload.
pub fn mutate<M, F>(
    mut reference: M,
    inputs: &[M::Input],
    mutations: Vec<Mutation<M>>,
    mut invariant: F,
) -> Result<Vec<MutationResult>, HarnessError>
where
    M: Machine,
    M::Input: Clone,
    M::Output: PartialEq,
    F: FnMut(&M) -> Result<(), String>,
{
    invariant(&reference).map_err(|detail| HarnessError::Invariant { step: 0, detail })?;

    let mut recorded = Vec::with_capacity(inputs.len());
    for (index, input) in inputs.iter().enumerate() {
        reference.take(input.clone());
        let outputs = drain(&mut reference);
        invariant(&reference).map_err(|detail| HarnessError::Invariant {
            step: index + 1,
            detail,
        })?;
        recorded.push((input.clone(), outputs));
    }

    let mut results = Vec::with_capacity(mutations.len());
    for mutation in mutations {
        let mut candidate = (mutation.make)();
        // The recorded outputs are compared in place: an output that permits an effect is not
        // `Clone`, so a trace is replayed by reference.
        let trace = recorded
            .iter()
            .map(|(input, expected): &(M::Input, Vec<M::Output>)| (input.clone(), expected));
        match replay_borrowed(&mut candidate, trace, &mut invariant) {
            Ok(_) => {
                return Err(HarnessError::MutationSurvived {
                    rule: mutation.rule.to_owned(),
                });
            }
            Err(caught_by) => results.push(MutationResult {
                rule: mutation.rule,
                caught_by,
            }),
        }
    }

    Ok(results)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Clone, Debug, PartialEq, Eq)]
    struct Counter {
        value: i32,
        limit: i32,
        broken_guard: bool,
        outputs: Vec<i32>,
    }

    impl Machine for Counter {
        type Input = i32;
        type Output = i32;

        fn take(&mut self, delta: i32) {
            let next = self.value + delta;
            if self.broken_guard || (0..=self.limit).contains(&next) {
                self.value = next;
            }
            self.outputs.push(self.value);
        }

        fn next(&mut self) -> Option<i32> {
            if self.outputs.is_empty() {
                None
            } else {
                Some(self.outputs.remove(0))
            }
        }
    }

    #[test]
    fn enumerate_replay_and_mutate_work_on_any_machine() {
        let start = Counter {
            value: 0,
            limit: 2,
            broken_guard: false,
            outputs: Vec::new(),
        };
        let mut visited = 0;
        let report = enumerate(
            start.clone(),
            4,
            Exploration {
                capture: |m: &Counter| m.value,
                rebuild: |&v: &i32, _: &[i32]| Counter {
                    value: v,
                    limit: 2,
                    broken_guard: false,
                    outputs: Vec::new(),
                },
                state_key: |v: &i32| v.to_string(),
                alphabet: |_: &Counter| vec![-1, 1],
                check: |m: &Counter| {
                    if (0..=m.limit).contains(&m.value) {
                        Ok(())
                    } else {
                        Err(format!("out of bounds: {}", m.value))
                    }
                },
                visit: |_: Transition<i32, i32, i32>| visited += 1,
            },
        );
        assert_eq!(
            report,
            Ok(EnumerationReport {
                states: 3,
                transitions: 6
            })
        );
        assert_eq!(visited, 6);

        let caught = mutate(
            start,
            &[-1, 1, 1, 1],
            vec![Mutation {
                rule: "drop_bounds_guard",
                make: Box::new(|| Counter {
                    value: 0,
                    limit: 2,
                    broken_guard: true,
                    outputs: Vec::new(),
                }),
            }],
            |m| {
                if (0..=m.limit).contains(&m.value) {
                    Ok(())
                } else {
                    Err(format!("out of bounds: {}", m.value))
                }
            },
        );
        assert!(matches!(
            caught.as_deref(),
            Ok([MutationResult {
                rule: "drop_bounds_guard",
                ..
            }])
        ));
    }
}
