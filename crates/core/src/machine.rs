//! The shape of every part of the core.

use vstd::prelude::*;

verus! {

/// A part of the core: state that changes only by the inputs it takes.
///
/// A machine is deterministic: the same state and the same input give the same state and the
/// same outputs. It performs nothing itself. A backend feeds it (bytes read from a socket, a
/// batch that ended on a device, the time) and carries its outputs out (a reply to write, a
/// batch to launch, a copy to start).
///
/// One harness drives every machine through small-configuration enumeration against its model,
/// deterministic replay of serving traces, and rule mutation testing.
///
/// In Verus builds, every `Machine` implementation states its inductive invariant (`inv`) and
/// its 1-to-1 TLA+ specification step relation (`spec_step`), and Verus proves that every call to
/// `take` preserves `inv` and performs a step of `spec_step`. Under ordinary `cargo` builds,
/// `verus_builtin_macros` erases all ghost specifications with zero runtime cost.
pub trait Machine: Sized {
    /// Everything that reaches the machine: a backend's completion, the time, and what a package
    /// returned. `take` checks a package's value against the machine's state before anything
    /// changes; a refused value leaves the state as it was and gives a fault as its only output.
    type Input;

    /// Everything the machine asks a backend to do.
    type Output;

    /// Machine inductive invariant preserved across every transition.
    spec fn inv(&self) -> bool;

    /// 1-to-1 specification transition relation (matching the machine's TLA+ `Next` or stuttering).
    spec fn spec_step(pre: Self, post: Self, input: Self::Input) -> bool;

    /// Applies one input.
    fn take(&mut self, input: Self::Input)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            Self::spec_step(*old(self), *final(self), input);

    /// The next output, in the order the machine produced them.
    fn next(&mut self) -> Option<Self::Output>
        requires
            old(self).inv(),
        ensures
            final(self).inv();
}

} // verus!

/// Drains every output currently queued by `machine` in FIFO order.
pub fn drain<M: Machine>(machine: &mut M) -> Vec<M::Output> {
    let mut outputs = Vec::new();
    while let Some(output) = machine.next() {
        outputs.push(output);
    }
    outputs
}

/// Replays recorded inputs on `machine` and holds the outputs it gives after each to the
/// recorded ones.
///
/// # Errors
///
/// The index of the first input after which the machine's outputs differ from the recorded
/// ones.
pub fn replay<M>(
    machine: &mut M,
    trace: impl IntoIterator<Item = (M::Input, Vec<M::Output>)>,
) -> Result<(), usize>
where
    M: Machine,
    M::Output: PartialEq,
{
    for (index, (input, recorded)) in trace.into_iter().enumerate() {
        machine.take(input);

        let outputs = drain(machine);
        if outputs != recorded {
            return Err(index);
        }
    }

    Ok(())
}
