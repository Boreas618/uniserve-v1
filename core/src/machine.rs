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

/// The native code a machine's outputs leave through and its inputs arrive from: the only code
/// that calls the operating system, a device driver, the network or a package's module.
///
/// A backend sees each output, never the machine. Whatever it needs to carry an output out is in
/// the output, and the effect it makes is the one the output names: a backend has no other source
/// of an effect, because every value that permits one (a batch to launch, a block to free, bytes
/// to write) is a type only its machine constructs, whose fields are private. What it gives back
/// is what happened: how an output it carried out ended, bytes read, the time, and a package's
/// answer to a question the machine asked, each made by consuming the output it answers. The
/// machine checks each against what it asked for, so a report of something it never asked for,
/// or an answer to a question it never put, changes nothing.
///
/// A backend must report truthfully what it saw (`specs/core.md` §6.4): a timeout or a peer that
/// disconnected is not the end of a task, and only the executor's end report or the exit of the
/// process that ran it is.
pub trait Backend<M: Machine> {
    /// Carries one output out.
    fn perform(&mut self, output: M::Output);

    /// What happened next; `None` once the backend stops.
    fn wait(&mut self) -> Option<M::Input>;
}

/// Joins a machine and its backend: carries out every output the machine gives, then gives the
/// machine what happened next, until the backend stops.
///
/// This loop is the whole of what stands between a machine and its effects. A process's other code
/// holds no state the machine holds and makes no effect: what it would have decided is a package's
/// answer, and what it would have done is an output.
pub fn run<M: Machine, B: Backend<M>>(machine: &mut M, backend: &mut B) {
    loop {
        while let Some(output) = machine.next() {
            backend.perform(output);
        }

        let Some(input) = backend.wait() else {
            return;
        };
        machine.take(input);
    }
}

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
