//! The shape of every part of the core.

/// A part of the core: state that changes only by the inputs it takes.
///
/// A machine is deterministic: the same state and the same input give the same state and the
/// same outputs. It performs nothing itself. A backend feeds it (bytes read from a socket, a
/// batch that ended on a device, the time) and carries its outputs out (a reply to write, a
/// batch to launch, a copy to start).
///
/// One harness drives every machine through small-configuration enumeration against its model,
/// deterministic replay of serving traces, and rule mutation testing.
pub trait Machine {
    /// Everything that reaches the machine: a backend's completion, the time, and what a package
    /// returned. `take` checks a package's value against the machine's state before anything
    /// changes; a refused value leaves the state as it was and gives a fault as its only output.
    type Input;

    /// Everything the machine asks a backend to do.
    type Output;

    /// Applies one input.
    fn take(&mut self, input: Self::Input);

    /// The next output, in the order the machine produced them.
    fn next(&mut self) -> Option<Self::Output>;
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
