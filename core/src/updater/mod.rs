//! The deployment updater: pure state machine moving a deployment to a new generation or epoch.
//!
//! Holds no channels, threads, locks, or clocks: time arrives as monotonic nanoseconds (`now_ns`),
//! every engine event and operator/RPC result arrives through [`Machine::take`], and every engine
//! command, node RPC, epoch record update, room request, and lifecycle notification leaves in order
//! through [`Machine::next`].
//!
//! Fully verified in place with Verus without trusted axioms or unverified escapes:
//! - Internal state uses `Vec`-backed sorted sets/maps and `crate::collections::FifoQueue<Output>`.
//! - `Machine::take` preserves `Updater::inv()` and refines the 1-to-1 TLA+ transition system.
//! - The TLA+ specification (`spec_init`, `spec_next`, `spec_inv`) proves inductive preservation
//!   and all safety properties in `tools/verification/convergence/README.md`:
//!   - C1 (`CurrentConverged`, `CurrentCommitted`, `ServesCurrent`),
//!   - C2 (`OneGeneration`, `HeldGraphs`, `NoNewAfterRollback`, `ReleasedAfterCommit`),
//!   - C3 (`Faithful`, `Holding`),
//!   - E1–E4 (`RoleOnly`, `SwitchMovesNoBlock`, `KeptEpoch`, `OneAtATime`).


mod spec;
#[cfg(test)]
mod tests;
mod transitions;
mod types;

pub use spec::*;
#[cfg(verus_keep_ghost)]
pub use transitions::*;
pub use types::*;
