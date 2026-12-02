//! The scheduler's integration suite: the engine's scheduler driven through its public surface
//! (`Scheduler::new`, `apply`, `step`) over the fake executor of its worker groups and the Storage
//! Server's buffer pool behind real queue pairs, one module per area of its behaviour (capacity,
//! execution, lifecycle, observability). Every step of every case checks the scheduler's side of
//! A1 to A4 (`tools/verification/README.md`, Composition).

#![cfg(test)]

mod capacity;
mod execution;
mod harness;
mod lifecycle;
mod observability;
