//! Measures a serving system through its public HTTP interface: one measurement
//! point per run, written to a bundle, and the checks of bundles against their
//! controls (`specs/eval-harness.md`). The `uniserve-eval` executable is its
//! command line.

#![recursion_limit = "256"]

pub mod dataset;
pub mod media;
pub mod metrics;
pub mod pyrandom;
pub mod record;
pub mod reports;
pub mod runtime;
pub mod score;
pub mod spec;
pub mod task;
pub mod transport;
