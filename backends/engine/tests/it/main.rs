//! Consolidated integration test binary for `engine`.

#![cfg(test)]
#![allow(clippy::unwrap_used)]

mod capture_costs;
mod device;
mod dual_registrations;
mod graph_pool;
mod graphs_device;
mod http_handler_wasm;
mod memory;
mod meta_forward;
mod obligations;
mod routed_device;
mod scheduler_step_perf;
