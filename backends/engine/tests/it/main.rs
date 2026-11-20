//! Consolidated integration test binary for `engine`.

#![cfg(test)]
#![allow(clippy::unwrap_used)]

mod device;
mod capture_costs;
mod dual_registrations;
mod experts_device;
mod graph_pool;
mod graphs_device;
mod http_handler_wasm;
mod memory;
mod obligations;
mod scheduler_step_perf;
