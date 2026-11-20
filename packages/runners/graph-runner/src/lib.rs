//! The built-in runner: what a deployment that registers no runner of its own is served by.
//!
//! Every shape the base prepared (the sizes of `cuda_graph_config`, each a step's function at a
//! number of tokens and requests) is captured once while warming up, and a step replays the
//! smallest captured shape that holds it (`uniserve::runner::GraphRunner`); a speculating
//! deployment's step replays the drafter's shape after its own
//! (`uniserve::speculative::SpeculativeRunner`). A deployment covers it by registering its own
//! runner at the key `runner`: another choice of shapes (`GraphRunner::new`), or a runner that
//! executes every step (`EagerRunner`, under `SpeculativeRunner::over` for a speculating one).

use uniserve::register;
use uniserve::speculative::SpeculativeRunner;

/// Registers the built-in runner at the key `runner`.
pub fn register() {
    register::runner(SpeculativeRunner::default());
}
