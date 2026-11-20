//! The precompiled WebAssembly module of UniServe's built-in packages (`specs/core.md` §3.5).
//!
//! Loaded by `registry` as the base layer of every instance's table; a deployment's own module
//! registers after it and covers any key by longest prefix or later registration at the same path.

fn main() {
    arrival::register();
    graph_runner::register();
    qwen3::register();
    qwen36_mtp::register();
    qwen4_exp::register();
    openai::register();
    step_probes::register();
    request_probes::register();
}
