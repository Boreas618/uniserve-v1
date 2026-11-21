//! Qwen3.6 over an expert union whose built-in runner cuts each decode of its default rows or more
//! into two microbatches: the measurement's treatment, the built-in runner as it ships.

fn main() {
    qwen36::register();
    graph_runner::register();
}
