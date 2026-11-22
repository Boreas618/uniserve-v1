//! Qwen3.6 over an expert union whose built-in runner cuts each decode of 32 rows or more into two
//! microbatches: the measurement's treatment.

fn main() {
    qwen36::register();
    graph_runner::register_split(32);
}
