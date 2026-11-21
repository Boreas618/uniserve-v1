//! Qwen3.6 over an expert union whose built-in runner runs every step whole: the measurement's
//! reference.

fn main() {
    qwen36::register();
    graph_runner::register_split(u32::MAX);
}
