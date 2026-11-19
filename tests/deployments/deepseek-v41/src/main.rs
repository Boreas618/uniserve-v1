//! DeepSeek-V4.1-Flash's text model served by the `deepseek-v41` package. The checkpoint's view
//! names a class the base's request side resolves, so the package registers there.

/// The class the checkpoint's view names.
const VIEW_CLASS: &str = "Qwen3ForCausalLM";

fn main() {
    deepseek_v41::register_for(VIEW_CLASS);
}
