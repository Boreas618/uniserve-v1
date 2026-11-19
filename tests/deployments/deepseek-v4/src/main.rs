//! A deployment of one package: DeepSeek-V4, registered for the class its checkpoint view
//! names. The base resolves a checkpoint only by a class one of its built-in families claims,
//! so the view (`model_dir`) states `Qwen3ForCausalLM` in its `config.json`, and the package
//! serves that class here.

/// The class the checkpoint view's `config.json` names.
const VIEW_CLASS: &str = "Qwen3ForCausalLM";

fn main() {
    deepseek_v4::register_for(VIEW_CLASS);
}
