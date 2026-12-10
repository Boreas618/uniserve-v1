//! The WebAssembly module of HLSE's built-in packages, which the engines build from this
//! source as they build a deployment's root crate, for each generation whose configuration names
//! it (`proto::config::EngineConfig::builtins`).
//!
//! Loaded by `registry` as the base layer of every instance's table; a deployment's own module
//! registers after it and covers any key by longest prefix or later registration at the same path,
//! but the paths of the base's own accounts (`hlse::kernel::RESERVED`), which the kernel
//! library registers first here and nothing registers at again.

fn main() {
    builtin_kernels::register();
    // Fused decoder-layer kernels for the tensor-parallel rank shapes their modules are built for,
    // which model packages select on matching devices and shapes.
    fused_layers::register();
    // Speculative decoding's acceptance, the kernel package a deployment may replace.
    accept::register();
    // Built-in in-instance host-tier byte budget (256 MiB); a deployment overrides this by
    // registering `host_tier` again in its own `main`.
    host_tier::register(256 * 1024 * 1024);
    schedules::arrival::register();
    // The pages of every arena, with a recurrent state's copy kept every 256 positions; a
    // deployment overrides this by registering `allocators::slab` again in its own `main`.
    allocators::slab::register(256);
    graph_runner::register();
    qwen3::register();
    qwen36::register();
    qwen4_exp::register();
    http_api::register();
    openai::register();
    sql_query::register();
    telemetry::register();
    kv_events::register();
    dynamo::register();
    probes::register_builtins();
    // The update trial controller with no threshold but a lost target and the comparison
    // tolerance: a deployment states its own by registering `trial` again in its `main`.
    controllers::trial::register(controllers::trial::Thresholds::default());
}
