//! The worker-group layouts the engine's media tests place a pipeline in, each stated once as the
//! `[[worker_groups]]` of a deployment file and expanded by the configuration's own parser.
//!
//! The tests state the layouts they exercise here instead of reading the example deployments a
//! release ships, so an example may change without changing what a test covers. The two-host
//! layouts name their hosts `host-0` and `host-1`, four devices each. Their blocks are the blocks
//! MiniMax-H3 declares (`Model::blocks`), and a media launch serves them with the deployment of
//! the MiniMax-H3 package ([`package`]).

use proto::config::WorkerGroupConfig;

/// The deployment of one package, `packages/minimax-h3`, whose module registers MiniMax-H3's
/// model and its request processor (`tests/deployments/minimax-h3`): what a media launch states
/// as its `package`.
///
/// It is named by the digest of its source, and its module and device slice are built once per
/// process and kept under that digest, as the built-in packages' are
/// (`crate::builtins::package`), so an engine a test starts with it builds nothing.
///
/// # Panics
///
/// When the deployment's source cannot be read or kept, or its module or device slice does not
/// build.
#[expect(
    clippy::expect_used,
    reason = "a test's deployment builds from the tree it is built in"
)]
pub fn package() -> proto::config::Package {
    static PACKAGE: std::sync::OnceLock<proto::config::Package> = std::sync::OnceLock::new();
    PACKAGE
        .get_or_init(|| {
            let directory = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../deployments/minimax-h3")
                .canonicalize()
                .expect("the MiniMax-H3 deployment is in the tree");
            // Named by the digest of its source, whose copy the host keeps, as a daemon names a
            // deployment's package: the module the first load builds is kept under the digest.
            let compile::package::Read {
                digest,
                files,
                kernels,
                ..
            } = compile::package::source(&directory, std::path::Path::new(proto::WORKSPACE))
                .expect("the MiniMax-H3 deployment reads");
            if !compile::package::copy::held(&digest, &directory).expect("the source copy reads") {
                compile::package::copy::keep(&digest, files).expect("the source copy is kept");
            }
            let package = proto::config::Package {
                directory: directory.to_string_lossy().into_owned(),
                digest,
                kernels,
            };
            engine::modules::slice(Some(&package)).expect("the MiniMax-H3 deployment builds");
            package
        })
        .clone()
}

/// FastH3 on one host of eight devices: the `text` group's eight ranks encode prompts eight-way
/// tensor parallel, and eight one-rank `flow` copies run every other block, copy `i` on the
/// device of text rank `i`.
const FASTH3_DP8_TEXT_TP8: &str = r#"
[[worker_groups]]
id = "text"
ranks = ["cuda:0-7"]
queue_depth = 24
mem_fraction_static = 0.18

[worker_groups.blocks.text_encoder]
tensor_parallel_size = 8

[[worker_groups]]
id = "flow"
copies = 8
ranks = ["cuda:0-7"]
queue_depth = 6
mem_fraction_static = 0.81

[worker_groups.blocks.transformer]

[worker_groups.blocks.video_decoder]
distribution = "temporal_units"

[worker_groups.blocks.audio_decoder]
distribution = "temporal_units"
"#;

/// FastH3 in two replicas, one per host: each host's four ranks encode prompts four-way tensor
/// parallel in its `text` replica and denoise four-way Ulysses parallel in its `flow` replica, so
/// no request's work crosses the hosts.
const FASTH3_ULYSSES4X2_TWO_HOST: &str = r#"
[[worker_groups]]
id = "text"
copies = 2
ranks = ["host-0/cuda:0-3", "host-1/cuda:0-3"]
queue_depth = 6
mem_fraction_static = 0.26

[worker_groups.blocks.text_encoder]
tensor_parallel_size = 4

[[worker_groups]]
id = "flow"
copies = 2
ranks = ["host-0/cuda:0-3", "host-1/cuda:0-3"]
queue_depth = 6
mem_fraction_static = 0.73

[worker_groups.blocks.transformer]
sequence_parallel = { kind = "ulysses", ulysses_degree = 4, projection = "exchange" }

[worker_groups.blocks.video_decoder]
distribution = "temporal_units"

[worker_groups.blocks.audio_decoder]
distribution = "temporal_units"
"#;

/// One Ulysses8 replica of `denoiser` over both hosts' ranks (the `model` group's ranks 0-3 on
/// `host-0`, 4-7 on `host-1`). `text_encoder` is further lines of the text encoder's block.
fn ulysses8(denoiser: &str, text_encoder: &str) -> String {
    format!(
        r#"
[[worker_groups]]
id = "model"
ranks = ["host-0/cuda:0-3", "host-1/cuda:0-3"]
queue_depth = 6

[worker_groups.blocks.{denoiser}]
sequence_parallel = {{ kind = "ulysses", ulysses_degree = 8, projection = "exchange" }}

[worker_groups.blocks.text_encoder]
{text_encoder}

[worker_groups.blocks.video_decoder]
distribution = "temporal_units"

[worker_groups.blocks.audio_decoder]
distribution = "temporal_units"
"#
    )
}

/// The groups of `text`, a layout's `[[worker_groups]]`, on `engine_host`.
#[expect(
    clippy::unwrap_used,
    reason = "every layout is a constant the parser accepts"
)]
fn parsed(text: &str, engine_host: &str) -> Vec<WorkerGroupConfig> {
    WorkerGroupConfig::parse_file(text, engine_host).unwrap()
}

/// [`FASTH3_DP8_TEXT_TP8`], on `engine_host`.
pub fn fasth3_dp8_text_tp8(engine_host: &str) -> Vec<WorkerGroupConfig> {
    parsed(FASTH3_DP8_TEXT_TP8, engine_host)
}

/// [`FASTH3_ULYSSES4X2_TWO_HOST`], whose leader is `engine_host`.
pub fn fasth3_ulysses4x2_two_host(engine_host: &str) -> Vec<WorkerGroupConfig> {
    parsed(FASTH3_ULYSSES4X2_TWO_HOST, engine_host)
}

/// MiniMax-H3's dense denoiser in one Ulysses8 replica over both hosts, whose text encoder holds
/// all eight ranks eight-way tensor parallel; the leader is `engine_host`.
pub fn ulysses8_two_host(engine_host: &str) -> Vec<WorkerGroupConfig> {
    parsed(
        &ulysses8("transformer", "tensor_parallel_size = 8"),
        engine_host,
    )
}

/// [`ulysses8_two_host`] with the reference denoiser, whose text encoder holds `host-0`'s four
/// ranks four-way tensor parallel (none of `host-1`'s loads it); the leader is `engine_host`.
pub fn ulysses8_reference_two_host(engine_host: &str) -> Vec<WorkerGroupConfig> {
    parsed(
        &ulysses8("transformer_ref", "ranks = [0, 1, 2, 3]\ntensor_parallel_size = 4"),
        engine_host,
    )
}
