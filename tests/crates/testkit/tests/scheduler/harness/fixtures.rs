use std::collections::{BTreeMap, HashMap, VecDeque};
use std::ops::Range;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Duration;

use engine::batch::{BatchOutput, CallOutput, CallStatus, ErrorCode, ScheduleOutput};
use proto::report::{ForwardStats, StreamTime};
use proto::request::{
    GenerationFeatures, GenerationLimits, GenerationRequest, ImageEncoder, ImageEncoderInput,
    ImageInput, RequestId,
};
use service::lock;
use storage::runtime::{self, GroupId};
use testkit::executor::output_of;
use testkit::text::scored;

/// The built-in packages' module of the source tree, which every case's schedule is registered
/// over.
pub(crate) fn builtins() -> &'static registry::Module {
    registry::tree_builtins().expect("the built-in packages build")
}

/// The architecture of the suite's media model, which its deployment module registers
/// (`tests/deployment`): a media request's calls are `encode`, one `denoise` a step of its
/// record and `decode_video`.
pub(crate) const MEDIA_ARCHITECTURE: &str = "TestkitPlannedMedia";

/// The functions of the suite's media model's calls.
pub(super) const MEDIA_FUNCTIONS: [&str; 3] = ["encode", "denoise", "decode_video"];

/// A configuration-only checkpoint of the suite's media model: a `config.json` that names its
/// architecture and nothing else, which the scheduler opens over no shard.
///
/// Each test process owns an isolated temporary directory so parallel test executables never
/// race on writing the same `config.json`.
fn media_checkpoint() -> std::path::PathBuf {
    static DIR: OnceLock<tempfile::TempDir> = OnceLock::new();

    DIR.get_or_init(|| {
        let dir = tempfile::Builder::new()
            .prefix("media-checkpoint-")
            .tempdir_in(env!("CARGO_TARGET_TMPDIR"))
            .expect("the checkpoint's directory is made");
        let config = format!("{{\"architectures\": [\"{MEDIA_ARCHITECTURE}\"]}}");
        std::fs::write(dir.path().join("config.json"), config)
            .expect("the checkpoint's config is written");
        dir
    })
    .path()
    .to_path_buf()
}

/// The checkpoint of the suite's media model as its schedulers ask it: one opening, which every
/// scheduler's model and every generation's graphs name.
pub(super) fn media_model() -> Arc<weights::Checkpoint> {
    static MODEL: OnceLock<Arc<weights::Checkpoint>> = OnceLock::new();

    Arc::clone(
        MODEL.get_or_init(|| Arc::new(weights::Checkpoint::config_only(&media_checkpoint()))),
    )
}

/// The architecture of the suite's variable-step token model (`tests/deployment`), whose
/// `Model::next` reads `Request::extra("step_width")` to pick per-request `(function, positions)`.
pub(crate) const ADAPTIVE_ARCHITECTURE: &str = "TestkitAdaptiveToken";

fn adaptive_checkpoint() -> std::path::PathBuf {
    static DIR: OnceLock<tempfile::TempDir> = OnceLock::new();

    DIR.get_or_init(|| {
        let dir = tempfile::Builder::new()
            .prefix("adaptive-checkpoint-")
            .tempdir_in(env!("CARGO_TARGET_TMPDIR"))
            .expect("the checkpoint's directory is made");
        let config = format!("{{\"architectures\": [\"{ADAPTIVE_ARCHITECTURE}\"]}}");
        std::fs::write(dir.path().join("config.json"), config)
            .expect("the checkpoint's config is written");
        dir
    })
    .path()
    .to_path_buf()
}

/// The config-only checkpoint for [`ADAPTIVE_ARCHITECTURE`].
pub(super) fn adaptive_model() -> Arc<weights::Checkpoint> {
    static MODEL: OnceLock<Arc<weights::Checkpoint>> = OnceLock::new();

    Arc::clone(
        MODEL.get_or_init(|| Arc::new(weights::Checkpoint::config_only(&adaptive_checkpoint()))),
    )
}

/// A media request of `steps` denoising steps, which writes no cache and reads none, as the
/// daemon submits a video request a model's processor lowered.
pub(crate) fn media_request(id: u64, steps: u32) -> proto::request::MediaRequest {
    proto::request::MediaRequest {
        request_id: RequestId(id),
        trace: 0,
        priority: 0,
        media: hlse::request::Media {
            width: 64,
            height: 64,
            frames: 8,
            fps: 8,
            seed: id,
            steps,
            units: 1,
            prompt: vec![1, 2, 3],
            ..hlse::request::Media::default()
        },
        cache: proto::request::CachePolicy::default(),
        containers: Vec::new(),
    }
}

/// The generation limits of every deployment: room for the images and scores a case asks for.
pub(super) fn limits() -> GenerationLimits {
    GenerationLimits {
        features: GenerationFeatures::all(),
        max_vae_grid_tokens: 1 << 16,
        max_vit_grid_tokens: 1 << 16,
        max_latent_feature_bytes: 1 << 30,
        max_vision_feature_bytes: 1 << 30,
        encoder_cache_entries: 64,
        max_logprobs: 8,
    }
}

pub(super) fn group_id(index: usize) -> GroupId {
    GroupId(index as u8)
}

pub(super) fn index(at: usize) -> u8 {
    u8::try_from(at).unwrap()
}

/// What the fake's batches return beside its own rule (`testkit::executor::output_of`).
#[derive(Default)]
pub(super) struct Rule {
    /// Per request, the tokens its sampling calls sample, in order; the fake's draw after them.
    pub(super) text: HashMap<RequestId, VecDeque<u32>>,
    /// Per request, the failure every later call of it returns.
    pub(super) failing: HashMap<RequestId, (ErrorCode, Option<String>)>,
    /// The microseconds of copy-stream time each batch's workers observe, when a case states
    /// them ([`Harness::observe_copies`]).
    pub(super) copy_us: Option<u64>,
}

/// A batch's output: the fake's rule, with each call of a failing request failed, the tokens a
/// verification's row holds past its first accepted where the host staged them, and a scripted
/// token in place of the one the call samples.
pub(super) fn respond(
    rule: &Mutex<Rule>,
    batch: &ScheduleOutput,
) -> Result<BatchOutput, engine::Error> {
    let mut output = output_of(batch, None);
    let mut rule = lock(rule);
    if let Some(us) = rule.copy_us {
        let copy = StreamTime {
            stream: "copy".to_owned(),
            state: "busy".to_owned(),
        };
        output.forward_stats = Some(ForwardStats {
            stream_us: BTreeMap::from([(copy, us)]),
            ..ForwardStats::default()
        });
    }
    let token = matches!(batch.function.as_ref(), "prefill" | "decode" | "verify");

    for (index, call) in output.calls.iter_mut().enumerate() {
        let Some(id) = batch.requests.get(index).copied() else {
            continue;
        };
        if let Some((code, message)) = rule.failing.get(&id).cloned() {
            *call = CallOutput {
                status: CallStatus::Error,
                error_code: Some(code),
                error_message: message,
                tokens: Vec::new(),
                token_logprobs: Vec::new(),
                prompt_logprobs: Vec::new(),
                ..call.clone()
            };
            continue;
        }
        if !token || call.tokens.is_empty() {
            continue;
        }

        let mut tokens = if batch.function == "verify" {
            drafts_of(batch, index)
        } else {
            Vec::new()
        };
        let sampled = rule
            .text
            .get_mut(&id)
            .and_then(VecDeque::pop_front)
            .unwrap_or(call.tokens[0]);
        tokens.push(sampled);
        call.token_logprobs = tokens.iter().map(|token| scored(*token)).collect();
        call.tokens = tokens;
    }
    Ok(output)
}

/// The drafts call `index` of a verification carried: its input ids after its first.
fn drafts_of(batch: &ScheduleOutput, index: usize) -> Vec<u32> {
    let rows = &batch.columns.rows;
    let Some(call) = rows.calls.get(index) else {
        return Vec::new();
    };
    let offset = |row: u32| {
        let at = rows.query_offsets.get(row as usize).copied().unwrap_or(0);
        usize::try_from(at).unwrap_or(0)
    };
    let span = offset(call.rows.start)..offset(call.rows.end);
    let ids = batch.columns.input_ids.get(span).unwrap_or_default();
    ids.iter()
        .skip(1)
        .filter_map(|id| u32::try_from(*id).ok())
        .collect()
}

/// The harness's time of one step: a tenth of the scheduler's floor of a withheld placement's
/// bound (a millisecond), so a placement the pool gives a few turns late launches with its answer
/// and one it withholds for ten steps is set aside.
pub(super) const STEP_TIME: Duration = Duration::from_micros(100);

/// Whether the buffer pool responds to `request`: every request but a reply to what it asked
/// (`Answer`, `Moved`), which consumes its question or move and is responded to by nothing.
pub(super) fn responded_to(request: &runtime::Request) -> bool {
    !matches!(
        request,
        runtime::Request::Reply { .. } | runtime::Request::Moved { .. }
    )
}

/// The span of request `id`'s row in token batch `batch`, in the batch's token columns: its
/// first token to its end. `None` when the batch carries no token row of it.
pub(crate) fn row_span(batch: &ScheduleOutput, id: RequestId) -> Option<Range<usize>> {
    let rows = &batch.columns.rows;
    let row = batch.requests.iter().position(|of| *of == id)?;
    let call = rows.calls.get(row)?;
    let offset = |at: u32| {
        let offset = rows.query_offsets.get(at as usize)?;
        usize::try_from(*offset).ok()
    };
    Some(offset(call.rows.start)?..offset(call.rows.end)?)
}

/// The cache positions request `id`'s row in token batch `batch` writes, `-1` where it writes
/// none; empty when the batch carries no token row of it.
pub(crate) fn row_positions(batch: &ScheduleOutput, id: RequestId) -> Vec<i32> {
    let positions = &batch.columns.rows.cache_positions;
    let span = row_span(batch, id).and_then(|span| positions.get(span));
    span.unwrap_or_default().to_vec()
}

/// The prompt of request `id` of `tokens` tokens: ids below the fake's sampled window, which no
/// other request's prompt of that length shares.
pub(crate) fn prompt(id: u64, tokens: u32) -> Vec<u32> {
    // Wrapping: a warm-up request's id lies at the top of the id space.
    (0..tokens)
        .map(|at| 10 + (id as u32).wrapping_mul(97).wrapping_add(at) % 900)
        .collect()
}

/// Token request `id` that may generate `max_tokens` tokens, whose prompt is request `of`'s
/// prompt of `prompt_tokens` tokens: it reads the blocks that request committed.
pub(crate) fn sharing(
    id: u64,
    of: u64,
    prompt_tokens: u32,
    max_tokens: usize,
) -> GenerationRequest {
    GenerationRequest {
        prompt_token_ids: prompt(of, prompt_tokens),
        ..token(id, prompt_tokens, max_tokens)
    }
}

/// Token request `id` of a prompt of `prompt_tokens` tokens ([`prompt`]) that may generate
/// `max_tokens` tokens, sampled greedily, with the default cache policy.
pub(crate) fn token(id: u64, prompt_tokens: u32, max_tokens: usize) -> GenerationRequest {
    GenerationRequest {
        trace: 0,
        request_id: RequestId(id),
        prompt_token_ids: prompt(id, prompt_tokens),
        multimodal_inputs: Default::default(),
        sampling: Default::default(),
        max_und_tokens: max_tokens,
        priority: 0,
        cache: Default::default(),
        generated_token_ids: Vec::new(),
        adapter: 0,
        transfer: false,
        lend: None,
        extras: Default::default(),
    }
}

/// Chat request `id`: [`token`] with one image in the middle of its prompt, whose vision encoder
/// writes a block of `image_tokens` cache rows.
pub(crate) fn chat_image(
    id: u64,
    prompt_tokens: u32,
    image_tokens: u32,
    max_tokens: usize,
) -> GenerationRequest {
    let mut request = token(id, prompt_tokens, max_tokens);
    let mut digest = [0; 32];
    digest[..8].copy_from_slice(&id.to_le_bytes());
    request.multimodal_inputs.images = vec![ImageInput {
        digest,
        encoded: b"image".to_vec(),
        position: prompt_tokens / 2,
        num_positions: image_tokens,
        encoders: vec![ImageEncoderInput {
            encoder: ImageEncoder::Vision,
            num_cache_tokens: Some(image_tokens),
            max_cache_tokens: None,
            height: None,
            width: None,
        }],
    }];
    request
}
