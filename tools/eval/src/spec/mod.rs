//! The run specification: a profile the caller composes at use, in TOML.
//!
//! A profile holds an optional `root` (default `.`, relative to the file) and
//! `artifact_root` (where `run` writes without `--output-root`), and three
//! tables: `[servers.<name>]`, how to launch a deployment; `[benchmarks.<name>]`,
//! one measured point against a named server, with the changes a timeline load
//! applies as `[[benchmarks.<name>.changes]]`; and `[suites.<name>]`, benchmark
//! names in execution order. The repository holds no profile: each campaign
//! writes its own beside its results, and every bundle records the point it
//! measured (`run.json`).
//!
//! String values in server and benchmark tables may name the process
//! environment as `${NAME}` or `${NAME:-default}` ([`expand_environment`]).
//!
//! A server's launch and what a bundle records of it are apart ([`Launch`]): the
//! process receives every expanded value and the evaluator's environment, while
//! the bundle records the value only of a variable [`PUBLISHED_ENVIRONMENT`] or
//! the server's `publish_environment` names, the other variables by name, and a
//! command reference to an unpublished variable as written. A credential is
//! therefore given to a server through a variable, never written into a
//! benchmark table: a benchmark's values are its workload, recorded whole.
//! Every
//! path a benchmark states is relative to `root` unless absolute: its
//! `dataset_path`, `load.warmup_manifest`, `load.priming_manifest`,
//! `video.media_dir` and `video.reference_root`, each change's `package` directory, and a
//! `tokenizer` that names a directory under `root`. Unknown keys are refused in every table.

mod profile;

pub use profile::{expand_environment, launch, load, require_resolved, unresolved};

use std::collections::{BTreeMap, BTreeSet};
use std::ffi::OsString;
use std::path::PathBuf;
use std::str::FromStr;

use anyhow::{Context, Result, bail, ensure};
use indexmap::IndexMap;
use serde::{Deserialize, Deserializer, Serialize};
use serde_json::Value;

/// The endpoint a chat task posts to unless a point names another.
pub const CHAT_COMPLETIONS: &str = "/v1/chat/completions";
/// The image-generation endpoint of the OpenAI images API.
pub const IMAGES_GENERATIONS: &str = "/v1/images/generations";
/// HLSE's synchronous video endpoint, which responses with the MP4.
pub const VIDEOS_SYNC: &str = "/v1/videos/sync";

/// What a point requests and how it validates it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum TaskName {
    /// A streamed chat completion.
    Text,
    /// A streamed chat completion scored by its extracted final answer.
    Gsm8k,
    /// An image generated from text, by chat or the images API.
    T2i,
    /// An image edited from a source image.
    I2i,
    /// A text completion about an input image.
    I2t,
    /// A streamed response that interleaves text and images.
    Interleave,
    /// A video with its soundtrack, from HLSE's `/v1/videos` body.
    Video,
}

impl FromStr for TaskName {
    type Err = anyhow::Error;

    fn from_str(name: &str) -> Result<Self> {
        Ok(match name {
            "text" => Self::Text,
            "gsm8k" => Self::Gsm8k,
            "t2i" => Self::T2i,
            "i2i" => Self::I2i,
            "i2t" => Self::I2t,
            "interleave" => Self::Interleave,
            "video" => Self::Video,
            _ => {
                bail!("unknown task {name:?}; known: gsm8k, i2i, i2t, interleave, t2i, text, video")
            }
        })
    }
}

/// Whether a task takes an explicit output image count.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ImageCount {
    Required,
    Forbidden,
    Optional,
}

/// The point's fields a video point states: the output shape and soundtrack
/// every request is held to; the frame count may come from each row instead.
const STATED_VIDEO_FIELDS: [&str; 4] = ["size", "fps", "audio_sample_rate", "audio_channels"];

impl TaskName {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Text => "text",
            Self::Gsm8k => "gsm8k",
            Self::T2i => "t2i",
            Self::I2i => "i2i",
            Self::I2t => "i2t",
            Self::Interleave => "interleave",
            Self::Video => "video",
        }
    }

    fn endpoints(self) -> &'static [&'static str] {
        match self {
            Self::T2i => &[CHAT_COMPLETIONS, IMAGES_GENERATIONS],
            Self::Video => &[VIDEOS_SYNC, "/v1/videos"],
            _ => &[CHAT_COMPLETIONS],
        }
    }

    fn default_endpoint(self) -> &'static str {
        match self {
            Self::Video => VIDEOS_SYNC,
            _ => CHAT_COMPLETIONS,
        }
    }

    /// `sampling.stream` when a point states none.
    pub fn default_stream(self) -> bool {
        matches!(
            self,
            Self::Text | Self::Gsm8k | Self::I2t | Self::Interleave
        )
    }

    /// Whether a point may state an `image` settings table. The i2t task's
    /// input image comes from the row, and its output is text.
    fn accepts_image(self) -> bool {
        matches!(self, Self::T2i | Self::I2i | Self::Interleave)
    }

    fn accepts_question(self) -> bool {
        self == Self::I2t
    }

    fn image_count(self) -> ImageCount {
        match self {
            Self::T2i => ImageCount::Required,
            Self::I2i => ImageCount::Optional,
            _ => ImageCount::Forbidden,
        }
    }

    /// The endpoint a point posts to: the one it names, which the task must
    /// accept, else the task's default.
    pub(crate) fn check_endpoint(self, endpoint: Option<String>, context: &str) -> Result<String> {
        let chosen = endpoint.unwrap_or_else(|| self.default_endpoint().to_owned());
        ensure!(
            self.endpoints().contains(&chosen.as_str()),
            "{context}.endpoint must be one of: {}",
            self.endpoints().join(", ")
        );
        Ok(chosen)
    }

    pub(crate) fn check_question(
        self,
        question: Option<String>,
        context: &str,
    ) -> Result<Option<String>> {
        let Some(question) = question else {
            return Ok(None);
        };
        ensure!(
            self.accepts_question(),
            "{context}.question is not valid for task {}",
            self.as_str()
        );
        ensure!(
            !question.is_empty(),
            "{context}.question must be a non-empty string"
        );
        Ok(Some(question))
    }

    pub(crate) fn check_image(self, image: &Image, context: &str) -> Result<()> {
        ensure!(
            !image.is_stated() || self.accepts_image(),
            "{context}.image is not valid for this task"
        );
        match self.image_count() {
            ImageCount::Required => {
                ensure!(
                    image.image_count.is_some(),
                    "{context} requires image.image_count"
                );
            }
            ImageCount::Forbidden => ensure!(
                image.image_count.is_none(),
                "{context} does not declare a per-request image count"
            ),
            ImageCount::Optional => {}
        }
        Ok(())
    }

    /// A video point states the output shape and soundtrack it measures; other
    /// tasks build no video request and take any settings.
    pub(crate) fn check_video(self, video: &Video, context: &str) -> Result<()> {
        if self != Self::Video {
            return Ok(());
        }
        let stated = [
            video.size.is_some(),
            video.fps.is_some(),
            video.audio_sample_rate.is_some(),
            video.audio_channels.is_some(),
        ];
        let missing: Vec<&str> = STATED_VIDEO_FIELDS
            .iter()
            .zip(stated)
            .filter(|(_, stated)| !stated)
            .map(|(name, _)| *name)
            .collect();
        ensure!(
            missing.is_empty(),
            "{context}: a video point states its output shape and soundtrack and requires {missing:?}"
        );
        Ok(())
    }
}

/// A dataset format.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DatasetKind {
    /// JSON Lines objects in file order, each with `id`, `prompt` and the
    /// optional fields of `Example`.
    Jsonl,
    /// ShareGPT's first two turns of each conversation, seeded, with their
    /// token counts under the point's tokenizer.
    ShareGpt,
    /// GSM8K's test split in file order, with each row's reference answer.
    Gsm8k,
    /// MJHQ-30K's prompts, seeded.
    Mjhq,
    /// PIE-Bench's image-editing pairs, seeded, as PNG.
    PieBench,
    /// Beans' photographs, seeded, as JPEG, each asked the point's question.
    Beans,
    /// UEval's prompts, seeded.
    Ueval,
    /// One prompt of exactly `video.prompt_tokens` tokens under the point's
    /// tokenizer, built from the base and filler texts of the file
    /// `dataset_path` names, repeated `num_prompts` times.
    FixedLength,
}

impl DatasetKind {
    /// The format a point names.
    ///
    /// # Errors
    ///
    /// For an unknown name.
    pub fn of(name: &str) -> Result<Self> {
        Ok(match name {
            "jsonl" => Self::Jsonl,
            "sharegpt" => Self::ShareGpt,
            "gsm8k" => Self::Gsm8k,
            "mjhq" => Self::Mjhq,
            "pie-bench" => Self::PieBench,
            "beans" => Self::Beans,
            "ueval" => Self::Ueval,
            "fixed-length" => Self::FixedLength,
            _ => bail!(
                "unknown dataset {name:?}; known: beans, fixed-length, gsm8k, jsonl, mjhq, pie-bench, sharegpt, ueval"
            ),
        })
    }

    pub fn requires_tokenizer(self) -> bool {
        matches!(self, Self::ShareGpt | Self::FixedLength)
    }

    pub fn requires_path(self) -> bool {
        matches!(self, Self::Jsonl | Self::FixedLength)
    }

    /// The point's path and tokenizer as this format needs them; an empty
    /// string counts as unset.
    pub(crate) fn check_point(
        self,
        tokenizer: Option<&str>,
        dataset_path: Option<&str>,
        context: &str,
    ) -> Result<()> {
        ensure!(
            !self.requires_tokenizer() || tokenizer.is_some_and(|tokenizer| !tokenizer.is_empty()),
            "{context}.tokenizer is required for dataset {}",
            self.name()
        );
        ensure!(
            !self.requires_path() || dataset_path.is_some_and(|path| !path.is_empty()),
            "{context}.dataset_path is required for dataset {}",
            self.name()
        );
        Ok(())
    }

    fn name(self) -> &'static str {
        match self {
            Self::Jsonl => "jsonl",
            Self::ShareGpt => "sharegpt",
            Self::Gsm8k => "gsm8k",
            Self::Mjhq => "mjhq",
            Self::PieBench => "pie-bench",
            Self::Beans => "beans",
            Self::Ueval => "ueval",
            Self::FixedLength => "fixed-length",
        }
    }
}

/// A validated profile.
#[derive(Debug, Clone)]
pub struct Profile {
    /// The directory the profile's relative paths resolve against.
    pub root: PathBuf,
    /// The default parent of the points' result directories.
    pub artifact_root: Option<PathBuf>,
    pub servers: IndexMap<String, Server>,
    pub benchmarks: IndexMap<String, Point>,
    pub suites: IndexMap<String, Vec<String>>,
}

impl Profile {
    /// The points a benchmark or suite name selects, in order; a benchmark
    /// name takes precedence over a suite of the same name.
    ///
    /// # Errors
    ///
    /// When `selection` names neither.
    pub fn selected(&self, selection: &str) -> Result<Vec<&Point>> {
        if let Some(point) = self.benchmarks.get(selection) {
            return Ok(vec![point]);
        }
        let Some(suite) = self.suites.get(selection) else {
            let mut known: Vec<&str> = self
                .benchmarks
                .keys()
                .chain(self.suites.keys())
                .map(String::as_str)
                .collect();
            known.sort_unstable();
            known.dedup();
            bail!(
                "unknown benchmark or suite {selection:?}; known: {}",
                known.join(", ")
            );
        };
        Ok(suite.iter().map(|name| &self.benchmarks[name]).collect())
    }
}

/// One deployment: a single server process, or independent replicas, each a
/// complete single-process server on its own devices, between which the
/// client routes requests.
///
/// A process is ready once its listener accepts a connection and, when
/// `ready_path` names one, that path responds 200. A process with `ready_fd`
/// reports its readiness records instead (`docs/admin.md`, Listeners): the
/// harness appends `--ready-fd N` to its command, the process is ready once a
/// record states that it serves, and the record's admin endpoint is the Unix
/// socket whose `/admin/query` the run reads the deployment's observations
/// from.
#[derive(Debug, Clone, Serialize)]
pub struct Server {
    pub name: String,
    pub command: Vec<String>,
    /// The command as a bundle records it: each environment reference expanded
    /// only when it names a published variable ([`Server::published`]), every
    /// other one left as written (`${NAME}`).
    pub published_command: Vec<String>,
    pub host: String,
    pub port: u16,
    pub environment: BTreeMap<String, String>,
    /// The environment variables whose values a bundle records: the ones of
    /// [`PUBLISHED_ENVIRONMENT`] and those the table names in
    /// `publish_environment`. Every other variable the process is given is
    /// recorded by name alone.
    pub published: BTreeSet<String>,
    pub replicas: Vec<Server>,
    pub ready_path: Option<String>,
    pub ready_fd: bool,
    /// Seconds to wait after SIGTERM before escalating to SIGKILL when stopping the server.
    pub stop_grace_s: f64,
    /// Seconds to wait for one TCP connect attempt when probing a non-`ready_fd` server.
    pub ready_connect_timeout_s: f64,
    /// Seconds to wait for an HTTP `ready_path` probe response.
    pub ready_probe_timeout_s: f64,
    /// Retry interval in seconds between TCP/HTTP readiness probes for non-`ready_fd` servers.
    pub ready_retry_interval_s: f64,
}

impl Server {
    /// The single-process servers the deployment is made of.
    pub fn instances(&self) -> Vec<&Server> {
        if self.replicas.is_empty() {
            vec![self]
        } else {
            self.replicas.iter().collect()
        }
    }

    /// The HTTP origin of a single process.
    pub fn base_url(&self) -> String {
        format!("http://{}:{}", self.host, self.port)
    }

    /// Every origin requests may be routed to.
    pub fn base_urls(&self) -> Vec<String> {
        self.instances()
            .iter()
            .map(|instance| instance.base_url())
            .collect()
    }
}

/// A protected metric: a dotted path into the summary's `metrics` and the
/// direction in which it improves.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Metric {
    pub path: Vec<String>,
    pub direction: Direction,
}

impl Metric {
    /// The dotted path.
    pub fn name(&self) -> String {
        self.path.join(".")
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Direction {
    Higher,
    Lower,
}

/// Arrivals, concurrency, warm-up and the seed of a point's load.
///
/// `num_prompts` measured rows resolve exactly; a timeline load
/// (`duration_s`) cycles over them, its request `n` taking row
/// `n mod num_prompts`, issues requests from its start until `duration_s`
/// later (or `settle_s` after its last change ended, when later) and then waits
/// for every stream to end. `request_rate` is the mean Poisson rate in requests
/// per second; unbounded, every request is submitted at once, or a timeline load
/// runs a closed loop of `max_concurrency` streams. `warmup_requests` concurrent
/// requests of the first row complete before measurement, unless a
/// `warmup_manifest` (JSON Lines rows) replaces them. `seed` seeds the datasets
/// that shuffle, the arrival intervals and the generation seed of image or video
/// rows that state none.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct Load {
    pub num_prompts: usize,
    #[serde(deserialize_with = "rate", serialize_with = "rate_out")]
    pub request_rate: f64,
    pub max_concurrency: Option<usize>,
    pub warmup_requests: usize,
    pub seed: u64,
    pub warmup_manifest: Option<String>,
    pub priming_manifest: Option<String>,
    pub request_timeout_s: f64,
    pub duration_s: Option<f64>,
    pub settle_s: f64,
    /// In a closed loop, how long a stream waits after a request that failed
    /// before it issues its next: a client's retry interval, so a server that
    /// refuses connections is not offered requests as fast as they fail.
    pub failure_delay_s: f64,
    /// In a timeline load, how long the deployment is left without a request
    /// after the warm-up and again after the last stream ended, so that what
    /// it holds at rest can be read before and after the measured load; the
    /// timeline records each interval as `quiet`.
    pub quiet_s: f64,
    /// Idle timeout in seconds for the HTTP client connection pool (`0` disables idle pooling).
    pub pool_idle_timeout_s: f64,
    /// Timeout in seconds for fetching the server's `GET /version` metadata.
    pub version_timeout_s: f64,
    /// GPU telemetry sampling interval in seconds during the measured load.
    pub gpu_interval_s: f64,
    /// Retry interval in seconds before reopening a broken admin event subscription.
    pub event_retry_s: f64,
    /// A timeline load whose traffic shifts: the mixes in turn, repeated until
    /// the load stops issuing. Empty: every row at `request_rate` throughout.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub mix: Vec<Mix>,
}

/// One interval of a shifting timeline load: for `duration_s`, Poisson
/// arrivals at `request_rate` of the rows whose `metadata.mix` is `name`, in
/// their file order, request `n` of the mix taking its row `n mod rows`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Mix {
    pub name: String,
    pub duration_s: f64,
    pub request_rate: f64,
}

impl Default for Load {
    fn default() -> Self {
        Self {
            num_prompts: 1000,
            request_rate: f64::INFINITY,
            max_concurrency: None,
            warmup_requests: 1,
            seed: 42,
            warmup_manifest: None,
            priming_manifest: None,
            request_timeout_s: 6.0 * 60.0 * 60.0,
            duration_s: None,
            settle_s: 0.0,
            failure_delay_s: 1.0,
            quiet_s: 0.0,
            pool_idle_timeout_s: 2.0,
            version_timeout_s: 15.0,
            gpu_interval_s: 0.5,
            event_retry_s: 1.0,
            mix: Vec::new(),
        }
    }
}

impl Load {
    pub(crate) fn check(&self) -> Result<()> {
        ensure!(self.num_prompts >= 1, "num_prompts must be positive");
        ensure!(
            self.request_rate > 0.0 && !self.request_rate.is_nan(),
            "request_rate must be positive"
        );
        ensure!(
            self.max_concurrency != Some(0),
            "max_concurrency must be positive"
        );
        ensure!(
            u32::try_from(self.seed).is_ok(),
            "seed must fit in an unsigned 32-bit integer (<= {})",
            u32::MAX
        );
        ensure!(
            self.request_timeout_s.is_finite() && self.request_timeout_s > 0.0,
            "request_timeout_s must be finite and positive"
        );
        if let Some(duration) = self.duration_s {
            ensure!(
                duration.is_finite() && duration > 0.0,
                "duration_s must be finite and positive"
            );
            // Unbounded arrivals over a duration would never stop arriving;
            // a closed loop's streams are its concurrency.
            ensure!(
                self.request_rate.is_finite() || self.max_concurrency.is_some(),
                "a timeline load at an unbounded request_rate is a closed loop and needs \
                 max_concurrency, its streams"
            );
        }
        ensure!(
            self.settle_s.is_finite() && self.settle_s >= 0.0,
            "settle_s must be finite and non-negative"
        );
        ensure!(
            self.settle_s == 0.0 || self.duration_s.is_some(),
            "settle_s applies only with duration_s"
        );
        ensure!(
            self.failure_delay_s.is_finite() && self.failure_delay_s >= 0.0,
            "failure_delay_s must be finite and non-negative"
        );
        ensure!(
            self.quiet_s.is_finite() && self.quiet_s >= 0.0,
            "quiet_s must be finite and non-negative"
        );
        ensure!(
            self.quiet_s == 0.0 || self.duration_s.is_some(),
            "quiet_s applies only with duration_s"
        );
        ensure!(
            self.pool_idle_timeout_s.is_finite() && self.pool_idle_timeout_s >= 0.0,
            "pool_idle_timeout_s must be finite and non-negative"
        );
        ensure!(
            self.version_timeout_s.is_finite() && self.version_timeout_s > 0.0,
            "version_timeout_s must be finite and positive"
        );
        ensure!(
            self.gpu_interval_s.is_finite() && self.gpu_interval_s > 0.0,
            "gpu_interval_s must be finite and positive"
        );
        ensure!(
            self.event_retry_s.is_finite() && self.event_retry_s > 0.0,
            "event_retry_s must be finite and positive"
        );
        if !self.mix.is_empty() {
            ensure!(
                self.duration_s.is_some() && self.request_rate.is_finite(),
                "a load's mix applies to a timeline load at a finite request_rate"
            );
            for mix in &self.mix {
                ensure!(
                    mix.duration_s.is_finite() && mix.duration_s > 0.0,
                    "mix {:?}: duration_s must be finite and positive",
                    mix.name
                );
                ensure!(
                    mix.request_rate.is_finite() && mix.request_rate > 0.0,
                    "mix {:?}: request_rate must be finite and positive",
                    mix.name
                );
            }
        }
        Ok(())
    }

    /// Whether the load is a timeline load.
    pub fn timeline(&self) -> bool {
        self.duration_s.is_some()
    }
}

/// `request_rate` is a number, TOML's `inf`, or the string `"inf"`.
fn rate<'de, D: Deserializer<'de>>(deserializer: D) -> Result<f64, D::Error> {
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum Rate {
        Number(f64),
        Text(String),
    }
    match Rate::deserialize(deserializer)? {
        Rate::Number(value) => Ok(value),
        Rate::Text(text) if text == "inf" => Ok(f64::INFINITY),
        Rate::Text(text) => Err(serde::de::Error::custom(format!(
            "request_rate must be a number or \"inf\", got {text:?}"
        ))),
    }
}

/// JSON has no infinity: an unbounded rate is written as `"inf"`.
fn rate_out<S: serde::Serializer>(value: &f64, serializer: S) -> Result<S::Ok, S::Error> {
    if value.is_infinite() {
        serializer.serialize_str("inf")
    } else {
        serializer.serialize_f64(*value)
    }
}

/// When a timeline change triggers: at a fixed time from load start, or after
/// an earlier change ends (or enters an update phase).
#[derive(Debug, Clone, PartialEq)]
pub enum Trigger {
    /// Fires at `at_s` seconds from the load's start.
    At { at_s: f64 },
    /// Fires `delay_s` seconds after `after` ends, or after `after`'s update
    /// enters `phase` when `phase` is stated.
    After {
        after: String,
        phase: Option<String>,
        delay_s: f64,
    },
}

/// Which streams a `cancel` change disconnects from a closed loop.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum CancelOrder {
    #[default]
    Oldest,
    Newest,
}

/// What a timeline change does when triggered.
#[derive(Debug, Clone, PartialEq)]
pub enum Action {
    /// Applies a deployment package by running `<executable> serve <package>`.
    Package(String),
    /// Sends a POSIX signal to the one process matching `process` (locally or
    /// on `host` over ssh).
    Signal {
        signal: String,
        process: String,
        host: Option<String>,
    },
    /// Runs an arbitrary command in the deployment's working directory and
    /// environment.
    Command(Vec<String>),
    /// Disconnects `count` in-flight closed-loop streams in `order`.
    Cancel { count: usize, order: CancelOrder },
}

/// One change a timeline load applies to the deployment as it runs.
///
/// Deserializes from and serializes to the flat TOML/JSON table format while
/// enforcing mutually exclusive triggers and actions by type.
#[derive(Debug, Clone, PartialEq)]
pub struct Change {
    pub name: String,
    pub trigger: Trigger,
    pub action: Action,
    pub configuration: Option<String>,
    pub trial_configuration: Option<String>,
}

/// Flat wire representation of [`Change`] for TOML/JSON serde compatibility.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawChange {
    name: String,
    #[serde(default)]
    at_s: Option<f64>,
    #[serde(default)]
    after: Option<String>,
    #[serde(default)]
    phase: Option<String>,
    #[serde(default)]
    delay_s: f64,
    #[serde(default)]
    package: Option<String>,
    #[serde(default)]
    signal: Option<String>,
    #[serde(default)]
    process: Option<String>,
    #[serde(default)]
    host: Option<String>,
    #[serde(default)]
    command: Vec<String>,
    #[serde(default)]
    cancel: Option<usize>,
    #[serde(default)]
    cancel_order: Option<CancelOrder>,
    #[serde(default)]
    configuration: Option<String>,
    #[serde(default)]
    trial_configuration: Option<String>,
}

impl TryFrom<RawChange> for Change {
    type Error = anyhow::Error;

    fn try_from(raw: RawChange) -> Result<Self> {
        ensure!(!raw.name.is_empty(), "a change needs a name");
        let trigger = match (raw.at_s, raw.after) {
            (Some(at_s), None) => {
                ensure!(
                    at_s.is_finite() && at_s >= 0.0,
                    "at_s must be finite and non-negative"
                );
                ensure!(
                    raw.phase.is_none() && raw.delay_s == 0.0,
                    "phase and delay_s count from the change after"
                );
                Trigger::At { at_s }
            }
            (None, Some(after)) => {
                ensure!(
                    raw.delay_s.is_finite() && raw.delay_s >= 0.0,
                    "delay_s must be finite and non-negative"
                );
                Trigger::After {
                    after,
                    phase: raw.phase,
                    delay_s: raw.delay_s,
                }
            }
            _ => bail!("a change states exactly one of at_s and after"),
        };

        let action_count = usize::from(raw.package.is_some())
            + usize::from(raw.signal.is_some())
            + usize::from(!raw.command.is_empty())
            + usize::from(raw.cancel.is_some());
        ensure!(
            action_count == 1,
            "a change states exactly one of package, signal, command and cancel"
        );
        ensure!(
            raw.signal.is_some() == raw.process.is_some(),
            "signal and process go together"
        );
        if let Some(host) = &raw.host {
            ensure!(
                raw.signal.is_some() && !host.is_empty() && !host.starts_with('-'),
                "host names the host of a signal's process"
            );
        }
        ensure!(
            raw.cancel_order.is_none() || raw.cancel.is_some(),
            "cancel_order applies only with cancel"
        );

        let action = if let Some(package) = raw.package {
            ensure!(!package.is_empty(), "package must name a package's address");
            Action::Package(package)
        } else if let Some(signal) = raw.signal {
            ensure!(
                SIGNALS.iter().any(|(name, _)| *name == signal),
                "unknown signal {signal:?}"
            );
            let process = raw.process.context("signal and process go together")?;
            regex::Regex::new(&process).context("process is not a pattern")?;
            Action::Signal {
                signal,
                process,
                host: raw.host,
            }
        } else if !raw.command.is_empty() {
            Action::Command(raw.command)
        } else {
            let count = raw.cancel.context("a change states an action")?;
            ensure!(count > 0, "cancel must be a positive number of streams");
            Action::Cancel {
                count,
                order: raw.cancel_order.unwrap_or_default(),
            }
        };

        ensure!(
            raw.configuration.as_deref() != Some(""),
            "configuration must be a non-empty name"
        );
        ensure!(
            raw.trial_configuration.as_deref() != Some(""),
            "trial_configuration must be a non-empty name"
        );
        ensure!(
            raw.configuration.is_none() || raw.trial_configuration.is_none(),
            "a change states at most one of configuration and trial_configuration"
        );
        Ok(Self {
            name: raw.name,
            trigger,
            action,
            configuration: raw.configuration,
            trial_configuration: raw.trial_configuration,
        })
    }
}

impl<'de> Deserialize<'de> for Change {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let raw = RawChange::deserialize(deserializer)?;
        Self::try_from(raw).map_err(serde::de::Error::custom)
    }
}

impl Serialize for Change {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeMap as _;
        let mut map = serializer.serialize_map(None)?;
        map.serialize_entry("name", &self.name)?;
        match &self.trigger {
            Trigger::At { at_s } => {
                map.serialize_entry("at_s", at_s)?;
            }
            Trigger::After {
                after,
                phase,
                delay_s,
            } => {
                map.serialize_entry("after", after)?;
                if let Some(phase) = phase {
                    map.serialize_entry("phase", phase)?;
                }
                map.serialize_entry("delay_s", delay_s)?;
            }
        }
        match &self.action {
            Action::Package(package) => {
                map.serialize_entry("package", package)?;
            }
            Action::Signal {
                signal,
                process,
                host,
            } => {
                map.serialize_entry("signal", signal)?;
                map.serialize_entry("process", process)?;
                if let Some(host) = host {
                    map.serialize_entry("host", host)?;
                }
            }
            Action::Command(command) => {
                map.serialize_entry("command", command)?;
            }
            Action::Cancel { count, order } => {
                map.serialize_entry("cancel", count)?;
                map.serialize_entry("cancel_order", order)?;
            }
        }
        if let Some(configuration) = &self.configuration {
            map.serialize_entry("configuration", configuration)?;
        }
        if let Some(trial) = &self.trial_configuration {
            map.serialize_entry("trial_configuration", trial)?;
        }
        map.end()
    }
}

/// The signals a change may send, by name.
pub const SIGNALS: &[(&str, i32)] = &[
    ("SIGSTOP", libc::SIGSTOP),
    ("SIGCONT", libc::SIGCONT),
    ("SIGTERM", libc::SIGTERM),
    ("SIGKILL", libc::SIGKILL),
    ("SIGINT", libc::SIGINT),
    ("SIGHUP", libc::SIGHUP),
    ("SIGUSR1", libc::SIGUSR1),
    ("SIGUSR2", libc::SIGUSR2),
    ("SIGQUIT", libc::SIGQUIT),
];

impl Change {
    /// Whether the change uses the admin socket: to wait for an update's
    /// phase.
    pub fn calls_admin(&self) -> bool {
        matches!(self.trigger, Trigger::After { phase: Some(_), .. })
    }

    /// Whether the change signals a local process of the deployment rather
    /// than a process on a remote host.
    pub fn is_local_signal(&self) -> bool {
        matches!(self.action, Action::Signal { host: None, .. })
    }

    /// The earlier change this change depends on, if any.
    pub fn after(&self) -> Option<&str> {
        match &self.trigger {
            Trigger::After { after, .. } => Some(after.as_str()),
            Trigger::At { .. } => None,
        }
    }

    /// The number of streams cancelled when this change is a cancel action.
    pub fn cancel_count(&self) -> Option<usize> {
        match self.action {
            Action::Cancel { count, .. } => Some(count),
            _ => None,
        }
    }
}

/// Model sampling and the request fields a task adds beside it.
///
/// Chat requests carry the sampling parameters, optional ones left out when
/// unset, and `extra_body` merged last, so its keys override any field the task
/// sets. Image-generation requests carry only `extra_body`, video requests none
/// of these. `max_tokens` is the output limit of rows without their own. With
/// `ignore_eos`, the text and i2t tasks also hold the output to its fixed length.
/// `server_sampling = true` in a profile states that the server's own schedule
/// governs every request: `temperature`, `top_p` and `ignore_eos` are then unset
/// and no token-sampling control may be named.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct Sampling {
    pub temperature: Option<f64>,
    pub top_p: Option<f64>,
    pub top_k: Option<i64>,
    pub min_p: Option<f64>,
    pub repetition_penalty: Option<f64>,
    pub frequency_penalty: Option<f64>,
    pub presence_penalty: Option<f64>,
    pub sampling_seed: Option<i64>,
    pub ignore_eos: Option<bool>,
    pub max_tokens: Option<u64>,
    pub stream: bool,
    pub extra_body: serde_json::Map<String, Value>,
}

impl Default for Sampling {
    fn default() -> Self {
        Self {
            temperature: Some(0.0),
            top_p: Some(1.0),
            top_k: None,
            min_p: None,
            repetition_penalty: None,
            frequency_penalty: None,
            presence_penalty: None,
            sampling_seed: None,
            ignore_eos: Some(true),
            max_tokens: None,
            stream: true,
            extra_body: serde_json::Map::new(),
        }
    }
}

impl Sampling {
    pub(crate) fn check(&self) -> Result<()> {
        for (name, value) in [
            ("temperature", self.temperature),
            ("top_p", self.top_p),
            ("min_p", self.min_p),
            ("repetition_penalty", self.repetition_penalty),
            ("frequency_penalty", self.frequency_penalty),
            ("presence_penalty", self.presence_penalty),
        ] {
            if let Some(value) = value {
                ensure!(value.is_finite(), "{name} must be finite");
            }
        }
        Ok(())
    }
}

/// The request-level controls a point with server-owned sampling may not set:
/// every token-sampling parameter and `ignore_eos`. A seed only selects the
/// random stream the server's schedule draws from.
const TOKEN_SAMPLING_CONTROLS: &[&str] = &[
    "temperature",
    "top_p",
    "top_k",
    "min_p",
    "repetition_penalty",
    "frequency_penalty",
    "presence_penalty",
    "ignore_eos",
];

/// Image resolution, denoising, guidance and output count.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct Image {
    pub width: Option<u32>,
    pub height: Option<u32>,
    pub steps: Option<u32>,
    pub image_count: Option<u32>,
    pub guidance_scale: Option<f64>,
    pub image_guidance_scale: Option<f64>,
    pub cfg_norm: Option<String>,
    pub cfg_interval: Option<[f64; 2]>,
    pub timestep_shift: Option<f64>,
}

impl Image {
    pub(crate) fn check(&self) -> Result<()> {
        ensure!(self.steps != Some(0), "steps must be positive");
        ensure!(self.image_count != Some(0), "image_count must be positive");
        for (name, value) in [
            ("guidance_scale", self.guidance_scale),
            ("image_guidance_scale", self.image_guidance_scale),
            ("timestep_shift", self.timestep_shift),
        ] {
            if let Some(value) = value {
                ensure!(value.is_finite(), "{name} must be finite");
            }
        }
        if let Some([low, high]) = self.cfg_interval {
            ensure!(
                low.is_finite() && high.is_finite(),
                "cfg_interval values must be finite"
            );
        }
        Ok(())
    }

    /// Whether the point states any image setting.
    pub fn is_stated(&self) -> bool {
        *self != Self::default()
    }
}

/// The serving system a video point asks, by the API its requests take.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum VideoBackend {
    /// HLSE's `/v1/videos` body, sent as is.
    #[default]
    Hlse,
    /// vLLM-Omni's multipart form with its `extra_params` field.
    VllmOmni,
    /// SGLang's native JSON request.
    Sglang,
    /// FastVideo's request.
    Fastvideo,
}

impl VideoBackend {
    /// The schedule fields the backend receives. A baseline runs whatever
    /// schedule it is sent, so a point measuring one states each of these;
    /// FastVideo takes the sigma point count alone, its shifts coming from the
    /// checkpoint; HLSE's checkpoint fixes its schedule.
    fn schedule_fields(self) -> &'static [&'static str] {
        match self {
            Self::Hlse => &[],
            Self::Sglang | Self::VllmOmni => &VIDEO_SCHEDULE_FIELDS,
            Self::Fastvideo => &["num_inference_steps"],
        }
    }

    /// The requested-target fields the backend's native form takes beside or
    /// instead of the size and frame count.
    fn target_fields(self) -> &'static [&'static str] {
        match self {
            Self::Hlse => &[],
            Self::Sglang | Self::VllmOmni => &["aspect_ratio", "duration_seconds"],
            Self::Fastvideo => &["duration_seconds"],
        }
    }

    /// The request fields that define the generated work, which the video task
    /// sets from each request and `extra_params` therefore may not; `None` for a
    /// backend that takes no serving options.
    pub fn work_fields(self) -> Option<&'static [&'static str]> {
        match self {
            Self::VllmOmni => Some(&["task", "duration", "audio_flow_shift"]),
            Self::Sglang => Some(&[
                "model",
                "prompt",
                "seed",
                "task",
                "conditions",
                "target",
                "num_inference_steps",
                "flow_shift",
                "audio_flow_shift",
            ]),
            Self::Hlse | Self::Fastvideo => None,
        }
    }
}

/// The schedule fields a point may state: sigma points including the clean
/// endpoint, then the video and audio schedule shifts.
pub const VIDEO_SCHEDULE_FIELDS: [&str; 3] =
    ["num_inference_steps", "flow_shift", "audio_flow_shift"];

/// The generated video work and how a backend is asked for it.
///
/// A point states the output shape it measures: `size` (`"WxH"`, one of the
/// deployment's served sizes), `fps`, and the soundtrack's `audio_sample_rate`
/// and `audio_channels`; `num_frames` is the exact frame count of rows that
/// state none, sent verbatim. A baseline is asked for the same work in its own
/// form: `aspect_ratio` and `duration_seconds` are the requested target its form
/// names, stating the ratio and duration that resolve to the point's shape, and
/// `num_inference_steps`, `flow_shift` and `audio_flow_shift` the schedule it
/// runs; each backend states exactly the fields it takes. `reference_root` is
/// the directory the media paths of rows' `input_references` are relative to.
/// `parallel_decoding` marks a FastVideo point of a parallel-decoding student,
/// whose schedule FastVideo counts in fused-block forwards. `prompt_tokens` is
/// the length of prompts a fixed-length dataset synthesizes. `extra_params` adds
/// serving options a backend accepts to every request, never the fields that fix
/// the work.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct Video {
    pub size: Option<String>,
    pub num_frames: Option<u32>,
    pub fps: Option<u32>,
    pub audio_sample_rate: Option<u32>,
    pub audio_channels: Option<u32>,
    pub aspect_ratio: Option<String>,
    pub duration_seconds: Option<f64>,
    pub num_inference_steps: Option<u32>,
    pub flow_shift: Option<f64>,
    pub audio_flow_shift: Option<f64>,
    pub prompt_tokens: usize,
    pub backend: VideoBackend,
    /// Default native task name for non-HLSE backends when a dataset row does not set `task`.
    pub native_task: Option<String>,
    pub poll_interval_s: f64,
    /// Timeout in seconds for probing a generated video file with `ffprobe`/`ffmpeg`.
    pub probe_timeout_s: f64,
    /// Chunk size in bytes read per step when decoding generated video frames.
    pub decode_chunk_bytes: usize,
    pub media_dir: Option<String>,
    pub reference_root: Option<String>,
    pub parallel_decoding: bool,
    pub extra_params: serde_json::Map<String, Value>,
}

impl Default for Video {
    fn default() -> Self {
        Self {
            size: None,
            num_frames: None,
            fps: None,
            audio_sample_rate: None,
            audio_channels: None,
            aspect_ratio: None,
            duration_seconds: None,
            num_inference_steps: None,
            flow_shift: None,
            audio_flow_shift: None,
            prompt_tokens: 1000,
            backend: VideoBackend::Hlse,
            native_task: None,
            poll_interval_s: 0.1,
            probe_timeout_s: 60.0,
            decode_chunk_bytes: 32 * 1024 * 1024,
            media_dir: None,
            reference_root: None,
            parallel_decoding: false,
            extra_params: serde_json::Map::new(),
        }
    }
}

impl Video {
    pub(crate) fn check(&self) -> Result<()> {
        if let Some(size) = &self.size {
            parse_size(size)?;
        }
        for (name, value) in [
            ("num_frames", self.num_frames),
            ("fps", self.fps),
            ("audio_sample_rate", self.audio_sample_rate),
            ("audio_channels", self.audio_channels),
        ] {
            ensure!(value != Some(0), "video {name} must be a positive integer");
        }
        ensure!(
            self.prompt_tokens >= 1,
            "video prompt_tokens must be positive"
        );
        ensure!(
            self.poll_interval_s.is_finite() && self.poll_interval_s > 0.0,
            "poll_interval_s must be finite and positive"
        );
        ensure!(
            self.probe_timeout_s.is_finite() && self.probe_timeout_s > 0.0,
            "video probe_timeout_s must be finite and positive"
        );
        ensure!(
            self.decode_chunk_bytes >= 1,
            "video decode_chunk_bytes must be positive"
        );
        ensure!(
            self.native_task.as_deref() != Some(""),
            "video native_task must be a non-empty string"
        );
        // Only FastVideo's request counts steps by the checkpoint's kind.
        ensure!(
            !self.parallel_decoding || self.backend == VideoBackend::Fastvideo,
            "video parallel_decoding applies only to fastvideo"
        );

        // One interval between the noise and the clean endpoint is the
        // shortest schedule.
        if let Some(steps) = self.num_inference_steps {
            ensure!(
                steps >= 2,
                "video num_inference_steps counts sigma points including the clean endpoint \
                 and must be an integer of at least 2"
            );
        }
        for (name, shift) in [
            ("flow_shift", self.flow_shift),
            ("audio_flow_shift", self.audio_flow_shift),
        ] {
            if let Some(shift) = shift {
                ensure!(
                    shift.is_finite() && shift > 0.0,
                    "video {name} must be finite and positive"
                );
            }
        }
        let stated_schedule: Vec<&str> = VIDEO_SCHEDULE_FIELDS
            .into_iter()
            .filter(|name| self.schedule().contains_key(*name))
            .collect();
        stated_exactly(
            self.backend,
            &stated_schedule,
            self.backend.schedule_fields(),
            "runs the schedule it is sent and requires",
        )?;

        let mut stated_target = Vec::new();
        if self.aspect_ratio.is_some() {
            stated_target.push("aspect_ratio");
        }
        if let Some(seconds) = self.duration_seconds {
            ensure!(
                seconds.is_finite() && seconds > 0.0,
                "video duration_seconds must be finite and positive"
            );
            stated_target.push("duration_seconds");
        }
        stated_exactly(
            self.backend,
            &stated_target,
            self.backend.target_fields(),
            "names a requested target and requires",
        )?;

        match self.backend.work_fields() {
            None => ensure!(
                self.extra_params.is_empty(),
                "video extra_params apply only to sglang and vllm-omni"
            ),
            Some(fixed) => {
                let mut named: Vec<&str> = fixed
                    .iter()
                    .copied()
                    .filter(|field| self.extra_params.contains_key(*field))
                    .collect();
                named.sort_unstable();
                ensure!(named.is_empty(), "video extra_params may not set {named:?}");
            }
        }
        Ok(())
    }

    /// The stated schedule fields.
    pub fn schedule(&self) -> serde_json::Map<String, Value> {
        let mut schedule = serde_json::Map::new();
        if let Some(steps) = self.num_inference_steps {
            schedule.insert("num_inference_steps".into(), steps.into());
        }
        if let Some(shift) = self.flow_shift {
            schedule.insert("flow_shift".into(), shift.into());
        }
        if let Some(shift) = self.audio_flow_shift {
            schedule.insert("audio_flow_shift".into(), shift.into());
        }
        schedule
    }

    /// Whether the point states any video setting.
    pub fn is_stated(&self) -> bool {
        *self != Self::default()
    }
}

/// Refuses a backend that is missing one of `required` or is sent another.
fn stated_exactly(
    backend: VideoBackend,
    stated: &[&str],
    required: &[&str],
    missing_phrase: &str,
) -> Result<()> {
    let name = serde_json::to_value(backend)
        .ok()
        .and_then(|value| value.as_str().map(str::to_owned))
        .unwrap_or_default();
    let missing: Vec<&str> = required
        .iter()
        .copied()
        .filter(|field| !stated.contains(field))
        .collect();
    ensure!(
        missing.is_empty(),
        "video backend {name} {missing_phrase} {missing:?}"
    );
    let unsent: Vec<&str> = stated
        .iter()
        .copied()
        .filter(|field| !required.contains(field))
        .collect();
    ensure!(
        unsent.is_empty(),
        "video backend {name} cannot receive {unsent:?}"
    );
    Ok(())
}

/// The `(width, height)` of a `"WxH"` size in pixels.
///
/// # Errors
///
/// When the size is not two positive decimal integers joined by `x`.
pub fn parse_size(size: &str) -> Result<(u32, u32)> {
    let parsed = size.split_once('x').and_then(|(width, height)| {
        let digits =
            |text: &str| !text.is_empty() && text.bytes().all(|byte| byte.is_ascii_digit());
        if !digits(width) || !digits(height) {
            return None;
        }
        Some((width.parse::<u32>().ok()?, height.parse::<u32>().ok()?))
    });
    match parsed {
        Some((width, height)) if width > 0 && height > 0 => Ok((width, height)),
        _ => bail!("video size must be WxH in pixels, got {size:?}"),
    }
}

/// One fully resolved measurement point: its workload, task, server and the
/// metrics it protects.
#[derive(Debug, Clone, Serialize)]
pub struct Point {
    pub name: String,
    pub server: String,
    pub task: TaskName,
    pub model: String,
    pub dataset: String,
    pub dataset_revision: Option<String>,
    pub dataset_path: Option<String>,
    pub tokenizer: Option<String>,
    pub endpoint: String,
    pub question: Option<String>,
    pub provenance: serde_json::Map<String, Value>,
    pub load: Load,
    pub sampling: Sampling,
    pub image: Image,
    pub video: Video,
    #[serde(serialize_with = "metrics_out")]
    pub metrics: Vec<Metric>,
    /// The changes a timeline load applies, in the profile's order; an `after`
    /// names a change before it.
    pub changes: Vec<Change>,
}

fn metrics_out<S: serde::Serializer>(metrics: &[Metric], serializer: S) -> Result<S::Ok, S::Error> {
    use serde::ser::SerializeSeq;
    let mut sequence = serializer.serialize_seq(Some(metrics.len()))?;
    for metric in metrics {
        sequence.serialize_element(&serde_json::json!({
            "path": metric.name(),
            "direction": metric.direction,
        }))?;
    }
    sequence.end()
}

impl Point {
    /// The point as a JSON value: what a bundle's `run.json` records of it.
    pub fn workload(&self) -> Value {
        serde_json::to_value(self).unwrap_or(Value::Null)
    }
}

/// The environment variables whose values every bundle records: they select
/// the devices a server runs on, which the GPU utilization of a run is read
/// for, and carry no credential.
pub const PUBLISHED_ENVIRONMENT: &[&str] = &["CUDA_VISIBLE_DEVICES", "CUDA_DEVICE_ORDER"];

/// A server's resolved launch: its command with its executable resolved, the
/// directory it runs in (the profile's root, so a relative path it was given
/// reads as in the file) and its environment.
///
/// This is launch configuration, which may hold credentials: the process is
/// started with exactly [`Launch::process_environment`], the evaluator's own
/// environment as it was when the launch was resolved (`inherited`) with the
/// profile's `environment` over it, and nothing else. What a bundle records of
/// a launch is [`Launch::provenance`], which publishes values only of the
/// variables `published` names.
#[derive(Debug, Clone)]
pub struct Launch {
    pub command: Vec<String>,
    /// The command as [`Launch::provenance`] records it: its executable
    /// resolved as in `command`, its other words as [`Server::published_command`].
    pub published_command: Vec<String>,
    pub working_directory: PathBuf,
    /// The profile's environment for the process, expanded.
    pub environment: BTreeMap<String, String>,
    /// The evaluator's environment the process inherits: every variable the
    /// profile does not state.
    pub inherited: BTreeMap<OsString, OsString>,
    /// The variables whose values the provenance records ([`Server::published`]).
    pub published: BTreeSet<String>,
}

impl Launch {
    /// The whole environment the process is started with: the inherited
    /// variables with the profile's over them.
    pub fn process_environment(&self) -> BTreeMap<OsString, OsString> {
        let mut environment = self.inherited.clone();
        environment.extend(
            self.environment
                .iter()
                .map(|(name, value)| (OsString::from(name), OsString::from(value))),
        );
        environment
    }

    /// The value the process is given for `name`, stated or inherited.
    pub fn variable(&self, name: &str) -> Option<String> {
        self.environment.get(name).cloned().or_else(|| {
            self.inherited
                .get(std::ffi::OsStr::new(name))
                .and_then(|value| value.to_str())
                .map(str::to_owned)
        })
    }

    /// What a bundle may record of the launch, safe to share: the published
    /// command, the working directory, `environment` with the value of each
    /// published variable the process is given (stated or inherited),
    /// `environment_withheld` naming every other variable the profile states
    /// or the process inherits that holds a value, and `environment_inherited`
    /// naming the variables inherited from the evaluator rather than stated by
    /// the profile. No withheld value appears anywhere in it.
    pub fn provenance(&self) -> Value {
        let mut published = serde_json::Map::new();
        let mut withheld = BTreeSet::new();
        for (name, value) in self.process_environment() {
            let name = name.to_string_lossy().into_owned();
            match value.to_str() {
                Some(value) if self.published.contains(&name) => {
                    published.insert(name, Value::String(value.to_owned()));
                }
                _ => {
                    withheld.insert(name);
                }
            }
        }
        let inherited: BTreeSet<String> = self
            .inherited
            .keys()
            .map(|name| name.to_string_lossy().into_owned())
            .collect();
        serde_json::json!({
            "command": self.published_command,
            "working_directory": self.working_directory,
            "environment": published,
            "environment_withheld": withheld,
            "environment_inherited": inherited,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn load_validates_configurable_pool_version_and_gpu_timeouts() {
        let mut load = Load::default();
        assert!(load.check().is_ok());

        load.pool_idle_timeout_s = 0.0;
        load.version_timeout_s = 3.5;
        load.gpu_interval_s = 0.25;
        assert!(load.check().is_ok());

        load.pool_idle_timeout_s = -1.0;
        assert!(load.check().is_err());

        load.pool_idle_timeout_s = 2.0;
        load.version_timeout_s = 0.0;
        assert!(load.check().is_err());

        load.version_timeout_s = 15.0;
        load.gpu_interval_s = f64::NAN;
        assert!(load.check().is_err());
    }
}
