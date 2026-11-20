//! Chat template, video, media fetching, and asynchronous video job configuration sections.

use std::collections::HashMap;
use std::fmt;
use std::num::{NonZeroU32, NonZeroUsize};
use std::path::PathBuf;
use std::str::FromStr;
use std::time::Duration;

use serde::{Deserialize, Serialize};
use serde_json::Value;

use super::values;

/// Which reasoning parser splits model output.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReasoningParser {
    /// The model description's parser splits `reasoning` from
    /// `content`.
    #[default]
    Auto,
    /// Reasoning delimiter tokens stream verbatim as content.
    None,
}

/// Chat-template rendering and reasoning output of the chat families (`chat_config`).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ChatConfig {
    /// The chat template every chat request renders with, in place of the checkpoint's own.
    pub template: Option<ChatTemplateSource>,
    /// Keyword arguments bound into every chat-template render.
    pub template_kwargs: Option<HashMap<String, Value>>,
    /// How message content renders: `auto`, `string` or `openai`.
    #[serde(with = "content_format")]
    pub template_content_format: Option<ChatTemplateContentFormat>,
    /// `auto` splits `reasoning` from `content`; `none` streams
    /// reasoning delimiters as content.
    pub reasoning_parser: ReasoningParser,
}

/// Where a configured chat template's Jinja source comes from (`chat_config.template`): a file,
/// `{ file = "/srv/templates/chat.jinja" }`, or the source itself,
/// `{ inline = "{{ messages[0].content }}" }`. Either is the template exactly as written.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum ChatTemplateSource {
    /// A file holding the template's Jinja source.
    File(PathBuf),
    /// The template's Jinja source.
    Inline(String),
}

/// The smallest prompt capacity, in tokens, a media deployment captures when
/// `video_config.text_capacities` is unset: a short prompt encodes in a graph of at most this
/// many tokens.
pub const DEFAULT_FIRST_TEXT_CAPACITY: u32 = 1024;

/// The tokens between two consecutive prompt capacities a media deployment captures when
/// `video_config.text_capacities` is unset: a prompt pads to at most this many tokens past its
/// own, and each capacity costs one captured encode per request count.
pub const DEFAULT_TEXT_CAPACITY_STEP: u32 = 2048;

/// The bytes of one page of a denoising rank's host latent region, where a preempted request's
/// trajectory is saved, when `video_config.latent_page_bytes` is unset: a mebibyte, a whole
/// number of float32 samples. A saved trajectory takes whole pages, so a page bounds what a save
/// copies past the trajectory, and the region's pages are what its numbering counts.
pub const DEFAULT_LATENT_PAGE_BYTES: u32 = 1 << 20;

/// Video generation (`video_config`).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct VideoConfig {
    /// Longest admitted output, in seconds, within the model's own bounds; the model family's
    /// default when unset, which the leader states once it reads the checkpoint.
    pub max_seconds: Option<f64>,
    /// Output sizes startup prepares, each `WxH` in pixels (`1344x768`); the model refuses a
    /// size it does not generate. The model family's default sizes when unset, which the leader
    /// states once it reads the checkpoint; none for a model that generates no video.
    pub sizes: Option<Vec<String>>,
    /// Prompt capacities startup captures, strictly increasing and none above
    /// `max_model_len`, which completes them as the largest;
    /// [`DEFAULT_FIRST_TEXT_CAPACITY`], then steps of [`DEFAULT_TEXT_CAPACITY_STEP`] below
    /// `max_model_len`, when unset.
    pub text_capacities: Option<Vec<NonZeroU32>>,
    /// Denoiser rows one request's conditions may take; the largest
    /// condition set the denoiser admits when unset.
    pub max_condition_rows: Option<u32>,
    /// The bytes of one page of a denoising rank's host latent region, a whole number of
    /// float32 samples; [`DEFAULT_LATENT_PAGE_BYTES`] when unset.
    pub latent_page_bytes: Option<NonZeroU32>,
}

impl VideoConfig {
    /// The prompt capacities the configuration states, or when it states none the default
    /// ladder below `longest`: [`DEFAULT_FIRST_TEXT_CAPACITY`], then steps of
    /// [`DEFAULT_TEXT_CAPACITY_STEP`]. Neither is completed with `longest` here.
    pub fn stated_text_capacities(&self, longest: u32) -> Vec<u32> {
        match &self.text_capacities {
            Some(capacities) => capacities.iter().map(|value| value.get()).collect(),
            None => std::iter::successors(Some(DEFAULT_FIRST_TEXT_CAPACITY), |capacity| {
                capacity.checked_add(DEFAULT_TEXT_CAPACITY_STEP)
            })
            .take_while(|capacity| *capacity < longest)
            .collect(),
        }
    }

    /// The bytes of one page of the host latent region: the stated ones, or
    /// [`DEFAULT_LATENT_PAGE_BYTES`].
    pub fn latent_page_bytes(&self) -> u32 {
        self.latent_page_bytes
            .map_or(DEFAULT_LATENT_PAGE_BYTES, NonZeroU32::get)
    }
}

/// Where a request's media may come from, its size and time limits, and how it is probed: the one
/// schema of the two media tables, input images of chat requests (`image_fetch_config`,
/// [`ImageFetchConfig`]) and condition media of video requests (`media_config`,
/// [`MediaConfig`]). A table's options are the same; what each leaves unset defaults to its own
/// values (`D`, [`MediaDefaults`]).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields, bound = "")]
pub struct MediaSources<D: MediaDefaults> {
    /// Directory `file://` media resolves under; `file://` is refused when unset. The directory
    /// is named by its canonical path, which `file://` URLs name it by.
    #[serde(default)]
    pub directory: Option<PathBuf>,
    /// Fetch `http(s)://` media.
    #[serde(default = "media_defaults::allow_remote")]
    pub allow_remote: bool,
    /// Allow `http(s)` URLs resolving to loopback, private, link-local, unique-local or cloud
    /// metadata addresses.
    #[serde(default)]
    pub allow_private: bool,
    /// Time to fetch one `http(s)` medium, redirects and body included.
    #[serde(default = "D::timeout", with = "values::duration")]
    pub timeout: Duration,
    /// Time to establish one connection.
    #[serde(default = "media_defaults::connect_timeout", with = "values::duration")]
    pub connect_timeout: Duration,
    /// Redirects one fetch follows before it fails.
    #[serde(default = "media_defaults::max_redirects")]
    pub max_redirects: u32,
    /// `http(s)` downloads in progress at once; further fetches wait for one to end. Each holds
    /// at most `max_bytes`, so the two bound the storage downloads hold.
    #[serde(default = "media_defaults::max_concurrent_fetches")]
    pub max_concurrent_fetches: NonZeroUsize,
    /// Largest medium, fetched, read or `data:`.
    #[serde(default = "D::max_bytes", with = "values::bytes")]
    pub max_bytes: u64,
    /// Media one request may carry in total; unbounded when unset.
    #[serde(default = "D::max_request_bytes", with = "values::optional_bytes")]
    pub max_request_bytes: Option<u64>,
    /// Time one medium's probe may take: its demuxer reading the streams of an audio or video
    /// file. An image's probe reads its header alone.
    #[serde(default = "media_defaults::probe_timeout", with = "values::duration")]
    pub probe_timeout: Duration,
    /// Media probed at once across requests; the daemon's available parallelism (its CPU set
    /// and quota) when unset.
    #[serde(default)]
    pub max_concurrent_probes: Option<NonZeroUsize>,
    /// The table's defaults.
    #[serde(skip)]
    pub defaults: std::marker::PhantomData<D>,
}

impl<D: MediaDefaults> Default for MediaSources<D> {
    fn default() -> Self {
        Self {
            directory: None,
            allow_remote: media_defaults::allow_remote(),
            allow_private: false,
            timeout: D::timeout(),
            connect_timeout: media_defaults::connect_timeout(),
            max_redirects: media_defaults::max_redirects(),
            max_concurrent_fetches: media_defaults::max_concurrent_fetches(),
            max_bytes: D::max_bytes(),
            max_request_bytes: D::max_request_bytes(),
            probe_timeout: media_defaults::probe_timeout(),
            max_concurrent_probes: None,
            defaults: std::marker::PhantomData,
        }
    }
}

/// The values a media table's options take when the deployment states none, where the tables
/// differ: each is an admission policy of its kind of media.
pub trait MediaDefaults {
    /// Time to fetch one `http(s)` medium.
    fn timeout() -> Duration;
    /// Largest medium, in bytes.
    fn max_bytes() -> u64;
    /// Media one request may carry in total, in bytes; unbounded for `None`.
    fn max_request_bytes() -> Option<u64>;
}

/// The defaults of input images of chat requests (`image_fetch_config`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ImageMedia;

impl MediaDefaults for ImageMedia {
    /// 20 seconds: a request-admission bound on one remote fetch, redirects and body included.
    fn timeout() -> Duration {
        Duration::from_secs(20)
    }

    /// 20 MB, the per-image limit OpenAI's API states for image inputs.
    fn max_bytes() -> u64 {
        20_000_000
    }

    /// A chat request's images are bounded each, not in total.
    fn max_request_bytes() -> Option<u64> {
        None
    }
}

/// The defaults of condition media of video requests (`media_config`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ConditionMedia;

impl MediaDefaults for ConditionMedia {
    /// 60 seconds: a reference video takes longer to fetch than an image.
    fn timeout() -> Duration {
        Duration::from_secs(60)
    }

    /// 256 MiB, the request total: one condition may use the whole of it.
    fn max_bytes() -> u64 {
        256 << 20
    }

    /// 256 MiB, which also bounds the request body that carries `data:` media.
    fn max_request_bytes() -> Option<u64> {
        Some(256 << 20)
    }
}

/// Fetching input images of chat requests (`image_fetch_config`).
pub type ImageFetchConfig = MediaSources<ImageMedia>;

/// Condition media of video requests (`media_config`).
pub type MediaConfig = MediaSources<ConditionMedia>;

/// The defaults the two media tables share, each a policy of the connector or the prober.
mod media_defaults {
    use std::num::NonZeroUsize;
    use std::time::Duration;

    /// `http(s)` media is fetched unless a deployment refuses it.
    pub(super) fn allow_remote() -> bool {
        true
    }

    /// 10 seconds to establish a connection, well past a reachable host's handshake.
    pub(super) fn connect_timeout() -> Duration {
        Duration::from_secs(10)
    }

    /// Three redirects, as many as a CDN chain takes, so a redirect loop ends early.
    pub(super) fn max_redirects() -> u32 {
        3
    }

    /// 64 downloads at once.
    pub(super) fn max_concurrent_fetches() -> NonZeroUsize {
        super::super::device::positive(64)
    }

    /// 30 seconds for a demuxer to read one medium's streams, which a crafted file could
    /// otherwise stretch without bound.
    pub(super) fn probe_timeout() -> Duration {
        Duration::from_secs(30)
    }
}

/// The shape a chat template takes message `content` in.
///
/// A configuration states `string` or `openai`, or leaves the shape to be detected from the
/// template's source (`auto`, which is the field unset). `Preserve` is never stated: only detection
/// selects it, for a template that handles both shapes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ChatTemplateContentFormat {
    /// Content is a simple string.
    #[default]
    String,
    /// Content is a list of structured parts (OpenAI format).
    OpenAi,
    /// String messages remain strings and structured messages remain lists.
    Preserve,
}

impl FromStr for ChatTemplateContentFormat {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        if value.eq_ignore_ascii_case("string") {
            Ok(Self::String)
        } else if value.eq_ignore_ascii_case("openai") {
            Ok(Self::OpenAi)
        } else {
            Err(format!(
                "invalid content format `{value}`; expected one of: auto, string, openai"
            ))
        }
    }
}

impl fmt::Display for ChatTemplateContentFormat {
    /// Writes the configuration literal.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::String => "string",
            Self::OpenAi => "openai",
            Self::Preserve => "preserve",
        })
    }
}

/// `chat_config.template_content_format`: `auto`, or the field unset, detects the shape.
mod content_format {
    use serde::{Deserialize, Deserializer, Serializer};

    use super::ChatTemplateContentFormat;

    pub(super) fn serialize<S: Serializer>(
        format: &Option<ChatTemplateContentFormat>,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        match format {
            Some(format) => serializer.collect_str(format),
            None => serializer.serialize_str("auto"),
        }
    }

    pub(super) fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<Option<ChatTemplateContentFormat>, D::Error> {
        let text = String::deserialize(deserializer)?;
        if text.eq_ignore_ascii_case("auto") {
            return Ok(None);
        }
        text.parse().map(Some).map_err(serde::de::Error::custom)
    }
}

/// How long a finished asynchronous video job stays retrievable when the deployment states none
/// (`video_job_config.retention`): a client policy of one hour.
pub const VIDEO_JOB_RETENTION: Duration = Duration::from_secs(3600);

/// The generated video the asynchronous jobs keep in shared memory when the deployment states no
/// budget (`video_job_config.max_bytes`), in bytes: a policy budget of 1 GiB, which an operator
/// sizes to the host storage the daemon may hold.
pub const VIDEO_JOB_MAX_BYTES: usize = 1 << 30;

/// Asynchronous video jobs (`video_job_config`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct VideoJobConfig {
    /// Time a finished job stays retrievable.
    #[serde(with = "values::duration")]
    pub retention: Duration,
    /// Generated video the jobs keep in shared memory.
    #[serde(with = "values::byte_count")]
    pub max_bytes: usize,
}

impl Default for VideoJobConfig {
    fn default() -> Self {
        Self {
            retention: VIDEO_JOB_RETENTION,
            max_bytes: VIDEO_JOB_MAX_BYTES,
        }
    }
}
