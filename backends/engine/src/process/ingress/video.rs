//! The lowering of a video request (`Action::Video`): the client's body (OpenAI's video request,
//! JSON or a `multipart/form-data` form) parsed into the SDK's [`Video`], its references'
//! containers read, lowered by the model's processor (`Processor::process`) under what the
//! deployment serves ([`served`]) into a [`MediaRequest`] whose conditions' containers travel
//! with it, one per reference in request order.
//!
//! A reference's container is in the request (`data:`), which this process decodes, or at a URL
//! (`file://`, `http(s)://`), which the leader daemon resolves under the deployment's media
//! policy (`media_config`) while the handler waits ([`Remote`]): the engine opens no file a client
//! names and makes no network connection.

use base64::Engine as _;
use hlse::handler::Failure;
use hlse::processor::{ProcessorLimits, Reference, ReferenceKind, Video};
use proto::request::{CachePolicy, MediaRequest, RequestId};
use serde::Deserialize;
use serde_json::{Map, Value};

use crate::package::processor::{Modules, Processors};

/// One reference medium of a video request, as the client states it.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ReferenceBody {
    /// `image`, `video` or `audio`.
    #[serde(rename = "type")]
    kind: String,
    /// A `data:` URL holding the medium's bytes in base64, or a `file://` or `http(s)://` URL
    /// the leader daemon resolves.
    url: String,
    #[serde(default)]
    frame_index: Option<i64>,
    #[serde(default)]
    start_time_seconds: Option<f64>,
}

/// A video request's public schema (OpenAI's `POST /v1/videos`, with vLLM-Omni's fields).
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct VideoBody {
    #[serde(default)]
    model: Option<String>,
    prompt: String,
    #[serde(default)]
    negative_prompt: Option<String>,
    #[serde(default)]
    size: Option<String>,
    #[serde(default)]
    seconds: Option<Number>,
    #[serde(default)]
    num_frames: Option<u32>,
    #[serde(default)]
    fps: Option<u32>,
    #[serde(default)]
    seed: Option<u64>,
    #[serde(default)]
    num_inference_steps: Option<u32>,
    #[serde(default)]
    guidance_scale: Option<f64>,
    #[serde(default)]
    priority: Option<i32>,
    #[serde(default)]
    input_references: Vec<ReferenceBody>,
    #[serde(default)]
    extra_params: Map<String, Value>,
}

impl VideoBody {
    /// Serde passes the accepted wire names to the deserializer before it reads any
    /// values. Both JSON and multipart requests use this same derived schema.
    fn fields() -> &'static [&'static str] {
        struct Fields(&'static [&'static str]);

        impl<'de> serde::Deserializer<'de> for &mut Fields {
            type Error = serde::de::value::Error;

            fn deserialize_struct<V: serde::de::Visitor<'de>>(
                self,
                _: &'static str,
                fields: &'static [&'static str],
                _: V,
            ) -> Result<V::Value, Self::Error> {
                self.0 = fields;
                Err(serde::de::Error::custom(
                    "only the field names are requested",
                ))
            }

            fn deserialize_any<V: serde::de::Visitor<'de>>(
                self,
                _: V,
            ) -> Result<V::Value, Self::Error> {
                Err(serde::de::Error::custom("expected a video request struct"))
            }

            serde::forward_to_deserialize_any! {
                bool i8 i16 i32 i64 i128 u8 u16 u32 u64 u128 f32 f64 char str string
                bytes byte_buf option unit unit_struct newtype_struct seq tuple
                tuple_struct map enum identifier ignored_any
            }
        }

        static NAMES: std::sync::OnceLock<&'static [&'static str]> = std::sync::OnceLock::new();
        NAMES.get_or_init(|| {
            let mut fields = Fields(&[]);
            let _ = Self::deserialize(&mut fields);
            fields.0
        })
    }
}

/// A number a client states as JSON's number or as text (OpenAI's `seconds` is a string).
#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum Number {
    Value(f64),
    Text(String),
}

/// A lowered video request: the engine request, its conditions' containers in condition order,
/// and the model the client named.
#[derive(Debug)]
pub(crate) struct Lowered {
    pub(crate) request: MediaRequest,
    pub(crate) conditions: Vec<Vec<u8>>,
    pub(crate) model: Option<String>,
}

/// The references of a request named by URL, which the leader daemon resolves.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Remote {
    /// The URLs, in the order of the references that name them.
    pub(crate) urls: Vec<String>,
    /// The bytes the request's `data:` references hold, which count against its media total.
    pub(crate) inline_bytes: u64,
}

/// Why a request's [`Remote`] references were not resolved.
#[derive(Debug)]
pub(crate) enum Unresolved {
    /// The daemon refused the URL at `position` of [`Remote::urls`].
    Refused { position: usize, message: String },
    /// The daemon could not be asked; the request fails with this.
    Failed(Failure),
}

/// Where a reference's container is.
enum Source {
    /// In the request: a `data:` URL's decoded bytes.
    Inline(Vec<u8>),
    /// At a URL the daemon resolves.
    Remote(String),
}

/// A refusal of the request's field `param` (`invalid_request_error`, 400).
fn invalid(param: Option<&str>, message: impl Into<String>) -> Failure {
    Failure {
        status: 400,
        code: "invalid_request_error".to_owned(),
        message: message.into(),
        param: param.map(str::to_owned),
    }
}

/// Whether the deployment serves video: its checkpoint is a diffusers modular pipeline, the
/// format the leader launches as a video model (`ModelKind::of` in the daemon), whatever
/// `video_config` states.
pub(crate) fn serves(config: &proto::config::EngineConfig) -> bool {
    crate::package::resolved_root(&config.model) == Some(proto::checkpoint::RootFile::ModularIndex)
}

/// What the deployment serves media requests in, from its options: the sizes it prepared, its
/// longest output, its prompt capacities (the stated ladder completed with `max_model_len`, the
/// largest), the condition rows one request may take, the blocks its worker groups place,
/// whose networks decide the requests it serves, and the options it states for the processor.
///
/// # Errors
///
/// A stated size that is not `WxH`.
pub(crate) fn served(
    config: &proto::config::EngineConfig,
    max_model_len: Option<u32>,
) -> Result<ProcessorLimits, String> {
    let max_model_len = max_model_len.ok_or_else(|| {
        "model context length (`max_model_len`) is not configured and could not be read from \
         checkpoint config.json"
            .to_owned()
    })?;
    let video = &config.video;
    let sizes = video
        .sizes
        .iter()
        .flatten()
        .map(|size| size_of(size).ok_or_else(|| format!("`video_config.sizes` holds `{size}`")))
        .collect::<Result<_, _>>()?;
    let mut text_capacities = video.stated_text_capacities(max_model_len);
    if text_capacities.last() != Some(&max_model_len) {
        text_capacities.push(max_model_len);
    }
    // Every block any worker group places, once each, in name order.
    let blocks: std::collections::BTreeSet<&String> = config
        .parallel
        .worker_groups
        .iter()
        .flat_map(|group| group.blocks.keys())
        .collect();
    Ok(ProcessorLimits {
        sizes,
        max_seconds: video.max_seconds,
        text_capacities,
        max_condition_rows: video.max_condition_rows,
        blocks: blocks.into_iter().cloned().collect(),
        // A JSON object's text crosses the processor's interface, whose codec carries no
        // self-describing value.
        options: match config.processor_options.is_empty() {
            true => Vec::new(),
            false => serde_json::to_vec(&config.processor_options)
                .map_err(|error| format!("`mm_processor_kwargs`: {error}"))?,
        },
    })
}

/// The capabilities the deployment's handlers are served (`hlse::handler`'s
/// capabilities): `daemon`'s, the daemon's statement (its video jobs' bounds), with the video
/// model's under `video.model` as the model's processor states them for what the deployment
/// serves (`Processor::capabilities`). `daemon` as it is for a model that generates no media, or
/// when the daemon states nothing.
pub(crate) fn capabilities(
    daemon: Vec<u8>,
    (processors, max_model_len): (&Processors, Option<u32>),
    modules: &Modules,
    config: &proto::config::EngineConfig,
) -> Vec<u8> {
    if !serves(config) {
        return daemon;
    }
    let Some(max_model_len) = max_model_len else {
        return daemon;
    };
    let Ok(Value::Object(mut stated)) = serde_json::from_slice::<Value>(&daemon) else {
        return daemon;
    };
    let model = served(config, Some(max_model_len))
        .ok()
        .and_then(|served| processors.capabilities(modules, &served))
        .and_then(|bytes| serde_json::from_slice::<Value>(&bytes).ok());
    let Some(model) = model else {
        return daemon;
    };
    let media = &config.media;
    let video = serde_json::json!({
        "model": model,
        "request_fields": VideoBody::fields(),
        "max_prompt_tokens": max_model_len,
        "media": {
            "data": true,
            "http": media.allow_remote,
            "file": media.directory.is_some(),
            "max_request_bytes": media.max_request_bytes,
        },
    });
    stated.insert("video".to_owned(), video);
    serde_json::to_vec(&Value::Object(stated)).unwrap_or(daemon)
}

/// `WxH` in pixels, both positive.
fn size_of(text: &str) -> Option<(u32, u32)> {
    let (width, height) = text.split_once(['x', 'X'])?;
    let size = (width.trim().parse().ok()?, height.trim().parse().ok()?);
    (size.0 > 0 && size.1 > 0).then_some(size)
}

/// Parses a video request's body of media type `content_type`, the seed drawn from `seed` when
/// the client states none, its references' containers read: a `data:` reference's decoded here,
/// each within `media.max_bytes` and all within `media.max_request_bytes`, and those named by URL
/// through `resolve`, which is called once, after every other field was read, and only when some
/// reference names a URL.
///
/// # Errors
///
/// A body that is not the schema, a size that is not `WxH`, a length stated twice, a reference
/// whose kind or `data:` URL does not read or that `resolve` refuses, each refused by the field at
/// fault; or the failure `resolve` reports.
pub(crate) fn parse(
    content_type: &str,
    body: &[u8],
    seed: impl FnOnce() -> u64,
    media: &proto::config::MediaConfig,
    resolve: impl FnOnce(Remote) -> Result<Vec<Vec<u8>>, Unresolved>,
) -> Result<(Video, Option<String>, i32), Failure> {
    let parsed: VideoBody = if content_type
        .to_ascii_lowercase()
        .starts_with("multipart/form-data")
    {
        let fields = form_fields(content_type, body).map_err(|error| invalid(None, error))?;
        serde_json::from_value(Value::Object(fields))
            .map_err(|error| invalid(None, format!("invalid video form request: {error}")))?
    } else {
        serde_json::from_slice(body)
            .map_err(|error| invalid(None, format!("invalid JSON video request body: {error}")))?
    };

    let size = parsed
        .size
        .as_deref()
        .map(|size| {
            size_of(size).ok_or_else(|| {
                invalid(
                    Some("size"),
                    format!("size must be WxH in pixels, got {size:?}"),
                )
            })
        })
        .transpose()?;
    let seconds = match parsed.seconds {
        None => None,
        Some(Number::Value(seconds)) => Some(seconds),
        Some(Number::Text(text)) => Some(text.trim().parse().map_err(|_| {
            invalid(
                Some("seconds"),
                format!("seconds must be a number, got {text:?}"),
            )
        })?),
    };
    if seconds.is_some() && parsed.num_frames.is_some() {
        return Err(invalid(
            Some("num_frames"),
            "a request states its length once: seconds or num_frames",
        ));
    }
    let extra_params = match parsed.extra_params.is_empty() {
        true => Vec::new(),
        false => serde_json::to_vec(&parsed.extra_params)
            .map_err(|error| invalid(Some("extra_params"), error.to_string()))?,
    };
    let references = references_of(&parsed.input_references, media, resolve)?;

    let video = Video {
        prompt: parsed.prompt,
        negative_prompt: parsed.negative_prompt,
        size,
        seconds,
        num_frames: parsed.num_frames,
        fps: parsed.fps,
        seed: parsed.seed.unwrap_or_else(seed),
        num_inference_steps: parsed.num_inference_steps,
        guidance_scale: parsed.guidance_scale,
        references,
        extra_params,
    };
    Ok((video, parsed.model, parsed.priority.unwrap_or(0)))
}

/// The references `bodies` state, in order, with their containers: each `data:` one decoded,
/// those named by URL resolved through `resolve` in one call.
fn references_of(
    bodies: &[ReferenceBody],
    media: &proto::config::MediaConfig,
    resolve: impl FnOnce(Remote) -> Result<Vec<Vec<u8>>, Unresolved>,
) -> Result<Vec<Reference>, Failure> {
    let param = |index: usize| format!("input_references[{index}]");

    let mut inline_bytes = 0_u64;
    let mut remote = Vec::new();
    let mut references = Vec::with_capacity(bodies.len());
    for (index, body) in bodies.iter().enumerate() {
        let (kind, source) = reference_of(index, body, media.max_bytes)?;
        let bytes = match source {
            Source::Inline(bytes) => {
                inline_bytes += bytes.len() as u64;
                if let Some(total) = media.max_request_bytes
                    && inline_bytes > total
                {
                    return Err(invalid(
                        Some(&param(index)),
                        format!("the request's media exceed {total} bytes in total"),
                    ));
                }
                bytes
            }
            // Filled once the daemon resolved every URL, below.
            Source::Remote(url) => {
                remote.push((index, url));
                Vec::new()
            }
        };
        references.push(Reference {
            kind,
            bytes,
            frame_index: body.frame_index,
            start_time_seconds: body.start_time_seconds,
        });
    }
    if remote.is_empty() {
        return Ok(references);
    }

    let asked = Remote {
        urls: remote.iter().map(|(_, url)| url.clone()).collect(),
        inline_bytes,
    };
    let resolved = resolve(asked).map_err(|unresolved| match unresolved {
        Unresolved::Refused { position, message } => {
            let index = remote.get(position).map_or(0, |(index, _)| *index);
            invalid(Some(&param(index)), message)
        }
        Unresolved::Failed(failure) => failure,
    })?;
    if resolved.len() != remote.len() {
        return Err(Failure {
            status: 500,
            code: "server_error".to_owned(),
            message: format!(
                "the daemon resolved {} of the request's {} URLs",
                resolved.len(),
                remote.len()
            ),
            param: None,
        });
    }
    for ((index, _), bytes) in remote.into_iter().zip(resolved) {
        references[index].bytes = bytes;
    }
    Ok(references)
}

/// The kind of reference `index` and where its container is: a `data:` URL's decoded bytes, of
/// at most `max_bytes`, or the URL the daemon resolves.
fn reference_of(
    index: usize,
    reference: &ReferenceBody,
    max_bytes: u64,
) -> Result<(ReferenceKind, Source), Failure> {
    let param = format!("input_references[{index}]");
    let kind = match reference.kind.as_str() {
        "image" => ReferenceKind::Image,
        "video" => ReferenceKind::Video,
        "audio" => ReferenceKind::Audio,
        other => {
            return Err(invalid(
                Some(&param),
                format!("type {other:?} is not image, video or audio"),
            ));
        }
    };
    // Any URL but `data:` is the daemon's to resolve, under the deployment's policy.
    let url = &reference.url;
    let is_data = url
        .get(.."data:".len())
        .is_some_and(|scheme| scheme.eq_ignore_ascii_case("data:"));
    if !is_data {
        return Ok((kind, Source::Remote(url.clone())));
    }

    // `data:[<media type>][;<parameter>]*;base64,<data>`.
    let encoded = url["data:".len()..]
        .split_once(',')
        .filter(|(header, _)| {
            header
                .rsplit(';')
                .next()
                .is_some_and(|marker| marker.eq_ignore_ascii_case("base64"))
        })
        .map(|(_, data)| data.trim())
        .ok_or_else(|| {
            invalid(
                Some(&param),
                "a data: URL must be data:[<type>][;<parameter>];base64,<payload>",
            )
        })?;
    // Padded base64 decodes to its estimate less at most two padding bytes, so a payload whose
    // smallest decoding exceeds the limit is refused before it is decoded.
    let too_large = || {
        invalid(
            Some(&param),
            format!("the medium exceeds {max_bytes} bytes"),
        )
    };
    if base64::decoded_len_estimate(encoded.len()).saturating_sub(2) as u64 > max_bytes {
        return Err(too_large());
    }
    let bytes = base64::engine::general_purpose::STANDARD
        .decode(encoded)
        .map_err(|error| {
            invalid(
                Some(&param),
                format!("url's base64 does not decode: {error}"),
            )
        })?;
    if bytes.len() as u64 > max_bytes {
        return Err(too_large());
    }
    if bytes.is_empty() {
        return Err(invalid(Some(&param), "the medium is empty"));
    }
    Ok((kind, Source::Inline(bytes)))
}

/// Finds the index of the first occurrence of `needle` in `haystack`.
fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || needle.len() > haystack.len() {
        return None;
    }
    haystack
        .windows(needle.len())
        .position(|window| window == needle)
}

/// Parses a `multipart/form-data` body at the byte level (RFC 7578) so binary media parts can
/// coexist alongside UTF-8 text/JSON form fields without failing UTF-8 validation on the whole
/// payload. Binary file parts named `input_reference` are converted into base64
/// `data:` URLs for downstream reference parsing.
fn form_fields(content_type: &str, body: &[u8]) -> Result<Map<String, Value>, String> {
    let boundary = content_type
        .split(';')
        .filter_map(|parameter| parameter.trim().strip_prefix("boundary="))
        .next()
        .map(|boundary| boundary.trim_matches('"'))
        .filter(|boundary| !boundary.is_empty())
        .ok_or("the form states no boundary")?;
    let delimiter = format!("--{boundary}");
    let delim_bytes = delimiter.as_bytes();

    let mut fields = Map::new();
    let Some(mut cursor) = find_subslice(body, delim_bytes) else {
        return Ok(fields);
    };
    cursor += delim_bytes.len();

    while cursor < body.len() {
        if body[cursor..].starts_with(b"--") {
            break;
        }
        let next = find_subslice(&body[cursor..], delim_bytes)
            .map_or(body.len(), |offset| cursor + offset);
        let mut part = &body[cursor..next];
        if let Some(rest) = part.strip_prefix(b"\r\n") {
            part = rest;
        }
        let header_end = find_subslice(part, b"\r\n\r\n").ok_or("a form part has no head")?;
        let head = std::str::from_utf8(&part[..header_end])
            .map_err(|_| "a form part's headers are not UTF-8")?;
        let raw_value = &part[header_end + 4..];
        let raw_value = raw_value.strip_suffix(b"\r\n").unwrap_or(raw_value);
        let name = head
            .split(';')
            .filter_map(|parameter| parameter.trim().strip_prefix("name="))
            .next()
            .map(|name| name.lines().next().unwrap_or(name).trim_matches('"'))
            .ok_or("a form part names no field")?;

        let parsed = match std::str::from_utf8(raw_value) {
            Ok(value) => match name {
                "input_references" | "extra_params" => serde_json::from_str(value)
                    .map_err(|error| format!("form field {name} is not JSON: {error}"))?,
                "prompt" | "negative_prompt" | "size" | "model" | "seconds" => {
                    Value::String(value.to_owned())
                }
                _ => {
                    serde_json::from_str(value).unwrap_or_else(|_| Value::String(value.to_owned()))
                }
            },
            Err(_) => {
                // Binary part (e.g. raw image/video upload): encode as a RFC 2397 `data:` URL
                // carrying the part's declared `Content-Type` so text fields in the same form
                // still parse cleanly.
                let mime = head
                    .lines()
                    .find_map(|line| {
                        let (k, v) = line.split_once(':')?;
                        k.trim()
                            .eq_ignore_ascii_case("content-type")
                            .then(|| v.trim())
                    })
                    .unwrap_or("application/octet-stream");
                let encoded =
                    base64::Engine::encode(&base64::engine::general_purpose::STANDARD, raw_value);
                Value::String(format!("data:{mime};base64,{encoded}"))
            }
        };
        fields.insert(name.to_owned(), parsed);
        cursor = next.saturating_add(delim_bytes.len());
    }
    Ok(fields)
}

/// Lowers the video request `video` through the processor `modules` register, under `served`:
/// the engine request (its identity the daemon's to give) with its cache partition, and its
/// conditions' containers, one per reference in request order, as the processor prepares one
/// condition per reference.
///
/// # Errors
///
/// The processor's refusal by the field at fault (400), a processor that cannot be called (500),
/// or a record the engine could not compute (400).
pub(crate) fn lower(
    processors: &Processors,
    modules: &Modules,
    (video, model, priority): (Video, Option<String>, i32),
    served: &ProcessorLimits,
    isolation_key: Option<u64>,
) -> Result<Lowered, Failure> {
    let media = processors
        .process(modules, &video, served)
        .map_err(|error| Failure {
            status: 500,
            code: "server_error".to_owned(),
            message: error,
            param: None,
        })?
        .map_err(|refusal| invalid(refusal.param.as_deref(), refusal.message))?;
    if media.conditions.len() != video.references.len() {
        return Err(Failure {
            status: 500,
            code: "server_error".to_owned(),
            message: format!(
                "the processor lowered {} references into {} conditions",
                video.references.len(),
                media.conditions.len()
            ),
            param: None,
        });
    }

    let request = MediaRequest {
        request_id: RequestId(0),
        trace: 0,
        priority,
        media,
        cache: CachePolicy {
            isolation_key,
            ..CachePolicy::default()
        },
        // The containers travel to the daemon in the compute task (`Lowered::conditions`), which
        // holds them with the request it submits.
        containers: Vec::new(),
    };
    request
        .validate()
        .map_err(|error| invalid(None, error.to_string()))?;
    let conditions = video
        .references
        .into_iter()
        .map(|reference| reference.bytes)
        .collect();
    Ok(Lowered {
        request,
        conditions,
        model,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The resolution of a request that names no URL: never called.
    fn unasked(remote: Remote) -> Result<Vec<Vec<u8>>, Unresolved> {
        panic!("a request of data: references alone asks for nothing, not {remote:?}")
    }

    /// Parses `body` as JSON under the default media policy, resolving URLs with `resolve`.
    fn parse_json(
        body: &Value,
        resolve: impl FnOnce(Remote) -> Result<Vec<Vec<u8>>, Unresolved>,
    ) -> Result<(Video, Option<String>, i32), Failure> {
        parse(
            "application/json",
            body.to_string().as_bytes(),
            || 0,
            &proto::config::MediaConfig::default(),
            resolve,
        )
    }

    /// A JSON request parses into the SDK's video request: its size, its length in seconds as
    /// OpenAI states it (text), the drawn seed, and an image keyframe decoded from its `data:`
    /// URL.
    #[test]
    fn a_json_request_parses_with_its_references_decoded() {
        let body = serde_json::json!({
            "model": "FastH3",
            "prompt": "a river",
            "size": "1344x768",
            "seconds": "5",
            "priority": 3,
            "input_references": [{
                "type": "image",
                "url": "data:image/png;base64,iVBORw0K",
                "frame_index": 0,
            }],
        });
        let (video, model, priority) = parse(
            "application/json",
            body.to_string().as_bytes(),
            || 11,
            &proto::config::MediaConfig::default(),
            unasked,
        )
        .unwrap();

        assert_eq!((model.as_deref(), priority), (Some("FastH3"), 3));
        assert_eq!(
            (video.size, video.seconds, video.seed),
            (Some((1344, 768)), Some(5.0), 11)
        );
        let [reference] = &video.references[..] else {
            panic!("one reference, not {:?}", video.references);
        };
        assert_eq!(reference.kind, ReferenceKind::Image);
        assert_eq!(reference.bytes, b"\x89PNG\r\n");
        assert_eq!(reference.frame_index, Some(0));
    }

    /// A form of text parts parses as its JSON does.
    #[test]
    fn a_form_of_text_parts_parses_as_json() {
        let form = "--b\r\nContent-Disposition: form-data; name=\"prompt\"\r\n\r\na river\r\n\
                    --b\r\nContent-Disposition: form-data; name=\"num_frames\"\r\n\r\n124\r\n\
                    --b\r\nContent-Disposition: form-data; name=\"seed\"\r\n\r\n7\r\n--b--\r\n";
        let (video, _, _) = parse(
            "multipart/form-data; boundary=b",
            form.as_bytes(),
            || 0,
            &proto::config::MediaConfig::default(),
            unasked,
        )
        .unwrap();
        assert_eq!(
            (video.prompt.as_str(), video.num_frames, video.seed),
            ("a river", Some(124), 7)
        );
    }

    /// A field the schema does not have, a length stated twice, a size that is not `WxH` and a
    /// `data:` URL that is not base64 are refused by their field.
    #[test]
    fn malformed_requests_are_refused_by_their_field() {
        let refused = |body: Value| parse_json(&body, unasked).unwrap_err().param;
        assert_eq!(
            refused(serde_json::json!({"prompt": "a", "task": "t2va"})),
            None
        );
        assert_eq!(
            refused(serde_json::json!({"prompt": "a", "seconds": 5, "num_frames": 124})),
            Some("num_frames".to_owned())
        );
        assert_eq!(
            refused(serde_json::json!({"prompt": "a", "size": "big"})),
            Some("size".to_owned())
        );
        assert_eq!(
            refused(serde_json::json!({"prompt": "a", "input_references": [
                {"type": "image", "url": "data:image/png,iVBORw0K"}]})),
            Some("input_references[0]".to_owned())
        );
    }

    /// References named by URL are resolved in one ask, in request order, with the bytes the
    /// request's `data:` references hold; each reference takes its own container, wherever it
    /// was.
    #[test]
    fn data_file_and_http_references_take_their_containers_in_order() {
        let body = serde_json::json!({"prompt": "a", "input_references": [
            {"type": "image", "url": "file:///srv/media/subject.png"},
            {"type": "image", "url": "DATA:image/png;base64,iVBORw0K", "frame_index": 0},
            {"type": "audio", "url": "https://example.com/voice.mp3"},
        ]});
        let mut asked = None;
        let (video, _, _) = parse_json(&body, |remote| {
            asked = Some(remote);
            Ok(vec![b"subject".to_vec(), b"voice".to_vec()])
        })
        .unwrap();

        assert_eq!(
            asked,
            Some(Remote {
                urls: vec![
                    "file:///srv/media/subject.png".to_owned(),
                    "https://example.com/voice.mp3".to_owned(),
                ],
                inline_bytes: 6,
            })
        );
        let containers: Vec<&[u8]> = video
            .references
            .iter()
            .map(|reference| reference.bytes.as_slice())
            .collect();
        assert_eq!(containers, [&b"subject"[..], b"\x89PNG\r\n", b"voice"]);
        assert_eq!(video.references[2].kind, ReferenceKind::Audio);
    }

    /// The daemon's refusal of a URL is the refusal of the reference that names it; a failure
    /// to ask it is the request's.
    #[test]
    fn a_refused_url_is_refused_by_its_reference() {
        let body = serde_json::json!({"prompt": "a", "input_references": [
            {"type": "image", "url": "data:image/png;base64,iVBORw0K"},
            {"type": "image", "url": "file:///srv/media/a.png"},
            {"type": "image", "url": "file:///etc/passwd"},
        ]});
        let refused = parse_json(&body, |_| {
            Err(Unresolved::Refused {
                position: 1,
                message: "/etc/passwd lies outside the media directory".to_owned(),
            })
        })
        .unwrap_err();
        assert_eq!(
            (refused.status, refused.param.as_deref()),
            (400, Some("input_references[2]"))
        );
        assert_eq!(
            refused.message,
            "/etc/passwd lies outside the media directory"
        );

        let failed = parse_json(&body, |_| {
            Err(Unresolved::Failed(Failure {
                status: 501,
                code: "unsupported_action".to_owned(),
                message: "no daemon resolves URLs".to_owned(),
                param: None,
            }))
        })
        .unwrap_err();
        assert_eq!(failed.status, 501);
    }

    /// A `data:` medium past `max_bytes`, and `data:` media past the request's total, are refused
    /// by the reference that passes the bound.
    #[test]
    fn inline_media_are_held_to_the_media_bounds() {
        let body = serde_json::json!({"prompt": "a", "input_references": [
            {"type": "image", "url": "data:image/png;base64,iVBORw0K"},
            {"type": "image", "url": "data:image/png;base64,iVBORw0K"},
        ]});
        let bounded = |max_bytes: u64, max_request_bytes: Option<u64>| {
            let media = proto::config::MediaConfig {
                max_bytes,
                max_request_bytes,
                ..proto::config::MediaConfig::default()
            };
            parse(
                "application/json",
                body.to_string().as_bytes(),
                || 0,
                &media,
                unasked,
            )
            .map(|_| ())
            .map_err(|failure| (failure.param, failure.message))
        };

        assert_eq!(bounded(6, Some(12)), Ok(()));
        assert_eq!(
            bounded(5, None),
            Err((
                Some("input_references[0]".to_owned()),
                "the medium exceeds 5 bytes".to_owned()
            ))
        );
        assert_eq!(
            bounded(6, Some(11)),
            Err((
                Some("input_references[1]".to_owned()),
                "the request's media exceed 11 bytes in total".to_owned()
            ))
        );
    }

    /// What the deployment serves: its sizes, its prompt capacities completed with the longest
    /// prompt, and the blocks its worker groups place, each once.
    #[test]
    fn the_deployment_serves_its_sizes_capacities_and_placed_blocks() {
        use proto::config::BlockConfig;

        let mut config = testkit::serving::launch().engine_config;
        config.video = proto::config::VideoConfig {
            sizes: Some(vec!["1344x768".to_owned()]),
            max_seconds: Some(5.0),
            text_capacities: Some(vec![std::num::NonZeroU32::new(1024).unwrap()]),
            ..proto::config::VideoConfig::default()
        };
        // Two groups, the second placing a block the first places too.
        let mut second = config.parallel.worker_groups[0].clone();
        config.parallel.worker_groups[0].blocks = [
            ("transformer_ref", BlockConfig::parallel(vec![0])),
            ("text_encoder", BlockConfig::parallel(vec![0])),
        ]
        .into_iter()
        .map(|(name, block)| (name.to_owned(), block))
        .collect();
        second.blocks = [("text_encoder".to_owned(), BlockConfig::parallel(vec![0]))].into();
        config.parallel.worker_groups.push(second);

        let served = served(&config, Some(4096)).unwrap();
        assert_eq!(served.sizes, [(1344, 768)]);
        assert_eq!(served.text_capacities, [1024, 4096]);
        assert_eq!(served.max_seconds, Some(5.0));
        assert_eq!(served.blocks, ["text_encoder", "transformer_ref"]);
    }

    #[test]
    fn multipart_parses_non_utf8_binary_reference_part() {
        let mut body = Vec::new();
        body.extend_from_slice(
            b"--bnd\r\nContent-Disposition: form-data; name=\"prompt\"\r\n\r\nhello\r\n",
        );
        body.extend_from_slice(
            b"--bnd\r\nContent-Disposition: form-data; name=\"input_reference\"; filename=\"frame.png\"\r\nContent-Type: image/png\r\n\r\n",
        );
        // Raw PNG signature bytes (invalid UTF-8: 0x89).
        body.extend_from_slice(&[0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a]);
        body.extend_from_slice(b"\r\n--bnd--\r\n");

        let fields = form_fields("multipart/form-data; boundary=bnd", &body)
            .expect("binary multipart parses");
        assert_eq!(fields["prompt"], serde_json::json!("hello"));
        let data_url = fields["input_reference"]
            .as_str()
            .expect("binary part encoded as data URL");
        assert!(data_url.starts_with("data:image/png;base64,"), "{data_url}");
    }

    #[test]
    fn serves_classifies_modular_pipeline_on_disk_when_root_is_unset() {
        let dir = tempfile::tempdir().unwrap();
        let modular = dir.path().join("modular");
        let flat = dir.path().join("flat");
        std::fs::create_dir_all(&modular).unwrap();
        std::fs::create_dir_all(&flat).unwrap();
        std::fs::write(modular.join("modular_model_index.json"), b"{}").unwrap();
        std::fs::write(flat.join("config.json"), b"{}").unwrap();

        let mut config = testkit::serving::launch().engine_config;
        config.model.root = None;
        config.model.model = modular.to_string_lossy().into_owned();
        assert!(serves(&config));

        config.model.model = flat.to_string_lossy().into_owned();
        assert!(!serves(&config));

        // Explicit leader-classified `root` takes precedence without re-scanning disk.
        config.model.model = modular.to_string_lossy().into_owned();
        config.model.root = Some(proto::checkpoint::RootFile::Config);
        assert!(!serves(&config));
        config.model.model = flat.to_string_lossy().into_owned();
        config.model.root = Some(proto::checkpoint::RootFile::ModularIndex);
        assert!(serves(&config));
    }

    /// The configuration of MiniMax-H3's transformer, as the release states it.
    const H3_TRANSFORMER: &str = r#"{
        "_class_name": "MiniMaxH3Transformer3DModel",
        "num_attention_heads": 56,
        "attention_head_dim": 128,
        "hidden_size": 5376,
        "num_layers": 50,
        "num_refiner_layers": 2,
        "ffn_dim": 14336,
        "in_channels": 24,
        "audio_in_channels": 32,
        "patch_size": [1, 2, 2],
        "text_dim": 5120,
        "freq_dim": 256,
        "time_embed_hidden_dim": 5376,
        "time_embed_dim": 2688,
        "rope_freq_dim": 16,
        "rope_theta": 10000.0,
        "norm_eps": 1e-05,
        "qk_norm_eps": 1e-05,
        "final_norm_eps": 1e-05
    }"#;

    /// The conditioner's image and video processor configurations, as the release states them.
    const H3_PREPROCESSORS: [(&str, &str); 2] = [
        (
            "preprocessor_config.json",
            r#"{"size": {"longest_edge": 16777216, "shortest_edge": 65536}, "patch_size": 16,
                "temporal_patch_size": 2, "merge_size": 2, "image_mean": [0.5, 0.5, 0.5],
                "image_std": [0.5, 0.5, 0.5], "processor_class": "Qwen3VLProcessor",
                "image_processor_type": "Qwen2VLImageProcessorFast"}"#,
        ),
        (
            "video_preprocessor_config.json",
            r#"{"size": {"longest_edge": 25165824, "shortest_edge": 4096}, "patch_size": 16,
                "temporal_patch_size": 2, "merge_size": 2, "image_mean": [0.5, 0.5, 0.5],
                "image_std": [0.5, 0.5, 0.5], "processor_class": "Qwen3VLProcessor",
                "video_processor_type": "Qwen3VLVideoProcessor"}"#,
        ),
    ];

    /// A word-level tokenizer of a few words, every other word its unknown token: what the
    /// processor tokenizes a prompt with.
    const TOKENIZER: &str = r#"{
        "version": "1.0", "truncation": null, "padding": null, "added_tokens": [],
        "normalizer": null, "pre_tokenizer": {"type": "Whitespace"}, "post_processor": null,
        "decoder": null,
        "model": {"type": "WordLevel", "vocab": {"[UNK]": 0, "a": 1, "river": 2},
                  "unk_token": "[UNK]"}
    }"#;

    /// Writes the BF16 safetensors file `path` of `tensors`, stating `metadata`.
    fn shard(path: &std::path::Path, metadata: &[(&str, &str)], tensors: &[(&str, &[usize])]) {
        let stored: Vec<(&str, weights::DType, Vec<usize>, Vec<u8>)> = tensors
            .iter()
            .map(|(name, shape)| {
                let values = vec![0.5_f32; shape.iter().product()];
                (
                    *name,
                    weights::DType::BF16,
                    shape.to_vec(),
                    nn_testing::encode(weights::DType::BF16, &values),
                )
            })
            .collect();
        nn_testing::write_file(path, metadata, &stored);
    }

    /// A MiniMax-H3 release in miniature, every file its request processor reads (the pipeline
    /// index, the transformer's configuration and one shard of a `[2, 3]` projection, the
    /// schedulers, the conditioner's processor files and a tokenizer) and no contract of a
    /// student; and the directory of a FastVideo adapter of the projection beside the contract of
    /// the four-step student it makes of the release.
    fn release_and_adapter() -> (tempfile::TempDir, tempfile::TempDir) {
        let release = tempfile::tempdir().unwrap();
        let root = release.path();
        let write = |name: &str, text: &str| {
            let path = root.join(name);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(path, text).unwrap();
        };
        write(
            "modular_model_index.json",
            r#"{"_class_name": "MiniMaxH3ModularPipeline",
                "transformer": ["diffusers", "MiniMaxH3Transformer3DModel"],
                "scheduler": ["diffusers", "MiniMaxH3Scheduler"],
                "audio_scheduler": ["diffusers", "MiniMaxH3Scheduler"],
                "processor": ["transformers", "Qwen3VLProcessor"],
                "tokenizer": ["transformers", "Qwen2TokenizerFast"]}"#,
        );
        write("transformer/config.json", H3_TRANSFORMER);
        shard(
            &root.join("transformer/diffusion_pytorch_model.safetensors"),
            &[],
            &[("blocks.0.proj.weight", &[2, 3])],
        );
        write("scheduler/scheduler_config.json", r#"{"shift": 12.0}"#);
        write("audio_scheduler/scheduler_config.json", r#"{"shift": 3.0}"#);
        for (name, text) in H3_PREPROCESSORS {
            write(&format!("processor/{name}"), text);
        }
        write("tokenizer/tokenizer.json", TOKENIZER);

        let adapter = tempfile::tempdir().unwrap();
        shard(
            &adapter.path().join("adapter_model.safetensors"),
            &[
                ("format", "fastvideo-lora-v2"),
                ("low_rank_tensors", "2"),
                ("diff_tensors", "0"),
                ("set_weight_tensors", "0"),
                ("rank", "1"),
            ],
            &[
                ("blocks.0.proj.lora_A.weight", &[1, 3]),
                ("blocks.0.proj.lora_B.weight", &[2, 1]),
            ],
        );
        std::fs::write(
            adapter.path().join("fastvideo_inference.json"),
            r#"{"task": "t2av", "dmd_denoising_steps": [999, 749, 500, 250],
                "attention_backend": "VIDEO_SPARSE_ATTN_H3", "vsa_tile_size": 64,
                "vsa_sparsity": 0.9}"#,
        )
        .unwrap();
        (release, adapter)
    }

    /// The deployment of the MiniMax-H3 package over the release at `release` with the weight
    /// adapter in `adapter` (`lora_dir`), at one size and prompt capacity, one group placing
    /// every block MiniMax-H3 declares.
    fn adapted_deployment(
        release: &std::path::Path,
        adapter: &std::path::Path,
    ) -> proto::config::EngineConfig {
        let mut config = testkit::serving::launch().engine_config;
        config.model.model = release.to_string_lossy().into_owned();
        config.model.root = Some(proto::checkpoint::RootFile::ModularIndex);
        config.model.lora_path = Some(adapter.to_string_lossy().into_owned());
        config.model.max_model_len = 1024;
        config.load.format = "safetensors".to_owned();
        config.package = Some(std::sync::Arc::new(testkit::layouts::package()));
        config.video = proto::config::VideoConfig {
            max_seconds: Some(4.0),
            sizes: Some(vec!["1344x768".to_owned()]),
            text_capacities: Some(vec![std::num::NonZeroU32::new(1024).unwrap()]),
            ..Default::default()
        };
        config.parallel.worker_groups = proto::config::WorkerGroupConfig::parse_file(
            r#"
[[worker_groups]]
id = "model"
ranks = ["cuda:0"]
queue_depth = 2

[worker_groups.blocks.transformer]
[worker_groups.blocks.text_encoder]
[worker_groups.blocks.video_decoder]
[worker_groups.blocks.audio_decoder]
"#,
            "localhost",
        )
        .unwrap();
        config
    }

    /// A deployment that fuses an adapter into a release serves the student the adapter's
    /// contract states, not the release: the capabilities the engine's request processors state
    /// name the contract's four denoiser evaluations, a request the processors lower computes
    /// four steps, and a request that asks for the release's 49 is refused by the field.
    #[test]
    fn a_deployment_with_an_adapter_serves_the_steps_of_its_students_contract() {
        let (release, adapter) = release_and_adapter();
        let config = adapted_deployment(release.path(), adapter.path());
        let chat = crate::process::ingress::chat::ChatEngine::of(
            &config,
            std::sync::Arc::new(crate::stats::Store::new()),
            std::sync::Arc::new(registry::Unreachable),
        )
        .expect("the chat engine of an adapted release loads");
        let (processors, max_model_len) = chat.media();
        let modules = Modules::of(&config.builtins, config.package.as_deref());

        let stated = capabilities(b"{}".to_vec(), chat.media(), &modules, &config);
        let stated: Value = serde_json::from_slice(&stated).unwrap();
        assert_eq!(
            stated["video"]["model"]["num_inference_steps"],
            Value::from(4),
            "capabilities: {stated}"
        );

        let deployed = served(&config, max_model_len).unwrap();
        let lowered = |body: Value| {
            let (video, _, _) = parse_json(&body, unasked).unwrap();
            processors.process(&modules, &video, &deployed).unwrap()
        };
        let record = lowered(serde_json::json!({
            "prompt": "a river",
            "size": "1344x768",
            "seconds": "4",
        }))
        .expect("a request of the deployment lowers");
        assert_eq!(record.steps, 4);

        let refused = lowered(serde_json::json!({
            "prompt": "a river",
            "size": "1344x768",
            "seconds": "4",
            "num_inference_steps": 49,
        }))
        .expect_err("a request for the release's schedule is refused");
        assert_eq!(refused.param.as_deref(), Some("num_inference_steps"));
    }
}
