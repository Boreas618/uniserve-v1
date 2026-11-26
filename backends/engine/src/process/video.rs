//! The lowering of a video request (`Action::Video`): the client's body (OpenAI's video request,
//! JSON or a `multipart/form-data` form) parsed into the SDK's [`Video`], its references'
//! containers decoded, lowered by the model's processor (`Processor::process`) under what the
//! deployment serves ([`served`]) into a [`MediaRequest`] whose conditions' containers travel
//! with it, one per reference in request order.

use base64::Engine as _;
use evoserve::handler::Failure;
use evoserve::processor::{Reference, ReferenceKind, Served, Video};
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
    /// A `data:` URL holding the medium's bytes in base64.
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

/// A refusal of the request's field `param` (`invalid_request_error`, 400).
fn invalid(param: Option<&str>, message: impl Into<String>) -> Failure {
    Failure {
        status: 400,
        code: "invalid_request_error".to_owned(),
        message: message.into(),
        param: param.map(str::to_owned),
    }
}

/// What the deployment serves media requests in, from its options: the sizes it prepared, its
/// longest output, its prompt capacities (the stated ladder completed with `max_model_len`, the
/// largest) and the condition rows one request may take.
///
/// # Errors
///
/// A stated size that is not `WxH`.
pub(crate) fn served(
    video: &proto::config::VideoConfig,
    max_model_len: u32,
) -> Result<Served, String> {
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
    Ok(Served {
        sizes,
        max_seconds: video.max_seconds,
        text_capacities,
        max_condition_rows: video.max_condition_rows,
    })
}

/// The capabilities the deployment's handlers are served (`evoserve::handler`'s
/// capabilities): `daemon`'s, the daemon's statement (its video jobs' bounds), with the video
/// model's under `video.model` as the model's processor states them for what the deployment
/// serves (`Processor::capabilities`). `daemon` as it is for a model that generates no media, or
/// when the daemon states nothing.
pub(crate) fn capabilities(
    daemon: Vec<u8>,
    (processors, max_model_len): (&Processors, u32),
    modules: &Modules,
    video: &proto::config::VideoConfig,
) -> Vec<u8> {
    let Ok(Value::Object(mut stated)) = serde_json::from_slice::<Value>(&daemon) else {
        return daemon;
    };
    let model = served(video, max_model_len)
        .ok()
        .and_then(|served| processors.capabilities(modules, &served))
        .and_then(|bytes| serde_json::from_slice::<Value>(&bytes).ok());
    let Some(model) = model else {
        return daemon;
    };
    stated.insert("video".to_owned(), serde_json::json!({ "model": model }));
    serde_json::to_vec(&Value::Object(stated)).unwrap_or(daemon)
}

/// `WxH` in pixels, both positive.
fn size_of(text: &str) -> Option<(u32, u32)> {
    let (width, height) = text.split_once(['x', 'X'])?;
    let size = (width.trim().parse().ok()?, height.trim().parse().ok()?);
    (size.0 > 0 && size.1 > 0).then_some(size)
}

/// Parses a video request's body of media type `content_type`, its references' containers
/// decoded, the seed drawn from `seed` when the client states none.
///
/// # Errors
///
/// A body that is not the schema, a size that is not `WxH`, a length stated twice, or a reference
/// whose kind or `data:` URL does not read, each refused by the field at fault.
pub(crate) fn parse(
    content_type: &str,
    body: &[u8],
    seed: impl FnOnce() -> u64,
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
    let references = parsed
        .input_references
        .iter()
        .enumerate()
        .map(|(index, reference)| reference_of(index, reference))
        .collect::<Result<_, _>>()?;
    let extra_params = match parsed.extra_params.is_empty() {
        true => Vec::new(),
        false => serde_json::to_vec(&parsed.extra_params)
            .map_err(|error| invalid(Some("extra_params"), error.to_string()))?,
    };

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

/// Reference `index` with its container decoded from its `data:` URL.
fn reference_of(index: usize, reference: &ReferenceBody) -> Result<Reference, Failure> {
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
    // `data:[<media type>][;base64],<data>`: this deployment reads media the request carries.
    let encoded = reference
        .url
        .strip_prefix("data:")
        .and_then(|rest| rest.split_once(','))
        .filter(|(header, _)| header.ends_with(";base64"))
        .map(|(_, data)| data)
        .ok_or_else(|| {
            invalid(
                Some(&param),
                "url must be a base64 `data:` URL holding the medium",
            )
        })?;
    let bytes = base64::engine::general_purpose::STANDARD
        .decode(encoded.trim())
        .map_err(|error| {
            invalid(
                Some(&param),
                format!("url's base64 does not decode: {error}"),
            )
        })?;
    if bytes.is_empty() {
        return Err(invalid(Some(&param), "the medium is empty"));
    }
    Ok(Reference {
        kind,
        bytes,
        frame_index: reference.frame_index,
        start_time_seconds: reference.start_time_seconds,
    })
}

/// The text fields of a `multipart/form-data` body, as the JSON schema names them: each part a
/// field, a number where its text is one, and `input_references` and `extra_params` JSON.
fn form_fields(content_type: &str, body: &[u8]) -> Result<Map<String, Value>, String> {
    let boundary = content_type
        .split(';')
        .filter_map(|parameter| parameter.trim().strip_prefix("boundary="))
        .next()
        .map(|boundary| boundary.trim_matches('"'))
        .ok_or("the form states no boundary")?;
    let text = std::str::from_utf8(body).map_err(|_| "the form is not text parts")?;
    let delimiter = format!("--{boundary}");

    let mut fields = Map::new();
    for part in text.split(delimiter.as_str()).skip(1) {
        if part.starts_with("--") {
            break;
        }
        let part = part.strip_prefix("\r\n").unwrap_or(part);
        let (head, value) = part
            .split_once("\r\n\r\n")
            .ok_or("a form part has no head")?;
        let value = value.strip_suffix("\r\n").unwrap_or(value);
        let name = head
            .split(';')
            .filter_map(|parameter| parameter.trim().strip_prefix("name="))
            .next()
            .map(|name| name.lines().next().unwrap_or(name).trim_matches('"'))
            .ok_or("a form part names no field")?;
        let parsed = match name {
            "input_references" | "extra_params" => serde_json::from_str(value)
                .map_err(|error| format!("form field {name} is not JSON: {error}"))?,
            "prompt" | "negative_prompt" | "size" | "model" | "seconds" => {
                Value::String(value.to_owned())
            }
            _ => serde_json::from_str(value).unwrap_or_else(|_| Value::String(value.to_owned())),
        };
        fields.insert(name.to_owned(), parsed);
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
    served: &Served,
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
        let (video, model, priority) =
            parse("application/json", body.to_string().as_bytes(), || 11).unwrap();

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
        let (video, _, _) =
            parse("multipart/form-data; boundary=b", form.as_bytes(), || 0).unwrap();
        assert_eq!(
            (video.prompt.as_str(), video.num_frames, video.seed),
            ("a river", Some(124), 7)
        );
    }

    /// A field the schema does not have, a length stated twice, a size that is not `WxH` and a
    /// reference that is not a `data:` URL are refused by their field.
    #[test]
    fn malformed_requests_are_refused_by_their_field() {
        let refused = |body: Value| {
            parse("application/json", body.to_string().as_bytes(), || 0)
                .unwrap_err()
                .param
        };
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
                {"type": "image", "url": "https://example.com/a.png"}]})),
            Some("input_references[0]".to_owned())
        );
    }

    /// What the deployment serves: its sizes, and its prompt capacities completed with the
    /// longest prompt.
    #[test]
    fn the_deployment_serves_its_sizes_and_completed_capacities() {
        let video = proto::config::VideoConfig {
            sizes: Some(vec!["1344x768".to_owned()]),
            max_seconds: Some(5.0),
            text_capacities: Some(vec![std::num::NonZeroU32::new(1024).unwrap()]),
            ..proto::config::VideoConfig::default()
        };
        let served = served(&video, 4096).unwrap();
        assert_eq!(served.sizes, [(1344, 768)]);
        assert_eq!(served.text_capacities, [1024, 4096]);
        assert_eq!(served.max_seconds, Some(5.0));
    }
}
