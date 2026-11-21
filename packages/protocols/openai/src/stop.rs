//! Protocol-side stop conditions (`stop`, `stop_token_ids`, `include_stop_str_in_output`,
//! `min_tokens`) and checkpoint `generation_config.json` sampling defaults for OpenAI endpoints.

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use uniserve::handler::{Failure, Stop};

use crate::error::{failure, refusal};

/// Stop criteria parsed from an OpenAI chat or completion request body.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub(crate) struct StopCriteria {
    /// Stop strings (`stop`: string or array of non-empty strings).
    #[serde(default)]
    pub(crate) strings: Vec<String>,
    /// Stop token identifiers (`stop_token_ids`).
    #[serde(default)]
    pub(crate) token_ids: Vec<u32>,
    /// Whether the matched stop string or stop token is kept in the returned text.
    #[serde(default)]
    pub(crate) include_stop: bool,
    /// Minimum generated tokens before stop strings or stop token identifiers may trigger.
    #[serde(default)]
    pub(crate) min_tokens: u32,
}

impl StopCriteria {
    /// Parses and validates `stop`, `stop_token_ids`, `include_stop_str_in_output`, and
    /// `min_tokens` from `body`.
    pub(crate) fn parse(body: &Value) -> Result<Self, uniserve::handler::http::Response> {
        let strings = match body.get("stop") {
            None | Some(Value::Null) => Vec::new(),
            Some(Value::String(s)) => vec![s.clone()],
            Some(Value::Array(items)) => {
                let mut out = Vec::with_capacity(items.len());
                for item in items {
                    let Some(s) = item.as_str() else {
                        return Err(failure(&Failure {
                            status: 400,
                            code: "invalid_request_error".to_owned(),
                            message: "stop must be a string or array of strings".to_owned(),
                            param: Some("stop".to_owned()),
                        }));
                    };
                    out.push(s.to_owned());
                }
                out
            }
            Some(_) => {
                return Err(failure(&Failure {
                    status: 400,
                    code: "invalid_request_error".to_owned(),
                    message: "stop must be a string or array of strings".to_owned(),
                    param: Some("stop".to_owned()),
                }));
            }
        };
        if strings.iter().any(String::is_empty) {
            return Err(failure(&Failure {
                status: 400,
                code: "invalid_request_error".to_owned(),
                message: "stop strings must not be empty".to_owned(),
                param: Some("stop".to_owned()),
            }));
        }

        let token_ids = match body.get("stop_token_ids") {
            None | Some(Value::Null) => Vec::new(),
            Some(Value::Array(items)) => {
                let mut out = Vec::with_capacity(items.len());
                for item in items {
                    let Some(id) = item.as_u64().and_then(|v| u32::try_from(v).ok()) else {
                        return Err(failure(&Failure {
                            status: 400,
                            code: "invalid_request_error".to_owned(),
                            message: "stop_token_ids must be an array of non-negative integers"
                                .to_owned(),
                            param: Some("stop_token_ids".to_owned()),
                        }));
                    };
                    out.push(id);
                }
                out
            }
            Some(_) => {
                return Err(failure(&refusal(
                    400,
                    "invalid_request_error",
                    "stop_token_ids must be an array of non-negative integers".to_owned(),
                )));
            }
        };

        let include_stop = body
            .get("include_stop_str_in_output")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let min_tokens = body
            .get("min_tokens")
            .and_then(Value::as_u64)
            .map_or(0, |n| u32::try_from(n).unwrap_or(u32::MAX));

        Ok(Self {
            strings,
            token_ids,
            include_stop,
            min_tokens,
        })
    }

    /// Whether the request declares any protocol-level stop condition.
    pub(crate) fn is_active(&self) -> bool {
        !self.strings.is_empty() || !self.token_ids.is_empty()
    }
}

/// Merges unstated sampling defaults from `generation_config.json` into a JSON request object.
///
/// Only fills fields that are absent or `null` in `body`. When `apply_max_new_tokens` is true
/// (chat completions), the checkpoint's `max_new_tokens` is stated as the request's
/// `max_new_tokens` if the client stated neither `max_tokens` nor `max_completion_tokens`: a
/// default the base caps by the room the context leaves, unlike a bound the client states, which
/// the base refuses when the context cannot hold it.
pub(crate) fn merge_generation_defaults(
    body: &mut Value,
    generation_config: &[u8],
    apply_max_new_tokens: bool,
) -> bool {
    if generation_config.is_empty() {
        return false;
    }
    let Ok(Value::Object(cfg)) = serde_json::from_slice::<Value>(generation_config) else {
        return false;
    };
    let Some(map) = body.as_object_mut() else {
        return false;
    };

    let mut changed = false;
    for key in [
        "temperature",
        "top_p",
        "top_k",
        "min_p",
        "repetition_penalty",
    ] {
        if is_unset(map, key)
            && let Some(val) = cfg.get(key)
            && !val.is_null()
        {
            map.insert(key.to_owned(), val.clone());
            changed = true;
        }
    }
    if apply_max_new_tokens
        && is_unset(map, "max_tokens")
        && is_unset(map, "max_completion_tokens")
        && is_unset(map, "max_new_tokens")
        && let Some(val) = cfg.get("max_new_tokens")
        && !val.is_null()
    {
        map.insert("max_new_tokens".to_owned(), val.clone());
        changed = true;
    }
    changed
}

/// The `max_tokens` OpenAI's text completion endpoint takes for a request that leaves the field
/// out (a stated `null` leaves the completion bounded by the context alone, as vLLM reads it).
pub(crate) const DEFAULT_COMPLETION_MAX_TOKENS: u32 = 16;

/// States OpenAI's default `max_tokens` ([`DEFAULT_COMPLETION_MAX_TOKENS`]) in a completion
/// request `body` that leaves the field out; whether it did.
pub(crate) fn state_completion_max_tokens(body: &mut Value) -> bool {
    let Some(map) = body.as_object_mut() else {
        return false;
    };
    if map.contains_key("max_tokens") {
        return false;
    }
    map.insert(
        "max_tokens".to_owned(),
        Value::from(DEFAULT_COMPLETION_MAX_TOKENS),
    );
    true
}

fn is_unset(map: &Map<String, Value>, key: &str) -> bool {
    matches!(map.get(key), None | Some(Value::Null))
}

/// Finds the earliest occurrence of any stop string in `text`.
pub(crate) fn find_stop_string(text: &str, stops: &[String]) -> Option<(String, usize)> {
    if stops.is_empty() {
        return None;
    }
    stops
        .iter()
        .filter_map(|stop| text.find(stop.as_str()).map(|offset| (stop.clone(), offset)))
        .min_by_key(|(_, offset)| *offset)
}

/// Byte length of the longest trailing suffix of `text` that is a proper prefix of any stop
/// string in `stops` (so streaming holds it back until later tokens either complete or rule out
/// the match).
pub(crate) fn partial_stop_suffix(text: &str, stops: &[String]) -> usize {
    let mut hold = 0usize;
    for stop in stops {
        let max_prefix = stop.len().saturating_sub(1).min(text.len());
        for k in (1..=max_prefix).rev() {
            if stop.is_char_boundary(k) && text.ends_with(&stop[..k]) {
                hold = hold.max(k);
                break;
            }
        }
    }
    hold
}

/// Cuts `text` at `(stop, offset)`, keeping or dropping `stop` according to `include_stop`.
pub(crate) fn cut_at_stop(text: &mut String, stop: &str, offset: usize, include_stop: bool) {
    let keep = if include_stop {
        offset.saturating_add(stop.len())
    } else {
        offset
    };
    let clamped = text.floor_char_boundary(keep.min(text.len()));
    text.truncate(clamped);
}

/// Checks whether any token in `step_ids` (starting at `before_tokens` already generated) triggers
/// `criteria.token_ids` above `criteria.min_tokens`, returning `(stop, tokens_count_at_match)`.
pub(crate) fn match_stop_token(
    before_tokens: u32,
    step_ids: &[u32],
    criteria: &StopCriteria,
) -> Option<(Stop, usize)> {
    if criteria.token_ids.is_empty() {
        return None;
    }
    for (idx, &id) in step_ids.iter().enumerate() {
        let total = before_tokens.saturating_add(u32::try_from(idx + 1).unwrap_or(u32::MAX));
        if total > criteria.min_tokens && criteria.token_ids.contains(&id) {
            return Some((Stop::Token(id), idx + 1));
        }
    }
    None
}

/// Incremental text-buffer filter for one streamed field (`content` or `reasoning`): holds back
/// trailing partial stop-string prefixes until a stop matches, is ruled out, or the choice ends.
/// It is part of a request's protocol state, which the base holds between the handler's calls.
#[derive(Default, Serialize, Deserialize)]
pub(crate) struct TextStopBuffer {
    pending: String,
}

impl TextStopBuffer {
    /// Feeds `delta` into the buffer given the total generated tokens after this step.
    /// Returns `(emitted_safe_text, matched_stop)`.
    pub(crate) fn push(
        &mut self,
        delta: &str,
        total_tokens: u32,
        criteria: &StopCriteria,
    ) -> (String, Option<Stop>) {
        self.pending.push_str(delta);
        if criteria.strings.is_empty() {
            return (std::mem::take(&mut self.pending), None);
        }
        if total_tokens > criteria.min_tokens
            && let Some((stop, offset)) = find_stop_string(&self.pending, &criteria.strings)
        {
            let mut text = std::mem::take(&mut self.pending);
            cut_at_stop(&mut text, &stop, offset, criteria.include_stop);
            return (text, Some(Stop::Text(stop)));
        }
        if total_tokens >= criteria.min_tokens {
            let hold = partial_stop_suffix(&self.pending, &criteria.strings);
            let keep = self
                .pending
                .floor_char_boundary(self.pending.len().saturating_sub(hold));
            let emit = self.pending[..keep].to_owned();
            self.pending.drain(..keep);
            (emit, None)
        } else {
            (std::mem::take(&mut self.pending), None)
        }
    }

    /// Flushes any held-back suffix when generation finishes without matching a stop string.
    pub(crate) fn flush(&mut self) -> String {
        std::mem::take(&mut self.pending)
    }

    /// Discards held-back bytes (used when a stop token ended the choice without
    /// `include_stop_str_in_output`).
    pub(crate) fn clear(&mut self) {
        self.pending.clear();
    }
}
