//! Shared TLC trace replay driver, dependency-free JSON codec, and hazard reporting for
//! `tools/verification/` drivers and harnesses.
//!
//! Compiled only under `#[cfg(any(test, feature = "verification"))]`, with zero external crate
//! dependencies and zero impact on production builds or Verus proof obligations.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

/// A dependency-free JSON value used to decode TLC simulation traces and emit model projections.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum JsonValue {
    Null,
    Bool(bool),
    Int(i64),
    Str(String),
    Arr(Vec<JsonValue>),
    Obj(Vec<(String, JsonValue)>),
}

impl crate::updater::Json for JsonValue {
    fn null() -> Self {
        Self::Null
    }

    fn bool(value: bool) -> Self {
        Self::Bool(value)
    }

    fn uint(value: u64) -> Self {
        Self::uint(value)
    }

    fn str(value: &str) -> Self {
        Self::str(value)
    }

    fn arr(items: Vec<Self>) -> Self {
        Self::Arr(items)
    }

    fn obj(fields: Vec<(&'static str, Self)>) -> Self {
        Self::obj(fields)
    }

    fn map(fields: Vec<(String, Self)>) -> Self {
        Self::Obj(fields)
    }
}

impl JsonValue {
    /// Parses a single JSON document from `input`.
    ///
    /// # Errors
    ///
    /// Returns a human-readable parse error with byte offset if `input` is malformed or contains
    /// trailing non-whitespace tokens.
    pub fn parse(input: &str) -> Result<Self, String> {
        let mut parser = Parser::new(input);
        let value = parser.parse_value()?;
        parser.skip_ws();
        if parser.pos != parser.bytes.len() {
            return Err(format!("trailing JSON content at byte {}", parser.pos));
        }
        Ok(value)
    }

    /// Constructs a JSON string value.
    pub fn str(value: impl Into<String>) -> Self {
        Self::Str(value.into())
    }

    /// Constructs a JSON integer from an unsigned 64-bit value.
    ///
    /// # Panics
    ///
    /// Panics if `value` exceeds `i64::MAX`.
    pub fn uint(value: u64) -> Self {
        match i64::try_from(value) {
            Ok(signed) => Self::Int(signed),
            Err(_) => panic!("u64 value {value} exceeds JSON i64 range"),
        }
    }

    /// Constructs a JSON object from an iterator of `(key, value)` pairs.
    pub fn obj<K, I>(fields: I) -> Self
    where
        K: Into<String>,
        I: IntoIterator<Item = (K, Self)>,
    {
        Self::Obj(fields.into_iter().map(|(k, v)| (k.into(), v)).collect())
    }

    /// Constructs a sorted, deduplicated JSON array of integers (a TLA+ set of numbers).
    pub fn int_set(items: &[u64]) -> Self {
        let mut sorted = items.to_vec();
        sorted.sort_unstable();
        sorted.dedup();
        Self::Arr(sorted.into_iter().map(Self::uint).collect())
    }

    /// Constructs a sorted, deduplicated JSON array of strings (a TLA+ set of strings).
    pub fn str_set(items: &[String]) -> Self {
        let mut sorted = items.to_vec();
        sorted.sort();
        sorted.dedup();
        Self::Arr(sorted.into_iter().map(Self::Str).collect())
    }

    /// Appends the compact JSON encoding of `self` to `out`.
    pub fn write_json(&self, out: &mut String) {
        match self {
            Self::Null => out.push_str("null"),
            Self::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
            Self::Int(n) => {
                let _ = fmt::Write::write_fmt(out, format_args!("{n}"));
            }
            Self::Str(s) => write_json_str(s, out),
            Self::Arr(items) => {
                out.push('[');
                for (index, item) in items.iter().enumerate() {
                    if index > 0 {
                        out.push(',');
                    }
                    item.write_json(out);
                }
                out.push(']');
            }
            Self::Obj(fields) => {
                out.push('{');
                for (index, (key, value)) in fields.iter().enumerate() {
                    if index > 0 {
                        out.push(',');
                    }
                    write_json_str(key, out);
                    out.push(':');
                    value.write_json(out);
                }
                out.push('}');
            }
        }
    }

    /// Serializes `self` into a compact JSON string.
    pub fn to_json(&self) -> String {
        let mut out = String::new();
        self.write_json(&mut out);
        out
    }

    /// Returns the string payload or panics with the unexpected variant.
    pub fn as_str(&self) -> &str {
        match self {
            Self::Str(s) => s.as_str(),
            other => panic!("expected Str, got {other:?}"),
        }
    }

    /// Returns the boolean payload or panics with the unexpected variant.
    pub fn as_bool(&self) -> bool {
        match self {
            Self::Bool(b) => *b,
            other => panic!("expected Bool, got {other:?}"),
        }
    }

    /// Returns the signed integer payload or panics with the unexpected variant.
    pub fn as_i64(&self) -> i64 {
        match self {
            Self::Int(n) => *n,
            other => panic!("expected Int, got {other:?}"),
        }
    }

    /// Returns the non-negative integer payload as `u64` or panics.
    pub fn as_u64(&self) -> u64 {
        let n = self.as_i64();
        assert!(n >= 0, "negative int {n}");
        n as u64
    }

    /// Returns the non-negative integer payload as `usize` or panics.
    pub fn as_usize(&self) -> usize {
        self.as_u64() as usize
    }

    /// Returns the array elements or panics with the unexpected variant.
    pub fn as_arr(&self) -> &[Self] {
        match self {
            Self::Arr(items) => items.as_slice(),
            other => panic!("expected Arr, got {other:?}"),
        }
    }

    /// Returns the object entries or panics with the unexpected variant.
    pub fn as_obj(&self) -> &[(String, Self)] {
        match self {
            Self::Obj(entries) => entries.as_slice(),
            other => panic!("expected Obj, got {other:?}"),
        }
    }

    /// Looks up `key` in a JSON object, panicking if `self` is not an object or `key` is absent.
    pub fn get(&self, key: &str) -> &Self {
        match self {
            Self::Obj(entries) => {
                for (k, v) in entries {
                    if k == key {
                        return v;
                    }
                }
                panic!("missing key {key:?} in {self:?}");
            }
            other => panic!("expected Obj for key {key:?}, got {other:?}"),
        }
    }

    /// Looks up `key` in a JSON object, returning `None` if absent or if `self` is not an object.
    pub fn try_get(&self, key: &str) -> Option<&Self> {
        match self {
            Self::Obj(entries) => {
                for (k, v) in entries {
                    if k == key {
                        return Some(v);
                    }
                }
                None
            }
            _ => None,
        }
    }

    /// Decodes a TLA+ function encoded either as `{"$fn": [[k, v], ...]}` or as a JSON object.
    pub fn as_tla_fn(&self) -> Vec<(String, &Self)> {
        if let Some(arr) = self.try_get("$fn") {
            arr.as_arr()
                .iter()
                .map(|pair| {
                    let pair_items = pair.as_arr();
                    assert!(
                        pair_items.len() >= 2,
                        "expected 2-element $fn pair, got {pair:?}"
                    );
                    let key_str = match &pair_items[0] {
                        Self::Str(s) => s.clone(),
                        Self::Int(n) => n.to_string(),
                        other => panic!("unexpected $fn key {other:?}"),
                    };
                    (key_str, &pair_items[1])
                })
                .collect()
        } else if let Self::Obj(entries) = self {
            entries.iter().map(|(k, v)| (k.clone(), v)).collect()
        } else {
            panic!("expected TLA $fn or Obj, got {self:?}");
        }
    }

    /// Looks up `key` inside a TLA+ function encoded as `$fn` or a JSON object.
    pub fn tla_fn_get(&self, key: &str) -> &Self {
        for (k, v) in self.as_tla_fn() {
            if k == key {
                return v;
            }
        }
        panic!("missing $fn key {key:?} in {self:?}");
    }

    /// Decodes a TLA+ function keyed by unsigned integers (or a 1-based TLA+ sequence).
    pub fn as_tla_int_fn(&self) -> Vec<(u64, &Self)> {
        if let Some(arr) = self.try_get("$fn") {
            arr.as_arr()
                .iter()
                .map(|pair| {
                    let pair_items = pair.as_arr();
                    assert!(
                        pair_items.len() >= 2,
                        "expected 2-element $fn pair, got {pair:?}"
                    );
                    let key = match &pair_items[0] {
                        Self::Int(n) => {
                            assert!(*n >= 0, "negative int key {n}");
                            *n as u64
                        }
                        Self::Str(text) => match text.parse::<u64>() {
                            Ok(parsed) => parsed,
                            Err(err) => panic!("invalid integer key {text:?}: {err}"),
                        },
                        other => panic!("unexpected integer $fn key {other:?}"),
                    };
                    (key, &pair_items[1])
                })
                .collect()
        } else if let Self::Arr(items) = self {
            items
                .iter()
                .enumerate()
                .map(|(index, item)| ((index + 1) as u64, item))
                .collect()
        } else if let Self::Obj(entries) = self {
            entries
                .iter()
                .map(|(k, v)| match k.parse::<u64>() {
                    Ok(parsed) => (parsed, v),
                    Err(err) => panic!("invalid integer object key {k:?}: {err}"),
                })
                .collect()
        } else {
            panic!("expected TLA integer function, got {self:?}");
        }
    }

    /// Decodes a TLA+ set encoded as `{"$set": [...]}`.
    pub fn as_tla_set(&self) -> &[Self] {
        self.get("$set").as_arr()
    }

    /// Decodes a TLA+ set of strings into a sorted `BTreeSet<String>`.
    pub fn tla_str_set(&self) -> BTreeSet<String> {
        self.as_tla_set()
            .iter()
            .map(|item| item.as_str().to_owned())
            .collect()
    }
}

impl fmt::Display for JsonValue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.to_json())
    }
}

fn write_json_str(s: &str, out: &mut String) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = fmt::Write::write_fmt(out, format_args!("\\u{:04x}", c as u32));
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

struct Parser<'a> {
    input: &'a str,
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Parser<'a> {
    fn new(input: &'a str) -> Self {
        Self {
            input,
            bytes: input.as_bytes(),
            pos: 0,
        }
    }

    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len()
            && matches!(self.bytes[self.pos], b' ' | b'\n' | b'\r' | b'\t')
        {
            self.pos += 1;
        }
    }

    fn peek(&self) -> Result<u8, String> {
        self.bytes
            .get(self.pos)
            .copied()
            .ok_or_else(|| format!("unexpected end of JSON at byte {}", self.pos))
    }

    fn expect_bytes(&mut self, literal: &[u8]) -> Result<(), String> {
        let end = self.pos + literal.len();
        if end <= self.bytes.len() && &self.bytes[self.pos..end] == literal {
            self.pos = end;
            Ok(())
        } else {
            Err(format!("unexpected token at byte {}", self.pos))
        }
    }

    fn parse_value(&mut self) -> Result<JsonValue, String> {
        self.skip_ws();
        match self.peek()? {
            b'"' => self.parse_string().map(JsonValue::Str),
            b'[' => self.parse_array(),
            b'{' => self.parse_object(),
            b't' => {
                self.expect_bytes(b"true")?;
                Ok(JsonValue::Bool(true))
            }
            b'f' => {
                self.expect_bytes(b"false")?;
                Ok(JsonValue::Bool(false))
            }
            b'n' => {
                self.expect_bytes(b"null")?;
                Ok(JsonValue::Null)
            }
            b'-' | b'0'..=b'9' => self.parse_int(),
            other => Err(format!(
                "unexpected JSON byte {:?} at byte {}",
                other as char, self.pos
            )),
        }
    }

    fn parse_string(&mut self) -> Result<String, String> {
        if self.peek()? != b'"' {
            return Err(format!("expected '\"' at byte {}", self.pos));
        }
        self.pos += 1;
        let mut out = String::new();
        let mut chunk_start = self.pos;

        while self.pos < self.bytes.len() {
            let byte = self.bytes[self.pos];
            if byte == b'"' {
                out.push_str(&self.input[chunk_start..self.pos]);
                self.pos += 1;
                return Ok(out);
            }
            if byte == b'\\' {
                out.push_str(&self.input[chunk_start..self.pos]);
                self.pos += 1;
                let esc = self.peek()?;
                self.pos += 1;
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'b' => out.push('\u{0008}'),
                    b'f' => out.push('\u{000C}'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'u' => {
                        let end = self.pos + 4;
                        if end > self.bytes.len() {
                            return Err(format!("truncated \\u escape at byte {}", self.pos));
                        }
                        let hex = &self.input[self.pos..end];
                        let code = u32::from_str_radix(hex, 16).map_err(|_| {
                            format!("invalid \\u escape {hex:?} at byte {}", self.pos)
                        })?;
                        let ch = char::from_u32(code).ok_or_else(|| {
                            format!("invalid unicode scalar U+{code:04X} at byte {}", self.pos)
                        })?;
                        out.push(ch);
                        self.pos = end;
                    }
                    other => {
                        return Err(format!(
                            "unknown JSON escape \\{} at byte {}",
                            other as char, self.pos
                        ));
                    }
                }
                chunk_start = self.pos;
            } else {
                self.pos += 1;
            }
        }

        Err("unterminated JSON string".to_owned())
    }

    fn parse_int(&mut self) -> Result<JsonValue, String> {
        let start = self.pos;
        if self.bytes[self.pos] == b'-' {
            self.pos += 1;
        }
        let digits_start = self.pos;
        while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_digit() {
            self.pos += 1;
        }
        if self.pos == digits_start {
            return Err(format!("expected digits at byte {start}"));
        }
        let slice = &self.input[start..self.pos];
        let parsed = slice
            .parse::<i64>()
            .map_err(|err| format!("invalid integer {slice:?} at byte {start}: {err}"))?;
        Ok(JsonValue::Int(parsed))
    }

    fn parse_array(&mut self) -> Result<JsonValue, String> {
        if self.peek()? != b'[' {
            return Err(format!("expected '[' at byte {}", self.pos));
        }
        self.pos += 1;
        let mut items = Vec::new();
        self.skip_ws();
        if self.peek()? == b']' {
            self.pos += 1;
            return Ok(JsonValue::Arr(items));
        }
        loop {
            items.push(self.parse_value()?);
            self.skip_ws();
            match self.peek()? {
                b',' => self.pos += 1,
                b']' => {
                    self.pos += 1;
                    return Ok(JsonValue::Arr(items));
                }
                other => {
                    return Err(format!(
                        "expected ',' or ']' in array at byte {}, got {:?}",
                        self.pos, other as char
                    ));
                }
            }
        }
    }

    fn parse_object(&mut self) -> Result<JsonValue, String> {
        if self.peek()? != b'{' {
            return Err(format!("expected '{{' at byte {}", self.pos));
        }
        self.pos += 1;
        let mut entries = Vec::new();
        self.skip_ws();
        if self.peek()? == b'}' {
            self.pos += 1;
            return Ok(JsonValue::Obj(entries));
        }
        loop {
            self.skip_ws();
            let key = self.parse_string()?;
            self.skip_ws();
            if self.peek()? != b':' {
                return Err(format!(
                    "expected ':' after object key at byte {}",
                    self.pos
                ));
            }
            self.pos += 1;
            let value = self.parse_value()?;
            entries.push((key, value));
            self.skip_ws();
            match self.peek()? {
                b',' => self.pos += 1,
                b'}' => {
                    self.pos += 1;
                    return Ok(JsonValue::Obj(entries));
                }
                other => {
                    return Err(format!(
                        "expected ',' or '}}' in object at byte {}, got {:?}",
                        self.pos, other as char
                    ));
                }
            }
        }
    }
}

/// Assigns deterministic consecutive numeric ids starting at `first` to a sorted set of TLA+
/// symbol names.
pub fn numbered_ids<T>(names: impl IntoIterator<Item = String>, first: usize) -> BTreeMap<String, T>
where
    T: TryFrom<usize>,
    T::Error: fmt::Debug,
{
    let sorted: BTreeSet<String> = names.into_iter().collect();
    sorted
        .into_iter()
        .enumerate()
        .map(|(index, name)| match T::try_from(index + first) {
            Ok(id) => (name, id),
            Err(err) => panic!("symbol id {} overflows target type: {err:?}", index + first),
        })
        .collect()
}

/// Control flow returned by [`TraceReplay::step`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StepAction {
    /// Continue replaying the remaining steps of the current trace.
    Continue,
    /// Stop replaying the current trace cleanly (for example when a model step cannot be offered
    /// to the Rust interface after every session closed).
    StopEarly,
}

/// Context passed to [`TraceReplay::step`] for one step of one TLC trace.
#[derive(Clone, Copy, Debug)]
pub struct TraceStep<'a> {
    pub config: &'a str,
    pub trace_index: usize,
    pub step_index: usize,
    pub action: &'a str,
    pub step: &'a JsonValue,
    pub prev: Option<&'a JsonValue>,
    pub next: Option<&'a JsonValue>,
}

impl<'a> TraceStep<'a> {
    /// Standard diagnostic context prefix: `"{config} trace#{trace_index} step#{step_index} {action}"`.
    pub fn context(&self) -> String {
        format!(
            "{} trace#{} step#{} {}",
            self.config, self.trace_index, self.step_index, self.action
        )
    }

    /// Returns the action's argument slice (`step.get("args").as_arr()`).
    pub fn args(&self) -> &'a [JsonValue] {
        self.step.get("args").as_arr()
    }

    /// Returns the pre-step `"state"` field (for state-sequence traces).
    pub fn prev_state(&self) -> &'a JsonValue {
        match self.prev {
            Some(prev) => prev.get("state"),
            None => panic!(
                "{}: requested prev_state on step with no predecessor",
                self.context()
            ),
        }
    }

    /// Returns the post-step `"state"` field.
    pub fn post_state(&self) -> &'a JsonValue {
        self.step.get("state")
    }
}

/// Aggregate summary returned by [`ReplayDriver::run`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReplayReport {
    pub config: String,
    pub traces: usize,
    pub steps: usize,
    pub ended_early: usize,
    pub actions: BTreeMap<String, usize>,
}

impl ReplayReport {
    /// Comma-separated sorted list of distinct actions executed.
    pub fn action_names(&self) -> String {
        self.actions.keys().cloned().collect::<Vec<_>>().join(",")
    }

    /// Standard single-line success summary emitted by `tlc_drive.py` drivers.
    pub fn summary_line(&self, model: &str) -> String {
        format!(
            "ok    tlc->rust {model} {}: {} traces, {} steps, {} actions ({}), 0 mismatches",
            self.config,
            self.traces,
            self.steps,
            self.actions.len(),
            self.action_names(),
        )
    }
}

/// Adapter from TLC-simulated JSON traces to a shipped `hlse-core` machine or protocol model.
///
/// Implementors supply only model-specific state construction, step translation, and state
/// assertions; [`ReplayDriver`] handles JSON loading, trace iteration, step context formatting,
/// early termination, and action accounting.
pub trait TraceReplay {
    /// Per-trace machine and tracking state built in [`begin_trace`](Self::begin_trace).
    type State;

    /// Returns the configuration name stored in `root` (defaults to `root.get("config").as_str()`).
    fn config_name<'a>(&self, root: &'a JsonValue) -> &'a str {
        root.get("config").as_str()
    }

    /// Returns the slice of step objects for one trace entry (defaults to `trace.as_arr()`).
    fn trace_steps<'a>(&self, trace: &'a JsonValue) -> &'a [JsonValue] {
        trace.as_arr()
    }

    /// Whether step index `0` is an `Init` state consumed by [`begin_trace`](Self::begin_trace)
    /// rather than dispatched to [`step`](Self::step). Defaults to `true`.
    fn has_init_step(&self) -> bool {
        true
    }

    /// Extracts the action label from one step object (`"action"`, `"act"`, or `"kind"`).
    fn step_action<'a>(&self, step: &'a JsonValue) -> &'a str {
        if let Some(action) = step.try_get("action") {
            action.as_str()
        } else if let Some(action) = step.try_get("act") {
            action.as_str()
        } else {
            step.get("kind").as_str()
        }
    }

    /// Builds per-trace state and asserts initial-state agreement (when [`has_init_step`](Self::has_init_step)
    /// is `true`, `steps[0]` holds the `Init` record).
    fn begin_trace(
        &mut self,
        root: &JsonValue,
        trace: &JsonValue,
        steps: &[JsonValue],
        trace_index: usize,
        init_ctx: &str,
    ) -> Self::State;

    /// Applies one TLC step to `state` and asserts output and post-state agreement.
    fn step(&mut self, state: &mut Self::State, step: &TraceStep<'_>) -> StepAction;

    /// Hook invoked after each trace completes (or stops early), before `state` is dropped.
    fn finish_trace(&mut self, _state: Self::State, _trace_index: usize) {}
}

/// Drives any [`TraceReplay`] implementation over a parsed TLC simulation JSON bundle.
pub struct ReplayDriver<R> {
    replay: R,
}

impl<R: TraceReplay> ReplayDriver<R> {
    /// Creates a new driver wrapping `replay`.
    pub fn new(replay: R) -> Self {
        Self { replay }
    }

    /// Returns a shared reference to the underlying replay adapter.
    pub fn replay(&self) -> &R {
        &self.replay
    }

    /// Returns a mutable reference to the underlying replay adapter.
    pub fn replay_mut(&mut self) -> &mut R {
        &mut self.replay
    }

    /// Consumes the driver and returns the underlying replay adapter.
    pub fn into_inner(self) -> R {
        self.replay
    }

    /// Replays every trace in `root` and returns the summary report.
    pub fn run(&mut self, root: &JsonValue) -> ReplayReport {
        let config = self.replay.config_name(root).to_owned();
        let traces = root.get("traces").as_arr();
        let start_step = if self.replay.has_init_step() { 1 } else { 0 };

        let mut total_steps = 0usize;
        let mut ended_early = 0usize;
        let mut actions: BTreeMap<String, usize> = BTreeMap::new();

        for (trace_index, trace) in traces.iter().enumerate() {
            let steps = self.replay.trace_steps(trace);
            let init_ctx = format!("{config} trace#{trace_index} Init");
            let mut state = self
                .replay
                .begin_trace(root, trace, steps, trace_index, &init_ctx);

            for step_index in start_step..steps.len() {
                let step = &steps[step_index];
                let action = self.replay.step_action(step);
                let prev = if step_index > 0 {
                    Some(&steps[step_index - 1])
                } else {
                    None
                };
                let next = steps.get(step_index + 1);
                let trace_step = TraceStep {
                    config: &config,
                    trace_index,
                    step_index,
                    action,
                    step,
                    prev,
                    next,
                };
                match self.replay.step(&mut state, &trace_step) {
                    StepAction::Continue => {
                        *actions.entry(action.to_owned()).or_default() += 1;
                        total_steps += 1;
                    }
                    StepAction::StopEarly => {
                        ended_early += 1;
                        break;
                    }
                }
            }

            self.replay.finish_trace(state, trace_index);
        }

        ReplayReport {
            config,
            traces: traces.len(),
            steps: total_steps,
            ended_early,
            actions,
        }
    }

    /// Parses `json` and replays all traces contained in it.
    ///
    /// # Errors
    ///
    /// Returns a parse error if `json` is malformed.
    pub fn run_str(&mut self, json: &str) -> Result<ReplayReport, String> {
        let root = JsonValue::parse(json)?;
        Ok(self.run(&root))
    }
}

/// Prints a safety-property violation marker in the canonical `VIOLATED:<property>: <detail>`
/// format parsed by `tools/verification/*/scripts/rust_hazards.py`.
pub fn report_violation(property: &str, detail: impl fmt::Display) {
    println!("VIOLATED:{property}: {detail}");
}

/// Reports a safety-property violation and terminates the hazard harness with exit status 1.
pub fn violate(property: &str, detail: impl fmt::Display) -> ! {
    report_violation(property, detail);
    std::process::exit(1);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn json_round_trip_and_tla_helpers() {
        let raw = r#"{"config":"MC_Demo","num":-42,"flag":true,"nil":null,"utf8":"αβ\"\\\n","fn":{"$fn":[["a",1],[2,"b"]]},"set":{"$set":["x","y"]}}"#;
        let parsed = match JsonValue::parse(raw) {
            Ok(v) => v,
            Err(err) => panic!("parse failed: {err}"),
        };
        assert_eq!(parsed.get("config").as_str(), "MC_Demo");
        assert_eq!(parsed.get("num").as_i64(), -42);
        assert!(parsed.get("flag").as_bool());
        assert_eq!(parsed.get("nil"), &JsonValue::Null);
        assert_eq!(parsed.get("utf8").as_str(), "αβ\"\\\n");
        assert_eq!(parsed.get("fn").tla_fn_get("a").as_u64(), 1);
        assert_eq!(parsed.get("fn").tla_fn_get("2").as_str(), "b");
        assert_eq!(
            parsed.get("set").tla_str_set(),
            BTreeSet::from(["x".to_owned(), "y".to_owned()])
        );

        let serialized = parsed.to_json();
        let reparsed = match JsonValue::parse(&serialized) {
            Ok(v) => v,
            Err(err) => panic!("reparse failed: {err}"),
        };
        assert_eq!(parsed, reparsed);

        let int_fn = JsonValue::parse(r#"{"$fn":[[10,"ten"],["20","twenty"]]}"#);
        let int_fn = match int_fn {
            Ok(v) => v,
            Err(err) => panic!("parse int_fn failed: {err}"),
        };
        let decoded: Vec<(u64, &str)> = int_fn
            .as_tla_int_fn()
            .into_iter()
            .map(|(k, v)| (k, v.as_str()))
            .collect();
        assert_eq!(decoded, vec![(10, "ten"), (20, "twenty")]);

        let ids: BTreeMap<String, u32> =
            numbered_ids(["r2".to_owned(), "r1".to_owned(), "r2".to_owned()], 1);
        assert_eq!(ids.get("r1"), Some(&1));
        assert_eq!(ids.get("r2"), Some(&2));
    }

    #[test]
    fn json_parse_rejects_malformed_input() {
        assert!(JsonValue::parse("").is_err());
        assert!(JsonValue::parse("{\"a\": 1} trailing").is_err());
        assert!(JsonValue::parse("\"unterminated").is_err());
        assert!(JsonValue::parse("-").is_err());
    }

    #[test]
    fn replay_driver_runs_traces_and_handles_early_stop() {
        struct CountingReplay {
            observed: Vec<(usize, usize, String, i64)>,
        }

        impl TraceReplay for CountingReplay {
            type State = i64;

            fn begin_trace(
                &mut self,
                _root: &JsonValue,
                _trace: &JsonValue,
                steps: &[JsonValue],
                _trace_index: usize,
                _init_ctx: &str,
            ) -> Self::State {
                steps[0].get("state").as_i64()
            }

            fn step(&mut self, state: &mut Self::State, step: &TraceStep<'_>) -> StepAction {
                if step.action == "Stop" {
                    return StepAction::StopEarly;
                }
                assert_eq!(step.prev_state().as_i64(), *state);
                *state = step.post_state().as_i64();
                self.observed
                    .push((step.trace_index, step.step_index, step.context(), *state));
                StepAction::Continue
            }
        }

        let json = r#"{
            "config": "MC_Tiny",
            "traces": [
                [
                    {"state": 0},
                    {"action": "Inc", "args": [], "state": 1},
                    {"action": "Inc", "args": [], "state": 2}
                ],
                [
                    {"state": 10},
                    {"action": "Inc", "args": [], "state": 11},
                    {"action": "Stop", "args": [], "state": 11},
                    {"action": "Inc", "args": [], "state": 12}
                ]
            ]
        }"#;

        let mut driver = ReplayDriver::new(CountingReplay {
            observed: Vec::new(),
        });
        let report = match driver.run_str(json) {
            Ok(report) => report,
            Err(err) => panic!("run_str failed: {err}"),
        };

        assert_eq!(report.config, "MC_Tiny");
        assert_eq!(report.traces, 2);
        assert_eq!(report.steps, 3);
        assert_eq!(report.ended_early, 1);
        assert_eq!(report.actions.get("Inc"), Some(&3));
        assert_eq!(
            report.summary_line("demo"),
            "ok    tlc->rust demo MC_Tiny: 2 traces, 3 steps, 1 actions (Inc), 0 mismatches"
        );
        assert_eq!(driver.into_inner().observed.len(), 3);
    }
}
