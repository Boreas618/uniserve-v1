//! Structured chat-message vs plain-text completion content state and processor ABI binding.

use hlse::handler::Output;
use hlse::processor::Completion;
use serde::{Deserialize, Serialize};

use crate::package::processor::Modules;

use super::super::{ChatEngine, LoweredChatRequest, next_tool_call_id};
use super::decode::DecodeStep;

/// The region of a chat message the completion begins inside, as determined when rendering
/// the prompt.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(super) enum InitialRegion {
    /// Completion begins outside reasoning.
    Content,
    /// Prompt opened a reasoning block, so completion starts inside reasoning.
    Reasoning,
}

impl InitialRegion {
    pub(super) fn from_reasoning(reasoning: bool) -> Self {
        if reasoning {
            Self::Reasoning
        } else {
            Self::Content
        }
    }

    pub(super) fn starts_in_reasoning(self) -> bool {
        matches!(self, Self::Reasoning)
    }
}

/// Binding between a chat-message session and the processor generation that parses its completion,
/// enforcing SDK ABI compatibility across engine hot-swaps and epoch migrations.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(in super::super) enum ProcessorBinding {
    /// No processor generation recorded; must bind to the serving engine's target.
    Unbound,
    /// Bound to `modules` by an engine running SDK ABI `abi_identity`.
    Bound {
        modules: Modules,
        abi_identity: String,
    },
    /// Bound to `modules` without an SDK ABI stamp (checked against `incompatible_predecessor`).
    Unstamped(Modules),
}

impl ProcessorBinding {
    pub(super) fn current(modules: Modules) -> Self {
        Self::Bound {
            modules,
            abi_identity: hlse::abi::IDENTITY.to_owned(),
        }
    }

    pub(super) fn modules(&self) -> Option<&Modules> {
        match self {
            Self::Unbound => None,
            Self::Bound { modules, .. } | Self::Unstamped(modules) => Some(modules),
        }
    }

    /// Rebinds to `target` under this engine's SDK ABI whenever this binding is unset, carries a
    /// foreign ABI identity, or is an unstamped binding matching `incompatible_predecessor`.
    pub(super) fn rebind(&mut self, target: &Modules, incompatible_predecessor: Option<&Modules>) {
        let needs_rebind = match self {
            Self::Unbound => true,
            Self::Bound { abi_identity, .. } => abi_identity != hlse::abi::IDENTITY,
            Self::Unstamped(modules) => {
                incompatible_predecessor.is_some_and(|pred| pred == modules)
            }
        };
        if needs_rebind {
            *self = Self::current(target.clone());
        }
    }

    #[cfg(test)]
    pub(in super::super) fn abi_identity(&self) -> Option<&str> {
        match self {
            Self::Bound { abi_identity, .. } => Some(abi_identity.as_str()),
            Self::Unbound | Self::Unstamped(_) => None,
        }
    }
}

/// Parsing specification owned exclusively by structured chat-message choices.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub(super) struct MessageConfig {
    processor: ProcessorBinding,
    initial_region: InitialRegion,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    tools: Option<String>,
}

impl MessageConfig {
    fn from_lowered(lowered: &LoweredChatRequest) -> Self {
        Self {
            processor: ProcessorBinding::current(lowered.modules.clone()),
            initial_region: InitialRegion::from_reasoning(lowered.reasoning),
            tools: lowered.tools.clone(),
        }
    }

    pub(super) fn rebind(&mut self, target: &Modules, incompatible_predecessor: Option<&Modules>) {
        self.processor.rebind(target, incompatible_predecessor);
    }

    pub(super) fn modules(&self) -> Option<&Modules> {
        self.processor.modules()
    }

    pub(super) fn starts_in_reasoning(&self) -> bool {
        self.initial_region.starts_in_reasoning()
    }

    pub(super) fn tools(&self) -> Option<&str> {
        self.tools.as_deref()
    }

    fn parse(
        &self,
        engine: &ChatEngine,
        fallback: Option<&Modules>,
        text: &str,
        finished: bool,
    ) -> Result<ParsedMessage, String> {
        engine.parse_message(
            self.processor.modules(),
            fallback,
            (
                self.initial_region.starts_in_reasoning(),
                self.tools.as_deref(),
            ),
            text,
            true,
            finished,
        )
    }

    fn parse_incremental(
        &self,
        engine: &ChatEngine,
        fallback: Option<&Modules>,
        delta: &str,
        finished: bool,
        state: Option<&[u8]>,
    ) -> Result<IncrementalParsedMessage, String> {
        engine.parse_incremental_message(
            self.processor.modules(),
            fallback,
            (
                self.initial_region.starts_in_reasoning(),
                self.tools.as_deref(),
            ),
            delta,
            finished,
            state,
        )
    }

    #[cfg(test)]
    pub(super) fn processor(&self) -> &ProcessorBinding {
        &self.processor
    }

    #[cfg(test)]
    pub(super) fn set_processor(&mut self, binding: ProcessorBinding) {
        self.processor = binding;
    }
}

/// Content interpretation of a buffered (non-streaming) choice at completion.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub(super) enum ContentKind {
    /// Plain completion text (`/v1/completions`): emitted verbatim as content.
    PlainText,
    /// Structured chat message (`/v1/chat/completions`): parsed by its model processor.
    ChatMessage(MessageConfig),
}

impl ContentKind {
    pub(super) fn from_lowered(lowered: &LoweredChatRequest) -> Self {
        if lowered.message {
            Self::ChatMessage(MessageConfig::from_lowered(lowered))
        } else {
            Self::PlainText
        }
    }

    pub(super) fn rebind(&mut self, target: &Modules, incompatible_predecessor: Option<&Modules>) {
        if let Self::ChatMessage(spec) = self {
            spec.rebind(target, incompatible_predecessor);
        }
    }

    #[cfg(test)]
    pub(super) fn processor(&self) -> Option<&ProcessorBinding> {
        match self {
            Self::PlainText => None,
            Self::ChatMessage(spec) => Some(spec.processor()),
        }
    }

    #[cfg(test)]
    pub(super) fn set_processor(&mut self, binding: ProcessorBinding) {
        if let Self::ChatMessage(spec) = self {
            spec.set_processor(binding);
        }
    }
}

/// Incremental structured-message formatting state for an active streamed chat choice.
///
/// Processors that support O(1) incremental parsing (`packages/chat::Chat`) return an opaque
/// `state` token on each step so this struct holds zero accumulated text and runs in O(1) per
/// token. Legacy/custom processors that omit `state` transparently fall back to full-prefix diff.
#[derive(Debug, Serialize, Deserialize)]
pub(super) struct ChatMessageStream {
    spec: MessageConfig,
    /// Opaque incremental parser state returned by `Processor::parse` (`incremental: true`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    parser_state: Option<Vec<u8>>,
    /// Whether the bound processor supports O(1) incremental delta parsing.
    #[serde(default = "default_true")]
    incremental: bool,
    /// Whether the parser is currently inside a reasoning block (used to tag `Output::Tokens`).
    #[serde(default)]
    in_reasoning: bool,
    /// Total distinct tool calls emitted so far (for `Output::Finished.tool_calls`).
    #[serde(default)]
    emitted_tools: u32,
    /// Retained full decoded text used only when falling back for a non-incremental processor.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    decoded_text: String,
    #[serde(default)]
    emitted_reasoning_len: usize,
    #[serde(default)]
    emitted_content_len: usize,
    /// Emitted argument byte length per discovered tool call, in tool-call index order (fallback).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    emitted_tool_args: Vec<usize>,
}

fn default_true() -> bool {
    true
}

impl ChatMessageStream {
    fn from_lowered(lowered: &LoweredChatRequest) -> Self {
        Self {
            spec: MessageConfig::from_lowered(lowered),
            parser_state: None,
            incremental: true,
            in_reasoning: lowered.reasoning,
            emitted_tools: 0,
            decoded_text: String::new(),
            emitted_reasoning_len: 0,
            emitted_content_len: 0,
            emitted_tool_args: Vec::new(),
        }
    }

    fn apply_decode_step(
        &mut self,
        engine: &ChatEngine,
        fallback: Option<&Modules>,
        step: DecodeStep,
        finished: bool,
    ) -> Result<(Vec<Output>, bool), String> {
        // Fast O(1) incremental path: feed only the newly decoded delta and saved parser state.
        if self.incremental {
            let delta = match &step {
                DecodeStep::Unchanged => Some(""),
                DecodeStep::Delta(d) => Some(d.as_str()),
                DecodeStep::ResyncFull(full)
                    if self.parser_state.is_none()
                        && self.emitted_reasoning_len == 0
                        && self.emitted_content_len == 0
                        && self.emitted_tools == 0 =>
                {
                    Some(full.as_str())
                }
                DecodeStep::ResyncFull(_) => None,
            };

            if let Some(delta) = delta {
                if delta.is_empty() && !finished {
                    return Ok((Vec::new(), self.in_reasoning));
                }
                let was_in_reasoning = self.in_reasoning;
                let parsed = self.spec.parse_incremental(
                    engine,
                    fallback,
                    delta,
                    finished,
                    self.parser_state.as_deref(),
                )?;
                if let Some(in_reasoning) = parsed.in_reasoning {
                    self.parser_state = parsed.state;
                    let mut out = Vec::new();
                    let mut added_reasoning = false;
                    let mut added_visible = false;
                    if let Some(reasoning) = parsed.reasoning
                        && !reasoning.is_empty()
                    {
                        self.emitted_reasoning_len += reasoning.len();
                        out.push(Output::Reasoning(reasoning));
                        added_reasoning = true;
                    }
                    if let Some(content) = parsed.content
                        && !content.is_empty()
                    {
                        self.emitted_content_len += content.len();
                        out.push(Output::Text(content));
                        added_visible = true;
                    }
                    for call in parsed.tool_calls {
                        added_visible = true;
                        let index = if let Some(name) = call.name {
                            let idx = self.emitted_tools;
                            self.emitted_tools = self.emitted_tools.saturating_add(1);
                            out.push(Output::ToolCall {
                                index: idx,
                                id: next_tool_call_id(),
                                name,
                            });
                            idx
                        } else {
                            self.emitted_tools.saturating_sub(1)
                        };
                        if !call.arguments.is_empty() {
                            out.push(Output::Arguments {
                                index,
                                text: call.arguments,
                            });
                        }
                    }
                    self.in_reasoning = in_reasoning;
                    // Tag this step's tokens as reasoning if reasoning text was emitted, if we
                    // are still inside a reasoning block without visible text, or if this step
                    // solely closed the reasoning delimiter without emitting visible output.
                    let step_is_reasoning = added_reasoning
                        || (!added_visible && (self.in_reasoning || was_in_reasoning));
                    return Ok((out, step_is_reasoning));
                }

                // Processor ignored `incremental: true` (omitted `state`): fall back to full-text
                // diff for this choice without losing the delta we just parsed.
                self.incremental = false;
                self.decoded_text.push_str(delta);
                let full_parsed = ParsedMessage {
                    reasoning: parsed.reasoning.unwrap_or_default(),
                    content: parsed.content.unwrap_or_default(),
                    tool_calls: parsed
                        .tool_calls
                        .into_iter()
                        .map(|c| (c.name.unwrap_or_default(), c.arguments))
                        .collect(),
                };
                let (out, added_reasoning) = diff_parsed_message(
                    full_parsed,
                    &mut self.emitted_reasoning_len,
                    &mut self.emitted_content_len,
                    &mut self.emitted_tool_args,
                );
                self.emitted_tools =
                    u32::try_from(self.emitted_tool_args.len()).unwrap_or(u32::MAX);
                return Ok((out, added_reasoning));
            }

            // `DecodeStep::ResyncFull` after partial output was already emitted: switch cleanly
            // to full-prefix diff using the resynced text.
            self.incremental = false;
        }

        match step {
            DecodeStep::Unchanged => {}
            DecodeStep::Delta(delta) => self.decoded_text.push_str(&delta),
            DecodeStep::ResyncFull(full) => self.decoded_text = full,
        }
        let parsed = self
            .spec
            .parse(engine, fallback, &self.decoded_text, finished)?;
        let (out, added_reasoning) = diff_parsed_message(
            parsed,
            &mut self.emitted_reasoning_len,
            &mut self.emitted_content_len,
            &mut self.emitted_tool_args,
        );
        self.emitted_tools = u32::try_from(self.emitted_tool_args.len()).unwrap_or(u32::MAX);
        Ok((out, added_reasoning))
    }
}

/// Incremental content formatter state for an active streamed choice.
///
/// Plain text completions emit deltas directly in O(1) memory without retaining decoded text or
/// processor bindings; chat messages box [`ChatMessageStream`] so plain completions pay no stack
/// overhead for structured parser state.
#[derive(Debug, Serialize, Deserialize)]
pub(super) enum StreamContent {
    PlainText {
        #[serde(default)]
        emitted_bytes: usize,
    },
    ChatMessage(Box<ChatMessageStream>),
}

impl StreamContent {
    pub(super) fn from_lowered(lowered: &LoweredChatRequest) -> Self {
        if lowered.message {
            Self::ChatMessage(Box::new(ChatMessageStream::from_lowered(lowered)))
        } else {
            Self::PlainText { emitted_bytes: 0 }
        }
    }

    pub(super) fn rebind(&mut self, target: &Modules, incompatible_predecessor: Option<&Modules>) {
        if let Self::ChatMessage(stream) = self {
            stream.spec.rebind(target, incompatible_predecessor);
        }
    }

    /// Applies one incremental [`DecodeStep`] and computes the newly ready `Output` deltas plus
    /// whether this step emitted reasoning text.
    pub(super) fn apply_decode_step(
        &mut self,
        engine: &ChatEngine,
        fallback: Option<&Modules>,
        step: DecodeStep,
        finished: bool,
    ) -> Result<(Vec<Output>, bool), String> {
        match self {
            Self::PlainText { emitted_bytes } => match step {
                DecodeStep::Unchanged => Ok((Vec::new(), false)),
                DecodeStep::Delta(delta) => {
                    *emitted_bytes += delta.len();
                    let out = if delta.is_empty() {
                        Vec::new()
                    } else {
                        vec![Output::Text(delta)]
                    };
                    Ok((out, false))
                }
                DecodeStep::ResyncFull(full) => {
                    let mut out = Vec::new();
                    if full.len() > *emitted_bytes {
                        let start = full.floor_char_boundary(*emitted_bytes);
                        let delta = &full[start..];
                        if !delta.is_empty() {
                            out.push(Output::Text(delta.to_owned()));
                        }
                        *emitted_bytes = full.len();
                    }
                    Ok((out, false))
                }
            },
            Self::ChatMessage(stream) => stream.apply_decode_step(engine, fallback, step, finished),
        }
    }

    pub(super) fn emitted_tool_count(&self) -> u32 {
        match self {
            Self::PlainText { .. } => 0,
            Self::ChatMessage(stream) => stream.emitted_tools,
        }
    }

    #[cfg(test)]
    pub(super) fn processor(&self) -> Option<&ProcessorBinding> {
        match self {
            Self::PlainText { .. } => None,
            Self::ChatMessage(stream) => Some(stream.spec.processor()),
        }
    }

    #[cfg(test)]
    pub(super) fn set_processor(&mut self, binding: ProcessorBinding) {
        if let Self::ChatMessage(stream) = self {
            stream.spec.set_processor(binding);
        }
    }
}

/// Computes incremental `Output` deltas from `parsed` against previously emitted byte offsets,
/// returning `(outputs, added_reasoning)`.
fn diff_parsed_message(
    parsed: ParsedMessage,
    emitted_reasoning_len: &mut usize,
    emitted_content_len: &mut usize,
    emitted_tool_args: &mut Vec<usize>,
) -> (Vec<Output>, bool) {
    let ParsedMessage {
        reasoning,
        content,
        tool_calls: tools,
    } = parsed;

    let mut out = Vec::new();
    let mut added_reasoning = false;
    if reasoning.len() > *emitted_reasoning_len {
        let start = reasoning.floor_char_boundary(*emitted_reasoning_len);
        let delta = &reasoning[start..];
        if !delta.is_empty() {
            out.push(Output::Reasoning(delta.to_owned()));
            added_reasoning = true;
        }
        *emitted_reasoning_len = reasoning.len();
    }
    if content.len() > *emitted_content_len {
        let start = content.floor_char_boundary(*emitted_content_len);
        let delta = &content[start..];
        if !delta.is_empty() {
            out.push(Output::Text(delta.to_owned()));
        }
        *emitted_content_len = content.len();
    }
    for (idx, (name, args)) in tools.into_iter().enumerate() {
        if idx >= emitted_tool_args.len() {
            out.push(Output::ToolCall {
                index: u32::try_from(idx).unwrap_or(u32::MAX),
                id: next_tool_call_id(),
                name,
            });
            emitted_tool_args.push(0);
        }
        let emitted_args = emitted_tool_args[idx];
        if args.len() > emitted_args {
            let start = args.floor_char_boundary(emitted_args);
            let delta = &args[start..];
            if !delta.is_empty() {
                out.push(Output::Arguments {
                    index: u32::try_from(idx).unwrap_or(u32::MAX),
                    text: delta.to_owned(),
                });
            }
            emitted_tool_args[idx] = args.len();
        }
    }
    (out, added_reasoning)
}

impl ChatEngine {
    /// The message `text` parses into: for a chat message, the processor of the generation
    /// `modules` names parses it, from the region the prompt ended in and against the tools
    /// the model may call (`prompt`); text that is no message (a completion's) is its content
    /// alone. A text still generating (`finished` false) holds back what a later token may turn
    /// into a delimiter.
    pub(in super::super) fn parse_message(
        &self,
        modules: Option<&Modules>,
        fallback: Option<&Modules>,
        (reasoning, tools): (bool, Option<&str>),
        text: &str,
        message: bool,
        finished: bool,
    ) -> Result<ParsedMessage, String> {
        if !message {
            return Ok(ParsedMessage {
                content: text.to_owned(),
                ..ParsedMessage::default()
            });
        }
        let modules = modules
            .or(fallback)
            .ok_or("the request names no processor of its message")?;
        let completion =
            Completion::new(text, finished, reasoning).with_tools(tools.map(str::to_owned));
        let json = self.processors.parse(modules, fallback, &completion)?;
        ParsedMessage::read(&json)
    }

    /// Parses one incremental text `delta` using `state` from the previous call
    /// (`Completion::with_incremental`).
    pub(super) fn parse_incremental_message(
        &self,
        modules: Option<&Modules>,
        fallback: Option<&Modules>,
        (reasoning, tools): (bool, Option<&str>),
        delta: &str,
        finished: bool,
        state: Option<&[u8]>,
    ) -> Result<IncrementalParsedMessage, String> {
        let modules = modules
            .or(fallback)
            .ok_or("the request names no processor of its message")?;
        let completion = Completion::new(delta, finished, reasoning)
            .with_tools(tools.map(str::to_owned))
            .with_incremental(state.map(<[u8]>::to_vec));
        let json = self.processors.parse(modules, fallback, &completion)?;
        IncrementalParsedMessage::read(&json)
    }
}

/// Incremental delta returned by a processor supporting `Completion::with_incremental`.
#[derive(Debug, Default)]
pub(super) struct IncrementalParsedMessage {
    pub(super) reasoning: Option<String>,
    pub(super) content: Option<String>,
    pub(super) tool_calls: Vec<IncrementalToolCall>,
    pub(super) state: Option<Vec<u8>>,
    pub(super) in_reasoning: Option<bool>,
}

#[derive(Debug)]
pub(super) struct IncrementalToolCall {
    pub(super) name: Option<String>,
    pub(super) arguments: String,
}

impl IncrementalParsedMessage {
    fn read(json: &[u8]) -> Result<Self, String> {
        #[derive(Deserialize)]
        struct Wire {
            content: Option<String>,
            reasoning_content: Option<String>,
            #[serde(default)]
            tool_calls: Vec<WireCall>,
            state: Option<Vec<u8>>,
            in_reasoning: Option<bool>,
        }
        #[derive(Deserialize)]
        struct WireCall {
            function: WireFunction,
        }
        #[derive(Deserialize)]
        struct WireFunction {
            #[serde(default)]
            name: Option<String>,
            #[serde(default)]
            arguments: String,
        }

        let wire: Wire = serde_json::from_slice(json)
            .map_err(|error| format!("the processor parsed no incremental message: {error}"))?;
        let tool_calls = wire
            .tool_calls
            .into_iter()
            .map(|call| IncrementalToolCall {
                name: call.function.name,
                arguments: call.function.arguments,
            })
            .collect();
        Ok(Self {
            reasoning: wire.reasoning_content,
            content: wire.content,
            tool_calls,
            state: wire.state,
            in_reasoning: wire.in_reasoning,
        })
    }
}

/// The message a processor parsed a completion into (`hlse::processor::Processor::parse`):
/// its reasoning, its visible text, and each tool call's function and arguments.
#[derive(Debug, Default, PartialEq, Eq)]
pub(in super::super) struct ParsedMessage {
    pub(in super::super) reasoning: String,
    pub(in super::super) content: String,
    pub(in super::super) tool_calls: Vec<(String, String)>,
}

impl ParsedMessage {
    /// The message of the JSON a processor returns: OpenAI's chat completion message, of
    /// `content`, `reasoning_content` and `tool_calls`, each a `{"function": {"name",
    /// "arguments"}}`.
    fn read(json: &[u8]) -> Result<Self, String> {
        #[derive(Deserialize)]
        struct Message {
            content: Option<String>,
            reasoning_content: Option<String>,
            #[serde(default)]
            tool_calls: Vec<Call>,
        }
        #[derive(Deserialize)]
        struct Call {
            function: Function,
        }
        #[derive(Deserialize)]
        struct Function {
            name: String,
            #[serde(default)]
            arguments: String,
        }

        let message: Message = serde_json::from_slice(json)
            .map_err(|error| format!("the processor parsed no message: {error}"))?;
        Ok(Self {
            reasoning: message.reasoning_content.unwrap_or_default(),
            content: message.content.unwrap_or_default(),
            tool_calls: message
                .tool_calls
                .into_iter()
                .map(|call| (call.function.name, call.function.arguments))
                .collect(),
        })
    }
}
