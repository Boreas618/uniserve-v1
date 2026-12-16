//! The parsing of a chat response's decoded text into the events its message is assembled from
//! ([`Event`]), as vLLM's chat serving does with its reasoning and tool parsers, in the output
//! formats a model writes ([`ReasoningFormat`], [`ToolCallFormat`]).
//!
//! A response's [`Parser`] holds an optional reasoning parser, which splits reasoning from
//! visible text by the delimiters of the family's reasoning format (`reasoning`), and an
//! optional tool stage, which extracts tool calls from the visible text in the model's
//! tool-call format (`tool`, over the format's parser in `tools`). Which parsers a response has
//! is the model's formats and the tools the request lets the model call. Text a parser holds back
//! as a possible partial delimiter is released by a later push or by [`Parser::finish`].

pub mod reasoning;
mod tool;
pub mod tools;

use serde::{Deserialize, Serialize};

use crate::conversation::Tool;

use self::reasoning::{DelimitedReasoningParser, ReasoningDelta, ReasoningState};
use self::tool::ToolStage;
use self::tools::ToolParserState;

/// A boxed source error.
pub type BoxError = Box<dyn std::error::Error + Send + Sync>;

/// Why a response's text cannot be parsed, or its parser built.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    /// The reasoning or tool-call parser of the family's format cannot be built for the
    /// request.
    #[error("cannot build the {kind} parser {name:?}: {message}")]
    Parser {
        /// `reasoning` or `tool`.
        kind: &'static str,
        /// The format's name.
        name: String,
        /// Why it cannot be built.
        message: String,
    },
    /// The model's text is not a tool call of the format its family declares: it breaks the
    /// format's grammar, a value is not what its tool's schema states, or the text ended
    /// inside a call.
    #[error("the model wrote a malformed {format} tool call: {message}")]
    ToolCall {
        /// The tool-call format's name.
        format: &'static str,
        /// What the text breaks.
        message: String,
        /// The syntax error of the call's JSON, where the format's JSON broke.
        #[source]
        source: Option<BoxError>,
    },
    /// Tool-call updates arrive out of order: arguments with no open call, or for another call
    /// than the open one.
    #[error("tool call stream state is inconsistent: {message}")]
    ToolCallStream {
        /// The violated order.
        message: String,
    },
}

impl Error {
    /// The error with its sources, as one line: what fails the response.
    pub fn report(&self) -> String {
        let mut report = self.to_string();
        let mut source = std::error::Error::source(self);
        while let Some(cause) = source {
            report.push_str(": ");
            report.push_str(&cause.to_string());
            source = cause.source();
        }
        report
    }
}

/// Result type of parsing.
pub type Result<T> = std::result::Result<T, Error>;

/// What a response's parsers are built from: its reasoning delimiters when reasoning is parsed,
/// and its tool-call format and callable tools when tool calls are.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Options {
    /// Whether reasoning is parsed.
    pub reasoning: bool,
    /// The callable tools, when tool calls are parsed.
    pub tools: Option<Vec<Tool>>,
}

/// Compact serializable state of [`Parser`] for O(1) incremental cross-step streaming.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ParserState {
    pub reasoning: Option<ReasoningState>,
    pub tool_open_call: Option<usize>,
    pub tool: Option<ToolParserState>,
}

/// The parsers of one response: its reasoning and tool-call parsers, either of which may be
/// absent. Without a reasoning parser all text is visible; without a tool stage visible text
/// passes unchanged.
pub struct Parser {
    reasoning: Option<DelimitedReasoningParser>,
    tools: Option<ToolStage>,
}

impl Parser {
    /// The parsers `options` state for a response of a model whose reasoning is written in
    /// `reasoning` and whose tool calls are written in `format`, each when it has one; the
    /// reasoning parser starts inside reasoning when `starts_in_reasoning`, as a prompt that
    /// opens the reasoning ends.
    ///
    /// # Errors
    ///
    /// [`Error::Parser`] when a tool's parameter schema is no valid JSON Schema.
    pub fn new(
        options: Options,
        reasoning: Option<ReasoningFormat>,
        format: Option<ToolCallFormat>,
        starts_in_reasoning: bool,
    ) -> Result<Self> {
        let reasoning = match options.reasoning {
            false => None,
            true => {
                reasoning.map(|format| DelimitedReasoningParser::new(format, starts_in_reasoning))
            }
        };
        let tools = match (format, options.tools.as_deref()) {
            (Some(format), Some(tools)) => Some(ToolStage::new(tools::parser(format, tools)?)),
            _ => None,
        };
        Ok(Self { reasoning, tools })
    }

    /// Parses one decoded text delta into events.
    ///
    /// One delta may span several delimiters, as when several tokens decode into one update;
    /// its reasoning text precedes its visible text.
    ///
    /// # Errors
    ///
    /// [`Error::ToolCall`] for a malformed tool call and [`Error::ToolCallStream`] when the
    /// tool parser's output is out of order.
    pub fn push(&mut self, delta: &str) -> Result<Vec<Event>> {
        let parsed = match self.reasoning.as_mut() {
            Some(reasoning) => reasoning.push(delta),
            None => ReasoningDelta {
                reasoning: None,
                content: Some(delta.to_owned()),
            },
        };
        self.split(parsed)
    }

    /// Releases the text held back at the end of generation: the reasoning parser's partial
    /// delimiter as text of its current region, then the tool parser's buffered input.
    ///
    /// # Errors
    ///
    /// As [`Self::push`], and [`Error::ToolCall`] when the text ended inside a call.
    pub fn finish(&mut self) -> Result<Vec<Event>> {
        let parsed = self
            .reasoning
            .as_mut()
            .map(DelimitedReasoningParser::finish)
            .unwrap_or_default();
        let mut events = self.split(parsed)?;
        if let Some(tools) = self.tools.as_mut() {
            events.extend(tools.finish()?);
        }
        Ok(events)
    }

    /// Parses one decoded text delta into events, recovering gracefully from malformed tool-call
    /// syntax by emitting malformed text as visible content instead of failing the request.
    pub fn push_recovering(&mut self, delta: &str) -> Vec<Event> {
        let parsed = match self.reasoning.as_mut() {
            Some(reasoning) => reasoning.push(delta),
            None => ReasoningDelta {
                reasoning: None,
                content: Some(delta.to_owned()),
            },
        };
        self.split_recovering(parsed)
    }

    /// Releases held-back text at end of generation, recovering gracefully from any incomplete or
    /// malformed tool call.
    pub fn finish_recovering(&mut self) -> Vec<Event> {
        let parsed = self
            .reasoning
            .as_mut()
            .map(DelimitedReasoningParser::finish)
            .unwrap_or_default();
        let mut events = self.split_recovering(parsed);
        if let Some(tools) = self.tools.as_mut() {
            events.extend(tools.finish_recovering());
        }
        events
    }

    /// Whether the reasoning parser is currently inside the reasoning region.
    pub fn in_reasoning(&self) -> bool {
        self.reasoning
            .as_ref()
            .is_some_and(DelimitedReasoningParser::in_reasoning)
    }

    /// Captures compact state for O(1) incremental cross-step continuation.
    pub fn save_state(&self) -> ParserState {
        let (tool_open_call, tool) = match &self.tools {
            Some(stage) => {
                let (open, state) = stage.save_state();
                (open, Some(state))
            }
            None => (None, None),
        };
        ParserState {
            reasoning: self
                .reasoning
                .as_ref()
                .map(DelimitedReasoningParser::save_state),
            tool_open_call,
            tool,
        }
    }

    /// Restores parser state saved by [`Self::save_state`].
    pub fn restore_state(&mut self, state: ParserState) -> Result<()> {
        if let (Some(reasoning), Some(saved)) = (self.reasoning.as_mut(), state.reasoning) {
            reasoning.restore_state(saved);
        }
        if let (Some(stage), Some(saved)) = (self.tools.as_mut(), state.tool) {
            stage.restore_state(state.tool_open_call, saved)?;
        }
        Ok(())
    }

    /// Emits the reasoning part of `parsed`, then its visible part through the tool stage.
    fn split(&mut self, parsed: ReasoningDelta) -> Result<Vec<Event>> {
        let mut events = Vec::new();
        if let Some(text) = parsed.reasoning.filter(|text| !text.is_empty()) {
            if let Some(tools) = self.tools.as_mut() {
                tools.interrupt();
            }
            events.push(Event::Reasoning(text));
        }
        if let Some(text) = parsed.content.filter(|text| !text.is_empty()) {
            match self.tools.as_mut() {
                Some(tools) => events.extend(tools.push(&text)?),
                None => events.push(Event::Content(text)),
            }
        }
        Ok(events)
    }

    /// Fault-tolerant counterpart of [`Self::split`].
    fn split_recovering(&mut self, parsed: ReasoningDelta) -> Vec<Event> {
        let mut events = Vec::new();
        if let Some(text) = parsed.reasoning.filter(|text| !text.is_empty()) {
            if let Some(tools) = self.tools.as_mut() {
                tools.interrupt();
            }
            events.push(Event::Reasoning(text));
        }
        if let Some(text) = parsed.content.filter(|text| !text.is_empty()) {
            match self.tools.as_mut() {
                Some(tools) => events.extend(tools.push_recovering(&text)),
                None => events.push(Event::Content(text)),
            }
        }
        events
    }
}

/// What a model's decoded text parses into, in output order.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Event {
    /// Reasoning text.
    Reasoning(String),
    /// Visible text.
    Content(String),
    /// A tool call opens; the arguments that follow are its own.
    ToolCall {
        /// The function called.
        name: String,
    },
    /// Arguments text of the open call; a call's increments concatenate to one JSON object.
    Arguments(String),
}

/// A reasoning output format: the reasoning a model writes between two delimiters, each one token
/// of its vocabulary.
///
/// The delimiters are the model's data: one parser reads every model's reasoning, parameterized
/// by them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReasoningFormat {
    /// The text that opens a reasoning section.
    pub open: &'static str,
    /// The text that closes it.
    pub close: &'static str,
}

/// Reasoning between `<think>` and `</think>`, as the Qwen and DeepSeek models write it.
pub const THINK: ReasoningFormat = ReasoningFormat {
    open: "<think>",
    close: "</think>",
};

/// Reasoning between the control pieces `<ctrl1>` and `<ctrl2>`, as Amazon's Ergo writes it.
pub const CONTROL: ReasoningFormat = ReasoningFormat {
    open: "<ctrl1>",
    close: "<ctrl2>",
};

/// A tool-call output format, named for what the model writes and not for a model: several
/// models may write one format.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ToolCallFormat {
    /// One JSON object per call, naming the function and its arguments, between `<tool_call>`
    /// and `</tool_call>`:
    ///
    /// ```text
    /// <tool_call>
    /// {"name": NAME, "arguments": {ARG: VALUE}}
    /// </tool_call>
    /// ```
    Json,
    /// Function and parameter tags between `<tool_call>` and `</tool_call>`, each value as
    /// text that the tool's JSON schema types:
    ///
    /// ```text
    /// <tool_call>
    /// <function=NAME>
    /// <parameter=ARG>
    /// VALUE
    /// </parameter>
    /// </function>
    /// </tool_call>
    /// ```
    Xml,
    /// One JSON object per call, as [`ToolCallFormat::Json`]'s, between the control pieces
    /// `<ctrl3>` and `<ctrl4>` with nothing around the object:
    ///
    /// ```text
    /// <ctrl3>{"name":NAME,"arguments":{ARG:VALUE}}<ctrl4>
    /// ```
    ControlJson,
    /// DeepSeek DSML markup between `<｜DSML｜ calls>` and `</｜DSML｜ calls>`, where each
    /// parameter carries an explicit `string="true|false"` type attribute:
    ///
    /// ```text
    /// <｜DSML｜ calls>
    /// <｜DSML｜ invoke name="NAME">
    /// <｜DSML｜ parameter name="ARG" string="true|false">VALUE</｜DSML｜ parameter>
    /// </｜DSML｜ invoke>
    /// </｜DSML｜ calls>
    /// ```
    Dsml,
}

impl ToolCallFormat {
    /// The format's name, which a malformed call's failure states it by.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Json => "json",
            Self::Xml => "xml",
            Self::ControlJson => "control_json",
            Self::Dsml => "dsml",
        }
    }

    /// Parses a format by its canonical [`Self::name`].
    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "json" => Some(Self::Json),
            "xml" => Some(Self::Xml),
            "control_json" => Some(Self::ControlJson),
            "dsml" => Some(Self::Dsml),
            _ => None,
        }
    }

    /// The text that opens one tool-call region and the text that closes it.
    ///
    /// The JSON format's newlines belong to its delimiters, as its models' chat templates
    /// instruct them, so a bare `<tool_call>` mentioned in prose stays text. The tag format
    /// writes its tags on lines of their own, and whitespace between its tags carries no
    /// meaning, so its delimiters are the tags alone.
    pub const fn delimiters(self) -> (&'static str, &'static str) {
        match self {
            Self::Json => ("<tool_call>\n", "\n</tool_call>"),
            Self::Xml => ("<tool_call>", "</tool_call>"),
            Self::ControlJson => ("<ctrl3>", "<ctrl4>"),
            Self::Dsml => ("<｜DSML｜ calls>", "</｜DSML｜ calls>"),
        }
    }
}

#[cfg(test)]
mod tests;
