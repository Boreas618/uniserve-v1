//! The parser of the function-and-parameter tag tool-call format
//! (`crate::ToolCallFormat::Xml`).
//!
//! The format names the function and each argument in a tag and writes every value as text:
//!
//! ```text
//! <tool_call>
//! <function=NAME>
//! <parameter=ARG>
//! VALUE
//! </parameter>
//! </function>
//! </tool_call>
//! ```
//!
//! Its grammar, which the parser holds the text to:
//!
//! - Outside a region, text is plain text up to the region's start delimiter; a trailing partial
//!   delimiter is held back until the next chunk decides.
//! - Inside a region, whitespace separates the tags; a `<function=NAME>` tag opens a call and the
//!   end delimiter closes the region. A region may hold several calls.
//! - Inside a call, whitespace separates the tags; a `<parameter=ARG>` tag opens an argument
//!   whose value runs to its `</parameter>`, and `</function>` closes the call. One newline after
//!   the parameter tag and one before its end tag belong to the format and are not the value's.
//!
//! Any other text inside a region or a call is a malformed call. A call is published (its first
//! delta names the function) at its function tag; each argument is published once its value
//! ended, as one fragment of the arguments object (`{"ARG":VALUE`, then `,"ARG":VALUE`), and
//! `</function>` closes the object. Text that ends inside a region is read as vLLM's parser of
//! the format (`qwen3_coder`) reads it: the open call's arguments run to the next tag or to the
//! end of the text, and the call is closed; a region that opened no call is text.
//!
//! A value is converted by the type its tool declares for the argument (the `type` of its schema
//! among the `properties` of the tool's `parameters`), as vLLM's parser converts it: `null` in
//! any case is JSON's null; a string type keeps the text; an integer or number type the number
//! the text states; a boolean type `true` for the text `true` in any case and `false` for any
//! other; an object or array type the JSON the text states, and any other type, or a value that
//! is no JSON, the Python literal it states (`True`, `None`, `{'a': 1}`); a value no conversion
//! reads, an argument with no declared type, and one no tool declares, are their text.

#[cfg(test)]
mod tests;

use std::collections::HashMap;
use std::mem::take;

use scheduling::processing::Tool;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use super::{ToolCallDelta, ToolParser, ToolParserOutput, partial_prefix_len, text_before};
use crate::output::{BoxError, Error, Result};
use crate::serving::ToolCallFormat;

/// The format this module parses.
const FORMAT: ToolCallFormat = ToolCallFormat::Xml;

/// The tag that opens a call, before the function's name and its `>`.
const FUNCTION_PREFIX: &str = "<function=";
/// The tag that closes a call.
const FUNCTION_END: &str = "</function>";
/// The tag that opens an argument, before the argument's name and its `>`.
const PARAMETER_PREFIX: &str = "<parameter=";
/// The tag that closes an argument's value.
const PARAMETER_END: &str = "</parameter>";

/// A malformed call's failure.
fn malformed(message: impl Into<String>) -> Error {
    Error::ToolCall {
        format: FORMAT.name(),
        message: message.into(),
        source: None,
    }
}

/// The parser of the function-and-parameter tag tool-call format.
pub struct XmlToolParser {
    /// The type each tool declares for each of its arguments (its schema's `type`, lowercased,
    /// a list of types written as its JSON text), by function name, then argument name.
    types: HashMap<String, HashMap<String, String>>,
    /// Input no complete tag or argument consumed.
    buffer: String,
    /// Whether the text parsed so far is inside a tool-call region.
    in_region: bool,
    /// The function whose call is open, from its function tag to its `</function>`.
    function: Option<String>,
    /// Arguments the open call has published.
    parameters: usize,
    /// Calls started in the turn; the next call's index, and one past the open call's.
    started: usize,
}

impl XmlToolParser {
    /// A parser of calls to `tools`, before any input.
    ///
    /// # Errors
    ///
    /// Fails when an argument's schema is no valid JSON Schema.
    pub fn new(tools: &[Tool]) -> std::result::Result<Self, BoxError> {
        let mut types = HashMap::new();
        for Tool::Function { function } in tools {
            let Some(Value::Object(properties)) = function.parameters.get("properties") else {
                continue;
            };
            let mut arguments = HashMap::new();
            for (name, schema) in properties {
                jsonschema::validator_for(schema)?;
                let declared = match schema.get("type") {
                    Some(Value::String(declared)) => declared.trim().to_lowercase(),
                    Some(declared) => declared.to_string().to_lowercase(),
                    None => "string".to_owned(),
                };
                arguments.insert(name.clone(), declared);
            }
            types.insert(function.name.clone(), arguments);
        }

        Ok(Self {
            types,
            buffer: String::new(),
            in_region: false,
            function: None,
            parameters: 0,
            started: 0,
        })
    }

    /// Advances over the buffered input as far as complete tags and arguments reach.
    fn advance(&mut self, output: &mut ToolParserOutput) -> Result<()> {
        let (start, end) = FORMAT.delimiters();
        loop {
            if !self.in_region {
                let (text, opens) = text_before(&self.buffer, start);
                output.push_text(&self.buffer[..text]);
                let taken = if opens { text + start.len() } else { text };
                self.buffer.drain(..taken);
                if !opens {
                    return Ok(());
                }
                self.in_region = true;
                continue;
            }

            // Inside a region or a call, whitespace between tags carries no meaning.
            let blank = self.buffer.len() - self.buffer.trim_start().len();
            self.buffer.drain(..blank);
            if self.buffer.is_empty() {
                return Ok(());
            }

            let taken = match self.function.take() {
                None => self.region_tag(end, output)?,
                Some(function) => self.call_tag(function, output)?,
            };
            match taken {
                Some(taken) => {
                    self.buffer.drain(..taken);
                }
                None => return Ok(()),
            }
        }
    }

    /// Reads the tag the buffer starts with inside a region, outside a call, and returns its
    /// length; `None` while the tag is incomplete.
    fn region_tag(&mut self, end: &str, output: &mut ToolParserOutput) -> Result<Option<usize>> {
        if self.buffer.starts_with(end) {
            self.in_region = false;
            return Ok(Some(end.len()));
        }
        if self.buffer.starts_with(FUNCTION_PREFIX) {
            let Some((name, taken)) = tag_name(&self.buffer, FUNCTION_PREFIX)? else {
                return Ok(None);
            };
            output.push_call(ToolCallDelta {
                tool_index: self.started,
                name: Some(name.clone()),
                arguments: String::new(),
            });
            self.started += 1;
            self.function = Some(name);
            self.parameters = 0;
            return Ok(Some(taken));
        }
        if is_partial(&self.buffer, &[end, FUNCTION_PREFIX]) {
            return Ok(None);
        }
        Err(malformed(
            "a tool-call region holds function tags and its end delimiter alone",
        ))
    }

    /// Reads the tag the buffer starts with inside the call of `function`, and returns its
    /// length; `None` while the tag, or an argument's value, is incomplete.
    fn call_tag(
        &mut self,
        function: String,
        output: &mut ToolParserOutput,
    ) -> Result<Option<usize>> {
        let index = self.started - 1;
        if self.buffer.starts_with(FUNCTION_END) {
            // A call without arguments never opened its object.
            let closing = if self.parameters == 0 { "{}" } else { "}" };
            output.push_call(ToolCallDelta {
                tool_index: index,
                name: None,
                arguments: closing.to_owned(),
            });
            self.parameters = 0;
            return Ok(Some(FUNCTION_END.len()));
        }

        let taken = if self.buffer.starts_with(PARAMETER_PREFIX) {
            self.parameter(&function, index, output)?
        } else if is_partial(&self.buffer, &[FUNCTION_END, PARAMETER_PREFIX]) {
            None
        } else {
            return Err(malformed(
                "a call holds parameter tags and its `</function>` alone",
            ));
        };
        self.function = Some(function);
        Ok(taken)
    }

    /// Publishes the argument the buffer starts with as one fragment of the open call's
    /// arguments, and returns the bytes it took; `None` while its tag or its value is
    /// incomplete.
    fn parameter(
        &mut self,
        function: &str,
        index: usize,
        output: &mut ToolParserOutput,
    ) -> Result<Option<usize>> {
        let Some((name, tag)) = tag_name(&self.buffer, PARAMETER_PREFIX)? else {
            return Ok(None);
        };
        let rest = &self.buffer[tag..];
        let Some(end) = rest.find(PARAMETER_END) else {
            return Ok(None);
        };

        let raw = rest[..end].to_owned();
        self.publish_argument(function, index, (name, &raw), output);
        Ok(Some(tag + end + PARAMETER_END.len()))
    }

    /// Publishes the argument `name` of the open call `index` to `function`, whose value's text
    /// between its tags is `raw`, as one fragment of the call's arguments.
    fn publish_argument(
        &mut self,
        function: &str,
        index: usize,
        (name, raw): (String, &str),
        output: &mut ToolParserOutput,
    ) {
        // One newline after the tag and one before the end tag are the format's.
        let raw = raw.strip_prefix('\n').unwrap_or(raw);
        let raw = raw.strip_suffix('\n').unwrap_or(raw);
        let value = self.typed(function, &name, raw);

        let separator = if self.parameters == 0 { "{" } else { "," };
        output.push_call(ToolCallDelta {
            tool_index: index,
            name: None,
            arguments: format!("{separator}{}:{value}", Value::String(name)),
        });
        self.parameters += 1;
    }

    /// Closes the open call `index` to `function` at the end of the text: each argument the
    /// buffer still holds runs to the next tag or to the end, and is published; the call's
    /// object is closed.
    fn close_at_end(&mut self, function: &str, index: usize, output: &mut ToolParserOutput) {
        let mut rest = take(&mut self.buffer);
        loop {
            let trimmed = rest.trim_start();
            if !trimmed.starts_with(PARAMETER_PREFIX) {
                break;
            }
            let Ok(Some((name, tag))) = tag_name(trimmed, PARAMETER_PREFIX) else {
                break;
            };
            let value = &trimmed[tag..];
            let end = [PARAMETER_END, PARAMETER_PREFIX, FUNCTION_END]
                .iter()
                .filter_map(|tag| value.find(tag))
                .min()
                .unwrap_or(value.len());
            self.publish_argument(function, index, (name, &value[..end]), output);
            let value = &value[end..];
            rest = value
                .strip_prefix(PARAMETER_END)
                .unwrap_or(value)
                .to_owned();
        }
        let closing = if self.parameters == 0 { "{}" } else { "}" };
        output.push_call(ToolCallDelta {
            tool_index: index,
            name: None,
            arguments: closing.to_owned(),
        });
        self.parameters = 0;
    }

    /// The JSON value of the argument `name` of `function` whose text is `raw`, converted by
    /// the type the tool declares for it (the module's documentation).
    fn typed(&self, function: &str, name: &str, raw: &str) -> Value {
        let text = || Value::String(raw.to_owned());
        if raw.eq_ignore_ascii_case("null") {
            return Value::Null;
        }
        let Some(declared) = self
            .types
            .get(function)
            .and_then(|arguments| arguments.get(name))
        else {
            return text();
        };

        let declared = declared.as_str();
        let starts = |prefixes: &[&str]| prefixes.iter().any(|prefix| declared.starts_with(prefix));
        if ["string", "str", "text", "varchar", "char", "enum"].contains(&declared) {
            return text();
        }
        if starts(&["int", "uint", "long", "short", "unsigned"]) {
            return raw
                .trim()
                .parse::<i64>()
                .map_or_else(|_| text(), Value::from);
        }
        if starts(&["num", "float"]) {
            return match raw.trim().parse::<f64>() {
                Ok(number)
                    if number.is_finite() && number.fract() == 0.0 && number.abs() < 9e15 =>
                {
                    Value::from(number as i64)
                }
                Ok(number) => serde_json::Number::from_f64(number).map_or_else(text, Value::Number),
                Err(_) => text(),
            };
        }
        if ["boolean", "bool", "binary"].contains(&declared) {
            return Value::Bool(raw.eq_ignore_ascii_case("true"));
        }
        let structured =
            ["object", "array", "arr"].contains(&declared) || starts(&["dict", "list"]);
        if structured && let Ok(value) = serde_json::from_str::<Value>(raw) {
            return value;
        }
        literal(raw).unwrap_or_else(text)
    }
}

impl ToolParser for XmlToolParser {
    fn parse_into(&mut self, chunk: &str, output: &mut ToolParserOutput) -> Result<()> {
        self.buffer.push_str(chunk);
        self.advance(output)
    }

    fn finish(&mut self) -> Result<ToolParserOutput> {
        let mut output = ToolParserOutput::default();
        if self.in_region {
            self.in_region = false;
            match self.function.take() {
                Some(function) => self.close_at_end(&function, self.started - 1, &mut output),
                // A region that opened no call is the text it holds, its start delimiter with it.
                None if self.started == 0 => {
                    output.push_text(FORMAT.delimiters().0);
                    output.push_text(&take(&mut self.buffer));
                }
                None => {
                    if !self.buffer.trim().is_empty() {
                        output.push_text(&take(&mut self.buffer));
                    }
                    self.buffer.clear();
                }
            }
            return Ok(output);
        }
        output.push_text(&take(&mut self.buffer));
        Ok(output)
    }

    fn state(&self) -> super::State {
        super::State::Xml(State {
            buffer: self.buffer.clone(),
            in_region: self.in_region,
            function: self.function.clone(),
            parameters: self.parameters,
            started: self.started,
        })
    }

    fn resume(&mut self, state: super::State) -> Result<()> {
        let super::State::Xml(state) = state else {
            return Err(Error::State {
                part: "tag tool-call parser",
            });
        };
        if state.function.is_some() && (!state.in_region || state.started == 0) {
            return Err(Error::State {
                part: "region and started call for its open tag tool call",
            });
        }
        self.buffer = state.buffer;
        self.in_region = state.in_region;
        self.function = state.function;
        self.parameters = state.parameters;
        self.started = state.started;
        Ok(())
    }
}

/// The function-and-parameter tag tool-call parser's state.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct State {
    /// Input no complete tag or parameter consumed.
    pub buffer: String,
    /// Whether the text parsed so far is inside a tool-call region.
    pub in_region: bool,
    /// The function whose call is open, from its `<function=NAME>` tag until its
    /// `</function>`; the open call is the last one started.
    pub function: Option<String>,
    /// Parameters the open call has published.
    pub parameters: usize,
    /// Calls started in the turn; the next call's index.
    pub started: usize,
}

/// The name of the tag `prefix` the buffer starts with, and the tag's length; `None` while its
/// `>` has not arrived.
fn tag_name(buffer: &str, prefix: &str) -> Result<Option<(String, usize)>> {
    let Some(close) = buffer.find('>') else {
        return Ok(None);
    };
    let name = &buffer[prefix.len()..close];
    if name.is_empty() || name.contains(['<', '\n']) {
        return Err(malformed(format!("`{prefix}` names no name")));
    }
    Ok(Some((name.to_owned(), close + 1)))
}

/// Whether the whole buffer is a proper prefix of one of `tags`, which the next chunk may
/// complete.
fn is_partial(buffer: &str, tags: &[&str]) -> bool {
    tags.iter()
        .any(|tag| partial_prefix_len(buffer, tag) == buffer.len())
}

/// The value of the Python literal `text` states, as `ast.literal_eval` reads it: numbers,
/// strings in either quote, `True`, `False` and `None`, and lists, tuples and dicts of them; a
/// tuple is a JSON array, a dict's keys their text. `None` for text that is no such literal.
fn literal(text: &str) -> Option<Value> {
    let mut reader = Literal {
        text: text.trim().as_bytes(),
        at: 0,
    };
    let value = reader.value()?;
    reader.blank();
    (reader.at == reader.text.len()).then_some(value)
}

/// A reader of a Python literal ([`literal`]): the text and the position reached.
struct Literal<'a> {
    text: &'a [u8],
    at: usize,
}

impl Literal<'_> {
    fn blank(&mut self) {
        while self.text.get(self.at).is_some_and(u8::is_ascii_whitespace) {
            self.at += 1;
        }
    }

    fn eat(&mut self, byte: u8) -> bool {
        self.blank();
        let found = self.text.get(self.at) == Some(&byte);
        if found {
            self.at += 1;
        }
        found
    }

    fn value(&mut self) -> Option<Value> {
        self.blank();
        match *self.text.get(self.at)? {
            b'[' => self.sequence(b']'),
            b'(' => self.sequence(b')'),
            b'{' => self.dict(),
            quote @ (b'\'' | b'"') => self.string(quote).map(Value::String),
            _ => self.word(),
        }
    }

    /// The items up to `close`, a trailing comma allowed.
    fn sequence(&mut self, close: u8) -> Option<Value> {
        self.at += 1;
        let mut items = Vec::new();
        loop {
            if self.eat(close) {
                return Some(Value::Array(items));
            }
            items.push(self.value()?);
            if !self.eat(b',') {
                return self.eat(close).then_some(Value::Array(items));
            }
        }
    }

    fn dict(&mut self) -> Option<Value> {
        self.at += 1;
        let mut entries = serde_json::Map::new();
        loop {
            if self.eat(b'}') {
                return Some(Value::Object(entries));
            }
            let key = match self.value()? {
                Value::String(key) => key,
                other => other.to_string(),
            };
            if !self.eat(b':') {
                return None;
            }
            entries.insert(key, self.value()?);
            if !self.eat(b',') {
                return self.eat(b'}').then_some(Value::Object(entries));
            }
        }
    }

    /// A string in `quote`, with Python's common escapes.
    fn string(&mut self, quote: u8) -> Option<String> {
        self.at += 1;
        let mut bytes = Vec::new();
        loop {
            let byte = *self.text.get(self.at)?;
            self.at += 1;
            match byte {
                _ if byte == quote => return String::from_utf8(bytes).ok(),
                b'\\' => {
                    let escaped = *self.text.get(self.at)?;
                    self.at += 1;
                    bytes.push(match escaped {
                        b'n' => b'\n',
                        b't' => b'\t',
                        b'r' => b'\r',
                        other => other,
                    });
                }
                _ => bytes.push(byte),
            }
        }
    }

    /// A number, `True`, `False` or `None`.
    fn word(&mut self) -> Option<Value> {
        let start = self.at;
        while self
            .text
            .get(self.at)
            .is_some_and(|byte| byte.is_ascii_alphanumeric() || b"+-._".contains(byte))
        {
            self.at += 1;
        }
        let word = std::str::from_utf8(&self.text[start..self.at]).ok()?;
        match word {
            "True" => Some(Value::Bool(true)),
            "False" => Some(Value::Bool(false)),
            "None" => Some(Value::Null),
            _ => {
                let word = word.replace('_', "");
                if let Ok(integer) = word.parse::<i64>() {
                    return Some(Value::from(integer));
                }
                let number = word
                    .parse::<f64>()
                    .ok()
                    .filter(|number| number.is_finite())?;
                serde_json::Number::from_f64(number).map(Value::Number)
            }
        }
    }
}
