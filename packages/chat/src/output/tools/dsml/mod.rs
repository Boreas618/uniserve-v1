//! The parser of DeepSeek's DSML tool-call format (`crate::ToolCallFormat::Dsml`).
//!
//! Each tool-call region holds one or more `<｜DSML｜ invoke>` calls, and every parameter tag
//! carries an explicit `string="true|false"` type attribute:
//!
//! ```text
//! <｜DSML｜ calls>
//! <｜DSML｜ invoke name="NAME">
//! <｜DSML｜ parameter name="ARG" string="true">TEXT</｜DSML｜ parameter>
//! <｜DSML｜ parameter name="COUNT" string="false">42</｜DSML｜ parameter>
//! </｜DSML｜ invoke>
//! </｜DSML｜ calls>
//! ```
//!
//! Its grammar, matching the model checkpoint's `encoding/encoding.py` and `chat_template.jinja`:
//!
//! - Outside a region, text is plain text up to `<｜DSML｜ calls>`; a trailing partial prefix
//!   is held back until the next chunk decides.
//! - Inside a region, whitespace separates tags; `<｜DSML｜ invoke name="NAME">` opens a call and
//!   `</｜DSML｜ calls>` closes the region. A region may hold several calls.
//! - Inside a call, whitespace separates tags; `<｜DSML｜ parameter name="ARG" string="true|false">`
//!   opens an argument whose raw value runs verbatim (preserving all characters and newlines) to
//!   `</｜DSML｜ parameter>`, and `</｜DSML｜ invoke>` closes the call.
//! - A parameter with `string="true"` is JSON-encoded as a string; one with `string="false"` is
//!   parsed as a JSON value and serialized into the call's arguments object.

#[cfg(test)]
mod tests;

use std::mem::take;

use serde_json::Value;

use super::{ToolCallDelta, ToolParser, ToolParserOutput, ToolParserState, text_before};
use crate::output::{Error, Result, ToolCallFormat};

/// The format this module parses.
const FORMAT: ToolCallFormat = ToolCallFormat::Dsml;

/// Prefix of the tag that opens a call, before its `name="..."` attribute and `>`.
const INVOKE_PREFIX: &str = "<｜DSML｜ invoke";
/// Tag that closes a call.
const INVOKE_END: &str = "</｜DSML｜ invoke>";
/// Prefix of the tag that opens a parameter, before its attributes and `>`.
const PARAMETER_PREFIX: &str = "<｜DSML｜ parameter";
/// Tag that closes a parameter's value.
const PARAMETER_END: &str = "</｜DSML｜ parameter>";

/// A malformed DSML call failure without a JSON parse source.
fn malformed(message: impl Into<String>) -> Error {
    Error::ToolCall {
        format: FORMAT.name(),
        message: message.into(),
        source: None,
    }
}

/// Streaming parser for DeepSeek's DSML tool-call format.
#[derive(Default)]
pub struct DsmlToolParser {
    /// Input not yet consumed by a complete tag or argument.
    buffer: String,
    /// Whether the parser is inside `<｜DSML｜ calls> ... </｜DSML｜ calls>`.
    in_region: bool,
    /// Whether a leading `\n\n` separator was stripped immediately before opening the current
    /// region, so an unclosed prose mention (`started == 0`) can restore it losslessly.
    stripped_separator: bool,
    /// Whether an `<｜DSML｜ invoke ...>` call is currently open.
    invoke_open: bool,
    /// Number of parameters emitted for the open call.
    parameters: usize,
    /// Number of calls opened in this turn; the next call's index (and one past the open call).
    started: usize,
}

impl DsmlToolParser {
    /// Creates a parser before any input.
    pub fn new() -> Self {
        Self::default()
    }

    /// Advances over the buffered input as far as complete tags and parameters reach.
    fn advance(&mut self, output: &mut ToolParserOutput) -> Result<()> {
        let (start, end) = FORMAT.delimiters();
        loop {
            if !self.in_region {
                let (pos, opens) = text_before(&self.buffer, start);
                if opens {
                    // The DeepSeek-V4.1 format separates visible text from `<｜DSML｜ calls>` with
                    // a blank line (`\n\n`); strip that structural separator so content matches
                    // `encoding.py::parse_message_from_completion_text` verbatim.
                    let (visible, stripped) = match self.buffer[..pos].strip_suffix("\n\n") {
                        Some(trimmed) => (trimmed, true),
                        None => (&self.buffer[..pos], false),
                    };
                    output.push_text(visible);
                    self.buffer.drain(..pos + start.len());
                    self.in_region = true;
                    self.stripped_separator = stripped;
                    continue;
                }
                // Hold back up to two trailing newlines ahead of any partial `<｜DSML｜ calls>`
                // prefix so a chunk split between `\n\n` and `<｜DSML｜ calls>` strips the
                // structural separator identically to whole-buffer parsing.
                let emit = hold_back_separator(&self.buffer[..pos]);
                output.push_text(&self.buffer[..emit]);
                self.buffer.drain(..emit);
                return Ok(());
            }

            // Inside a region or call, whitespace between tags carries no meaning.
            let blank = self.buffer.len() - self.buffer.trim_start().len();
            self.buffer.drain(..blank);
            if self.buffer.is_empty() {
                return Ok(());
            }

            let taken = if self.invoke_open {
                self.call_tag(output)?
            } else {
                self.region_tag(end, output)?
            };
            match taken {
                Some(taken) => {
                    self.buffer.drain(..taken);
                }
                None => return Ok(()),
            }
        }
    }

    /// Parses the next tag inside `<｜DSML｜ calls>` outside any open `<｜DSML｜ invoke>`.
    fn region_tag(&mut self, end: &str, output: &mut ToolParserOutput) -> Result<Option<usize>> {
        if self.buffer.starts_with(end) {
            self.in_region = false;
            return Ok(Some(end.len()));
        }
        if let Some(rest) = self.buffer.strip_prefix(INVOKE_PREFIX) {
            if rest.is_empty() {
                return Ok(None);
            }
            if !rest.starts_with(char::is_whitespace) {
                return Err(malformed(
                    "expected whitespace after `<｜DSML｜ invoke` before attributes",
                ));
            }
            let Some(tag) = parse_tag_attrs(&self.buffer, INVOKE_PREFIX.len())? else {
                return Ok(None);
            };
            let name = extract_invoke_name(&tag.attrs)?;
            output.push_call(ToolCallDelta {
                tool_index: self.started,
                name: Some(name),
                arguments: String::new(),
            });
            self.started += 1;
            self.invoke_open = true;
            self.parameters = 0;
            return Ok(Some(tag.len));
        }
        if is_partial(&self.buffer, &[end, INVOKE_PREFIX]) {
            return Ok(None);
        }
        Err(malformed(
            "a DSML tool-call region holds `<｜DSML｜ invoke>` tags and `</｜DSML｜ calls>` alone",
        ))
    }

    /// Parses the next tag inside an open `<｜DSML｜ invoke>`.
    fn call_tag(&mut self, output: &mut ToolParserOutput) -> Result<Option<usize>> {
        let index = self.started - 1;
        if self.buffer.starts_with(INVOKE_END) {
            let closing = if self.parameters == 0 { "{}" } else { "}" };
            output.push_call(ToolCallDelta {
                tool_index: index,
                name: None,
                arguments: closing.to_owned(),
            });
            self.invoke_open = false;
            self.parameters = 0;
            return Ok(Some(INVOKE_END.len()));
        }

        if let Some(rest) = self.buffer.strip_prefix(PARAMETER_PREFIX) {
            if rest.is_empty() {
                return Ok(None);
            }
            if !rest.starts_with(char::is_whitespace) {
                return Err(malformed(
                    "expected whitespace after `<｜DSML｜ parameter` before attributes",
                ));
            }
            return self.parameter(index, output);
        }
        if is_partial(&self.buffer, &[INVOKE_END, PARAMETER_PREFIX]) {
            return Ok(None);
        }
        Err(malformed(
            "a DSML invoke holds `<｜DSML｜ parameter>` tags and `</｜DSML｜ invoke>` alone",
        ))
    }

    /// Parses one complete `<｜DSML｜ parameter ...>VALUE</｜DSML｜ parameter>` element.
    fn parameter(&mut self, index: usize, output: &mut ToolParserOutput) -> Result<Option<usize>> {
        let Some(tag) = parse_tag_attrs(&self.buffer, PARAMETER_PREFIX.len())? else {
            return Ok(None);
        };
        let (name, is_string) = extract_parameter_attrs(&tag.attrs)?;
        let rest = &self.buffer[tag.len..];
        let Some(end) = rest.find(PARAMETER_END) else {
            return Ok(None);
        };
        let raw = &rest[..end];
        let value = encode_parameter_value(&name, raw, is_string)?;

        let separator = if self.parameters == 0 { "{" } else { "," };
        output.push_call(ToolCallDelta {
            tool_index: index,
            name: None,
            arguments: format!("{separator}{}:{value}", Value::String(name)),
        });
        self.parameters += 1;
        Ok(Some(tag.len + end + PARAMETER_END.len()))
    }

    /// Closes an open `<｜DSML｜ invoke>` at end of generation: emits any remaining parameters
    /// whose values can be closed and terminates the call's JSON arguments object.
    fn close_at_end(&mut self, index: usize, output: &mut ToolParserOutput) -> Result<()> {
        let mut rest = take(&mut self.buffer);
        loop {
            let trimmed = rest.trim_start();
            let Some(after) = trimmed.strip_prefix(PARAMETER_PREFIX) else {
                break;
            };
            if after.is_empty() || !after.starts_with(char::is_whitespace) {
                break;
            }
            let Ok(Some(tag)) = parse_tag_attrs(trimmed, PARAMETER_PREFIX.len()) else {
                break;
            };
            let Ok((name, is_string)) = extract_parameter_attrs(&tag.attrs) else {
                break;
            };
            let value_area = &trimmed[tag.len..];
            let end = [PARAMETER_END, PARAMETER_PREFIX, INVOKE_END]
                .iter()
                .filter_map(|tag| value_area.find(tag))
                .min()
                .unwrap_or(value_area.len());
            let raw = &value_area[..end];
            // A truncated non-string JSON parameter at EOF may be incomplete; only emit valid JSON.
            if let Ok(encoded) = encode_parameter_value(&name, raw, is_string) {
                let separator = if self.parameters == 0 { "{" } else { "," };
                output.push_call(ToolCallDelta {
                    tool_index: index,
                    name: None,
                    arguments: format!("{separator}{}:{encoded}", Value::String(name)),
                });
                self.parameters += 1;
            }
            let tail = &value_area[end..];
            rest = tail.strip_prefix(PARAMETER_END).unwrap_or(tail).to_owned();
        }
        let closing = if self.parameters == 0 { "{}" } else { "}" };
        output.push_call(ToolCallDelta {
            tool_index: index,
            name: None,
            arguments: closing.to_owned(),
        });
        self.invoke_open = false;
        self.parameters = 0;
        Ok(())
    }
}

impl ToolParser for DsmlToolParser {
    fn parse_into(&mut self, chunk: &str, output: &mut ToolParserOutput) -> Result<()> {
        self.buffer.push_str(chunk);
        self.advance(output)
    }

    fn finish(&mut self) -> Result<ToolParserOutput> {
        let mut output = ToolParserOutput::default();
        if self.in_region {
            self.in_region = false;
            if self.invoke_open {
                self.close_at_end(self.started - 1, &mut output)?;
            } else if self.started == 0 {
                // A `<｜DSML｜ calls>` that opened no call is plain text.
                if self.stripped_separator {
                    output.push_text("\n\n");
                }
                output.push_text(FORMAT.delimiters().0);
                output.push_text(&take(&mut self.buffer));
            } else {
                if !self.buffer.trim().is_empty() {
                    output.push_text(&take(&mut self.buffer));
                }
                self.buffer.clear();
            }
            return Ok(output);
        }
        output.push_text(&take(&mut self.buffer));
        Ok(output)
    }

    fn save_state(&self) -> ToolParserState {
        ToolParserState::Dsml {
            buffer: self.buffer.clone(),
            in_region: self.in_region,
            stripped_separator: self.stripped_separator,
            invoke_open: self.invoke_open,
            parameters: self.parameters,
            started: self.started,
        }
    }

    fn restore_state(&mut self, state: ToolParserState) -> Result<()> {
        let ToolParserState::Dsml {
            buffer,
            in_region,
            stripped_separator,
            invoke_open,
            parameters,
            started,
        } = state
        else {
            return Err(Error::ToolCallStream {
                message: "tool parser state does not match dsml format".to_owned(),
            });
        };
        self.buffer = buffer;
        self.in_region = in_region;
        self.stripped_separator = stripped_separator;
        self.invoke_open = invoke_open;
        self.parameters = parameters;
        self.started = started;
        Ok(())
    }

    fn recover_malformed(&mut self, output: &mut ToolParserOutput) {
        let was_in_region = self.in_region;
        let was_stripped = self.stripped_separator;
        self.in_region = false;
        self.stripped_separator = false;
        if self.invoke_open {
            let closing = if self.parameters == 0 { "{}" } else { "}" };
            output.push_call(ToolCallDelta {
                tool_index: self.started.saturating_sub(1),
                name: None,
                arguments: closing.to_owned(),
            });
            self.invoke_open = false;
            self.parameters = 0;
        } else if was_in_region && self.started == 0 {
            if was_stripped {
                output.push_text("\n\n");
            }
            output.push_text(FORMAT.delimiters().0);
        }
        output.push_text(&take(&mut self.buffer));
    }
}

struct ParsedTag {
    attrs: Vec<(String, String)>,
    len: usize,
}

/// Parses `key="value"` attributes from `buffer[offset..]` up to the unquoted closing `>`.
///
/// Returns `Ok(None)` while the closing `>` has not arrived yet.
fn parse_tag_attrs(buffer: &str, offset: usize) -> Result<Option<ParsedTag>> {
    let bytes = buffer.as_bytes();
    let mut i = offset;
    let mut attrs = Vec::new();

    loop {
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= bytes.len() {
            return Ok(None);
        }
        if bytes[i] == b'>' {
            return Ok(Some(ParsedTag { attrs, len: i + 1 }));
        }
        if bytes[i] == b'<' {
            return Err(malformed("unexpected `<` inside DSML tag"));
        }

        let key_start = i;
        while i < bytes.len()
            && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_' || bytes[i] == b'-')
        {
            i += 1;
        }
        if i == key_start {
            return Err(malformed("expected attribute name in DSML tag"));
        }
        let key = buffer[key_start..i].to_owned();

        if i >= bytes.len() {
            return Ok(None);
        }
        if bytes[i] != b'=' {
            return Err(malformed(format!("expected `=` after attribute `{key}`")));
        }
        i += 1;
        if i >= bytes.len() {
            return Ok(None);
        }
        if bytes[i] != b'"' {
            return Err(malformed(format!(
                "expected quoted value for attribute `{key}`"
            )));
        }
        i += 1;

        let val_start = i;
        while i < bytes.len() && bytes[i] != b'"' {
            if bytes[i] == b'\n' {
                return Err(malformed(format!(
                    "unterminated quoted value for attribute `{key}`"
                )));
            }
            i += 1;
        }
        if i >= bytes.len() {
            return Ok(None);
        }
        let val = buffer[val_start..i].to_owned();
        i += 1; // consume closing `"`
        attrs.push((key, val));
    }
}

/// Extracts the required non-empty `name` attribute from an `<｜DSML｜ invoke>` tag.
fn extract_invoke_name(attrs: &[(String, String)]) -> Result<String> {
    let mut name: Option<&str> = None;
    for (key, value) in attrs {
        match key.as_str() {
            "name" if name.is_none() => name = Some(value.as_str()),
            "name" => {
                return Err(malformed(
                    "duplicate `name` attribute on `<｜DSML｜ invoke>`",
                ));
            }
            other => {
                return Err(malformed(format!(
                    "unexpected attribute `{other}` on `<｜DSML｜ invoke>`"
                )));
            }
        }
    }
    let Some(name) = name.filter(|name| !name.is_empty()) else {
        return Err(malformed("`<｜DSML｜ invoke>` requires a non-empty `name`"));
    };
    Ok(name.to_owned())
}

/// Extracts `(name, is_string)` from a `<｜DSML｜ parameter>` tag's attributes.
fn extract_parameter_attrs(attrs: &[(String, String)]) -> Result<(String, bool)> {
    let mut name: Option<&str> = None;
    let mut is_string: Option<bool> = None;
    for (key, value) in attrs {
        match key.as_str() {
            "name" if name.is_none() => name = Some(value.as_str()),
            "name" => {
                return Err(malformed(
                    "duplicate `name` attribute on `<｜DSML｜ parameter>`",
                ));
            }
            "string" if is_string.is_none() => {
                is_string = Some(match value.as_str() {
                    "true" => true,
                    "false" => false,
                    other => {
                        return Err(malformed(format!(
                            "`<｜DSML｜ parameter>` `string` attribute must be `true` or `false`, got `{other}`"
                        )));
                    }
                });
            }
            "string" => {
                return Err(malformed(
                    "duplicate `string` attribute on `<｜DSML｜ parameter>`",
                ));
            }
            other => {
                return Err(malformed(format!(
                    "unexpected attribute `{other}` on `<｜DSML｜ parameter>`"
                )));
            }
        }
    }
    let Some(name) = name.filter(|name| !name.is_empty()) else {
        return Err(malformed(
            "`<｜DSML｜ parameter>` requires a non-empty `name`",
        ));
    };
    let Some(is_string) = is_string else {
        return Err(malformed(
            "`<｜DSML｜ parameter>` requires a `string` attribute",
        ));
    };
    Ok((name.to_owned(), is_string))
}

/// Encodes one parameter's raw text into a valid JSON value fragment.
fn encode_parameter_value(name: &str, raw: &str, is_string: bool) -> Result<String> {
    if is_string {
        return Ok(Value::String(raw.to_owned()).to_string());
    }
    let parsed: Value = serde_json::from_str(raw.trim()).map_err(|error| Error::ToolCall {
        format: FORMAT.name(),
        message: format!("parameter `{name}` with `string=\"false\"` is not valid JSON"),
        source: Some(Box::new(error)),
    })?;
    Ok(parsed.to_string())
}

/// Whether `buffer` is a proper prefix of any tag in `tags`.
fn is_partial(buffer: &str, tags: &[&str]) -> bool {
    tags.iter()
        .any(|tag| tag.len() > buffer.len() && tag.starts_with(buffer))
}

/// Returns the safe prefix length of `prefix` to emit immediately outside a DSML region, holding
/// back up to two trailing `\n` bytes that may be the structural `\n\n` separator preceding
/// `<｜DSML｜ calls>`.
fn hold_back_separator(prefix: &str) -> usize {
    if prefix.ends_with("\n\n") {
        prefix.len() - 2
    } else if prefix.ends_with('\n') {
        prefix.len() - 1
    } else {
        prefix.len()
    }
}
