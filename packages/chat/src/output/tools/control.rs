//! The parser of the control-piece JSON tool-call format (`crate::ToolCallFormat::ControlJson`,
//! Amazon Ergo's): each call's payload between `<ctrl3>` and `<ctrl4>`, which are special tokens
//! of the model's tokenizer, judged whole once its closing piece arrives.
//!
//! ```text
//! <ctrl3>{"name":"get_weather","arguments":{"location":"Tokyo"}}<ctrl4>
//! ```
//!
//! The format is lenient where the JSON format is strict, as the model's reference serving parses
//! it (SGLang's Ergo output parser): a payload that is a JSON object stating a string `name` and an
//! object `arguments`, whatever its other keys and their order, is a call; any other payload is
//! text, written without its pieces; and a payload the generation leaves open is text at the
//! finish. A call's arguments are the object written as Python's `json.dumps` writes it (`", "`
//! and `": "` separators, keys in their order, non-ASCII text as is), the reference's spelling.

use serde_json::Value;

use super::{ToolCallDelta, ToolParser, ToolParserOutput, text_before};
use crate::output::{Result, ToolCallFormat};

/// The format this module parses.
const FORMAT: ToolCallFormat = ToolCallFormat::ControlJson;

/// The parser of the control-piece JSON tool-call format.
#[derive(Default)]
pub struct ControlJsonToolParser {
    /// Input after the text emitted: a partial opening piece outside a call, or the open call's
    /// payload so far.
    buffer: String,
    /// Whether the buffer is an open call's payload.
    in_call: bool,
    /// Calls published since the parser began; the next call's index.
    calls: usize,
}

impl ControlJsonToolParser {
    /// A parser before any input.
    pub fn new() -> Self {
        Self::default()
    }

    /// Advances over the buffered input as far as it completes the grammar.
    fn advance(&mut self, output: &mut ToolParserOutput) {
        let (start, end) = FORMAT.delimiters();
        loop {
            let delimiter = if self.in_call { end } else { start };
            let (text, found) = text_before(&self.buffer, delimiter);
            if !self.in_call {
                output.push_text(&self.buffer[..text]);
            }
            if !found {
                if !self.in_call {
                    self.buffer.drain(..text);
                }
                return;
            }
            if self.in_call {
                let payload = self.buffer[..text].to_owned();
                self.judge(&payload, output);
            }
            self.buffer.drain(..text + delimiter.len());
            self.in_call = !self.in_call;
        }
    }

    /// Publishes `payload` as a call when it states one, as text otherwise.
    fn judge(&mut self, payload: &str, output: &mut ToolParserOutput) {
        match call(payload) {
            Some((name, arguments)) => {
                output.push_call(ToolCallDelta {
                    tool_index: self.calls,
                    name: Some(name),
                    arguments,
                });
                self.calls += 1;
            }
            None => output.push_text(payload),
        }
    }
}

/// The function and the Python-spelled arguments `payload` states as a call, if it does.
fn call(payload: &str) -> Option<(String, String)> {
    let Value::Object(object) = serde_json::from_str::<Value>(payload).ok()? else {
        return None;
    };
    let name = object.get("name")?.as_str()?.to_owned();
    let arguments = object.get("arguments").filter(|value| value.is_object())?;
    Some((name, python_json(arguments)))
}

/// `value` as Python's `json.dumps(value, ensure_ascii=False)` writes it.
fn python_json(value: &Value) -> String {
    let mut bytes = Vec::new();
    let mut serializer = serde_json::Serializer::with_formatter(&mut bytes, PythonFormatter);
    // A `Value` always serializes, into a vector of bytes that cannot fail.
    let _ = serde::Serialize::serialize(value, &mut serializer);
    String::from_utf8(bytes).unwrap_or_default()
}

/// Python's default JSON separators: `", "` between items and `": "` after a key.
struct PythonFormatter;

impl serde_json::ser::Formatter for PythonFormatter {
    fn begin_array_value<W: ?Sized + std::io::Write>(
        &mut self,
        writer: &mut W,
        first: bool,
    ) -> std::io::Result<()> {
        match first {
            true => Ok(()),
            false => writer.write_all(b", "),
        }
    }

    fn begin_object_key<W: ?Sized + std::io::Write>(
        &mut self,
        writer: &mut W,
        first: bool,
    ) -> std::io::Result<()> {
        match first {
            true => Ok(()),
            false => writer.write_all(b", "),
        }
    }

    fn begin_object_value<W: ?Sized + std::io::Write>(
        &mut self,
        writer: &mut W,
    ) -> std::io::Result<()> {
        writer.write_all(b": ")
    }
}

impl ToolParser for ControlJsonToolParser {
    fn parse_into(&mut self, chunk: &str, output: &mut ToolParserOutput) -> Result<()> {
        self.buffer.push_str(chunk);
        self.advance(output);
        Ok(())
    }

    /// Releases what the parser holds: a held-back partial opening piece, or the payload of a
    /// call the generation left open, as text.
    fn finish(&mut self) -> Result<ToolParserOutput> {
        let mut output = ToolParserOutput::default();
        output.push_text(&std::mem::take(&mut self.buffer));
        self.in_call = false;
        Ok(output)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::tool_parsing::parse_whole;

    /// The calls of `output` as `(index, name, arguments)`.
    fn calls(output: &ToolParserOutput) -> Vec<(usize, String, String)> {
        output
            .calls()
            .map(|call| {
                (
                    call.tool_index,
                    call.name.clone().unwrap_or_default(),
                    call.arguments.clone(),
                )
            })
            .collect()
    }

    /// Calls after text, the arguments spelled as Python writes them, keys in any order with
    /// others beside them; a payload that is no call is text without its pieces.
    #[test]
    fn a_payload_is_a_call_when_it_states_one_and_text_otherwise() {
        let text = concat!(
            "Checking.",
            r#"<ctrl3>{"arguments":{"city":"Zürich","days":[1,2]},"name":"get_weather","id":7}<ctrl4>"#,
            r#"<ctrl3>{"name":"get_time"}<ctrl4>"#,
            r#"<ctrl3>{"name":"get_time","arguments":{}}<ctrl4>"#,
        );
        let output = parse_whole(&mut ControlJsonToolParser::new(), text).unwrap();
        assert_eq!(output.normal_text(), r#"Checking.{"name":"get_time"}"#);
        assert_eq!(
            calls(&output),
            [
                (
                    0,
                    "get_weather".to_owned(),
                    r#"{"city": "Zürich", "days": [1, 2]}"#.to_owned()
                ),
                (1, "get_time".to_owned(), "{}".to_owned()),
            ]
        );
    }

    /// A call the generation leaves open is text at the finish, without its opening piece.
    #[test]
    fn an_open_call_at_the_finish_is_text() {
        let output = parse_whole(
            &mut ControlJsonToolParser::new(),
            r#"Done<ctrl3>{"name":"get_ti"#,
        )
        .unwrap();
        assert_eq!(output.normal_text(), r#"Done{"name":"get_ti"#);
        assert!(calls(&output).is_empty());
    }
}
