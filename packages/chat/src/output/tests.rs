//! Reasoning and tool-call parsing of a response's text across stream boundaries, in each
//! tool-call format.

use crate::output::Event;

use super::{Error, Options, Parser};
use crate::output::{ReasoningFormat, ToolCallFormat};
use crate::testing::chat;

/// `<think>` reasoning.
const THINK: ReasoningFormat = ReasoningFormat {
    open: "<think>",
    close: "</think>",
};

/// The parsers of a response in `format`, starting inside reasoning when `in_reasoning`:
/// reasoning when `reasoning` is set, tool calls against `tools` when the request lets the
/// model call them.
fn parser(
    format: ToolCallFormat,
    reasoning: bool,
    tools: Option<Vec<crate::conversation::Tool>>,
    in_reasoning: bool,
) -> Parser {
    Parser::new(
        Options { reasoning, tools },
        Some(THINK),
        Some(format),
        in_reasoning,
    )
    .unwrap()
}

/// Runs `parser` over `deltas`, then finishes it.
fn parse(mut parser: Parser, deltas: &[&str]) -> Result<Vec<Event>, Error> {
    let mut events = Vec::new();
    for delta in deltas {
        events.extend(parser.push(delta)?);
    }
    events.extend(parser.finish()?);
    Ok(events)
}

/// Output in stream order, with adjacent text events of one kind merged and each call's
/// argument increments joined, so the comparison does not depend on how deltas are split.
#[derive(Debug, PartialEq, Eq)]
enum Ordered {
    Reasoning(String),
    Text(String),
    Call { name: String, arguments: String },
}

/// Folds events into their ordered output.
fn ordered(events: Vec<Event>) -> Vec<Ordered> {
    let mut ordered = Vec::<Ordered>::new();
    for event in events {
        match (event, ordered.last_mut()) {
            (Event::Reasoning(delta), Some(Ordered::Reasoning(text)))
            | (Event::Content(delta), Some(Ordered::Text(text))) => text.push_str(&delta),
            (Event::Reasoning(delta), _) => ordered.push(Ordered::Reasoning(delta)),
            (Event::Content(delta), _) => ordered.push(Ordered::Text(delta)),
            (Event::ToolCall { name }, _) => ordered.push(Ordered::Call {
                name,
                arguments: String::new(),
            }),
            (Event::Arguments(delta), Some(Ordered::Call { arguments, .. })) => {
                arguments.push_str(&delta);
            }
            (Event::Arguments(delta), _) => panic!("arguments {delta:?} follow no tool call"),
        }
    }
    ordered
}

fn text(value: &str) -> Ordered {
    Ordered::Text(value.to_owned())
}

fn lookup(q: &str) -> Ordered {
    Ordered::Call {
        name: "lookup".to_owned(),
        arguments: format!(r#"{{"q":"{q}"}}"#),
    }
}

/// The `lookup` tool, whose `q` is a string and `limit` an integer.
fn lookup_tool() -> crate::conversation::Tool {
    chat::function(
        "lookup",
        serde_json::json!({
            "type": "object",
            "properties": {"q": {"type": "string"}, "limit": {"type": "integer"}},
        }),
    )
}

/// One decoded delta holding a reasoning section, text and two calls separates into the
/// reasoning, the visible text with the calls' markup removed, and one call per region.
#[test]
fn reasoning_text_and_json_calls_separate_in_order() {
    // The prompt's tail ends at `<|im_end|>` with no delimiter, so generation starts outside a
    // reasoning section and the `<think>` in the output opens one.
    let parser = parser(ToolCallFormat::Json, true, Some(Vec::new()), false);
    let events = parse(
        parser,
        &[concat!(
            "<think>hidden</think>before",
            "<tool_call>\n",
            r#"{"name":"lookup","arguments":{"q":"x"}}"#,
            "\n</tool_call>",
            "between",
            "<tool_call>\n",
            r#"{"name":"lookup","arguments":{"q":"y"}}"#,
            "\n</tool_call>",
            "after"
        )],
    )
    .unwrap();

    assert_eq!(
        ordered(events),
        vec![
            Ordered::Reasoning("hidden".to_owned()),
            text("before"),
            lookup("x"),
            text("between"),
            lookup("y"),
            text("after"),
        ]
    );
}

/// Text and calls keep their stream order when one delta spans call boundaries, both from
/// outside a call and from inside a call's arguments.
#[test]
fn text_and_json_calls_keep_their_order_within_a_delta() {
    let parser = parser(ToolCallFormat::Json, false, Some(Vec::new()), false);
    let events = parse(
        parser,
        &[
            concat!(
                "before",
                "<tool_call>\n",
                r#"{"name":"lookup","arguments":{"q":"x"}}"#,
                "\n</tool_call>",
                "between",
                "<tool_call>\n",
                r#"{"name":"lookup","arguments":{"q":"#,
            ),
            concat!(
                r#""y"}}"#,
                "\n</tool_call>",
                "after",
                "<tool_call>\n",
                r#"{"name":"lookup","arguments":{"q":"z"}}"#,
                "\n</tool_call>",
            ),
        ],
    )
    .unwrap();

    assert_eq!(
        ordered(events),
        vec![
            text("before"),
            lookup("x"),
            text("between"),
            lookup("y"),
            text("after"),
            lookup("z"),
        ]
    );
}

/// A malformed call fails the response instead of reaching the client as text.
#[test]
fn a_malformed_tool_call_fails_the_output() {
    let parser = parser(ToolCallFormat::Json, false, Some(Vec::new()), false);
    let error = parse(
        parser,
        &["before<tool_call>\n{\"name\":\"lookup\",\"arguments\":{'q': 1}}\n</tool_call>"],
    )
    .expect_err("a malformed call is no text");

    assert!(
        matches!(error, Error::ToolCall { format: "json", .. }),
        "{error}"
    );
    assert!(
        error.report().contains("malformed json tool call"),
        "{}",
        error.report()
    );
}

/// Without reasoning parsing, `<think>` delimiters stream verbatim as content, also when they
/// arrive in separate deltas; without callable tools, call markup is text.
#[test]
fn unparsed_formats_stream_as_content() {
    let parser = parser(ToolCallFormat::Json, false, None, false);
    let events = parse(
        parser,
        &["<think>", "hi</think>after<tool_call>\n{}\n</tool_call>"],
    )
    .unwrap();

    assert_eq!(
        ordered(events),
        vec![text("<think>hi</think>after<tool_call>\n{}\n</tool_call>")]
    );
}

/// Function and parameter tags become calls, each value typed by the schema of the tool the
/// request declared, after the reasoning and among the text.
#[test]
fn function_and_parameter_tags_become_typed_tool_calls() {
    let parser = parser(ToolCallFormat::Xml, true, Some(vec![lookup_tool()]), false);

    // The deltas cut the reasoning delimiter, a tag and a value.
    let events = parse(
        parser,
        &[
            "<think>look it up</think>Searching.<tool_call>\n<func",
            "tion=lookup>\n<parameter=q>\nrust tra",
            "its\n</parameter>\n<parameter=limit>\n3\n</parameter>\n</function>\n</tool_call>",
            "<tool_call>\n<function=lookup>\n<parameter=q>\nx\n</parameter>\n</function>\n</tool_call>done",
        ],
    )
    .unwrap();

    assert_eq!(
        ordered(events),
        vec![
            Ordered::Reasoning("look it up".to_owned()),
            text("Searching."),
            Ordered::Call {
                name: "lookup".to_owned(),
                arguments: r#"{"q":"rust traits","limit":3}"#.to_owned(),
            },
            Ordered::Call {
                name: "lookup".to_owned(),
                arguments: r#"{"q":"x"}"#.to_owned(),
            },
            text("done"),
        ]
    );
}
