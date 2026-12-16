//! Tests for DeepSeek's DSML tool-call parser: grammar, typing, streaming across UTF-8 chunks,
//! multi-call blocks, reasoning composition, and error/truncation handling.

use serde_json::{Value, json};

use super::DsmlToolParser;
use crate::conversation::{Function, Tool};
use crate::output::tools::ToolParserOutput;
use crate::output::{Error, Event, Options, Parser, THINK, ToolCallFormat};
use crate::testing::tool_parsing::{chunks_of, parse_chunks, parse_whole};

type DsmlParam<'a> = (&'a str, bool, &'a str);
type DsmlInvoke<'a> = (&'a str, &'a [DsmlParam<'a>]);

fn dsml_block(invokes: &[DsmlInvoke<'_>]) -> String {
    let mut out = String::from("<｜DSML｜ calls>\n");
    for (name, params) in invokes {
        out.push_str(&format!("<｜DSML｜ invoke name=\"{name}\">\n"));
        for (pname, is_str, value) in *params {
            let flag = if *is_str { "true" } else { "false" };
            out.push_str(&format!(
                "<｜DSML｜ parameter name=\"{pname}\" string=\"{flag}\">{value}</｜DSML｜ parameter>\n"
            ));
        }
        out.push_str("</｜DSML｜ invoke>\n");
    }
    out.push_str("</｜DSML｜ calls>");
    out
}

fn calls(output: &ToolParserOutput) -> Vec<(usize, String, Value)> {
    output
        .calls()
        .map(|call| {
            let arguments = serde_json::from_str(&call.arguments)
                .unwrap_or_else(|error| panic!("{:?}: {error}", call.arguments));
            (
                call.tool_index,
                call.name
                    .clone()
                    .expect("a coalesced call names its function"),
                arguments,
            )
        })
        .collect()
}

fn is_malformed(error: &Error) -> bool {
    matches!(error, Error::ToolCall { format: "dsml", .. })
}

#[test]
fn parses_single_and_parallel_calls_with_typed_parameters() {
    let text = dsml_block(&[
        ("get_kernel_latency", &[("kernel_name", true, "expert_up")]),
        (
            "compute",
            &[
                ("count", false, "42"),
                ("ratio", false, "2.5"),
                ("exact", false, "true"),
                ("nothing", false, "null"),
                ("limits", false, r#"{"low": 1, "high": [2, 3]}"#),
                ("note", true, "line1\nline2\n\"quoted\""),
            ],
        ),
        ("ping", &[]),
    ]);
    let output = parse_whole(&mut DsmlToolParser::new(), &text).unwrap();

    assert_eq!(output.normal_text(), "");
    assert_eq!(
        calls(&output),
        vec![
            (
                0,
                "get_kernel_latency".to_owned(),
                json!({"kernel_name": "expert_up"}),
            ),
            (
                1,
                "compute".to_owned(),
                json!({
                    "count": 42,
                    "ratio": 2.5,
                    "exact": true,
                    "nothing": null,
                    "limits": {"low": 1, "high": [2, 3]},
                    "note": "line1\nline2\n\"quoted\"",
                }),
            ),
            (2, "ping".to_owned(), json!({})),
        ]
    );
}

#[test]
fn preserves_exact_newlines_in_string_parameters_and_streams_across_arbitrary_splits() {
    let text = format!(
        "Checking latency.\n\n{}\nDone.",
        dsml_block(&[(
            "write_file",
            &[
                ("path", true, "src/main.rs"),
                ("content", true, "\nfn main() {}\n"),
                ("overwrite", false, "true"),
            ],
        )])
    );
    let whole = parse_whole(&mut DsmlToolParser::new(), &text).unwrap();
    assert_eq!(whole.normal_text(), "Checking latency.\nDone.");
    assert_eq!(
        calls(&whole),
        vec![(
            0,
            "write_file".to_owned(),
            json!({
                "path": "src/main.rs",
                "content": "\nfn main() {}\n",
                "overwrite": true,
            }),
        )]
    );

    // Every char-chunk size (including 1 char across multi-byte `｜DSML｜`) must match whole parse.
    for size in [1, 2, 3, 5, 7, 13] {
        let chunks = chunks_of(&text, size);
        let streamed = parse_chunks(
            &mut DsmlToolParser::new(),
            chunks.iter().map(String::as_str),
        )
        .unwrap();
        assert_eq!(
            streamed.normal_text(),
            whole.normal_text(),
            "text mismatch for chunk size {size}"
        );
        assert_eq!(
            calls(&streamed),
            calls(&whole),
            "calls mismatch for chunk size {size}"
        );
    }
}

#[test]
fn composes_with_think_reasoning_parser_in_streaming_mode() {
    let tools = vec![Tool::Function {
        function: Function {
            name: "get_kernel_latency".to_owned(),
            description: None,
            parameters: json!({
                "type": "object",
                "properties": {"kernel_name": {"type": "string"}},
            }),
            strict: None,
        },
    }];
    let options = Options {
        reasoning: true,
        tools: Some(tools),
    };
    let full = format!(
        "Need to query expert_up.</think>\n\n{}",
        dsml_block(&[("get_kernel_latency", &[("kernel_name", true, "expert_up")])])
    );

    let mut parser = Parser::new(options, Some(THINK), Some(ToolCallFormat::Dsml), true).unwrap();
    let mut events = Vec::new();
    for chunk in chunks_of(&full, 3) {
        events.extend(parser.push(&chunk).unwrap());
    }
    events.extend(parser.finish().unwrap());

    let mut reasoning = String::new();
    let mut tool_name = None;
    let mut args = String::new();
    for event in events {
        match event {
            Event::Reasoning(t) => reasoning.push_str(&t),
            Event::ToolCall { name } => tool_name = Some(name),
            Event::Arguments(t) => args.push_str(&t),
            Event::Content(_) => {}
        }
    }
    assert_eq!(reasoning, "Need to query expert_up.");
    assert_eq!(tool_name.as_deref(), Some("get_kernel_latency"));
    assert_eq!(
        serde_json::from_str::<Value>(&args).unwrap(),
        json!({"kernel_name": "expert_up"})
    );
}

#[test]
fn rejects_malformed_json_and_tags_and_treats_lone_opener_as_text() {
    let bad_json = dsml_block(&[("compute", &[("count", false, "not_json")])]);
    let err = parse_whole(&mut DsmlToolParser::new(), &bad_json).unwrap_err();
    assert!(is_malformed(&err), "{err}");

    let bad_attr = "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"f\">\n<｜DSML｜ parameter name=\"x\" string=\"maybe\">1</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>";
    let err = parse_whole(&mut DsmlToolParser::new(), bad_attr).unwrap_err();
    assert!(is_malformed(&err), "{err}");

    let bad_region = "<｜DSML｜ calls>\nnot a tag\n</｜DSML｜ calls>";
    let err = parse_whole(&mut DsmlToolParser::new(), bad_region).unwrap_err();
    assert!(is_malformed(&err), "{err}");

    let lone_opener = "Use <｜DSML｜ calls>";
    let out = parse_whole(&mut DsmlToolParser::new(), lone_opener).unwrap();
    assert!(out.calls().next().is_none());
    assert_eq!(out.normal_text(), lone_opener);

    let lone_with_sep = "Example:\n\n<｜DSML｜ calls>";
    let out = parse_whole(&mut DsmlToolParser::new(), lone_with_sep).unwrap();
    assert!(out.calls().next().is_none());
    assert_eq!(out.normal_text(), lone_with_sep);
}

#[test]
fn accepts_reversed_parameter_attributes_and_truncated_call_at_eof() {
    let reversed = "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"ns::run\">\n<｜DSML｜ parameter string=\"false\" name=\"n\">7</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>";
    let out = parse_whole(&mut DsmlToolParser::new(), reversed).unwrap();
    assert_eq!(
        calls(&out),
        vec![(0, "ns::run".to_owned(), json!({"n": 7}))]
    );

    let truncated = "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"write\">\n<｜DSML｜ parameter name=\"path\" string=\"true\">a.rs</｜DSML｜ parameter>\n<｜DSML｜ parameter name=\"body\" string=\"true\">partial";
    let out = parse_whole(&mut DsmlToolParser::new(), truncated).unwrap();
    assert_eq!(
        calls(&out),
        vec![(
            0,
            "write".to_owned(),
            json!({"path": "a.rs", "body": "partial"})
        )]
    );
}
