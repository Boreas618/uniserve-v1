//! Incremental reasoning-parser behavior across delimiter boundaries.

use super::DelimitedReasoningParser;
use crate::output::ReasoningFormat;

/// `<think>` reasoning.
const THINK: ReasoningFormat = ReasoningFormat {
    open: "<think>",
    close: "</think>",
};

/// The parser of `<think>` reasoning, starting inside reasoning when `in_reasoning`.
fn think_parser(in_reasoning: bool) -> DelimitedReasoningParser {
    DelimitedReasoningParser::new(THINK, in_reasoning)
}

#[test]
fn delimited_parser_splits_reasoning_across_chunk_boundaries() {
    let mut parser = think_parser(false);

    // A partial start delimiter is held back until the next delta completes it.
    assert!(parser.push("<thi").is_empty());
    let delta = parser.push("nk>reason</think>answer");
    assert_eq!(delta.reasoning.as_deref(), Some("reason"));
    assert_eq!(delta.content.as_deref(), Some("answer"));
}

#[test]
fn delimited_parser_flushes_partial_end_marker() {
    let mut parser = think_parser(true);

    let delta = parser.push("unfinished</thi");
    assert_eq!(delta.reasoning.as_deref(), Some("unfinished"));

    // At end of stream the incomplete delimiter is text of the current region.
    assert_eq!(parser.finish().reasoning.as_deref(), Some("</thi"));
}

#[test]
fn without_a_prompt_boundary_reasoning_waits_for_its_start() {
    let mut parser = think_parser(false);

    let delta = parser.push("reason</think>answer");
    assert_eq!(delta.reasoning, None);
    assert_eq!(delta.content.as_deref(), Some("reason</think>answer"));
}

#[test]
fn the_prompts_region_is_the_initial_output_region() {
    let mut content = think_parser(false);
    assert_eq!(content.push("answer").content.as_deref(), Some("answer"));

    let mut reasoning = think_parser(true);
    let delta = reasoning.push("reason</think>answer");
    assert_eq!(delta.reasoning.as_deref(), Some("reason"));
    assert_eq!(delta.content.as_deref(), Some("answer"));
}
