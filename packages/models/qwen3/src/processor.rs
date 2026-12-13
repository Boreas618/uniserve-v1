//! Qwen3's request processing: a conversation rendered through the checkpoint's chat template,
//! `<think>` reasoning, and tool calls written as one JSON object each.

use chat::{ChatFormat, ChatProcessor, Formats, ToolCallFormat};

/// Format configuration for Qwen3: `<think>` reasoning, JSON tool calls, text-only prompts.
pub struct Qwen3Format;

impl ChatFormat for Qwen3Format {
    const FORMATS: Formats = Formats {
        reasoning: Some(chat::output::THINK),
        tool_calls: Some(ToolCallFormat::Json),
        images: None,
    };
}

/// Qwen3's processor.
pub type Qwen3Processor = ChatProcessor<Qwen3Format>;
