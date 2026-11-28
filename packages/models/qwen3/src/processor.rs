//! Qwen3's request processing: a conversation rendered through the checkpoint's chat template,
//! `<think>` reasoning, and tool calls written as one JSON object each.

use chat::{Chat, Formats, ToolCallFormat};
use evoserve::checkpoint::Checkpoint;
use evoserve::processor::{Completion, Messages, Processor, Prompt, Refusal};

/// What Qwen3 writes; its prompts take no images.
const FORMATS: Formats = Formats {
    reasoning: Some(chat::output::THINK),
    tool_calls: Some(ToolCallFormat::Json),
    images: None,
};

/// Qwen3's processor.
pub struct Qwen3Processor(Chat);

impl Processor for Qwen3Processor {
    fn open(checkpoint: &Checkpoint) -> evoserve::Result<Self> {
        Chat::open(checkpoint, FORMATS).map(Self)
    }

    fn render(&self, messages: &Messages) -> Result<Prompt, Refusal> {
        self.0.render(messages)
    }

    fn parse(&self, completion: &Completion) -> evoserve::Result<Vec<u8>> {
        self.0.parse(completion)
    }

    fn delimiters(&self) -> Vec<String> {
        self.0.delimiters()
    }
}
