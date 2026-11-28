//! Ergo's request processing: a conversation rendered through the checkpoint's chat template
//! (`Label<ctrl0>…<ctrl100>` turns), reasoning between `<ctrl1>` and `<ctrl2>`, which every
//! assistant turn opens, and tool calls written as one JSON object each between `<ctrl3>` and
//! `<ctrl4>`.

use chat::{Chat, Formats, ToolCallFormat};
use evoserve::checkpoint::Checkpoint;
use evoserve::processor::{Completion, Messages, Processor, Prompt, Refusal};

/// What Ergo writes; its prompts take no images.
const FORMATS: Formats = Formats {
    reasoning: Some(chat::output::CONTROL),
    tool_calls: Some(ToolCallFormat::ControlJson),
    images: None,
};

/// Ergo's processor.
pub struct ErgoProcessor(Chat);

impl Processor for ErgoProcessor {
    fn open(checkpoint: &Checkpoint) -> evoserve::Result<Self> {
        Chat::open(checkpoint, FORMATS).map(Self)
    }

    fn render(&self, messages: &Messages) -> Result<Prompt, Refusal> {
        self.0.render(messages)
    }

    fn parse(&self, completion: &Completion) -> evoserve::Result<Vec<u8>> {
        self.0.parse(completion)
    }

    /// The control pieces `<ctrl1>`…`<ctrl4>`: special tokens of Ergo's tokenizer, which the
    /// base keeps in the completion for the parse even when the request skips special tokens.
    fn delimiters(&self) -> Vec<String> {
        self.0.delimiters()
    }
}
