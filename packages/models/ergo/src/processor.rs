//! Ergo's request processing: a conversation encoded as its reference serving encodes it
//! (`crate::encoding`: `Label<ctrl0>…<ctrl100>` turns, each text tokenized on its own and each
//! control piece appended by its identifier), reasoning between `<ctrl1>` and `<ctrl2>`, which
//! every assistant turn opens, and tool calls written as one JSON object each between `<ctrl3>`
//! and `<ctrl4>`.

use chat::{Formats, ToolCallFormat};
use evoserve::checkpoint::Checkpoint;
use evoserve::processor::{Completion, Messages, Processor, Prompt, Refusal};

use crate::encoding;

/// What Ergo writes; its prompts take no images.
const FORMATS: Formats = Formats {
    reasoning: Some(chat::output::CONTROL),
    tool_calls: Some(ToolCallFormat::ControlJson),
    images: None,
};

/// Ergo's processor. Its encoding is the protocol's own, so it reads none of the checkpoint's
/// files: the base tokenizes its pieces with the checkpoint's tokenizer.
pub struct ErgoProcessor;

impl Processor for ErgoProcessor {
    fn open(_checkpoint: &Checkpoint) -> evoserve::Result<Self> {
        Ok(Self)
    }

    fn render(&self, messages: &Messages) -> Result<Prompt, Refusal> {
        encoding::encode(messages)
    }

    fn parse(&self, completion: &Completion) -> evoserve::Result<Vec<u8>> {
        chat::parse(&FORMATS, completion)
    }

    /// The control pieces `<ctrl1>`…`<ctrl4>`: special tokens of Ergo's tokenizer, which the
    /// base keeps in the completion for the parse even when the request skips special tokens.
    fn delimiters(&self) -> Vec<String> {
        FORMATS.delimiters()
    }
}
