//! Qwen3.6's request processing: a conversation rendered through the checkpoint's chat
//! template, `<think>` reasoning, tool calls written as function and parameter tags, and images
//! the Qwen3-VL tower encodes standing at their `<|image_pad|>`.

use chat::{Chat, Formats, ImageMarkup, ToolCallFormat};
use qwen3_vl::ImageRules;
use uniserve::checkpoint::Checkpoint;
use uniserve::processor::{Completion, Messages, Processor, Prompt, Refusal};

/// What Qwen3.6 writes and how its prompts take images.
const FORMATS: Formats = Formats {
    reasoning: Some(chat::output::THINK),
    tool_calls: Some(ToolCallFormat::Xml),
    images: Some(ImageMarkup {
        placeholder: qwen3_vl::IMAGE_PAD,
        markup: qwen3_vl::IMAGE_MARKUP,
        function: qwen3_vl::ENCODE,
    }),
};

/// Qwen3.6's processor: chat template rendering, output parsing, and the sizing of each image
/// by the checkpoint's Qwen3-VL image processor.
pub struct Qwen36Processor {
    chat: Chat,
    /// The checkpoint's image processor; `None` for a checkpoint that states none, whose
    /// conversations take no image.
    images: Option<ImageRules>,
}

impl Processor for Qwen36Processor {
    fn open(checkpoint: &Checkpoint) -> uniserve::Result<Self> {
        let chat = Chat::open(checkpoint, FORMATS)?;
        let images = ImageRules::open(checkpoint).ok();
        Ok(Self { chat, images })
    }

    fn render(&self, messages: &Messages) -> Result<Prompt, Refusal> {
        qwen3_vl::render(&self.chat, self.images.as_ref(), messages)
    }

    fn parse(&self, completion: &Completion) -> uniserve::Result<Vec<u8>> {
        self.chat.parse(completion)
    }
}
