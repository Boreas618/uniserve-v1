//! Qwen3.6's request processing: a conversation rendered through the checkpoint's chat
//! template, `<think>` reasoning, tool calls written as function and parameter tags, and images
//! the Qwen3-VL tower encodes standing at their `<|image_pad|>`.

use chat::{Chat, Formats, ImageMarkup, ToolCallFormat};
use qwen3_vl::ImageRules;
use uniserve::checkpoint::Checkpoint;
use uniserve::processor::{Completion, Messages, Processor, Prompt, Refusal};
use uniserve::tensor::DType;

use crate::config::Config;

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

/// Qwen3.6's processor: chat template rendering, output parsing, and Qwen3-VL image preparation.
pub struct Qwen36Processor {
    chat: Chat,
    images: Option<ImageRules>,
    dtype: DType,
}

impl Processor for Qwen36Processor {
    fn open(checkpoint: &Checkpoint) -> uniserve::Result<Self> {
        let chat = Chat::open(checkpoint, FORMATS)?;
        let images = ImageRules::open(checkpoint).ok();
        let dtype = checkpoint
            .config::<Config>()
            .map(|cfg| cfg.text_config.dtype())
            .unwrap_or(DType::Bf16);
        Ok(Self {
            chat,
            images,
            dtype,
        })
    }

    fn render(&self, messages: &Messages) -> Result<Prompt, Refusal> {
        let mut prompt = self.chat.render(messages)?;
        if !prompt.inputs.is_empty() {
            let images = self.images.as_ref().ok_or_else(|| {
                Refusal::of("messages", "unsupported multimodal content: image_url")
            })?;
            for input in &mut prompt.inputs {
                let (block, payload) = images
                    .encode_input_image(&input.bytes, self.dtype)
                    .map_err(|err| Refusal::of("messages", err.to_string()))?;
                input.tokens = block.tokens;
                input.positions = block.positions;
                input.bytes = payload;
            }
        }
        Ok(prompt)
    }

    fn parse(&self, completion: &Completion) -> uniserve::Result<Vec<u8>> {
        self.chat.parse(completion)
    }
}
