//! Qwen3.8 Flash Next's request processing: a conversation rendered through the checkpoint's
//! chat template, `<think>` reasoning, and tool calls written as XML function/parameter tags.
//! The model computes text alone and refuses conversations carrying images.

use chat::{ChatFormat, ChatProcessor, Formats, ToolCallFormat};

/// Format configuration for Qwen4-Exp: `<think>` reasoning, XML tool calls, text-only prompts.
pub struct Qwen4ExpFormat;

impl ChatFormat for Qwen4ExpFormat {
    const FORMATS: Formats = Formats {
        reasoning: Some(chat::output::THINK),
        tool_calls: Some(ToolCallFormat::Xml),
        images: None,
    };
}

/// Qwen4-Exp's text-only processor.
pub type Qwen4ExpProcessor = ChatProcessor<Qwen4ExpFormat>;

#[cfg(test)]
mod tests {
    use hlse::processor::{Messages, Processor};
    use hlse::{Error, Result as SdkResult};

    use super::*;

    const TEMPLATE: &str = concat!(
        "{% for message in messages %}<|im_start|>{{ message.role }}\n",
        "{% for part in message.content %}{% if part.type == 'image' %}",
        "<|vision_start|><|image_pad|><|vision_end|>{% else %}{{ part.text }}{% endif %}",
        "{% endfor %}<|im_end|>\n{% endfor %}<|im_start|>assistant\n",
    );

    const IMAGE_CONFIG: &str = r#"{"patch_size": 16, "temporal_patch_size": 2, "merge_size": 2,
        "image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5],
        "size": {"shortest_edge": 65536, "longest_edge": 16777216}}"#;

    struct Files;

    impl hlse::objects::Checkpoint for Files {
        fn file(&self, name: &str) -> SdkResult<Vec<u8>> {
            match name {
                "chat_template.jinja" => Ok(TEMPLATE.as_bytes().to_vec()),
                "preprocessor_config.json" => Ok(IMAGE_CONFIG.as_bytes().to_vec()),
                _ => Err(Error::new(format!("reading {name}: no such file"))),
            }
        }

        fn format(&self) -> String {
            "safetensors".to_owned()
        }

        fn chat(&self) -> SdkResult<hlse::processor::ChatOptions> {
            Ok(hlse::processor::ChatOptions::default())
        }
    }

    struct Dispatcher;

    impl hlse::base::test_objects::Dispatcher for Dispatcher {
        fn call(
            &mut self,
            handle: u32,
            interface: &str,
            method: u32,
            input: &[u8],
        ) -> SdkResult<Vec<u8>> {
            use hlse::interface::Interface;
            use hlse::objects::Checkpoint;

            assert_eq!(interface, "Checkpoint");
            assert_eq!(handle, 7);
            let mut files = Files;
            <dyn Checkpoint as Interface>::dispatch(&mut files, method, input)
        }

        fn startup(&mut self, _interface: &str) -> SdkResult<u32> {
            Ok(1)
        }
    }

    #[test]
    fn refuses_images_even_when_checkpoint_holds_image_processor_config() {
        let image = Messages::new(
            br#"{"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"data:image/png;base64,NjcyOjQ0OA=="}},{"type":"text","text":"what is it?"}]}]}"#
                .to_vec(),
        );
        let text = Messages::new(
            br#"{"messages":[{"role":"user","content":[{"type":"text","text":"what is it?"}]}]}"#
                .to_vec(),
        );

        let (_, (refused, accepted)) =
            hlse::base::test_objects::scope(Box::new(Dispatcher), || {
                hlse::checkpoint::lend_checkpoint(7, |checkpoint| {
                    let processor = Qwen4ExpProcessor::open(checkpoint)?;
                    SdkResult::Ok((processor.render(&image), processor.render(&text)))
                })
                .expect("a processor")
            });

        assert!(
            matches!(&refused, Err(refusal) if refusal.message.contains("image")),
            "{refused:?}"
        );
        let prompt = accepted.expect("a text conversation");
        assert!(prompt.inputs.is_empty());
    }
}
