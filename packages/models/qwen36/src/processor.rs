//! Qwen3.6's request processing: a conversation rendered through the checkpoint's chat template,
//! `<think>` reasoning, tool calls written as XML function/parameter tags, and each image sized
//! by the checkpoint's Qwen-VL image processor ([`ImageRules`]).

use chat::{Chat, Formats, ImageMarkup, ToolCallFormat};
use hlse::checkpoint::Checkpoint;
use hlse::processor::{Completion, Messages, Processor, Prompt, RenderError};
use layers::vision::{ENCODE, IMAGE_MARKUP, IMAGE_PAD, ImageRules};

/// What Qwen3.6 writes and how its prompts take images.
const FORMATS: Formats = Formats {
    reasoning: Some(chat::output::THINK),
    tool_calls: Some(ToolCallFormat::Xml),
    images: Some(ImageMarkup {
        placeholder: IMAGE_PAD,
        markup: IMAGE_MARKUP,
        function: ENCODE,
    }),
};

/// Qwen3.6's processor: Hugging Face chat template rendering with Qwen-VL image sizing.
pub struct Qwen36Processor {
    chat: Chat,
    images: Option<ImageRules>,
}

impl Processor for Qwen36Processor {
    /// # Errors
    ///
    /// A chat template the chat renderer refuses, or a malformed image processor config
    /// ([`ImageRules::open`]).
    fn open(checkpoint: &Checkpoint) -> hlse::Result<Self> {
        let chat = Chat::open(checkpoint, FORMATS)?;
        let images = ImageRules::open(checkpoint)?;
        Ok(Self { chat, images })
    }

    fn render(&self, messages: &Messages) -> Result<Prompt, RenderError> {
        self.chat.render_with(messages, |inputs| {
            let images = self.images.as_ref().ok_or_else(|| {
                RenderError::of("messages", "unsupported multimodal content: image_url")
            })?;
            images.size(inputs)
        })
    }

    fn parse(&self, completion: &Completion) -> hlse::Result<Vec<u8>> {
        self.chat.parse(completion)
    }

    fn delimiters(&self) -> Vec<String> {
        self.chat.delimiters()
    }
}

#[cfg(test)]
mod tests {
    use hlse::{Error, Result as SdkResult};

    use super::*;

    /// The released image processor config.
    const IMAGE_CONFIG: &str = r#"{"patch_size": 16, "temporal_patch_size": 2, "merge_size": 2,
        "image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5],
        "size": {"shortest_edge": 65536, "longest_edge": 16777216}}"#;

    /// A ChatML template writing Qwen's image markup for an image part.
    const TEMPLATE: &str = concat!(
        "{% for message in messages %}<|im_start|>{{ message.role }}\n",
        "{% for part in message.content %}{% if part.type == 'image' %}",
        "<|vision_start|><|image_pad|><|vision_end|>{% else %}{{ part.text }}{% endif %}",
        "{% endfor %}<|im_end|>\n{% endfor %}<|im_start|>assistant\n",
    );

    /// Media probe standing in for the engine's: reads `width:height` payloads and refuses others.
    struct Probe;

    impl hlse::objects::Media for Probe {
        fn decode_image(&self, _bytes: &[u8]) -> SdkResult<(u32, u32, Vec<u8>)> {
            Err(Error::new("a processor probes images, it decodes none"))
        }

        fn probe(&self, kind: &str, bytes: &[u8]) -> SdkResult<Vec<u8>> {
            let text = std::str::from_utf8(bytes).map_err(|error| Error::new(error.to_string()))?;
            let (width, height) = text
                .split_once(':')
                .ok_or_else(|| Error::new("an unknown image format"))?;
            let side = |side: &str| {
                side.parse::<u32>()
                    .map_err(|error| Error::new(error.to_string()))
            };
            assert_eq!(kind, "image");
            let (w, h) = (side(width)?, side(height)?);
            Ok(format!(r#"{{"kind":"image","width":{w},"height":{h}}}"#).into_bytes())
        }

        fn resize_image(
            &self,
            _rgb: &[u8],
            _src: (u32, u32),
            _resized: (u32, u32),
            _crop: (u32, u32, u32, u32),
        ) -> SdkResult<Vec<u8>> {
            Err(Error::new("a processor resizes no image"))
        }

        fn decode_video(
            &self,
            _bytes: &[u8],
            _fps: u32,
            _width: u32,
            _height: u32,
            _start_frame: u32,
            _frames: u32,
        ) -> SdkResult<Vec<u8>> {
            Err(Error::new("a processor decodes no video"))
        }

        fn decode_audio(
            &self,
            _bytes: &[u8],
            _native_rate: u32,
            _target_rate: u32,
            _start_sample: u64,
            _source_samples: u64,
            _samples: u64,
        ) -> SdkResult<Vec<u8>> {
            Err(Error::new("a processor decodes no audio"))
        }

        fn encode_video(
            &self,
            _rgb: &[u8],
            _width: u32,
            _height: u32,
            _frames: u32,
            _fps: u32,
        ) -> SdkResult<Vec<u8>> {
            Err(Error::new("a processor encodes no video"))
        }

        fn encode_audio(&self, _pcm: &[u8], _sample_rate: u32) -> SdkResult<Vec<u8>> {
            Err(Error::new("a processor encodes no audio"))
        }

        fn mux_mp4(
            &self,
            _units: &[Vec<u8>],
            _audio: &[u8],
            _frame_rate: u32,
            _audio_rate: u32,
        ) -> SdkResult<Vec<u8>> {
            Err(Error::new("a processor muxes nothing"))
        }
    }

    struct Files {
        image: Option<&'static str>,
    }

    impl hlse::objects::Checkpoint for Files {
        fn file(&self, name: &str) -> SdkResult<Vec<u8>> {
            match (name, self.image) {
                ("chat_template.jinja", _) => Ok(TEMPLATE.as_bytes().to_vec()),
                ("preprocessor_config.json", Some(image)) => Ok(image.as_bytes().to_vec()),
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

    struct Lent(Files);

    impl hlse::base::test_objects::Dispatcher for Lent {
        fn call(
            &mut self,
            handle: u32,
            interface: &str,
            method: u32,
            input: &[u8],
        ) -> SdkResult<Vec<u8>> {
            use hlse::interface::Interface;
            use hlse::objects::{Checkpoint, Media};

            match interface {
                "Checkpoint" => {
                    assert_eq!(handle, 7);
                    <dyn Checkpoint as Interface>::dispatch(&mut self.0, method, input)
                }
                _ => {
                    assert_eq!(interface, "Media");
                    let mut probe: Box<dyn Media> = Box::new(Probe);
                    <dyn Media as Interface>::dispatch(&mut *probe, method, input)
                }
            }
        }

        fn startup(&mut self, interface: &str) -> SdkResult<u32> {
            assert_eq!(interface, "Media");
            Ok(1)
        }
    }

    fn conversation(parts: &[(&str, &str)]) -> Messages {
        let items: Vec<String> = parts
            .iter()
            .map(|(kind, value)| match *kind {
                "image" => format!(
                    r#"{{"type":"image_url","image_url":{{"url":"data:image/png;base64,{value}"}}}}"#
                ),
                _ => format!(r#"{{"type":"text","text":"{value}"}}"#),
            })
            .collect();
        let json = format!(
            r#"{{"messages":[{{"role":"user","content":[{}]}}]}}"#,
            items.join(",")
        );
        Messages::new(json.into_bytes())
    }

    fn processed(
        image: Option<&'static str>,
        messages: &Messages,
    ) -> SdkResult<Result<Prompt, RenderError>> {
        let (_, processed) =
            hlse::base::test_objects::scope(Box::new(Lent(Files { image })), || {
                hlse::checkpoint::lend_checkpoint(7, |checkpoint| {
                    let processor = Qwen36Processor::open(checkpoint)?;
                    Ok(processor.render(messages))
                })
            });
        processed
    }

    #[test]
    fn render_states_each_image_at_its_placeholder_sized_from_its_probed_dimensions() {
        let messages = conversation(&[
            ("image", "NjcyOjQ0OA=="),
            ("text", "and"),
            ("image", "MTAwOjIwMA=="),
            ("text", "what differs?"),
        ]);
        let prompt = processed(Some(IMAGE_CONFIG), &messages)
            .expect("a processor")
            .expect("two probed images");

        assert_eq!(
            prompt.pieces,
            [hlse::processor::PromptItem::Markup(format!(
                "<|im_start|>user\n{IMAGE_MARKUP}and{IMAGE_MARKUP}what differs?<|im_end|>\n<|im_start|>assistant"
            ))]
        );
        let sized: Vec<_> = prompt
            .inputs
            .iter()
            .map(|input| {
                (
                    (input.function.as_str(), input.placeholder.as_str()),
                    input.bytes.as_slice(),
                    input.tokens,
                    input.positions,
                )
            })
            .collect();
        let input = (ENCODE, IMAGE_PAD);
        assert_eq!(
            sized,
            vec![
                (input, &b"672:448"[..], 21 * 14, 21),
                (input, &b"100:200"[..], 12 * 6, 12),
            ]
        );

        for refused in ["YSBKUEVH", "MjAxOjE="] {
            let messages = conversation(&[("image", refused), ("text", "what is it?")]);
            let refusal = processed(Some(IMAGE_CONFIG), &messages)
                .expect("a processor")
                .unwrap_err();
            assert_eq!(refusal.param.as_deref(), Some("messages"), "{refusal}");
        }
    }

    #[test]
    fn a_malformed_image_processor_config_is_reported_and_an_absent_one_takes_no_image() {
        let image = conversation(&[("image", "NjcyOjQ0OA=="), ("text", "what is it?")]);

        let malformed = processed(Some(r#"{"patch_size": "sixteen"}"#), &image);
        let error = malformed.expect_err("a malformed image processor config");
        assert!(
            error.to_string().contains("preprocessor_config.json"),
            "{error}"
        );

        let absent = processed(None, &image).expect("a processor");
        assert!(
            matches!(&absent, Err(refusal) if refusal.param.as_deref() == Some("messages")),
            "{absent:?}"
        );
    }
}
