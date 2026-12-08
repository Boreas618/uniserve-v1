//! Qwen-VL chat processor composition (`QwenProcessor`, `Modalities`, `render`) bridging
//! [`chat::Chat`] with the shared vision tower and image rules in [`layers::vision`].
//!
//! All vision tower, M-RoPE, and image/video sizing implementations live in [`layers::vision`].

use hlse::Result as SdkResult;
use hlse::checkpoint::Checkpoint;
use hlse::processor::Refusal;
use layers::vision::{ENCODE, IMAGE_MARKUP, IMAGE_PAD, ImageRules};

/// Renders a conversation as a Qwen-VL model's processor does: the chat template's text, with
/// one [`IMAGE_PAD`] where each image stands, and each image an input of the model's `encode`
/// holding the client's bytes, sized from its probed dimensions ([`ImageRules::size`]). Without
/// image rules (`images` `None`: a model that encodes no image, or a checkpoint that states no
/// image processor) a conversation with an image is refused.
///
/// # Errors
///
/// A conversation `chat` refuses, and an image the rules refuse.
pub fn render(
    chat: &chat::Chat,
    images: Option<&ImageRules>,
    messages: &hlse::processor::Messages,
) -> Result<hlse::processor::Prompt, Refusal> {
    let mut prompt = chat.render(messages)?;
    if !prompt.inputs.is_empty() {
        let images = images
            .ok_or_else(|| Refusal::of("messages", "unsupported multimodal content: image_url"))?;
        images.size(&mut prompt.inputs)?;
    }
    Ok(prompt)
}

/// The inputs besides text a Qwen chat model's numerical implementation computes, which its
/// request processing accepts ([`QwenProcessor`]). A model states what it implements: it
/// accepts images only when it has an image context its `encode` ([`layers::vision::ENCODE`])
/// writes and its forward places ([`layers::vision::place`]).
pub trait Modalities {
    /// Whether the model encodes images.
    const IMAGES: bool;
}

/// The request processing of a Qwen chat model `M`: a conversation rendered through the
/// checkpoint's chat template, `<think>` reasoning, tool calls written as function and parameter
/// tags, and, when `M` encodes images ([`Modalities::IMAGES`]), each image standing at its
/// [`IMAGE_PAD`], sized by the checkpoint's Qwen-VL image processor. A model that encodes no
/// image refuses a conversation with one, whatever image processor files its checkpoint holds.
pub struct QwenProcessor<M> {
    chat: chat::Chat,
    /// The checkpoint's image rules: `None` for a model that encodes no image or a checkpoint
    /// that states no image processor.
    images: Option<ImageRules>,
    model: std::marker::PhantomData<fn() -> M>,
}

impl<M: Modalities + 'static> hlse::processor::Processor for QwenProcessor<M> {
    /// # Errors
    ///
    /// A chat template the chat renderer refuses, and for a model that encodes images, a
    /// malformed image processor config ([`ImageRules::open`]).
    fn open(checkpoint: &Checkpoint) -> SdkResult<Self> {
        let images = M::IMAGES.then_some(chat::ImageMarkup {
            placeholder: IMAGE_PAD,
            markup: IMAGE_MARKUP,
            function: ENCODE,
        });
        let formats = chat::Formats {
            reasoning: Some(chat::output::THINK),
            tool_calls: Some(chat::ToolCallFormat::Xml),
            images,
        };

        let chat = chat::Chat::open(checkpoint, formats)?;
        let images = if M::IMAGES {
            ImageRules::open(checkpoint)?
        } else {
            None
        };

        Ok(Self {
            chat,
            images,
            model: std::marker::PhantomData,
        })
    }

    fn render(
        &self,
        messages: &hlse::processor::Messages,
    ) -> Result<hlse::processor::Prompt, Refusal> {
        render(&self.chat, self.images.as_ref(), messages)
    }

    fn parse(&self, completion: &hlse::processor::Completion) -> SdkResult<Vec<u8>> {
        self.chat.parse(completion)
    }

    fn delimiters(&self) -> Vec<String> {
        self.chat.delimiters()
    }
}

#[cfg(test)]
mod tests {
    use hlse::Error;

    use super::*;

    /// The released processor bound with the normalization the release states.
    fn rules() -> ImageRules {
        ImageRules::parse(
            r#"{"patch_size": 16, "temporal_patch_size": 2, "merge_size": 2,
                "image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5],
                "size": {"shortest_edge": 65536, "longest_edge": 16777216}}"#,
            r#"{"patch_size": 16, "temporal_patch_size": 2, "merge_size": 2,
                "size": {"shortest_edge": 4096, "longest_edge": 25165824}}"#,
        )
        .expect("the released processor")
    }

    /// The base's media backend, standing in for the engine's, which probes a client's image:
    /// it states the size of the image whose bytes are `width:height`, and refuses any other.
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
            Ok(serde_json::to_vec(&serde_json::json!({
                "kind": "image", "width": side(width)?, "height": side(height)?,
            }))?)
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

    /// Serves the base's `Media` object to a package's call on the test thread.
    struct Media;

    impl hlse::base::test_objects::Dispatcher for Media {
        fn call(
            &mut self,
            _handle: u32,
            interface: &str,
            method: u32,
            input: &[u8],
        ) -> SdkResult<Vec<u8>> {
            use hlse::interface::Interface;
            assert_eq!(interface, "Media");
            let mut probe: Box<dyn hlse::objects::Media> = Box::new(Probe);
            <dyn hlse::objects::Media as Interface>::dispatch(&mut *probe, method, input)
        }

        fn startup(&mut self, interface: &str) -> SdkResult<u32> {
            assert_eq!(interface, "Media");
            Ok(1)
        }
    }

    /// A ChatML template writing Qwen's image markup for an image part.
    const TEMPLATE: &str = concat!(
        "{% for message in messages %}<|im_start|>{{ message.role }}\n",
        "{% for part in message.content %}{% if part.type == 'image' %}",
        "<|vision_start|><|image_pad|><|vision_end|>{% else %}{{ part.text }}{% endif %}",
        "{% endfor %}<|im_end|>\n{% endfor %}<|im_start|>assistant\n",
    );

    /// The chat processor of a Qwen-VL model over [`TEMPLATE`].
    fn chat() -> chat::Chat {
        let formats = chat::Formats {
            reasoning: None,
            tool_calls: None,
            images: Some(chat::ImageMarkup {
                placeholder: IMAGE_PAD,
                markup: IMAGE_MARKUP,
                function: ENCODE,
            }),
        };
        chat::Chat::new(
            formats,
            Some(TEMPLATE.to_owned()),
            None,
            hlse::processor::ChatOptions::default(),
        )
        .expect("a template")
    }

    /// A user message of `parts`, each an image of the base64 `bytes` or a text.
    fn conversation(parts: &[(&str, &str)]) -> hlse::processor::Messages {
        let content: Vec<serde_json::Value> = parts
            .iter()
            .map(|(kind, value)| match *kind {
                "image" => serde_json::json!({"type": "image_url",
                    "image_url": {"url": format!("data:image/png;base64,{value}")}}),
                _ => serde_json::json!({"type": "text", "text": value}),
            })
            .collect();
        let messages = serde_json::json!({"messages": [{"role": "user", "content": content}]});
        hlse::processor::Messages::new(messages.to_string().into_bytes())
    }

    /// `messages` rendered with the base's media object on the test thread.
    fn rendered(
        images: Option<&ImageRules>,
        messages: &hlse::processor::Messages,
    ) -> Result<hlse::processor::Prompt, Refusal> {
        let chat = chat();
        let (_, prompt) =
            hlse::base::test_objects::scope(Box::new(Media), || render(&chat, images, messages));
        prompt
    }

    /// The prompt's text holds one image pad where each image stands, and each image is an
    /// input of `encode` holding the client's bytes, taking the rows of the grid its probed size
    /// resizes to and skipping its larger merged side. An image the base cannot probe, one of an
    /// aspect beyond 200:1, and any image of a checkpoint that states no image processor are
    /// refused as the request's `messages`.
    #[test]
    fn render_states_each_image_at_its_placeholder_sized_from_its_probed_dimensions() {
        let rules = rules();
        // "672:448" is a 672 x 448 image: 42 x 28 patches, 21 x 14 merged rows, the longer side
        // 21. "100:200" (width by height) falls under the 64Ki budget and grows to 24 x 12
        // patches: 12 x 6 merged rows, the longer side 12.
        let messages = conversation(&[
            ("image", "NjcyOjQ0OA=="),
            ("text", "and"),
            ("image", "MTAwOjIwMA=="),
            ("text", "what differs?"),
        ]);
        let prompt = rendered(Some(&rules), &messages).expect("two probed images");

        let markup = IMAGE_MARKUP;
        assert_eq!(
            prompt.pieces,
            // The template's text, one piece; its last newline is dropped, as Jinja drops it by
            // default.
            [hlse::processor::Piece::Markup(format!(
                "<|im_start|>user\n{markup}and{markup}what differs?<|im_end|>\n<|im_start|>assistant"
            ))]
        );
        let sized: Vec<_> = prompt
            .inputs
            .iter()
            .map(|input| {
                let fields = (input.function.as_str(), input.placeholder.as_str());
                (
                    fields,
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
                (input, &b"100:200"[..], 12 * 6, 12)
            ]
        );

        for refused in ["YSBKUEVH", "MjAxOjE="] {
            let messages = conversation(&[("image", refused), ("text", "what is it?")]);
            let refusal = rendered(Some(&rules), &messages).unwrap_err();
            assert_eq!(refusal.param.as_deref(), Some("messages"), "{refusal}");
        }
        let refusal = rendered(None, &messages).unwrap_err();
        assert_eq!(refusal.param.as_deref(), Some("messages"));
    }

    /// A checkpoint of [`TEMPLATE`] and the image processor config `image`, when one is given,
    /// whose files the base reads as a deployment's checkpoint directory.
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

    /// Serves a processor's calls on the test thread: the checkpoint [`Files`] lent as handle
    /// 7, and the media probe.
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
            use hlse::objects::Checkpoint;

            match interface {
                "Checkpoint" => {
                    assert_eq!(handle, 7);
                    <dyn Checkpoint as Interface>::dispatch(&mut self.0, method, input)
                }
                _ => Media.call(handle, interface, method, input),
            }
        }

        fn startup(&mut self, interface: &str) -> SdkResult<u32> {
            Media.startup(interface)
        }
    }

    /// A model that encodes images.
    struct Images;

    impl Modalities for Images {
        const IMAGES: bool = true;
    }

    /// A model that computes text alone.
    struct Text;

    impl Modalities for Text {
        const IMAGES: bool = false;
    }

    /// The released image processor config, as [`rules`] parses it.
    const IMAGE_CONFIG: &str = r#"{"patch_size": 16, "temporal_patch_size": 2, "merge_size": 2,
        "image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5],
        "size": {"shortest_edge": 65536, "longest_edge": 16777216}}"#;

    /// `QwenProcessor<M>` opened over a checkpoint of the image processor config `image`, and
    /// what it renders of `messages`.
    fn processed<M: Modalities + 'static>(
        image: Option<&'static str>,
        messages: &hlse::processor::Messages,
    ) -> SdkResult<Result<hlse::processor::Prompt, Refusal>> {
        use hlse::processor::Processor;

        let (_, processed) =
            hlse::base::test_objects::scope(Box::new(Lent(Files { image })), || {
                hlse::checkpoint::lend_checkpoint(7, |checkpoint| {
                    let processor = QwenProcessor::<M>::open(checkpoint)?;
                    Ok(processor.render(messages))
                })
            });
        processed
    }

    /// A model that encodes images takes each image of a conversation as an input of its
    /// `encode`, by the checkpoint's image processor; a model that computes text alone refuses
    /// a conversation with an image even when its checkpoint holds an image processor, and
    /// renders a text conversation.
    #[test]
    fn a_processor_accepts_images_only_for_a_model_that_encodes_them() {
        let image = conversation(&[("image", "NjcyOjQ0OA=="), ("text", "what is it?")]);
        let text = conversation(&[("text", "what is it?")]);

        let prompt = processed::<Images>(Some(IMAGE_CONFIG), &image)
            .expect("a processor")
            .expect("an image of a model that encodes images");
        let functions: Vec<&str> = prompt.inputs.iter().map(|input| &*input.function).collect();
        assert_eq!(functions, [ENCODE]);

        let refused = processed::<Text>(Some(IMAGE_CONFIG), &image).expect("a processor");
        assert!(
            matches!(&refused, Err(refusal) if refusal.message.contains("image")),
            "{refused:?}"
        );
        let prompt = processed::<Text>(Some(IMAGE_CONFIG), &text)
            .expect("a processor")
            .expect("a text conversation");
        assert!(prompt.inputs.is_empty());
    }

    /// A checkpoint whose image processor config is malformed fails the processor's open with
    /// the config's error; one that holds no image processor config opens a processor that
    /// refuses images.
    #[test]
    fn a_malformed_image_processor_config_is_reported_and_an_absent_one_takes_no_image() {
        let image = conversation(&[("image", "NjcyOjQ0OA=="), ("text", "what is it?")]);

        let malformed = processed::<Images>(Some(r#"{"patch_size": "sixteen"}"#), &image);
        let error = malformed.expect_err("a malformed image processor config");
        assert!(
            error.to_string().contains("preprocessor_config.json"),
            "{error}"
        );

        let absent = processed::<Images>(None, &image).expect("a processor");
        assert!(
            matches!(&absent, Err(refusal) if refusal.param.as_deref() == Some("messages")),
            "{absent:?}"
        );
    }
}
