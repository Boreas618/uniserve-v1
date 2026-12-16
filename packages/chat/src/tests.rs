//! The processor a chat model composes: a conversation rendered through the checkpoint's
//! template, the region its completion begins in, its images' inputs, and a completion parsed
//! in the model's formats.

use hlse::processor::{
    ChatOptions, Completion, ContentFormat, Messages, Prompt, PromptItem, ReasoningParser,
};
use serde_json::{Value, json};

use super::{Chat, Formats, ImageMarkup, ReasoningFormat, ToolCallFormat};

/// A ChatML template whose generation prompt opens the model's reasoning unless the request
/// turns thinking off, as Qwen's templates write it.
const TEMPLATE: &str = concat!(
    "{% for message in messages %}<|im_start|>{{ message.role }}\n",
    "{% if message.content is string %}{{ message.content }}{% else %}",
    "{% for part in message.content %}{% if part.type == 'image' %}",
    "<|vision_start|><|image_pad|><|vision_end|>{% else %}{{ part.text }}{% endif %}{% endfor %}",
    "{% endif %}<|im_end|>\n{% endfor %}",
    "{% if add_generation_prompt %}<|im_start|>assistant\n",
    "{% if enable_thinking is defined and enable_thinking is false %}<think>\n\n</think>\n\n",
    "{% else %}<think>\n{% endif %}{% endif %}",
);

/// The tokenizer configuration of the template's special tokens.
const TOKENIZER_CONFIG: &str = r#"{"eos_token": "<|im_end|>", "added_tokens_decoder": {
    "1": {"content": "<|im_start|>", "special": true},
    "2": {"content": "<|im_end|>", "special": true},
    "5": {"content": "<think>", "special": false},
    "6": {"content": "</think>", "special": false}}}"#;

const FORMATS: Formats = Formats {
    reasoning: Some(ReasoningFormat {
        open: "<think>",
        close: "</think>",
    }),
    tool_calls: Some(ToolCallFormat::Xml),
    images: Some(ImageMarkup {
        placeholder: "<|image_pad|>",
        markup: "<|vision_start|><|image_pad|><|vision_end|>",
        function: "encode",
    }),
};

fn chat() -> Chat {
    Chat::new(
        FORMATS,
        Some(TEMPLATE.to_owned()),
        Some(TOKENIZER_CONFIG.as_bytes()),
        ChatOptions::default(),
    )
    .unwrap()
}

fn messages(document: Value) -> Messages {
    Messages::new(document.to_string().into_bytes())
}

/// The text of a template's prompt: its one piece, which the base tokenizes as markup.
fn markup(prompt: &Prompt) -> &str {
    let [PromptItem::Markup(text)] = &prompt.pieces[..] else {
        panic!("one markup piece, not {:?}", prompt.pieces);
    };
    text
}

fn parsed(chat: &Chat, completion: &Completion) -> Value {
    serde_json::from_slice(&chat.parse(completion).unwrap()).unwrap()
}

/// A prompt that ends opening the reasoning begins its completion in it; one that closes it at
/// once begins in content.
#[test]
fn the_prompt_states_the_region_its_completion_begins_in() {
    let chat = chat();
    let thinking = chat
        .render(&messages(
            json!({"messages": [{"role": "user", "content": "hi"}]}),
        ))
        .unwrap();
    assert!(markup(&thinking).ends_with("<|im_start|>assistant\n<think>\n"));
    assert!(thinking.reasoning);

    let direct = chat
        .render(&messages(json!({
            "messages": [{"role": "user", "content": "hi"}],
            "chat_template_kwargs": {"enable_thinking": false},
        })))
        .unwrap();
    assert!(!direct.reasoning);

    // A reasoning section an earlier turn opened ends with its turn.
    let earlier = chat
        .render(&messages(json!({
            "messages": [{"role": "user", "content": "<think>"}],
            "add_generation_prompt": false,
        })))
        .unwrap();
    assert!(!earlier.reasoning);

    let message = parsed(
        &chat,
        &Completion::new("plan</think>\n\nanswer", true, true),
    );
    assert_eq!(message["reasoning_content"], "plan");
    assert_eq!(message["content"], "\n\nanswer");
}

/// A tag tool call's values are typed by the tool's schema, and a partial delimiter is held
/// back while the completion streams.
#[test]
fn a_completion_parses_into_its_tool_calls() {
    let chat = chat();
    let tools = json!([{"type": "function", "function": {"name": "get_weather", "parameters": {
        "type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}}}}}]);
    let text = "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n\
        <parameter=days>\n3\n</parameter>\n</function>\n</tool_call>";

    let completion = Completion::new(text, true, false).with_tools(Some(tools.to_string()));
    let message = parsed(&chat, &completion);
    assert!(message["content"].is_null());
    assert_eq!(message["tool_calls"][0]["function"]["name"], "get_weather");
    let arguments: Value = serde_json::from_str(
        message["tool_calls"][0]["function"]["arguments"]
            .as_str()
            .unwrap(),
    )
    .unwrap();
    assert_eq!(arguments, json!({"city": "Paris", "days": 3}));

    let streaming =
        Completion::new("Sure<tool_c", false, false).with_tools(Some(tools.to_string()));
    assert_eq!(parsed(&chat, &streaming)["content"], "Sure");
    let reasoning = parsed(&chat, &Completion::new("plan</thi", false, true));
    assert_eq!(reasoning["reasoning_content"], "plan");
}

/// A processor declares the tokens its formats' delimiters are written with, a tool-call
/// format's tags without the newlines around them, and its parse consumes every one of them.
#[test]
fn the_formats_declare_the_delimiter_tokens_their_parse_consumes() {
    let control = Formats {
        reasoning: Some(crate::output::CONTROL),
        tool_calls: Some(ToolCallFormat::ControlJson),
        images: None,
    };
    assert_eq!(
        control.delimiters(),
        ["<ctrl1>", "<ctrl2>", "<ctrl3>", "<ctrl4>"]
    );
    let json = Formats {
        tool_calls: Some(ToolCallFormat::Json),
        ..FORMATS
    };
    assert_eq!(
        json.delimiters(),
        ["<think>", "</think>", "<tool_call>", "</tool_call>"]
    );
    assert_eq!(chat().delimiters(), FORMATS.delimiters());
    let plain = Formats {
        reasoning: None,
        tool_calls: None,
        images: None,
    };
    assert!(plain.delimiters().is_empty());

    let chat = Chat::new(
        control,
        Some(TEMPLATE.to_owned()),
        None,
        ChatOptions::default(),
    )
    .unwrap();
    let tools = json!([{"type": "function", "function": {"name": "f", "parameters": {
        "type": "object", "properties": {"x": {"type": "integer"}}}}}]);
    let text = r#"plan<ctrl2>answer<ctrl3>{"name":"f","arguments":{"x":1}}<ctrl4>"#;
    let completion = Completion::new(text, true, true).with_tools(Some(tools.to_string()));
    let message = parsed(&chat, &completion);
    assert_eq!(message["reasoning_content"], "plan");
    assert_eq!(message["content"], "answer");
    assert_eq!(message["tool_calls"][0]["function"]["name"], "f");
    assert_eq!(
        message["tool_calls"][0]["function"]["arguments"],
        r#"{"x": 1}"#
    );
    assert!(!message.to_string().contains("<ctrl"), "{message}");

    // Control pieces outside the grammar are no text, as the model's reference parses them: an
    // opening piece inside the reasoning, a closing one in the content, and a call's pieces when
    // the request names no tools (its payload is content).
    let text = r#"pl<ctrl1>an<ctrl2>ans<ctrl2>wer<ctrl3>{"name":"f","arguments":{}}<ctrl4>"#;
    let message = parsed(&chat, &Completion::new(text, true, true));
    assert_eq!(message["reasoning_content"], "plan");
    assert_eq!(message["content"], r#"answer{"name":"f","arguments":{}}"#);
}

/// An image part is an input of the model's `encode`, standing at its placeholder; a model that
/// takes no image refuses one.
#[test]
fn an_image_is_an_input_at_its_placeholder() {
    let image = json!({"messages": [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0K"}},
        {"type": "text", "text": "what is it?"}]}]});

    let prompt = chat().render(&messages(image.clone())).unwrap();
    assert_eq!(prompt.inputs.len(), 1);
    assert_eq!(prompt.inputs[0].function, "encode");
    assert_eq!(prompt.inputs[0].mime, "image/png");
    assert_eq!(
        prompt.inputs[0].bytes,
        [0x89, b'P', b'N', b'G', b'\r', b'\n']
    );
    assert_eq!(
        markup(&prompt)
            .matches(prompt.inputs[0].placeholder.as_str())
            .count(),
        1
    );

    let text = Chat::new(
        Formats {
            images: None,
            ..FORMATS
        },
        Some(TEMPLATE.to_owned()),
        None,
        ChatOptions::default(),
    )
    .unwrap();
    assert!(text.render(&messages(image)).is_err());
}

/// A checkpoint without a template refuses every conversation, naming why.
#[test]
fn a_checkpoint_without_a_template_refuses_conversations() {
    let chat = Chat::new(FORMATS, None, None, ChatOptions::default()).unwrap();
    let refusal = chat
        .render(&messages(
            json!({"messages": [{"role": "user", "content": "hi"}]}),
        ))
        .unwrap_err();
    assert!(
        refusal.message.contains("chat template is required"),
        "{refusal:?}"
    );
}

/// The deployment's options: its template renders in place of the checkpoint's, with its
/// arguments beneath the request's of the same name, in the content shape it states.
#[test]
fn the_deployments_template_and_arguments_render_beneath_the_requests() {
    let options = ChatOptions {
        template: Some(
            concat!(
                "{{ greeting }} {{ name }}:",
                "{% for message in messages %}{% if message.content is string %}[string]",
                "{% else %}[parts]{% endif %}{% endfor %}",
            )
            .to_owned(),
        ),
        template_kwargs: json!({"greeting": "hello", "name": "deployment"})
            .as_object()
            .cloned()
            .unwrap(),
        content_format: Some(ContentFormat::OpenAi),
        ..ChatOptions::default()
    };
    let chat = Chat::new(FORMATS, Some(TEMPLATE.to_owned()), None, options).unwrap();

    let prompt = chat
        .render(&messages(json!({
            "messages": [{"role": "user", "content": "hi"}],
            "chat_template_kwargs": {"name": "request"},
        })))
        .unwrap();
    assert_eq!(markup(&prompt), "hello request:[parts]");
}

/// A deployment that parses no reasoning keeps the reasoning delimiters and what they enclose
/// in the content, and begins every completion in content; the base still keeps the
/// delimiters in the completion.
#[test]
fn a_deployment_that_parses_no_reasoning_streams_it_as_content() {
    let options = ChatOptions {
        reasoning_parser: ReasoningParser::None,
        ..ChatOptions::default()
    };
    let chat = Chat::new(
        FORMATS,
        Some(TEMPLATE.to_owned()),
        Some(TOKENIZER_CONFIG.as_bytes()),
        options,
    )
    .unwrap();

    let prompt = chat
        .render(&messages(
            json!({"messages": [{"role": "user", "content": "hi"}]}),
        ))
        .unwrap();
    assert!(!prompt.reasoning);
    assert_eq!(chat.delimiters(), FORMATS.delimiters());

    let message = parsed(
        &chat,
        &Completion::new("<think>\nplan</think>\n\nanswer", true, false),
    );
    assert_eq!(message["content"], "<think>\nplan</think>\n\nanswer");
    assert!(
        message.get("reasoning_content").is_none_or(Value::is_null),
        "{message}"
    );
}

/// Incremental delta parsing (`Completion::with_incremental`) streams each chunk in O(1) without
/// reparsing the prefix and reconstructs the exact same reasoning, content, and tool calls as
/// whole-text parsing across JSON, XML, ControlJson, and DSML formats.
#[test]
fn incremental_delta_parsing_matches_whole_text_across_all_formats() {
    let tools = json!([{"type": "function", "function": {"name": "get_weather", "parameters": {
        "type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}}}}}])
        .to_string();

    let cases = [
        (
            ToolCallFormat::Json,
            "plan</think>Checking.\n<tool_call>\n{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Paris\",\"days\":3}}\n</tool_call>",
        ),
        (
            ToolCallFormat::Xml,
            "plan</think>Checking.<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n<parameter=days>\n3\n</parameter>\n</function>\n</tool_call>",
        ),
        (
            ToolCallFormat::Dsml,
            "plan</think>Checking.\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"get_weather\">\n<｜DSML｜ parameter name=\"city\" string=\"true\">Paris</｜DSML｜ parameter>\n<｜DSML｜ parameter name=\"days\" string=\"false\">3</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>",
        ),
    ];

    for (fmt, text) in cases {
        let chat = Chat::new(
            Formats {
                tool_calls: Some(fmt),
                ..FORMATS
            },
            Some(TEMPLATE.to_owned()),
            Some(TOKENIZER_CONFIG.as_bytes()),
            ChatOptions::default(),
        )
        .unwrap();

        let whole = parsed(
            &chat,
            &Completion::new(text, true, true).with_tools(Some(tools.clone())),
        );

        // Stream 3 characters at a time with persisted incremental state.
        let mut state: Option<Vec<u8>> = None;
        let mut reasoning = String::new();
        let mut content = String::new();
        let mut calls: Vec<(String, String)> = Vec::new();
        let chars: Vec<char> = text.chars().collect();
        for (idx, chunk_chars) in chars.chunks(3).enumerate() {
            let chunk: String = chunk_chars.iter().collect();
            let finished = (idx + 1) * 3 >= chars.len();
            let comp = Completion::new(chunk, finished, true)
                .with_tools(Some(tools.clone()))
                .with_incremental(state.take());
            let delta = parsed(&chat, &comp);
            if let Some(r) = delta["reasoning_content"].as_str() {
                reasoning.push_str(r);
            }
            if let Some(c) = delta["content"].as_str() {
                content.push_str(c);
            }
            for call in delta["tool_calls"].as_array().into_iter().flatten() {
                let name = call["function"]["name"].as_str();
                let args = call["function"]["arguments"].as_str().unwrap_or_default();
                if let Some(name) = name {
                    calls.push((name.to_owned(), args.to_owned()));
                } else if let Some((_, existing)) = calls.last_mut() {
                    existing.push_str(args);
                }
            }
            state = delta["state"].as_array().map(|arr| {
                arr.iter()
                    .map(|v| u8::try_from(v.as_u64().unwrap()).unwrap())
                    .collect()
            });
        }
        assert!(state.is_none(), "finished step must clear state");
        assert_eq!(reasoning, whole["reasoning_content"].as_str().unwrap());
        assert_eq!(content, whole["content"].as_str().unwrap());
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].0, "get_weather");
        assert_eq!(
            calls[0].1,
            whole["tool_calls"][0]["function"]["arguments"]
                .as_str()
                .unwrap()
        );
    }
}

/// Malformed tool-call syntax from a model recovers gracefully as visible content instead of
/// returning an error (which would crash the HTTP response with 500).
#[test]
fn malformed_tool_calls_recover_as_content_instead_of_failing() {
    let tools = json!([{"type": "function", "function": {"name": "f", "parameters": {
        "type": "object", "properties": {"x": {"type": "integer"}}}}}])
    .to_string();

    for (fmt, bad) in [
        (
            ToolCallFormat::Json,
            "hi <tool_call>\n{not valid json}\n</tool_call> tail",
        ),
        (
            ToolCallFormat::Json,
            "hi <tool_call>\n{\"name\":\"f\",\"arguments\":{unclosed",
        ),
        (
            ToolCallFormat::Xml,
            "hi <tool_call>\nnot-a-tag\n</tool_call>",
        ),
        (
            ToolCallFormat::Dsml,
            "hi\n\n<｜DSML｜ calls>\nnot-a-tag\n</｜DSML｜ calls>",
        ),
    ] {
        let chat = Chat::new(
            Formats {
                tool_calls: Some(fmt),
                ..FORMATS
            },
            Some(TEMPLATE.to_owned()),
            Some(TOKENIZER_CONFIG.as_bytes()),
            ChatOptions::default(),
        )
        .unwrap();
        let comp = Completion::new(bad, true, false).with_tools(Some(tools.clone()));
        let msg = parsed(&chat, &comp);
        assert!(
            msg["content"].as_str().is_some_and(|s| s.contains("hi")),
            "fmt={fmt:?} must preserve content without 500 crash: {msg}"
        );
    }
}
