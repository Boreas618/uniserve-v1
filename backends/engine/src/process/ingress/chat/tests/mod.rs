//! Chat lowering and response formatting over fixture checkpoints and the built-in packages.

mod completions;
mod ergo;
mod session;

use std::fs;
use std::io::Cursor;
use std::path::Path;

use base64::Engine as _;
use hlse::handler::{Failure, Output, Stop, Usage};
use hlse::processor::{Messages, Prompt, PromptItem};
use hlse::request::{Generate, Prompt as RequestPrompt, TokenBound};
use proto::request::{
    Event, FinishReason, GenerationLimits, ImageEncoder, PositionLogprobs, RequestId, StopReason,
    TokenLogprob,
};
use serde::Deserialize;
use serde_json::Value;
use serde_json::json;
use tempfile::tempdir;
use tokenizers::models::bpe::{BPE, Vocab};
use tokenizers::pre_tokenizers::byte_level::ByteLevel;
use tokenizers::{AddedToken, Tokenizer};

use crate::package::processor::Modules;

use super::format::*;
use super::tokenizer::*;
use super::*;

/// The generation the tests' requests are processed by: the tree's built-in packages.
fn modules() -> Modules {
    let builtins = proto::config::Package {
        directory: "packages/builtins".to_owned(),
        digest: "tree".to_owned(),
        kernels: proto::config::Kernels::new(),
    };
    Modules::of(&builtins, None)
}

/// The chat engine of the checkpoint at `dir`, its requests processed by the processors the
/// tree's built-in packages register, which read images through the engine's media backend.
fn engine(dir: &Path, max_model_len: u32) -> ChatEngine {
    let engine = ChatEngine::load(dir, None, false, max_model_len, &Default::default());
    let builtins = registry::tree_builtins().expect("the built-in packages build");
    engine
        .processors
        .adopt(&modules(), (builtins.clone(), None));
    engine
}

/// Builds a minimal Qwen3-like checkpoint on disk (BPE tokenizer with ChatML / `<think>` /
/// `<tool_call>` / `<|image_pad|>` tokens, `config.json`, `tokenizer_config.json`,
/// `chat_template.jinja`, and optional `generation_config.json` / Qwen-VL processor files).
/// A byte-level BPE tokenizer without merges whose vocabulary is one token per printable
/// ASCII character, newline and tab, so any such text encodes cleanly, and one per byte-level
/// character of `characters`.
fn byte_level_tokenizer(characters: &[&str]) -> Tokenizer {
    let mut vocab: Vocab = Vocab::new();
    let mut next_id = 0_u32;
    vocab.insert("<unk>".to_owned(), next_id);
    next_id += 1;
    for byte in (*b"\n\t").into_iter().chain(32_u8..=126_u8) {
        let ch = if byte == b' ' {
            "Ġ".to_owned()
        } else if byte == b'\n' {
            "Ċ".to_owned()
        } else if byte == b'\t' {
            "ĉ".to_owned()
        } else {
            (byte as char).to_string()
        };
        vocab.insert(ch, next_id);
        next_id += 1;
    }
    for &character in characters {
        vocab.insert(character.to_owned(), next_id);
        next_id += 1;
    }
    let model = BPE::builder()
        .vocab_and_merges(vocab, Vec::new())
        .unk_token("<unk>".to_owned())
        .build()
        .unwrap();
    let mut tokenizer = Tokenizer::new(model);
    tokenizer.with_pre_tokenizer(Some(ByteLevel::new(false, true, false)));
    tokenizer.with_decoder(Some(tokenizers::decoders::byte_level::ByteLevel::default()));
    tokenizer
}

fn fixture_checkpoint(vision: bool, gen_config: Option<&str>) -> tempfile::TempDir {
    let dir = tempdir().unwrap();

    let mut tokenizer = byte_level_tokenizer(&[]);
    tokenizer.add_special_tokens(&[
        AddedToken::from("<|im_start|>", true),
        AddedToken::from("<|im_end|>", true),
        AddedToken::from("<|endoftext|>", true),
        AddedToken::from("<|vision_start|>", true),
        AddedToken::from("<|vision_end|>", true),
        AddedToken::from("<|image_pad|>", true),
    ]);
    tokenizer.add_tokens(&[
        AddedToken::from("<think>", false),
        AddedToken::from("</think>", false),
        AddedToken::from("<tool_call>", false),
        AddedToken::from("</tool_call>", false),
    ]);
    tokenizer
        .save(dir.path().join("tokenizer.json"), false)
        .unwrap();

    let arch = if vision {
        "Qwen3_5MoeForConditionalGeneration"
    } else {
        "Qwen3ForCausalLM"
    };
    let config = if vision {
        json!({
            "architectures": [arch],
            "text_config": { "max_position_embeddings": 2048 }
        })
    } else {
        json!({
            "architectures": [arch],
            "max_position_embeddings": 1024
        })
    };
    fs::write(dir.path().join("config.json"), config.to_string()).unwrap();

    fs::write(
        dir.path().join("tokenizer_config.json"),
        json!({
            "eos_token": "<|im_end|>",
            "bos_token": "<|endoftext|>"
        })
        .to_string(),
    )
    .unwrap();

    let template = concat!(
        "{%- if tools %}<|im_start|>system\n# Tools\n",
        "{%- for tool in tools %}{{ tool | tojson }}\n{%- endfor %}<|im_end|>\n{%- endif %}",
        "{%- for message in messages %}",
        "<|im_start|>{{ message.role }}\n",
        "{%- if message.content is string %}{{ message.content }}",
        "{%- else %}{%- for part in message.content %}",
        "{%- if part.type == 'text' %}{{ part.text }}",
        "{%- elif part.type == 'image' %}<|vision_start|><|image_pad|><|vision_end|>",
        "{%- endif %}{%- endfor %}{%- endif %}",
        "{%- if message.reasoning_content is defined and message.reasoning_content %}",
        "<think>{{ message.reasoning_content }}</think>",
        "{%- endif %}",
        "<|im_end|>\n{%- endfor %}",
        "{%- if add_generation_prompt %}<|im_start|>assistant\n",
        "{%- if enable_thinking is defined and enable_thinking is false %}<think>\n\n</think>\n\n{%- endif %}",
        "{%- endif %}"
    );
    fs::write(dir.path().join("chat_template.jinja"), template).unwrap();

    if let Some(gc) = gen_config {
        fs::write(dir.path().join("generation_config.json"), gc).unwrap();
    }
    if vision {
        let proc = json!({
            "patch_size": 16,
            "temporal_patch_size": 2,
            "merge_size": 2,
            "size": { "shortest_edge": 65536, "longest_edge": 16777216 }
        })
        .to_string();
        fs::write(dir.path().join("preprocessor_config.json"), &proc).unwrap();
        fs::write(dir.path().join("video_preprocessor_config.json"), &proc).unwrap();
    }
    dir
}

fn png_data_url(width: u32, height: u32) -> String {
    let img = image::RgbImage::new(width, height);
    let mut bytes = Vec::new();
    img.write_to(&mut Cursor::new(&mut bytes), image::ImageFormat::Png)
        .unwrap();
    format!(
        "data:image/png;base64,{}",
        base64::engine::general_purpose::STANDARD.encode(&bytes)
    )
}

/// A chat request's stated bound must fit the context with its prompt, as OpenAI and vLLM
/// refuse one that cannot; with none stated, the completion takes the room the context
/// leaves, at most the checkpoint's `max_new_tokens` that the protocol handler states.
#[test]
fn chat_token_bounds_fit_the_context_or_are_refused() {
    let dir = fixture_checkpoint(false, None);
    let engine = engine(dir.path(), 0);
    let lower = |field: Option<(&str, usize)>| {
        let mut body = json!({"messages": [{"role": "user", "content": "hi"}]});
        if let Some((name, tokens)) = field {
            body[name] = json!(tokens);
        }
        lower_chat(&engine, body.to_string().as_bytes(), RequestId(1), None, 20)
    };

    // The fixture's context is 1024 positions.
    let unbounded = lower(None).unwrap();
    let room = 1024 - unbounded.generation.prompt_token_ids.len();
    assert_eq!(unbounded.generation.max_und_tokens, room);

    for name in ["max_tokens", "max_completion_tokens"] {
        let whole = lower(Some((name, room))).unwrap();
        assert_eq!(whole.generation.max_und_tokens, room);

        let refused = lower(Some((name, room + 1)))
            .err()
            .expect("a bound past the room is refused");
        // The engine names the bound by the generation's field, whichever of the protocol's
        // two names the client stated it by.
        assert_eq!(refused.status, 400);
        assert_eq!(refused.param.as_deref(), Some("max_tokens"), "{refused:?}");
    }

    let capped = |tokens| {
        lower(Some(("max_new_tokens", tokens)))
            .unwrap()
            .generation
            .max_und_tokens
    };
    assert_eq!(capped(8), 8);
    assert_eq!(capped(room + 100), room);
}

#[test]
fn sampling_defaults_and_all_parameters_lower_and_validate() {
    let dir = fixture_checkpoint(false, None);
    let engine = engine(dir.path(), 0);

    // Unset temperature defaults to 1.0 (OpenAI/vLLM default), max_tokens fills context.
    let default_req = json!({
        "model": "qwen3-test",
        "messages": [{"role": "user", "content": "hi"}]
    });
    let lowered = lower_chat(
        &engine,
        &default_req.to_string().into_bytes(),
        RequestId(1),
        None,
        20,
    )
    .expect("lower default request");
    assert_eq!(lowered.generation.sampling.temperature, 1.0);
    assert_eq!(lowered.generation.sampling.top_p, 1.0);
    assert_eq!(lowered.generation.sampling.top_k, 0);
    assert_eq!(lowered.generation.sampling.min_p, 0.0);
    assert_eq!(lowered.generation.sampling.typical_p, 1.0);
    assert_eq!(lowered.generation.sampling.repetition_penalty, 1.0);
    assert_eq!(
        lowered.generation.max_und_tokens,
        1024 - lowered.generation.prompt_token_ids.len()
    );
    assert!(lowered.generation.cache.read);
    assert!(lowered.skip_special_tokens);

    // Explicit full sampling parameters, logprobs, prompt_logprobs, cache_salt.
    let full_req = json!({
        "model": "qwen3-test",
        "messages": [{"role": "user", "content": "hi"}],
        "max_completion_tokens": 32,
        "temperature": 0.0,
        "top_p": 0.9,
        "top_k": 40,
        "min_p": 0.05,
        "typical_p": 0.95,
        "seed": 42,
        "ignore_eos": true,
        "min_tokens": 2,
        "presence_penalty": 0.5,
        "frequency_penalty": 0.25,
        "repetition_penalty": 1.1,
        "logit_bias": {"10": 1.5, "2": -2.0},
        "bad_words_ids": [[1, 2]],
        "allowed_token_ids": [1, 2, 3],
        "skip_special_tokens": false,
        "logprobs": true,
        "top_logprobs": 5,
        "prompt_logprobs": 5,
        "priority": -3,
        "cache_salt": "tenant-a"
    });
    let lowered = lower_chat(
        &engine,
        &full_req.to_string().into_bytes(),
        RequestId(2),
        None,
        20,
    )
    .expect("lower full request");
    let s = &lowered.generation.sampling;
    assert_eq!(s.temperature, 0.0);
    assert_eq!(s.top_p, 0.9);
    assert_eq!(s.top_k, 40);
    assert_eq!(s.min_p, 0.05);
    assert_eq!(s.typical_p, 0.95);
    assert_eq!(s.seed, Some(42));
    assert!(s.ignore_eos);
    assert_eq!(s.min_tokens, 2);
    assert_eq!(s.presence_penalty, 0.5);
    assert_eq!(s.frequency_penalty, 0.25);
    assert_eq!(s.repetition_penalty, 1.1);
    assert_eq!(s.logit_bias, vec![(2, -2.0), (10, 1.5)]);
    assert_eq!(s.bad_words_ids, vec![vec![1, 2]]);
    assert_eq!(s.allowed_token_ids, Some(vec![1, 2, 3]));
    assert!(s.return_logprobs);
    assert_eq!(s.n_logprobs, 5);
    assert!(s.return_prompt_logprobs);
    assert_eq!(s.n_prompt_logprobs, 5);
    assert!(!lowered.skip_special_tokens);
    assert_eq!(lowered.generation.priority, -3);
    assert!(lowered.generation.cache.isolation_key.is_some());
    // Prompt logprobs disables prefix-cache reads so every prompt position is scored.
    assert!(!lowered.generation.cache.read);
    assert!(lowered.generation.cache.write);

    // Invalid parameters produce 400 `invalid_request_error` rather than 500 or panicking.
    for bad in [
        json!({"messages": [{"role": "user", "content": "hi"}], "temperature": -0.5}),
        json!({"messages": [{"role": "user", "content": "hi"}], "top_p": 0.0}),
        json!({"messages": [{"role": "user", "content": "hi"}], "top_logprobs": 50}),
        json!({"messages": [{"role": "user", "content": "hi"}], "logit_bias": {"abc": 1.0}}),
        json!({"messages": [{"role": "user", "content": "hi"}], "max_tokens": 1, "max_completion_tokens": 2}),
    ] {
        let err = lower_chat(
            &engine,
            &bad.to_string().into_bytes(),
            RequestId(3),
            None,
            20,
        )
        .err()
        .expect("invalid request should fail");
        assert_eq!(err.status, 400, "{bad} -> {err:?}");
        assert_eq!(err.code, "invalid_request_error");
    }
}

#[test]
fn checkpoint_generation_config_defaults_and_bool_prompt_logprobs() {
    use crate::process::ingress::handlers::{AcceptedFrame, HandlerContext, HandlerHost};

    let dir = fixture_checkpoint(
        false,
        Some(
            r#"{"temperature": 0.6, "top_p": 0.95, "top_k": 20, "eos_token_id": [151645, 151643]}"#,
        ),
    );
    let engine = engine(dir.path(), 0);
    let mut host = HandlerHost::new(
        registry::tree_builtins().expect("the built-in packages build"),
        None,
        "/",
        HandlerContext {
            models: vec!["qwen3-test".to_owned()],
            capabilities: b"{}".to_vec(),
            stats_json: b"[]".to_vec(),
            events_json: b"[]".to_vec(),
            generation_config: engine.generation_config().to_vec(),
            fetch: None,
        },
    )
    .expect("instantiate HandlerHost");
    let body = json!({
        "model": "qwen3-test",
        "messages": [{"role": "user", "content": "hi"}],
        "prompt_logprobs": true,
        "top_logprobs": 3
    })
    .to_string();
    let req_wire = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: local\r\nContent-Length: {}\r\n\r\n{}",
        body.len(),
        body
    );
    let AcceptedFrame::Compute { request, .. } = host.accept(req_wire.as_bytes()).unwrap() else {
        panic!("expected Compute frame");
    };
    let Some(hlse::request::Action::Generate(generate)) = request.action() else {
        panic!("expected Action::Generate");
    };
    let lowered = engine
        .lower_with_extras(&modules(), generate, &[], (RequestId(1), 0), (None, 20))
        .unwrap()
        .remove(0);
    assert_eq!(lowered.generation.sampling.temperature, 0.6);
    assert_eq!(lowered.generation.sampling.top_p, 0.95);
    assert_eq!(lowered.generation.sampling.top_k, 20);
    assert!(lowered.generation.sampling.return_logprobs);
    assert_eq!(lowered.generation.sampling.n_logprobs, 3);
    assert!(lowered.generation.sampling.return_prompt_logprobs);
    assert_eq!(lowered.generation.sampling.n_prompt_logprobs, 0);
}

#[test]
fn vision_data_url_splices_qwen_vl_image_blocks_with_stable_digest() {
    let dir = fixture_checkpoint(true, None);
    let engine = engine(dir.path(), 0);

    // 672x448 -> 42x28 patches -> 21x14 = 294 merged tokens, 21 positions (matches test_vision_package_http.py).
    let img_url = png_data_url(672, 448);
    let png = base64::engine::general_purpose::STANDARD
        .decode(img_url.trim_start_matches("data:image/png;base64,"))
        .unwrap();
    let req = json!({
        "messages": [{
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": img_url}},
                {"type": "text", "text": "What shapes?"}
            ]
        }],
        "max_completion_tokens": 16,
        "chat_template_kwargs": {"enable_thinking": false}
    });
    let r1 = lower_chat(
        &engine,
        &req.to_string().into_bytes(),
        RequestId(1),
        None,
        20,
    )
    .expect("lower vision request");
    assert_eq!(r1.generation.multimodal_inputs.images.len(), 1);
    let image = &r1.generation.multimodal_inputs.images[0];
    assert_eq!(image.num_positions, 21);
    // The input the image's encode decodes is the container the client sent.
    assert_eq!(image.encoded, png);
    assert_eq!(image.encoders.len(), 1);
    assert_eq!(image.encoders[0].encoder, ImageEncoder::Vision);
    assert_eq!(image.encoders[0].num_cache_tokens, Some(294));
    // `<|image_pad|>` itself is spliced out; the image sits immediately after `<|vision_start|>`.
    let pad_id = engine
        .tokenizer
        .as_ref()
        .unwrap()
        .token_to_id("<|image_pad|>")
        .unwrap();
    assert!(!r1.generation.prompt_token_ids.contains(&pad_id));

    // Sending the identical image again yields the exact same content digest for cache reuse.
    let r2 = lower_chat(
        &engine,
        &req.to_string().into_bytes(),
        RequestId(2),
        None,
        20,
    )
    .expect("lower second vision request");
    assert_eq!(
        r1.generation.multimodal_inputs.images[0].digest,
        r2.generation.multimodal_inputs.images[0].digest
    );
}

#[test]
fn build_outputs_formats_logprobs_reasoning_tool_calls_and_stop_reason() {
    let dir = fixture_checkpoint(false, None);
    let engine = engine(dir.path(), 0);
    let tok = engine.tokenizer.as_ref().unwrap();

    let prompt_ids = tok
        .encode(
            "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n",
            false,
        )
        .unwrap();
    let gen_text = "<think>step</think>hello<tool_call>\n{\"name\":\"get_weather\",\"arguments\":{\"city\":\"SF\"}}\n</tool_call>";
    let gen_ids = tok.encode(gen_text, false).unwrap();

    let tools = json!([{"type": "function", "function": {
        "name": "get_weather",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"]
        }
    }}])
    .to_string();

    let prompt_positions: Vec<PositionLogprobs> = prompt_ids[1..]
        .iter()
        .map(|&id| PositionLogprobs {
            entries: vec![TokenLogprob {
                token_id: id,
                logprob: -0.25,
                rank: 1,
            }],
        })
        .collect();
    let token_positions: Vec<Vec<TokenLogprob>> = gen_ids
        .iter()
        .map(|&id| {
            vec![TokenLogprob {
                token_id: id,
                logprob: -0.1,
                rank: 1,
            }]
        })
        .collect();

    let outputs = engine.build_outputs(
        CompletedChat {
            prompt_ids: &prompt_ids,
            reasoning: false,
            modules: Some(&modules()),
            tokens: &gen_ids,
            token_logprobs: &token_positions,
            prompt_logprobs: &prompt_positions,
            return_logprobs: true,
            return_prompt_logprobs: true,
            skip_special_tokens: true,
            delimiters: &[],
            tools: Some(&tools),
            reason: FinishReason::Stop,
            stop_reason: Some(StopReason::Token(151645)),
            prompt_tokens: prompt_ids.len(),
            completion_tokens: gen_ids.len(),
            cached_tokens: 2,
            message: true,
            echo: None,
            tokens_by_id: false,
        },
        None,
    );

    // Verify Prompt logprobs count matches positions `1..prompt_ids.len()`.
    match &outputs[0] {
        Output::Prompt {
            token_ids,
            logprobs: Some(lp),
            echo: None,
            ..
        } => {
            assert_eq!(token_ids, &prompt_ids);
            assert_eq!(lp.len(), prompt_ids.len() - 1);
        }
        other => panic!("expected Output::Prompt with logprobs, got {other:?}"),
    }

    assert!(
        outputs
            .iter()
            .any(|o| matches!(o, Output::Reasoning(r) if r == "step"))
    );
    assert!(
        outputs
            .iter()
            .any(|o| matches!(o, Output::Text(t) if t == "hello"))
    );
    assert!(
        outputs
            .iter()
            .any(|o| matches!(o, Output::ToolCall { index: 0, name, .. } if name == "get_weather"))
    );
    assert!(
        outputs
            .iter()
            .any(|o| matches!(o, Output::Arguments { index: 0, text } if text.contains("SF")))
    );
    // Reasoning tokens and visible content/tool tokens are tagged separately so
    // `include_reasoning: false` preserves visible logprobs and token_ids.
    let mut reasoning_tokens = 0usize;
    let mut visible_tokens = 0usize;
    for o in &outputs {
        if let Output::Tokens {
            ids,
            logprobs: Some(lp),
            reasoning,
            ..
        } = o
        {
            assert_eq!(ids.len(), lp.len());
            if *reasoning {
                reasoning_tokens += ids.len();
            } else {
                visible_tokens += ids.len();
            }
        }
    }
    assert!(reasoning_tokens > 0 && visible_tokens > 0);
    assert_eq!(reasoning_tokens + visible_tokens, gen_ids.len());
    assert!(outputs.iter().any(|o| matches!(
        o,
        Output::Finished {
            reason,
            stop: Some(Stop::Token(151645)),
            tool_calls: 1,
            usage: Usage { cached_tokens: 2, .. },
        } if reason == "stop"
    )));
}

#[test]
fn missing_tokenizer_allows_token_prompts_and_refuses_messages() {
    let dir = tempdir().unwrap();
    let engine = engine(dir.path(), 128);

    // A completion of token identifiers takes no tokenizer.
    let direct = json!({
        "prompt": [1, 2, 3],
        "max_tokens": 8,
        "temperature": 0.0
    });
    let lowered = lower_completions(
        &engine,
        &direct.to_string().into_bytes(),
        RequestId(1),
        None,
        20,
    )
    .expect("a token prompt works without tokenizer.json");
    assert_eq!(lowered[0].generation.prompt_token_ids, vec![1, 2, 3]);
    assert_eq!(lowered[0].generation.max_und_tokens, 8);

    // A text prompt and a conversation need the tokenizer.
    let text = json!({"prompt": "hi"});
    let err = lower_completions(
        &engine,
        &text.to_string().into_bytes(),
        RequestId(2),
        None,
        20,
    )
    .err()
    .expect("a text prompt fails cleanly when tokenizer.json is absent");
    assert_eq!(err.status, 400);

    let msgs = json!({
        "messages": [{"role": "user", "content": "hi"}]
    });
    let err = lower_chat(
        &engine,
        &msgs.to_string().into_bytes(),
        RequestId(2),
        None,
        20,
    )
    .err()
    .expect("messages fails cleanly when tokenizer.json is absent");
    assert_eq!(err.status, 400);
    assert_eq!(err.code, "invalid_request_error");
}

/// A choice's outputs as the request's whole response: its finish, then the request's end
/// with the choice's usage.
fn ended(mut outputs: Vec<Output>) -> Vec<Output> {
    let usage = outputs.iter().find_map(|output| match output {
        Output::Finished { usage, .. } => Some(usage.clone()),
        _ => None,
    });
    outputs.extend(usage.map(Output::Done));
    outputs
}

#[test]
fn outputs_round_trip_through_openai_wasm_handler_non_stream_and_stream() {
    use crate::process::ingress::handlers::{HandlerContext, HandlerHost};

    let dir = fixture_checkpoint(false, None);
    let engine = engine(dir.path(), 0);
    let tok = engine.tokenizer.as_ref().unwrap();

    let mut host = HandlerHost::new(
        registry::tree_builtins().expect("the built-in packages build"),
        None,
        "/",
        HandlerContext {
            models: vec!["qwen3-test".to_owned()],
            capabilities: b"{}".to_vec(),
            stats_json: b"[]".to_vec(),
            events_json: b"[]".to_vec(),
            ..HandlerContext::default()
        },
    )
    .expect("instantiate HandlerHost");

    // 1. Non-streaming with `logprobs`, `top_logprobs`, `prompt_logprobs`, and `stop`.
    let body = json!({
        "model": "qwen3-test",
        "messages": [{"role": "user", "content": "hi"}],
        "max_completion_tokens": 8,
        "temperature": 0.0,
        "stop": " wor",
        "logprobs": true,
        "top_logprobs": 2,
        "prompt_logprobs": 2,
        "chat_template_kwargs": {"enable_thinking": false}
    })
    .to_string();
    let req_wire = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: local\r\nContent-Length: {}\r\n\r\n{}",
        body.len(),
        body
    );
    let crate::handlers::AcceptedFrame::Compute { key, request, .. } =
        host.accept(req_wire.as_bytes()).unwrap()
    else {
        panic!("expected Compute frame");
    };
    assert_eq!(key, "/v1/chat/completions");

    let lowered = lower_chat(&engine, body.as_bytes(), RequestId(1), None, 20).unwrap();
    let prompt_ids = &lowered.generation.prompt_token_ids;
    let gen_ids = tok.encode("hello world", false).unwrap();

    let prompt_positions: Vec<PositionLogprobs> = prompt_ids[1..]
        .iter()
        .map(|&id| PositionLogprobs {
            entries: vec![TokenLogprob {
                token_id: id,
                logprob: -0.2,
                rank: 1,
            }],
        })
        .collect();
    let token_positions: Vec<Vec<TokenLogprob>> = gen_ids
        .iter()
        .map(|&id| {
            vec![TokenLogprob {
                token_id: id,
                logprob: -0.05,
                rank: 1,
            }]
        })
        .collect();

    // Stop-string truncation (`" wor"` excluded) happens inside the OpenAI wasm `Handler`.
    let outputs = engine.build_outputs(
        CompletedChat {
            prompt_ids,
            reasoning: false,
            modules: Some(&modules()),
            tokens: &gen_ids,
            token_logprobs: &token_positions,
            prompt_logprobs: &prompt_positions,
            return_logprobs: true,
            return_prompt_logprobs: true,
            skip_special_tokens: true,
            delimiters: &[],
            tools: None,
            reason: FinishReason::Stop,
            stop_reason: None,
            prompt_tokens: prompt_ids.len(),
            completion_tokens: gen_ids.len(),
            cached_tokens: 0,
            message: true,
            echo: None,
            tokens_by_id: false,
        },
        None,
    );
    let http_resp = host.respond(&key, &request, &ended(outputs)).unwrap();
    assert!(http_resp.finished);
    let text = std::str::from_utf8(&http_resp.bytes).unwrap();
    assert!(text.starts_with("HTTP/1.1 200 OK\r\n"), "{text}");
    let json_body: Value = serde_json::from_str(text.split_once("\r\n\r\n").unwrap().1).unwrap();
    assert_eq!(json_body["choices"][0]["message"]["content"], "hello");
    assert_eq!(json_body["choices"][0]["stop_reason"], " wor");
    // Prompt logprobs has `null` at position 0 and maps for positions `1..prompt_ids.len()`.
    let plp = json_body["prompt_logprobs"].as_array().unwrap();
    assert_eq!(plp.len(), prompt_ids.len());
    assert!(plp[0].is_null());
    assert!(plp[1].is_object());
    // Stop-string `" wor"` truncates `"hello world"` to `"hello"`, so logprobs match the
    // visible prefix rather than leaking post-stop tokens.
    let visible_ids = tok.encode("hello", false).unwrap();
    assert_eq!(
        json_body["choices"][0]["logprobs"]["content"]
            .as_array()
            .unwrap()
            .len(),
        visible_ids.len()
    );

    // 2. Streaming (`stream: true`) concatenating head (`&[]`) + chunked SSE (`&outputs`).
    let stream_body = json!({
        "model": "qwen3-test",
        "messages": [{"role": "user", "content": "hi"}],
        "max_completion_tokens": 8,
        "temperature": 0.0,
        "stream": true,
        "stream_options": {"include_usage": true},
        "chat_template_kwargs": {"enable_thinking": false}
    })
    .to_string();
    let stream_req = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: local\r\nContent-Length: {}\r\n\r\n{}",
        stream_body.len(),
        stream_body
    );
    let crate::handlers::AcceptedFrame::Compute { key, request, .. } =
        host.accept(stream_req.as_bytes()).unwrap()
    else {
        panic!("expected streamed Compute frame");
    };
    assert!(request.is_streamed());
    let stream_outputs = engine.build_outputs(
        CompletedChat {
            prompt_ids,
            reasoning: false,
            modules: Some(&modules()),
            tokens: &gen_ids,
            token_logprobs: &[],
            prompt_logprobs: &[],
            return_logprobs: false,
            return_prompt_logprobs: false,
            skip_special_tokens: true,
            delimiters: &[],
            tools: None,
            reason: FinishReason::Eos,
            stop_reason: None,
            prompt_tokens: prompt_ids.len(),
            completion_tokens: gen_ids.len(),
            cached_tokens: 0,
            message: true,
            echo: None,
            tokens_by_id: false,
        },
        None,
    );
    let mut wire = host.respond(&key, &request, &[]).unwrap().bytes;
    wire.extend_from_slice(
        &host
            .respond(&key, &request, &ended(stream_outputs))
            .unwrap()
            .bytes,
    );
    let wire_text = std::str::from_utf8(&wire).unwrap();
    assert!(wire_text.starts_with("HTTP/1.1 200 OK\r\n"), "{wire_text}");
    assert!(wire_text.contains("text/event-stream"), "{wire_text}");
    assert!(
        wire_text.contains("transfer-encoding: chunked"),
        "{wire_text}"
    );
    assert!(wire_text.contains("hello world"), "{wire_text}");
    assert!(wire_text.contains("data: [DONE]\n\n"), "{wire_text}");
    assert!(wire_text.ends_with("0\r\n\r\n"), "{wire_text}");
}

#[test]
fn chat_format_session_stays_small_for_large_prompts_and_coalesces_tokens() {
    use crate::process::ingress::handlers::{HandlerContext, HandlerHost};

    let dir = fixture_checkpoint(false, None);
    let engine = engine(dir.path(), 131_072);
    let tok = engine.tokenizer.as_ref().unwrap();
    let mut host = HandlerHost::new(
        registry::tree_builtins().expect("the built-in packages build"),
        None,
        "/",
        HandlerContext {
            models: vec!["qwen3-test".to_owned()],
            capabilities: b"{}".to_vec(),
            stats_json: b"[]".to_vec(),
            events_json: b"[]".to_vec(),
            ..HandlerContext::default()
        },
    )
    .expect("instantiate HandlerHost");

    // Build a large (~200 KB) streaming request with a 65K-token prompt.
    let large_ids: Vec<u32> = vec![10; 65_536];
    let body = json!({
        "model": "qwen3-test",
        "prompt": large_ids,
        "max_tokens": 16,
        "temperature": 0.0,
        "stream": true
    })
    .to_string();
    assert!(body.len() > 150_000);
    let req_wire = format!(
        "POST /v1/completions HTTP/1.1\r\nHost: local\r\nContent-Length: {}\r\n\r\n{}",
        body.len(),
        body
    );
    let crate::handlers::AcceptedFrame::Compute { key, request, .. } =
        host.accept(req_wire.as_bytes()).unwrap()
    else {
        panic!("expected Compute frame");
    };
    let lowered = lower_completions(&engine, body.as_bytes(), RequestId(7), None, 20)
        .unwrap()
        .remove(0);
    let mut session = ChatFormatSession::new(key, request, &lowered, 7, 1_000);

    // Encoded session must be O(1) — neither the raw HTTP body nor the 65K prompt_ids
    // should be serialized across FormatEvents IPC.
    let encoded = service::msgpack::encode(&session).unwrap();
    assert!(
        encoded.len() < 2048,
        "ChatFormatSession must stay O(1) for large prompts, got {} bytes",
        encoded.len()
    );

    // Coalesce multiple speculative TextTokens in a single format_events call and verify
    // one handler respond call states the prompt and the whole token run.
    let gen_ids = tok.encode("hello world", false).unwrap();
    assert!(gen_ids.len() >= 2);
    let mut events: Vec<(u32, u64, Event)> = vec![(
        0,
        2_000,
        Event::Scheduled {
            cached_tokens: 0,
            queued_at: 1_000.0,
            scheduled_at: 2_000.0,
        },
    )];
    for (idx, &id) in gen_ids.iter().enumerate() {
        events.push((
            0,
            3_000 + idx as u64,
            Event::TextToken { id, logprob: None },
        ));
    }
    let mut respond_calls = 0usize;
    let formatted = engine
        .format_events(
            &mut session,
            None,
            None,
            |k, r, outputs| {
                respond_calls += 1;
                host.respond_without_probe(k, r, outputs)
                    .map_err(|err| err.to_string())
            },
            events,
        )
        .unwrap();
    // The prompt goes out with the first tokens, in the one call of the token run.
    assert_eq!(respond_calls, 1);
    let wire_text = std::str::from_utf8(&formatted.response).unwrap();
    assert!(wire_text.contains("hello world"), "{wire_text}");
}

/// A handler host over the tree's built-in packages, serving `qwen3-test`.
/// A generation a handler states in the base's typed terms, with no protocol schema, lowers
/// into its `prompts · n` choices: a token prompt computed as it is, a text tokenized
/// without a template, each sample seeded `seed + j`; the engine refuses what the model or
/// the workers cannot compute, naming the field of `Generate` it refused.
#[test]
fn a_typed_generation_lowers_without_a_protocol_schema() {
    use hlse::request::SamplingParams as Params;

    let dir = fixture_checkpoint(false, None);
    let engine = engine(dir.path(), 64);
    let tok = engine.tokenizer.as_ref().unwrap();
    let params = Params {
        n: 2,
        max_tokens: TokenBound::Stated(4),
        seed: Some(7),
        logprobs: Some(2),
        ..Params::default()
    };
    let generate = Generate::new(
        vec![
            RequestPrompt::Tokens(vec![5, 6, 7]),
            RequestPrompt::Text {
                text: "hello world".to_owned(),
                add_special_tokens: false,
            },
        ],
        params.clone(),
    );

    let choices = engine
        .lower_with_extras(&modules(), &generate, &[], (RequestId(1), 0), (None, 20))
        .unwrap();
    assert_eq!(choices.len(), 4);
    assert_eq!(choices[0].generation.prompt_token_ids, vec![5, 6, 7]);
    assert_eq!(
        choices[2].generation.prompt_token_ids,
        tok.encode("hello world", false).unwrap()
    );
    let seeds: Vec<_> = choices
        .iter()
        .map(|choice| choice.generation.sampling.seed)
        .collect();
    assert_eq!(seeds, vec![Some(7), Some(8), Some(7), Some(8)]);
    assert!(
        choices
            .iter()
            .all(|choice| choice.generation.max_und_tokens == 4)
    );
    assert!(
        choices
            .iter()
            .all(|choice| choice.generation.sampling.n_logprobs == 2)
    );
    assert_eq!(
        choices
            .iter()
            .map(|choice| choice.counts_prompt)
            .collect::<Vec<_>>(),
        vec![true, false, true, false]
    );

    let refused = |params: Params, prompt: RequestPrompt| {
        engine
            .lower_with_extras(
                &modules(),
                &Generate::new(vec![prompt], params),
                &[],
                (RequestId(2), 0),
                (None, 20),
            )
            .err()
            .expect("a refusal")
    };
    let tokens = RequestPrompt::Tokens(vec![5, 6, 7]);
    let past_room = refused(
        Params {
            max_tokens: TokenBound::Stated(62),
            ..params.clone()
        },
        tokens.clone(),
    );
    assert_eq!(past_room.param.as_deref(), Some("max_tokens"));
    let room = engine
        .lower_with_extras(
            &modules(),
            &Generate::new(
                vec![tokens.clone()],
                Params {
                    max_tokens: TokenBound::Remaining { cap: Some(100) },
                    ..params.clone()
                },
            ),
            &[],
            (RequestId(3), 0),
            (None, 20),
        )
        .unwrap();
    assert_eq!(room[0].generation.max_und_tokens, 61);
    let past_candidates = refused(
        Params {
            logprobs: Some(21),
            ..params.clone()
        },
        tokens,
    );
    assert_eq!(past_candidates.param.as_deref(), Some("logprobs"));
    let past_vocabulary = refused(params, RequestPrompt::Tokens(vec![u32::MAX - 1]));
    assert_eq!(past_vocabulary.param.as_deref(), Some("prompt"));
}

fn openai_host() -> crate::process::ingress::handlers::HandlerHost {
    crate::process::ingress::handlers::HandlerHost::new(
        registry::tree_builtins().expect("the built-in packages build"),
        None,
        "/",
        crate::process::ingress::handlers::HandlerContext {
            models: vec!["qwen3-test".to_owned()],
            capabilities: b"{}".to_vec(),
            stats_json: b"[]".to_vec(),
            events_json: b"[]".to_vec(),
            ..crate::process::ingress::handlers::HandlerContext::default()
        },
    )
    .expect("instantiate HandlerHost")
}

/// `body` posted to `/v1/completions`: the handler's key and the request it accepted.
fn accept_completion(
    host: &mut crate::process::ingress::handlers::HandlerHost,
    body: &Value,
) -> (String, hlse::request::Request) {
    let body = body.to_string();
    let wire = format!(
        "POST /v1/completions HTTP/1.1\r\nHost: local\r\nContent-Length: {}\r\n\r\n{}",
        body.len(),
        body
    );
    match host.accept(wire.as_bytes()).unwrap() {
        crate::process::ingress::handlers::AcceptedFrame::Compute { key, request, .. } => {
            (key, request)
        }
        _ => panic!("expected a Compute frame for /v1/completions"),
    }
}

fn lower_completion(engine: &ChatEngine, body: &Value) -> Result<Vec<LoweredChatRequest>, Failure> {
    lower_completions(engine, body.to_string().as_bytes(), RequestId(1), None, 20)
}

/// `body` posted to `path` through the built-in OpenAI handler: the request it accepted, or
/// the failure its refusal states (its status and error document).
fn accept_openai(path: &str, body: &[u8]) -> Result<hlse::request::Request, Failure> {
    use crate::process::ingress::handlers::{AcceptedFrame, HandlerHost};

    thread_local! {
        static HOST: std::cell::RefCell<HandlerHost> = std::cell::RefCell::new(openai_host());
    }
    let mut wire = format!(
        "POST {path} HTTP/1.1\r\nHost: local\r\nContent-Length: {}\r\n\r\n",
        body.len()
    )
    .into_bytes();
    wire.extend_from_slice(body);

    match HOST.with(|host| host.borrow_mut().accept(&wire).unwrap()) {
        AcceptedFrame::Compute { request, .. } => Ok(request),
        AcceptedFrame::Reply { bytes, .. } | AcceptedFrame::Close { bytes, .. } => {
            let text = String::from_utf8_lossy(&bytes);
            let status = text[9..12].parse().expect("a status line");
            let error = json_document(&bytes)["error"].clone();
            Err(Failure {
                status,
                code: error["code"].as_str().unwrap_or_default().to_owned(),
                message: error["message"].as_str().unwrap_or_default().to_owned(),
                param: error["param"].as_str().map(str::to_owned),
            })
        }
        other => panic!("expected the handler to accept or refuse {path}, got {other:?}"),
    }
}

/// The choices `engine` lowers `body`, posted to `path` through the built-in OpenAI
/// handler, into: the handler's refusal, the engine's, or the lowered choices.
fn lower_posted(
    engine: &ChatEngine,
    path: &str,
    body: &[u8],
    request_id: RequestId,
    limits: Option<&GenerationLimits>,
    max_logprobs: u32,
) -> Result<Vec<LoweredChatRequest>, Failure> {
    let request = accept_openai(path, body)?;
    let Some(hlse::request::Action::Generate(generate)) = request.action() else {
        panic!("expected Action::Generate from {path}");
    };
    engine.lower_with_extras(
        &modules(),
        generate,
        &[],
        (request_id, 0),
        (limits, max_logprobs),
    )
}

/// The choice `engine` lowers the chat completion request `body` into.
fn lower_chat(
    engine: &ChatEngine,
    body: &[u8],
    request_id: RequestId,
    limits: Option<&GenerationLimits>,
    max_logprobs: u32,
) -> Result<LoweredChatRequest, Failure> {
    lower_posted(
        engine,
        "/v1/chat/completions",
        body,
        request_id,
        limits,
        max_logprobs,
    )
    .map(|mut choices| choices.remove(0))
}

/// The choices `engine` lowers the completion request `body` into.
fn lower_completions(
    engine: &ChatEngine,
    body: &[u8],
    request_id: RequestId,
    limits: Option<&GenerationLimits>,
    max_logprobs: u32,
) -> Result<Vec<LoweredChatRequest>, Failure> {
    lower_posted(
        engine,
        "/v1/completions",
        body,
        request_id,
        limits,
        max_logprobs,
    )
}

/// The session of the response to `choices`.
fn completion_session(
    _engine: &ChatEngine,
    key: String,
    request: hlse::request::Request,
    choices: Vec<LoweredChatRequest>,
) -> ChatFormatSession {
    let request = request.accepted();
    let mut sessions = choices.iter().enumerate().map(|(index, lowered)| {
        ChatFormatSession::new(
            key.clone(),
            request.clone(),
            lowered,
            10 + index as u64,
            1_000,
        )
    });
    let first = sessions.next().expect("one choice at least");
    ChatFormatSession::response(first, sessions.collect())
}

/// The events of a choice that generated `ids` and then ended for `reason`.
fn generated(
    choice: u32,
    prompt: usize,
    ids: &[u32],
    reason: FinishReason,
) -> Vec<(u32, u64, Event)> {
    let mut events = vec![(
        choice,
        2_000,
        Event::Scheduled {
            cached_tokens: 1,
            queued_at: 1_000.0,
            scheduled_at: 2_000.0,
        },
    )];
    for (index, &id) in ids.iter().enumerate() {
        events.push((
            choice,
            3_000 + index as u64,
            Event::TextToken { id, logprob: None },
        ));
    }
    events.push((
        choice,
        9_000,
        Event::Finished {
            reason,
            stop_reason: None,
            prompt_tokens: prompt,
            completion_tokens: ids.len(),
        },
    ));
    events
}

fn format(
    engine: &ChatEngine,
    host: &mut crate::process::ingress::handlers::HandlerHost,
    session: &mut ChatFormatSession,
    events: Vec<(u32, u64, Event)>,
) -> FormattedBatch {
    engine
        .format_events(
            session,
            Some(&modules()),
            None,
            |key, request, outputs| {
                host.respond_without_probe(key, request, outputs)
                    .map_err(|err| err.to_string())
            },
            events,
        )
        .unwrap()
}

fn json_document(wire: &[u8]) -> Value {
    let text = std::str::from_utf8(wire).unwrap();
    serde_json::from_str(text.split_once("\r\n\r\n").unwrap().1).unwrap()
}

/// The `data:` payloads of a streamed body's events.
fn sse(wire: &[u8]) -> Vec<String> {
    String::from_utf8_lossy(wire)
        .lines()
        .filter_map(|line| line.strip_prefix("data: "))
        .map(str::to_owned)
        .collect()
}

#[test]
fn streaming_session_compacts_decoded_tokens_to_bounded_context_window() {
    use crate::process::ingress::handlers::{HandlerContext, HandlerHost};

    let dir = fixture_checkpoint(false, None);
    let engine = engine(dir.path(), 256);
    let mut host = HandlerHost::new(
        registry::tree_builtins().expect("the built-in packages build"),
        None,
        "/",
        HandlerContext {
            models: vec!["qwen3-test".to_owned()],
            capabilities: b"{}".to_vec(),
            stats_json: b"[]".to_vec(),
            events_json: b"[]".to_vec(),
            ..HandlerContext::default()
        },
    )
    .expect("instantiate HandlerHost");
    let body = json!({
        "model": "qwen3-test",
        "prompt": "hi",
        "max_tokens": 64,
        "temperature": 0.0,
        "stream": true
    })
    .to_string();
    let req_wire = format!(
        "POST /v1/completions HTTP/1.1\r\nHost: local\r\nContent-Length: {}\r\n\r\n{}",
        body.len(),
        body
    );
    let crate::handlers::AcceptedFrame::Compute { key, request, .. } =
        host.accept(req_wire.as_bytes()).unwrap()
    else {
        panic!("expected Compute frame");
    };
    let lowered = lower_completions(&engine, body.as_bytes(), RequestId(9), None, 20)
        .unwrap()
        .remove(0);
    let mut session = ChatFormatSession::new(key, request, &lowered, 9, 1_000);
    let baseline_bytes = service::msgpack::encode(&session).unwrap().len();

    // Emit 500 tokens one step at a time: because streaming compacts already-decoded tokens to a
    // fixed context window, the serialized session size stays O(1) instead of growing linearly.
    for step in 0..500_u64 {
        let _ = format(
            &engine,
            &mut host,
            &mut session,
            vec![(
                0,
                1_000 + step,
                Event::TextToken {
                    id: 5,
                    logprob: None,
                },
            )],
        );
    }
    let after_500_bytes = service::msgpack::encode(&session).unwrap().len();
    assert!(
        after_500_bytes < baseline_bytes + 256,
        "streaming ChatFormatSession grew unexpectedly: baseline={baseline_bytes}, after_500={after_500_bytes}"
    );
}
