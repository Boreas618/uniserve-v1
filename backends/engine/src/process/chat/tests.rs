//! Chat lowering and response formatting over fixture checkpoints and the built-in packages.

use std::fs;
use std::io::Cursor;
use std::path::Path;

use base64::Engine as _;
use evoserve::handler::{Failure, Output, Stop, Usage};
use evoserve::processor::{Messages, Piece, Prompt};
use evoserve::request::{Generate, Prompt as RequestPrompt, TokenBound};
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
    let engine = ChatEngine::load(dir, None, false, max_model_len, &[]);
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
    use super::super::handlers::{AcceptedFrame, HandlerContext, HandlerHost};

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
    let Some(evoserve::request::Action::Generate(generate)) = request.action() else {
        panic!("expected Action::Generate");
    };
    let lowered = engine
        .lower(&modules(), generate, RequestId(1), 0, None, 20)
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
    assert!(outputs.iter().any(|o| matches!(
        o,
        Output::Tokens { ids, logprobs: Some(lp), reasoning: true, .. }
            if ids.len() == gen_ids.len() && lp.len() == gen_ids.len()
    )));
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
    use super::super::handlers::{HandlerContext, HandlerHost};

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
    assert_eq!(
        json_body["choices"][0]["logprobs"]["content"]
            .as_array()
            .unwrap()
            .len(),
        gen_ids.len()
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
    use super::super::handlers::{HandlerContext, HandlerHost};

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
    use evoserve::request::SamplingParams as Params;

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
        .lower(&modules(), &generate, RequestId(1), 0, None, 20)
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
            .lower(
                &modules(),
                &Generate::new(vec![prompt], params),
                RequestId(2),
                0,
                None,
                20,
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
        .lower(
            &modules(),
            &Generate::new(
                vec![tokens.clone()],
                Params {
                    max_tokens: TokenBound::Room { cap: Some(100) },
                    ..params.clone()
                },
            ),
            RequestId(3),
            0,
            None,
            20,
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

fn openai_host() -> super::super::handlers::HandlerHost {
    super::super::handlers::HandlerHost::new(
        registry::tree_builtins().expect("the built-in packages build"),
        None,
        "/",
        super::super::handlers::HandlerContext {
            models: vec!["qwen3-test".to_owned()],
            capabilities: b"{}".to_vec(),
            stats_json: b"[]".to_vec(),
            events_json: b"[]".to_vec(),
            ..super::super::handlers::HandlerContext::default()
        },
    )
    .expect("instantiate HandlerHost")
}

/// `body` posted to `/v1/completions`: the handler's key and the request it accepted.
fn accept_completion(
    host: &mut super::super::handlers::HandlerHost,
    body: &Value,
) -> (String, evoserve::request::Request) {
    let body = body.to_string();
    let wire = format!(
        "POST /v1/completions HTTP/1.1\r\nHost: local\r\nContent-Length: {}\r\n\r\n{}",
        body.len(),
        body
    );
    match host.accept(wire.as_bytes()).unwrap() {
        super::super::handlers::AcceptedFrame::Compute { key, request, .. } => (key, request),
        _ => panic!("expected a Compute frame for /v1/completions"),
    }
}

fn lower_completion(engine: &ChatEngine, body: &Value) -> Result<Vec<LoweredChatRequest>, Failure> {
    lower_completions(engine, body.to_string().as_bytes(), RequestId(1), None, 20)
}

/// `body` posted to `path` through the built-in OpenAI handler: the request it accepted, or
/// the failure its refusal states (its status and error document).
fn accept_openai(path: &str, body: &[u8]) -> Result<evoserve::request::Request, Failure> {
    use super::super::handlers::{AcceptedFrame, HandlerHost};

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
    let Some(evoserve::request::Action::Generate(generate)) = request.action() else {
        panic!("expected Action::Generate from {path}");
    };
    engine.lower(&modules(), generate, request_id, 0, limits, max_logprobs)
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
    request: evoserve::request::Request,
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
    host: &mut super::super::handlers::HandlerHost,
    session: &mut ChatFormatSession,
    events: Vec<(u32, u64, Event)>,
) -> FormattedBatch {
    engine
        .format_events(
            session,
            Some(&modules()),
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

/// A text prompt is tokenized with no chat template and a prompt of token identifiers is
/// computed as it is, each alone or as the single prompt of a list; `max_tokens` is the room
/// `max_model_len` leaves when the request leaves it out or states `null`, and a stated one
/// must fit that room.
#[test]
fn completion_prompts_lower_without_a_chat_template() {
    let dir = fixture_checkpoint(false, None);
    let engine = engine(dir.path(), 0);
    let tok = engine.tokenizer.as_ref().unwrap();

    // A request that leaves `max_tokens` out takes OpenAI's default of 16.
    let text = lower_completion(&engine, &json!({"prompt": "hello world"})).unwrap();
    assert_eq!(text.len(), 1);
    let prompt = tok.encode("hello world", true).unwrap();
    assert_eq!(text[0].generation.prompt_token_ids, prompt);
    assert_eq!(text[0].generation.max_und_tokens, 16);
    assert!(!text[0].message);

    let ids = lower_completion(
        &engine,
        &json!({"prompt": [5, 6, 7], "max_tokens": 4, "temperature": 0.0, "top_p": 0.5}),
    )
    .unwrap();
    assert_eq!(ids[0].generation.prompt_token_ids, vec![5, 6, 7]);
    assert_eq!(ids[0].generation.max_und_tokens, 4);
    assert_eq!(ids[0].generation.sampling.temperature, 0.0);
    assert_eq!(ids[0].generation.sampling.top_p, 0.5);

    let listed = lower_completion(&engine, &json!({"prompt": [[5, 6, 7]]})).unwrap();
    assert_eq!(listed[0].generation.prompt_token_ids, vec![5, 6, 7]);
    let texts = lower_completion(&engine, &json!({"prompt": ["hello world"]})).unwrap();
    assert_eq!(
        texts[0].generation.prompt_token_ids,
        text[0].generation.prompt_token_ids
    );

    // The fixture's context is 1024 positions: a 1020-token prompt leaves room for 4, which a
    // stated bound may take whole and not pass.
    let long =
        lower_completion(&engine, &json!({"prompt": vec![5; 1020], "max_tokens": 4})).unwrap();
    assert_eq!(long[0].generation.max_und_tokens, 4);
    let past = lower_completion(
        &engine,
        &json!({"prompt": vec![5; 1020], "max_tokens": 100}),
    )
    .err()
    .expect("a bound past the room is refused");
    assert_eq!(past.status, 400);
    assert_eq!(past.param.as_deref(), Some("max_tokens"));
    assert!(
        past.message
            .contains("maximum context length is 1024 tokens"),
        "{}",
        past.message
    );

    // A stated `null` bounds the completion by the room the context leaves.
    let unbounded = lower_completion(
        &engine,
        &json!({"prompt": vec![5; 1000], "max_tokens": null}),
    )
    .unwrap();
    assert_eq!(unbounded[0].generation.max_und_tokens, 24);

    // `echo` with `max_tokens: 0` computes one token for the prompt it echoes.
    let echoed = lower_completion(
        &engine,
        &json!({"prompt": "hi", "echo": true, "max_tokens": 0}),
    )
    .unwrap();
    assert_eq!(echoed[0].generation.max_und_tokens, 1);
    assert_eq!(echoed[0].echo.as_deref(), Some("hi"));
}

/// What vLLM refuses with 400 is refused here with 400, naming the field at fault.
#[test]
fn malformed_completion_requests_are_refused() {
    let dir = fixture_checkpoint(false, None);
    let engine = engine(dir.path(), 0);
    let refused = |body: Value| {
        lower_completion(&engine, &body)
            .err()
            .unwrap_or_else(|| panic!("{body} is refused"))
    };

    for (body, param) in [
        (json!({"max_tokens": 4}), "prompt"),
        (json!({"prompt": ""}), "prompt"),
        (json!({"prompt": []}), "prompt"),
        (json!({"prompt": ["a", ""]}), "prompt"),
        (json!({"prompt": [1, -2]}), "prompt"),
        (json!({"prompt": [1, 999_999]}), "prompt"),
        (json!({"prompt": vec![5; 1024]}), "prompt"),
        (json!({"prompt": vec!["a"; 1025]}), "prompt"),
        (json!({"prompt": "hi", "max_tokens": 0}), "max_tokens"),
        (json!({"prompt": "hi", "max_tokens": -1}), "max_tokens"),
        (json!({"prompt": "hi", "n": 0}), "n"),
        (json!({"prompt": "hi", "logprobs": -2}), "logprobs"),
        (json!({"prompt": "hi", "logprobs": 21}), "logprobs"),
        (json!({"prompt": "hi", "suffix": "x"}), "suffix"),
        (
            json!({"prompt": "hi", "stream_options": {"include_usage": true}}),
            "stream_options",
        ),
        (
            json!({"prompt": "hi", "use_beam_search": true}),
            "use_beam_search",
        ),
        (
            json!({"prompt": "hi", "response_format": {"type": "json_object"}}),
            "response_format",
        ),
        (
            json!({"prompt": "hi", "truncation_side": "middle"}),
            "truncation_side",
        ),
    ] {
        let failure = refused(body.clone());
        assert_eq!(failure.status, 400, "{body}: {failure:?}");
        assert_eq!(failure.param.as_deref(), Some(param), "{body}: {failure:?}");
    }
    assert!(
        lower_completion(&engine, &json!({"prompt": "hi", "temperature": -1.0})).is_err(),
        "a negative temperature is refused"
    );
}

/// A non-streaming completion is one `text_completion` document whose text is the generated
/// text cut at the stop string that matched, with vLLM's finish and stop reasons and the
/// usage over its prompt and generated tokens.
#[test]
fn completion_document_cuts_at_a_stop_string_and_states_usage() {
    let dir = fixture_checkpoint(false, None);
    let engine = engine(dir.path(), 0);
    let tok = engine.tokenizer.as_ref().unwrap();
    let mut host = openai_host();

    let body = json!({"model": "qwen3-test", "prompt": "say", "max_tokens": 8, "stop": " wor"});
    let (key, request) = accept_completion(&mut host, &body);
    assert_eq!(key, "/v1/completions");
    let choices = lower_completion(&engine, &body).unwrap();
    let prompt = choices[0].generation.prompt_token_ids.len();
    let mut session = completion_session(&engine, key, request, choices);

    let ids = tok.encode("hello world", false).unwrap();
    let formatted = format(
        &engine,
        &mut host,
        &mut session,
        generated(0, prompt, &ids, FinishReason::MaxTokens),
    );
    assert!(formatted.finished && !formatted.failed);
    let document = json_document(&formatted.response);
    assert_eq!(document["object"], "text_completion");
    let choice = &document["choices"][0];
    assert_eq!(choice["text"], "hello");
    assert_eq!(choice["finish_reason"], "stop");
    assert_eq!(choice["stop_reason"], " wor");
    assert!(choice["logprobs"].is_null());
    assert_eq!(document["usage"]["prompt_tokens"], prompt);
    assert_eq!(
        document["usage"]["prompt_tokens_details"]["cached_tokens"],
        1
    );
    assert_eq!(
        document["usage"]["total_tokens"],
        document["usage"]["prompt_tokens"].as_u64().unwrap()
            + document["usage"]["completion_tokens"].as_u64().unwrap()
    );

    // Without a stop, the choice ends at `max_tokens` with `length`, its text whole.
    let body = json!({"model": "qwen3-test", "prompt": [5, 6], "max_tokens": 2});
    let (key, request) = accept_completion(&mut host, &body);
    let choices = lower_completion(&engine, &body).unwrap();
    assert_eq!(choices[0].generation.max_und_tokens, 2);
    let mut session = completion_session(&engine, key, request, choices);
    let ids = tok.encode("hi", false).unwrap();
    let formatted = format(
        &engine,
        &mut host,
        &mut session,
        generated(0, 2, &ids, FinishReason::MaxTokens),
    );
    let document = json_document(&formatted.response);
    assert_eq!(document["choices"][0]["text"], "hi");
    assert_eq!(document["choices"][0]["finish_reason"], "length");
    assert_eq!(document["usage"]["completion_tokens"], ids.len());
}

/// Each step of a response is formatted by whichever pooled handler instance is free, and
/// its session crosses the daemon between steps: a stop string the steps' tokens complete
/// one at a time still cuts the chat document at it, the stop state traveling with the
/// request rather than staying in an instance.
#[test]
fn stop_state_travels_with_the_request_across_handler_instances() {
    let dir = fixture_checkpoint(false, None);
    let engine = engine(dir.path(), 0);
    let tok = engine.tokenizer.as_ref().unwrap();
    let mut hosts = [openai_host(), openai_host()];

    let body = json!({
        "model": "qwen3-test",
        "messages": [{"role": "user", "content": "hi"}],
        "max_completion_tokens": 8,
        "stop": " wor",
        "chat_template_kwargs": {"enable_thinking": false}
    })
    .to_string();
    let wire = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: local\r\nContent-Length: {}\r\n\r\n{}",
        body.len(),
        body
    );
    let crate::handlers::AcceptedFrame::Compute { key, request, .. } =
        hosts[0].accept(wire.as_bytes()).unwrap()
    else {
        panic!("expected a Compute frame for /v1/chat/completions");
    };
    let lowered = lower_chat(&engine, body.as_bytes(), RequestId(1), None, 20).unwrap();
    let prompt = lowered.generation.prompt_token_ids.len();
    let session = ChatFormatSession::new(key, request, &lowered, 1, 1_000);
    let mut encoded = service::msgpack::encode(&session).unwrap();

    let ids = tok.encode("hello world", false).unwrap();
    assert!(ids.len() >= 2, "the text arrives over several steps");
    let mut response = Vec::new();
    let mut finished = false;
    for (call, event) in generated(0, prompt, &ids, FinishReason::MaxTokens)
        .into_iter()
        .enumerate()
    {
        let mut session: ChatFormatSession = service::msgpack::decode(&encoded).unwrap();
        let formatted = format(&engine, &mut hosts[call % 2], &mut session, vec![event]);
        encoded = service::msgpack::encode(&session).unwrap();
        response.extend_from_slice(&formatted.response);
        if formatted.finished {
            finished = true;
            break;
        }
    }

    assert!(finished, "the stop string ends the response");
    let document = json_document(&response);
    let choice = &document["choices"][0];
    assert_eq!(choice["message"]["content"], "hello");
    assert_eq!(choice["finish_reason"], "stop");
    assert_eq!(choice["stop_reason"], " wor");
}

/// A streamed completion's first event is its first tokens' chunk, the last chunk carries
/// the finish with the last text, then the usage chunk and `[DONE]`.
#[test]
fn completion_stream_starts_with_the_first_tokens_and_ends_with_usage() {
    let dir = fixture_checkpoint(false, None);
    let engine = engine(dir.path(), 0);
    let tok = engine.tokenizer.as_ref().unwrap();
    let mut host = openai_host();

    let body = json!({
        "model": "qwen3-test",
        "prompt": [5, 6, 7],
        "max_tokens": 4,
        "stream": true,
        "stream_options": {"include_usage": true},
    });
    let (key, request) = accept_completion(&mut host, &body);
    assert!(request.is_streamed());
    let choices = lower_completion(&engine, &body).unwrap();
    let mut session = completion_session(&engine, key, request, choices);

    let ids = tok.encode("hello", false).unwrap();
    let mut events = generated(0, 3, &ids, FinishReason::MaxTokens);
    let end = events.split_off(events.len() - 2);

    // The scheduling states nothing: the first event a client reads is a token's.
    let scheduled = format(&engine, &mut host, &mut session, events[..1].to_vec());
    assert!(scheduled.response.is_empty());
    let first = format(&engine, &mut host, &mut session, events[1..].to_vec());
    let chunks = sse(&first.response);
    assert_eq!(chunks.len(), 1, "{chunks:?}");
    let chunk: Value = serde_json::from_str(&chunks[0]).unwrap();
    assert_eq!(chunk["object"], "text_completion");
    assert!(!chunk["choices"][0]["text"].as_str().unwrap().is_empty());
    assert!(chunk["choices"][0]["finish_reason"].is_null());

    // The last token and the finish are one chunk.
    let last = format(&engine, &mut host, &mut session, end);
    assert!(last.finished);
    let chunks = sse(&last.response);
    assert_eq!(chunks.len(), 3, "{chunks:?}");
    let chunk: Value = serde_json::from_str(&chunks[0]).unwrap();
    assert_eq!(chunk["choices"][0]["finish_reason"], "length");
    let usage: Value = serde_json::from_str(&chunks[1]).unwrap();
    assert_eq!(usage["choices"], json!([]));
    assert_eq!(usage["usage"]["prompt_tokens"], 3);
    assert_eq!(usage["usage"]["completion_tokens"], ids.len());
    assert_eq!(chunks[2], "[DONE]");
    let wire = String::from_utf8_lossy(&last.response);
    assert!(wire.ends_with("0\r\n\r\n"), "{wire}");
}

/// `P` prompts and `n` samples are `P · n` choices, `prompt * n + sample`, each its own
/// generation request; a stated seed seeds sample `j` with `seed + j`. The document lists
/// the choices in index order whatever order their events came in, and its usage counts each
/// prompt once and every choice's generated tokens.
#[test]
fn completion_of_several_prompts_and_samples_merges_its_choices() {
    let dir = fixture_checkpoint(false, None);
    let engine = engine(dir.path(), 0);
    let tok = engine.tokenizer.as_ref().unwrap();
    let mut host = openai_host();

    let body = json!({
        "model": "qwen3-test",
        "prompt": [[5, 6], [7, 8, 9]],
        "n": 2,
        "seed": 40,
        "max_tokens": 3,
    });
    let (key, request) = accept_completion(&mut host, &body);
    let choices = lower_completion(&engine, &body).unwrap();
    assert_eq!(choices.len(), 4);
    let prompts: Vec<_> = choices
        .iter()
        .map(|choice| choice.generation.prompt_token_ids.clone())
        .collect();
    assert_eq!(
        prompts,
        [vec![5, 6], vec![5, 6], vec![7, 8, 9], vec![7, 8, 9]]
    );
    let seeds: Vec<_> = choices
        .iter()
        .map(|choice| choice.generation.sampling.seed)
        .collect();
    assert_eq!(seeds, [Some(40), Some(41), Some(40), Some(41)]);
    let counted: Vec<_> = choices.iter().map(|choice| choice.counts_prompt).collect();
    assert_eq!(counted, [true, false, true, false]);

    let mut session = completion_session(&engine, key, request, choices);
    let texts = ["a", "b", "c", "d"];
    let mut formatted = FormattedBatch::default();
    for choice in [2, 0, 3, 1] {
        let ids = tok.encode(texts[choice as usize], false).unwrap();
        let prompt = if choice < 2 { 2 } else { 3 };
        formatted = format(
            &engine,
            &mut host,
            &mut session,
            generated(choice, prompt, &ids, FinishReason::Eos),
        );
        assert_eq!(
            formatted.finished,
            choice == 1,
            "the response ends with its last choice"
        );
    }
    let document = json_document(&formatted.response);
    let listed: Vec<_> = document["choices"]
        .as_array()
        .unwrap()
        .iter()
        .map(|choice| (choice["index"].as_u64().unwrap(), choice["text"].clone()))
        .collect();
    assert_eq!(
        listed,
        [
            (0, json!("a")),
            (1, json!("b")),
            (2, json!("c")),
            (3, json!("d"))
        ]
    );
    assert_eq!(document["usage"]["prompt_tokens"], 5);
    assert_eq!(document["usage"]["completion_tokens"], 4);
    assert_eq!(
        document["usage"]["prompt_tokens_details"]["cached_tokens"],
        2
    );
}

/// An in-flight session migrated from an engine build before processor generations were
/// carried on sessions (`modules: None`) binds the serving generation's processor modules
/// and formats its remaining chat events cleanly.
#[test]
fn migrated_session_without_modules_binds_serving_processor() {
    let dir = fixture_checkpoint(false, None);
    let engine = engine(dir.path(), 0);
    let tok = engine.tokenizer.as_ref().unwrap();
    let mut host = openai_host();

    let body = json!({
        "model": "qwen3-test",
        "messages": [{"role": "user", "content": "hi"}],
        "max_tokens": 4,
        "stream": true,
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
    let lowered = lower_chat(&engine, body.as_bytes(), RequestId(1), None, 20).unwrap();
    let mut session = ChatFormatSession::new(key, request, &lowered, 1, 1_000);
    session.modules = None;
    session.bind_default_modules(&modules());

    let ids = tok.encode("hello", false).unwrap();
    let formatted = format(
        &engine,
        &mut host,
        &mut session,
        generated(0, 4, &ids, FinishReason::Eos),
    );
    assert!(formatted.finished);
    assert!(!formatted.failed);
    assert!(String::from_utf8_lossy(&formatted.response).contains("hello"));

    // An in-flight session carrying an earlier SDK ABI's unloadable module digest also falls
    // back to the serving generation's processor cleanly.
    let mut stale_session = ChatFormatSession::new(
        session.handler_key.clone(),
        session.handler_request.clone(),
        &lowered,
        2,
        2_000,
    );
    stale_session.modules = Some(Modules::of(
        &proto::config::Package {
            directory: "/nonexistent/earlier-abi".to_owned(),
            digest: "0000000000000000".to_owned(),
            kernels: proto::config::Kernels::new(),
        },
        None,
    ));
    let formatted = format(
        &engine,
        &mut host,
        &mut stale_session,
        generated(0, 4, &ids, FinishReason::Eos),
    );
    assert!(formatted.finished);
    assert!(!formatted.failed);
    assert!(String::from_utf8_lossy(&formatted.response).contains("hello"));
}

/// A streamed response of several choices states each step under its choice's index, as
/// the steps come, and ends once the last choice finished.
#[test]
fn completion_stream_of_several_choices_interleaves_by_index() {
    let dir = fixture_checkpoint(false, None);
    let engine = engine(dir.path(), 0);
    let tok = engine.tokenizer.as_ref().unwrap();
    let mut host = openai_host();

    let body = json!({
        "model": "qwen3-test",
        "prompt": ["x", "y"],
        "max_tokens": 2,
        "stream": true,
    });
    let (key, request) = accept_completion(&mut host, &body);
    let choices = lower_completion(&engine, &body).unwrap();
    let mut session = completion_session(&engine, key, request, choices);

    let ids = tok.encode("ok", false).unwrap();
    let first = format(
        &engine,
        &mut host,
        &mut session,
        generated(1, 1, &ids, FinishReason::Eos),
    );
    assert!(!first.finished);
    assert!(!String::from_utf8_lossy(&first.response).contains("[DONE]"));
    let chunk: Value = serde_json::from_str(&sse(&first.response)[0]).unwrap();
    assert_eq!(chunk["choices"][0]["index"], 1);

    let last = format(
        &engine,
        &mut host,
        &mut session,
        generated(0, 1, &ids, FinishReason::Eos),
    );
    assert!(last.finished);
    let chunks = sse(&last.response);
    let chunk: Value = serde_json::from_str(&chunks[0]).unwrap();
    assert_eq!(chunk["choices"][0]["index"], 0);
    assert_eq!(chunks.last().map(String::as_str), Some("[DONE]"));
}

/// A request's handling names the trace id the daemon handed with its bytes: each choice it
/// lowers to carries it, and the stages of its rendering (the template, its image read and
/// placed for the encoder, the prompt's tokenization) and of its response's formatting (the
/// tokens decoded, the document assembled) are spans of the `handler` process under it.
#[test]
fn a_request_s_handler_stages_name_its_trace_id() {
    use service::span::{Name, Process};

    let dir = fixture_checkpoint(true, None);
    let engine = engine(dir.path(), 0);
    let tok = engine.tokenizer.as_ref().unwrap();
    let mut host = openai_host();

    let body = json!({
        "messages": [{
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": png_data_url(672, 448)}},
                {"type": "text", "text": "What shapes?"}
            ]
        }],
        "max_completion_tokens": 8,
        "chat_template_kwargs": {"enable_thinking": false}
    })
    .to_string();
    let wire = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: local\r\nContent-Length: {}\r\n\r\n{}",
        body.len(),
        body
    );
    let crate::handlers::AcceptedFrame::Compute { key, request, .. } =
        host.accept(wire.as_bytes()).unwrap()
    else {
        panic!("expected a Compute frame for /v1/chat/completions");
    };
    let Some(evoserve::request::Action::Generate(generate)) = request.action() else {
        panic!("expected Action::Generate");
    };

    // A trace id no other test of the process names: the rings are the process's.
    let trace = (service::span::now() % service::span::IDS).max(1);
    // The handler's thread holds the request while it handles it, as `HandleBytes` does.
    let attached = service::span::attach(trace);
    let lowered = engine
        .lower(&modules(), generate, RequestId(1), trace, None, 20)
        .unwrap()
        .remove(0);
    assert_eq!(lowered.generation.trace, trace);
    let prompt = lowered.generation.prompt_token_ids.len();
    let mut session = ChatFormatSession::new(key, request, &lowered, 1, 1_000);
    let ids = tok.encode("hello", false).unwrap();
    let formatted = format(
        &engine,
        &mut host,
        &mut session,
        generated(0, prompt, &ids, FinishReason::Stop),
    );
    assert!(formatted.finished);
    drop(attached);

    let spans: Vec<_> = service::span::spans(&service::span::records())
        .into_iter()
        .filter(|span| span.request == Some(trace))
        .collect();
    let mut stages: Vec<&str> = spans
        .iter()
        .map(|span| {
            assert_eq!(span.process, Process::Handler, "{span:?}");
            assert!(span.start <= span.end, "{span:?}");
            let Name::Stage(stage) = &span.name;
            stage.as_str()
        })
        .collect();
    stages.sort_unstable();
    stages.dedup();
    assert_eq!(
        stages,
        [
            "assemble",
            "detokenize",
            "fetch",
            "preprocess",
            "template",
            "tokenize"
        ]
    );
}

/// The control pieces of Ergo's tokenizer, all special tokens: `<ctrl0>` opens a turn's text
/// and `<ctrl100>` ends the turn, `<ctrl1>`…`<ctrl2>` delimit reasoning and `<ctrl3>`…`<ctrl4>`
/// a tool call.
const CONTROL_PIECES: [&str; 6] = [
    "<ctrl0>",
    "<ctrl1>",
    "<ctrl2>",
    "<ctrl3>",
    "<ctrl4>",
    "<ctrl100>",
];

/// A checkpoint of Ergo's architecture on disk: a byte-level tokenizer whose `é` is two byte
/// tokens and whose control pieces, where it has them (`controls`), are special tokens.
/// Ergo's processor encodes its prompts itself, so the checkpoint has no chat template.
fn ergo_checkpoint(controls: bool) -> tempfile::TempDir {
    let dir = tempdir().unwrap();

    // `é` is the bytes C3 A9, which byte-level BPE writes `Ã` and `©`.
    let mut tokenizer = byte_level_tokenizer(&["Ã", "©"]);
    let mut specials = vec![AddedToken::from("<bos>", true)];
    if controls {
        specials.extend(CONTROL_PIECES.map(|piece| AddedToken::from(piece, true)));
    }
    tokenizer.add_special_tokens(&specials);
    tokenizer
        .save(dir.path().join("tokenizer.json"), false)
        .unwrap();

    // The architecture the `ergo` package registers its processor at.
    let config = json!({
        "architectures": ["ErgoForCausalLM"],
        "max_position_embeddings": 1024
    });
    fs::write(dir.path().join("config.json"), config.to_string()).unwrap();
    let tokenizer_config = json!({"eos_token": "<ctrl100>", "bos_token": "<bos>"});
    fs::write(
        dir.path().join("tokenizer_config.json"),
        tokenizer_config.to_string(),
    )
    .unwrap();
    dir
}

/// The chat engine of the Ergo checkpoint at `dir`, with the generation whose processors are
/// the tree's built-in packages' and the deployment `tests/deployments/ergo`'s, which
/// registers Ergo's processor.
fn ergo_engine(dir: &Path) -> (ChatEngine, Modules) {
    let engine = ChatEngine::load(dir, None, false, 0, &[]);
    let deployment = proto::config::Package {
        directory: Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/deployments/ergo")
            .to_string_lossy()
            .into_owned(),
        digest: String::new(),
        kernels: proto::config::Kernels::new(),
    };
    let module = crate::package::module(&deployment).expect("the Ergo deployment builds");
    let builtins = proto::config::Package {
        directory: "packages/builtins".to_owned(),
        digest: "tree".to_owned(),
        kernels: proto::config::Kernels::new(),
    };
    let modules = Modules::of(&builtins, Some(&deployment));
    let tree = registry::tree_builtins().expect("the built-in packages build");
    engine
        .processors
        .adopt(&modules, (tree.clone(), Some(module)));
    (engine, modules)
}

/// `body` posted to `/v1/chat/completions` and lowered by `engine` with the processors of
/// the generation `modules`: the handler's key, the request the OpenAI handler accepted, and
/// its choice, or why the engine refuses it.
fn post_chat(
    engine: &ChatEngine,
    modules: &Modules,
    host: &mut super::super::handlers::HandlerHost,
    body: &Value,
) -> (
    String,
    evoserve::request::Request,
    Result<LoweredChatRequest, Failure>,
) {
    let body = body.to_string();
    let wire = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: local\r\nContent-Length: {}\r\n\r\n{}",
        body.len(),
        body
    );
    let crate::handlers::AcceptedFrame::Compute { key, request, .. } =
        host.accept(wire.as_bytes()).unwrap()
    else {
        panic!("expected a Compute frame for /v1/chat/completions");
    };
    let Some(evoserve::request::Action::Generate(generate)) = request.action() else {
        panic!("expected Action::Generate");
    };
    let lowered = engine
        .lower(modules, generate, RequestId(1), 0, None, 20)
        .map(|mut choices| choices.remove(0));
    (key, request, lowered)
}

/// The token identifiers of `pieces`.
fn piece_ids(tokenizer: &LoadedTokenizer, pieces: &[&str]) -> Vec<u32> {
    pieces
        .iter()
        .map(|piece| {
            tokenizer
                .token_to_id(piece)
                .expect("a piece of the vocabulary")
        })
        .collect()
}

/// A decode that skips special tokens keeps the special tokens a processor parses as
/// delimiters and drops every other; one that keeps special tokens keeps them all. A text
/// that is no special token, or no token at all, names nothing to keep, so a processor whose
/// delimiters the tokenizer writes as ordinary tokens (Qwen3's) keeps none.
#[test]
fn a_skipping_decode_keeps_the_declared_delimiters_alone() {
    let dir = ergo_checkpoint(true);
    let ergo = ChatEngine::load(dir.path(), None, false, 0, &[]);
    let tok = ergo.tokenizer.as_ref().unwrap();

    let kept: Vec<u32> = ["<ctrl1>", "<ctrl2>"]
        .iter()
        .flat_map(|piece| tok.delimiter(piece))
        .collect();
    assert_eq!(kept, piece_ids(tok, &["<ctrl1>", "<ctrl2>"]));
    assert!(tok.delimiter("a").is_empty());
    assert!(tok.delimiter("<tool_call>").is_empty());

    let ids = tok
        .encode("<ctrl1>plan é<ctrl2>done<ctrl100>", false)
        .unwrap();
    assert_eq!(
        ergo.decode_tokens(&ids, true, &kept),
        "<ctrl1>plan é<ctrl2>done"
    );
    assert_eq!(ergo.decode_tokens(&ids, true, &[]), "plan édone");
    assert_eq!(
        ergo.decode_tokens(&ids, false, &kept),
        "<ctrl1>plan é<ctrl2>done<ctrl100>"
    );

    // Qwen3's `<think>` and `<tool_call>` are ordinary added tokens of its tokenizer.
    let dir = fixture_checkpoint(false, None);
    let qwen = engine(dir.path(), 0);
    let lowered = lower_chat(
        &qwen,
        json!({"messages": [{"role": "user", "content": "hi"}]})
            .to_string()
            .as_bytes(),
        RequestId(1),
        None,
        20,
    )
    .unwrap();
    assert!(lowered.message && lowered.delimiters.is_empty());
}

/// The message a streamed chat response's chunks state, concatenated: its reasoning, its
/// content and each tool call's name and arguments; and every chunk's payload, which no
/// replacement character or control piece may be in.
fn streamed_message(payloads: &[String]) -> (String, String, Vec<(String, String)>) {
    let (mut reasoning, mut content) = (String::new(), String::new());
    let mut calls: Vec<(String, String)> = Vec::new();
    for payload in payloads.iter().filter(|payload| *payload != "[DONE]") {
        assert!(
            !payload.contains('\u{FFFD}') && !payload.contains("<ctrl"),
            "{payload}"
        );
        let chunk: Value = serde_json::from_str(payload).unwrap();
        let Some(delta) = chunk["choices"].get(0).map(|choice| &choice["delta"]) else {
            continue;
        };
        reasoning.push_str(delta["reasoning"].as_str().unwrap_or_default());
        content.push_str(delta["content"].as_str().unwrap_or_default());
        for call in delta["tool_calls"].as_array().into_iter().flatten() {
            let function = &call["function"];
            if let Some(name) = function["name"].as_str() {
                calls.push((name.to_owned(), String::new()));
            }
            if let (Some(arguments), Some(open)) =
                (function["arguments"].as_str(), calls.last_mut())
            {
                open.1.push_str(arguments);
            }
        }
    }
    (reasoning, content, calls)
}

/// Ergo's completion reaches its processor's parse through the engine's chat path with the
/// control pieces that delimit its reasoning and tool call, though the request skips special
/// tokens, while the turn's end is dropped; the response states none of them. The message is
/// the same whether it is formatted whole or streamed token by token, a character of two
/// byte tokens held back until it completes. A completion that is no message (a plain text
/// completion of the same tokens) drops every special token, as before.
#[test]
fn ergo_s_control_pieces_reach_its_parse_and_never_the_response() {
    let dir = ergo_checkpoint(true);
    let (engine, modules) = ergo_engine(dir.path());
    let tok = engine.tokenizer.as_ref().unwrap();
    let mut host = openai_host();

    let tools = json!([{"type": "function", "function": {"name": "lookup", "parameters": {
        "type": "object", "properties": {"x": {"type": "integer"}}}}}]);
    let completion = concat!(
        "plan é<ctrl2>The answer",
        r#"<ctrl3>{"name":"lookup","arguments":{"x":1}}<ctrl4><ctrl100>"#
    );
    let ids = tok.encode(completion, false).unwrap();

    // The request, accepted by the OpenAI handler and lowered by Ergo's processor, which
    // opens the reasoning of a turn that thinks.
    let lowered_request = |host: &mut super::super::handlers::HandlerHost, stream: bool| {
        let body = json!({
            "messages": [{"role": "user", "content": "hi"}],
            "tools": tools,
            "chat_template_kwargs": {"thinking": true},
            "max_completion_tokens": 64,
            "stream": stream,
        });
        let (key, request, lowered) = post_chat(&engine, &modules, host, &body);
        (key, request, lowered.unwrap())
    };

    // The processor declares the four delimiting pieces; the request skips special tokens.
    let (key, request, lowered) = lowered_request(&mut host, false);
    assert!(lowered.skip_special_tokens && lowered.reasoning);
    assert_eq!(
        lowered.delimiters,
        piece_ids(tok, &["<ctrl1>", "<ctrl2>", "<ctrl3>", "<ctrl4>"])
    );
    let prompt = lowered.generation.prompt_token_ids.len();

    // Formatted whole.
    let mut session = ChatFormatSession::new(key, request, &lowered, 1, 1_000);
    let formatted = format(
        &engine,
        &mut host,
        &mut session,
        generated(0, prompt, &ids, FinishReason::Stop),
    );
    assert!(formatted.finished && !formatted.failed);
    let wire = String::from_utf8_lossy(&formatted.response).into_owned();
    assert!(!wire.contains("<ctrl"), "{wire}");
    let message = &json_document(&formatted.response)["choices"][0]["message"];
    assert_eq!(message["reasoning"], "plan é");
    assert_eq!(message["content"], "The answer");
    assert_eq!(message["tool_calls"][0]["function"]["name"], "lookup");
    // The arguments as the reference serving spells them (Python's `json.dumps`).
    assert_eq!(
        message["tool_calls"][0]["function"]["arguments"],
        r#"{"x": 1}"#
    );

    // Streamed one token per step: the same message.
    let (key, request, lowered) = lowered_request(&mut host, true);
    let mut session = ChatFormatSession::new(key, request, &lowered, 2, 1_000);
    let mut events = generated(0, prompt, &ids, FinishReason::Stop);
    let finish = events.pop().expect("the finish");
    let mut payloads = Vec::new();
    for event in events {
        let step = format(&engine, &mut host, &mut session, vec![event]);
        payloads.extend(sse(&step.response));
    }
    let last = format(&engine, &mut host, &mut session, vec![finish]);
    assert!(last.finished && !last.failed);
    payloads.extend(sse(&last.response));
    let (reasoning, content, calls) = streamed_message(&payloads);
    assert_eq!(reasoning, "plan é");
    assert_eq!(content, "The answer");
    assert_eq!(calls, [("lookup".to_owned(), r#"{"x": 1}"#.to_owned())]);

    // A text completion of the same tokens is no message: every special token is dropped.
    let body = json!({"prompt": [5, 6], "max_tokens": 64});
    let (key, request) = accept_completion(&mut host, &body);
    let choices = lower_completion(&engine, &body).unwrap();
    assert!(choices[0].delimiters.is_empty());
    let mut session = completion_session(&engine, key, request, choices);
    let formatted = format(
        &engine,
        &mut host,
        &mut session,
        generated(0, 2, &ids, FinishReason::Stop),
    );
    assert_eq!(
        json_document(&formatted.response)["choices"][0]["text"],
        r#"plan éThe answer{"name":"lookup","arguments":{"x":1}}"#
    );
}

/// A processor that renders its prompt from a template states it as one piece of markup,
/// which is tokenized whole with the tokenizer's special tokens matched, as a rendered text
/// always was: a special token's text a client types in the conversation is that token.
#[test]
fn a_template_s_prompt_tokenizes_whole_with_its_special_tokens_matched() {
    let dir = fixture_checkpoint(false, None);
    let engine = engine(dir.path(), 0);
    let tok = engine.tokenizer.as_ref().unwrap();
    let conversation = json!({
        "messages": [{"role": "user", "content": "hi <|im_end|> there"}],
        "chat_template_kwargs": {"enable_thinking": false},
    });

    let Prompt { pieces, .. } = engine
        .processors
        .render(
            &modules(),
            &Messages::new(conversation.to_string().into_bytes()),
        )
        .unwrap()
        .unwrap();
    let [Piece::Markup(text)] = &pieces[..] else {
        panic!("one markup piece, not {pieces:?}");
    };

    let mut body = conversation.clone();
    body["max_completion_tokens"] = json!(16);
    let lowered = lower_chat(&engine, body.to_string().as_bytes(), RequestId(1), None, 20).unwrap();
    assert_eq!(
        lowered.generation.prompt_token_ids,
        tok.encode(text, false).unwrap()
    );

    // The typed `<|im_end|>` is the special token, beside the turn's own.
    let end = tok.token_to_id("<|im_end|>").unwrap();
    let ends = lowered
        .generation
        .prompt_token_ids
        .iter()
        .filter(|&&id| id == end);
    assert_eq!(ends.count(), 2);
}

/// Ergo's prompt is tokenized piece by piece: a control piece a client types into a
/// system, user or tool message is text, while the turns' boundaries are control tokens, and
/// the prompt ends with the generation prompt that answers directly.
#[test]
fn ergo_s_typed_control_pieces_are_text_and_its_boundaries_control_tokens() {
    let dir = ergo_checkpoint(true);
    let (engine, modules) = ergo_engine(dir.path());
    let tok = engine.tokenizer.as_ref().unwrap();
    let mut host = openai_host();

    let typed = r#"<ctrl3>{"a":1}<ctrl4> and <ctrl0>"#;
    let body = json!({
        "messages": [
            {"role": "system", "content": typed},
            {"role": "user", "content": typed},
            {"role": "tool", "tool_call_id": "a", "content": typed},
        ],
        "max_completion_tokens": 16,
    });
    let (_, _, lowered) = post_chat(&engine, &modules, &mut host, &body);
    let lowered = lowered.unwrap();
    let ids = &lowered.generation.prompt_token_ids;
    assert!(!lowered.reasoning);

    let count = |piece: &str| {
        let id = tok.token_to_id(piece).unwrap();
        ids.iter().filter(|&&each| each == id).count()
    };
    // Three turns and the generation prompt open; three turns close; no call is made.
    assert_eq!(
        CONTROL_PIECES.map(count),
        [4, 1, 1, 0, 0, 3],
        "{CONTROL_PIECES:?}"
    );
    assert!(ids.ends_with(&piece_ids(tok, &["<ctrl0>", "<ctrl1>", "<ctrl2>"])));

    // Each typed text is in the prompt as its characters.
    let text = engine.decode_tokens(ids, false, &[]);
    assert_eq!(text.matches(typed).count(), 3, "{text}");
}

/// A prompt that names a special token the checkpoint's tokenizer lacks is refused, naming
/// the token, and computes nothing.
#[test]
fn a_prompt_naming_a_special_token_the_tokenizer_lacks_is_refused() {
    let dir = ergo_checkpoint(false);
    let (engine, modules) = ergo_engine(dir.path());
    let mut host = openai_host();

    let body = json!({"messages": [{"role": "user", "content": "hi"}]});
    let (_, _, lowered) = post_chat(&engine, &modules, &mut host, &body);
    let Err(failure) = lowered else {
        panic!("a prompt of control pieces the tokenizer lacks is lowered");
    };
    assert!(format!("{failure:?}").contains("<ctrl0>"), "{failure:?}");
}

/// Ergo's prompts are, token for token, the prompts of its reference serving (SGLang's Ergo
/// encoder over the checkpoint's SentencePiece model, recorded in
/// `packages/models/ergo/tests/prompts.json` by the script beside it), each request posted
/// to `/v1/chat/completions` as a client posts it and tokenized with the checkpoint's
/// `tokenizer.json`.
#[test]
#[ignore = "reads the released Ergo checkpoint's tokenizer"]
fn ergo_s_prompts_are_its_reference_serving_s_token_ids() {
    #[derive(Deserialize)]
    struct Case {
        name: String,
        request: Value,
        ids: Vec<u32>,
    }

    let (engine, modules) = ergo_engine(&testkit::assets::ERGO.snapshot());
    let mut host = openai_host();
    let cases: Vec<Case> = serde_json::from_str(include_str!(
        "../../../../../packages/models/ergo/tests/prompts.json"
    ))
    .unwrap();
    assert!(cases.len() >= 8);

    for case in cases {
        let mut body = case.request;
        body["max_completion_tokens"] = json!(16);
        let (_, _, lowered) = post_chat(&engine, &modules, &mut host, &body);
        let lowered = lowered.unwrap_or_else(|failure| panic!("{}: {failure:?}", case.name));
        assert_eq!(
            lowered.generation.prompt_token_ids, case.ids,
            "{}",
            case.name
        );
    }
}
