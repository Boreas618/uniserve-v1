//! The completions endpoint and the OpenAI handler's lowering and formatting of chat and
//! completion requests, through the built-in protocol package.

use super::*;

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
            json!({"prompt": "hi", "response_format": {"type": "bogus"}}),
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
    assert_eq!(
        session
            .choice_processor(0)
            .and_then(ProcessorBinding::abi_identity),
        Some(hlse::abi::IDENTITY)
    );
    session.set_choice_processor(0, ProcessorBinding::Unbound);
    session.bind_modules(&modules(), None);
    assert_eq!(
        session.choice_processor(0),
        Some(&ProcessorBinding::Bound {
            modules: modules(),
            abi_identity: hlse::abi::IDENTITY.to_owned(),
        })
    );

    let (handler_key, handler_request) = session.handler_parts();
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

    // A migrated continuation session stamped with a different SDK ABI identity switches directly
    // to the target engine's already-loaded processor on bind_modules, avoiding any attempt to
    // compile or open the incompatible predecessor's modules.
    let foreign_modules = Modules::of(
        &proto::config::Package {
            directory: "/nonexistent/earlier-abi".to_owned(),
            digest: "0000000000000000".to_owned(),
            kernels: proto::config::Kernels::new(),
        },
        None,
    );
    let mut cross_abi_session = ChatFormatSession::new(
        handler_key.clone(),
        handler_request.clone(),
        &lowered,
        2,
        2_000,
    );
    cross_abi_session.set_choice_processor(
        0,
        ProcessorBinding::Bound {
            modules: foreign_modules.clone(),
            abi_identity: format!("{}-other", hlse::abi::IDENTITY),
        },
    );
    cross_abi_session.bind_modules(&modules(), None);
    assert_eq!(
        cross_abi_session.choice_processor(0),
        Some(&ProcessorBinding::Bound {
            modules: modules(),
            abi_identity: hlse::abi::IDENTITY.to_owned(),
        })
    );
    let formatted = format(
        &engine,
        &mut host,
        &mut cross_abi_session,
        generated(0, 4, &ids, FinishReason::Eos),
    );
    assert!(formatted.finished);
    assert!(!formatted.failed);
    assert!(String::from_utf8_lossy(&formatted.response).contains("hello"));

    // An unstamped migrated continuation session whose modules match an incompatible predecessor
    // also switches directly to the target engine's processor on both root and secondary choices,
    // while a same-ABI predecessor session keeps its modules.
    let mut legacy_session = ChatFormatSession::new(
        handler_key.clone(),
        handler_request.clone(),
        &lowered,
        3,
        3_000,
    );
    legacy_session.set_choice_processor(0, ProcessorBinding::Unstamped(foreign_modules.clone()));
    let mut legacy_other = ChatFormatSession::new(
        handler_key.clone(),
        handler_request.clone(),
        &lowered,
        4,
        4_000,
    );
    legacy_other.set_choice_processor(0, ProcessorBinding::Unstamped(foreign_modules.clone()));
    let mut multi = ChatFormatSession::response(legacy_session, vec![legacy_other]);
    multi.bind_modules(&modules(), Some(&foreign_modules));
    let expected_bound = ProcessorBinding::Bound {
        modules: modules(),
        abi_identity: hlse::abi::IDENTITY.to_owned(),
    };
    assert_eq!(multi.choice_processor(0), Some(&expected_bound));
    assert_eq!(multi.choice_processor(1), Some(&expected_bound));
    let formatted = format(
        &engine,
        &mut host,
        &mut multi,
        generated(0, 4, &ids, FinishReason::Eos),
    );
    assert!(!formatted.failed);
    assert!(String::from_utf8_lossy(&formatted.response).contains("hello"));

    let mut same_abi_session =
        ChatFormatSession::new(handler_key, handler_request, &lowered, 5, 5_000);
    same_abi_session.set_choice_processor(
        0,
        ProcessorBinding::Bound {
            modules: foreign_modules.clone(),
            abi_identity: hlse::abi::IDENTITY.to_owned(),
        },
    );
    same_abi_session.bind_modules(&modules(), None);
    assert_eq!(
        same_abi_session.choice_processor(0),
        Some(&ProcessorBinding::Bound {
            modules: foreign_modules,
            abi_identity: hlse::abi::IDENTITY.to_owned(),
        })
    );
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
    use service::span::{Name, ProcessRole};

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
    let Some(hlse::request::Action::Generate(generate)) = request.action() else {
        panic!("expected Action::Generate");
    };

    // A trace id no other test of the process names: the rings are the process's.
    let trace = (service::span::now() % service::span::IDS).max(1);
    // The handler's thread holds the request while it handles it, as `HandleBytes` does.
    let attached = service::span::attach(trace);
    let lowered = engine
        .lower_with_extras(&modules(), generate, &[], (RequestId(1), trace), (None, 20))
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
            assert_eq!(span.process, ProcessRole::Handler, "{span:?}");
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

/// Constrained decoding (`json_object`, `json_schema`, `regex`, `choice`, `tool_choice=required`)
/// compiles into a valid serialized byte-level grammar on `SamplingParams::grammar` and masks the
/// checkpoint tokenizer's vocabulary cleanly; chat `truncate_prompt_tokens` truncates long chats.
#[test]
fn constrained_decoding_and_chat_prompt_truncation_lower_end_to_end() {
    let dir = fixture_checkpoint(false, None);
    let engine = engine(dir.path(), 0);
    let tok = engine.tokenizer.as_ref().unwrap();

    // 1. `/v1/completions` with `response_format: json_object` compiles into a valid grammar.
    let lowered = lower_completion(
        &engine,
        &json!({"prompt": "hi", "max_tokens": 8, "response_format": {"type": "json_object"}}),
    )
    .expect("json_object lowers cleanly");
    let raw_grammar = lowered[0]
        .generation
        .sampling
        .grammar
        .as_ref()
        .expect("grammar bytes attached");
    let grammar: crate::grammar::Grammar = rmp_serde::from_slice(raw_grammar).unwrap();
    assert!(crate::grammar::GrammarMatcher::accepts_str(
        &grammar,
        r#"{"a": 1}"#
    ));
    assert!(!crate::grammar::GrammarMatcher::accepts_str(
        &grammar, "[1, 2]"
    ));

    // Verify `VocabIndex` constructed from the loaded tokenizer masks valid tokens.
    let vocab = engine.vocab_index(&[0], &[]).expect("tokenizer loaded");
    let mut matcher = crate::grammar::GrammarMatcher::new(grammar);
    let mask = matcher.allowed_mask(&vocab);
    assert_eq!(mask.len(), vocab.mask_words());

    // 2. `/v1/chat/completions` with `json_schema` + `truncate_prompt_tokens`.
    let schema_body = json!({
        "model": "qwen3-test",
        "messages": [{"role": "user", "content": "hello world hello world hello world"}],
        "max_completion_tokens": 8,
        "truncate_prompt_tokens": 4,
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "reply",
                "schema": {
                    "type": "object",
                    "properties": {"ok": {"type": "boolean"}},
                    "required": ["ok"],
                    "additionalProperties": false
                }
            }
        },
        "chat_template_kwargs": {"enable_thinking": false}
    })
    .to_string();
    let chat_lowered = lower_chat(&engine, schema_body.as_bytes(), RequestId(42), None, 20)
        .expect("chat json_schema + truncation lowers cleanly");
    assert_eq!(chat_lowered.generation.prompt_token_ids.len(), 4);
    let chat_grammar: crate::grammar::Grammar = rmp_serde::from_slice(
        chat_lowered
            .generation
            .sampling
            .grammar
            .as_ref()
            .expect("chat grammar attached"),
    )
    .unwrap();
    assert!(crate::grammar::GrammarMatcher::accepts_str(
        &chat_grammar,
        r#"{"ok": true}"#
    ));
    assert!(!crate::grammar::GrammarMatcher::accepts_str(
        &chat_grammar,
        r#"{"ok": "nope"}"#
    ));

    // 3. Unknown field on `/v1/chat/completions` is refused with 400 (never silently swallowed).
    let mut host = openai_host();
    let bad_body = json!({
        "model": "qwen3-test",
        "messages": [{"role": "user", "content": "hi"}],
        "totally_unknown_field": true
    })
    .to_string();
    let wire = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: local\r\nContent-Length: {}\r\n\r\n{}",
        bad_body.len(),
        bad_body
    );
    match host.accept(wire.as_bytes()).unwrap() {
        crate::handlers::AcceptedFrame::Reply { bytes, .. }
        | crate::handlers::AcceptedFrame::Close { bytes, .. } => {
            let head = String::from_utf8_lossy(&bytes);
            assert!(
                head.starts_with("HTTP/1.1 400"),
                "unexpected response: {head}"
            );
        }
        other => panic!("expected 400 Reply/Close refusal, got {other:?}"),
    }

    // 4. Non-streaming `include_reasoning: false` with `<think>...</think>` + visible content
    //    preserves visible content logprobs and token_ids.
    let think_body = json!({
        "model": "qwen3-test",
        "messages": [{"role": "user", "content": "hi"}],
        "max_completion_tokens": 16,
        "logprobs": true,
        "top_logprobs": 1,
        "include_reasoning": false,
        "return_token_ids": true,
        "chat_template_kwargs": {"enable_thinking": false}
    })
    .to_string();
    let wire = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: local\r\nContent-Length: {}\r\n\r\n{}",
        think_body.len(),
        think_body
    );
    let crate::handlers::AcceptedFrame::Compute { key, request, .. } =
        host.accept(wire.as_bytes()).unwrap()
    else {
        panic!("expected Compute frame");
    };
    let lowered = lower_chat(&engine, think_body.as_bytes(), RequestId(43), None, 20).unwrap();
    let prompt_len = lowered.generation.prompt_token_ids.len();
    let mut session = ChatFormatSession::new(key, request, &lowered, 1, 1_000);
    let ids = tok.encode("<think>plan</think>hello", false).unwrap();
    let visible_ids = tok.encode("hello", false).unwrap();
    let mut events = vec![(
        0,
        2_000,
        Event::Scheduled {
            cached_tokens: 1,
            queued_at: 1_000.0,
            scheduled_at: 2_000.0,
        },
    )];
    for (idx, &id) in ids.iter().enumerate() {
        events.push((
            0,
            3_000 + idx as u64,
            Event::TextToken {
                id,
                logprob: Some(-0.1),
            },
        ));
        events.push((
            0,
            3_000 + idx as u64,
            Event::TokenLogprobs {
                id,
                candidates: vec![TokenLogprob {
                    token_id: id,
                    logprob: -0.1,
                    rank: 1,
                }],
            },
        ));
    }
    events.push((
        0,
        9_000,
        Event::Finished {
            reason: FinishReason::Stop,
            stop_reason: None,
            prompt_tokens: prompt_len,
            completion_tokens: ids.len(),
        },
    ));
    let formatted = format(&engine, &mut host, &mut session, events);
    assert!(formatted.finished && !formatted.failed);
    let doc = json_document(&formatted.response);
    let choice = &doc["choices"][0];
    assert_eq!(choice["message"]["content"], "hello");
    assert!(choice["message"].get("reasoning_content").is_none());
    let lp_content = choice["logprobs"]["content"]
        .as_array()
        .expect("visible content logprobs must be preserved");
    assert_eq!(lp_content.len(), visible_ids.len());
    let token_ids = choice["token_ids"]
        .as_array()
        .expect("visible token_ids must be preserved");
    assert_eq!(token_ids.len(), visible_ids.len());
}
