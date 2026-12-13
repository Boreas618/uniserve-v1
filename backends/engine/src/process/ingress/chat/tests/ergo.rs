//! Ergo's processor over a checkpoint of its tokenizer: its control pieces, special tokens and
//! the prompts of its reference serving.

use super::*;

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
    let engine = ChatEngine::load(dir, None, false, 0, &Default::default());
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
    host: &mut crate::process::ingress::handlers::HandlerHost,
    body: &Value,
) -> (
    String,
    hlse::request::Request,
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
    let Some(hlse::request::Action::Generate(generate)) = request.action() else {
        panic!("expected Action::Generate");
    };
    let lowered = engine
        .lower_with_extras(modules, generate, &[], (RequestId(1), 0), (None, 20))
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
    let ergo = ChatEngine::load(dir.path(), None, false, 0, &Default::default());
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
    let lowered_request = |host: &mut crate::process::ingress::handlers::HandlerHost,
                           stream: bool| {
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
    let [PromptItem::Markup(text)] = &pieces[..] else {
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
#[ignore = "[hw:checkpoint] reads the released Ergo checkpoint's tokenizer"]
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
        "../../../../../../../packages/models/ergo/tests/prompts.json"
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
