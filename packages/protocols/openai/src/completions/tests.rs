//! The completion endpoint's documents and chunks, checked against the fields vLLM's completion
//! protocol (`vllm/entrypoints/openai/completion/protocol.py`) names.

use std::collections::BTreeSet;

use hlse::request::TokenBound;

use super::*;

const MODEL: &str = "qwen3-test";

fn served() -> Vec<String> {
    vec![MODEL.to_owned()]
}

fn http_request(body: &Value) -> http::Request {
    http::Request::new(
        "POST",
        "/v1/completions",
        Vec::new(),
        body.to_string().into_bytes(),
    )
}

fn accept(body: &Value) -> Request {
    Completions
        .accept_http_with(&http_request(body), &served(), 1_700_000_000_000_000_000)
        .expect("the request is accepted")
}

fn json_body(wire: &[u8]) -> Value {
    let split = wire
        .windows(4)
        .position(|window| window == b"\r\n\r\n")
        .expect("HTTP response separator");
    serde_json::from_slice(&wire[split + 4..]).expect("JSON response body")
}

/// The `data:` payloads of a streamed response's events.
fn events(wire: &[u8]) -> Vec<String> {
    String::from_utf8_lossy(wire)
        .lines()
        .filter_map(|line| line.strip_prefix("data: "))
        .map(str::to_owned)
        .collect()
}

fn keys(value: &Value) -> BTreeSet<String> {
    value
        .as_object()
        .expect("a JSON object")
        .keys()
        .cloned()
        .collect()
}

fn names(names: &[&str]) -> BTreeSet<String> {
    names.iter().map(|&name| name.to_owned()).collect()
}

fn candidate(token_id: u32, token: &str, logprob: f32, rank: u32) -> Logprob {
    Logprob {
        token_id,
        token: token.to_owned(),
        logprob,
        rank,
    }
}

fn usage(prompt: u32, completion: u32) -> Usage {
    Usage {
        prompt_tokens: prompt,
        completion_tokens: completion,
        cached_tokens: 2,
    }
}

fn finished(reason: &str, stop: Option<Stop>, prompt: u32, completion: u32) -> Output {
    Output::Finished {
        reason: reason.to_owned(),
        stop,
        tool_calls: 0,
        usage: usage(prompt, completion),
    }
}

fn done(prompt: u32, completion: u32) -> Output {
    Output::Done(usage(prompt, completion))
}

fn prompt(token_ids: Vec<u32>) -> Output {
    let prompt_tokens = u32::try_from(token_ids.len()).unwrap_or(u32::MAX);
    Output::Prompt {
        token_ids,
        logprobs: None,
        echo: None,
        prompt_tokens,
        cached_tokens: 0,
    }
}

fn tokens(ids: Vec<u32>) -> Output {
    Output::Tokens {
        ids,
        logprobs: None,
        reasoning: false,
        offset: 0,
    }
}

/// A document names vLLM's fields: `text_completion` with `id`, `created`, `model`, `choices`
/// and `usage`; each choice its `index`, `text`, `logprobs`, `finish_reason`, `stop_reason`,
/// `token_ids`, `prompt_logprobs` and `prompt_token_ids`, `null` where the request asked for
/// none; usage the prompt's, the completion's and their total, with the cached prompt tokens.
#[test]
fn document_names_vllm_fields_and_states_usage() {
    let request = accept(&json!({"model": MODEL, "prompt": "hi", "max_tokens": 4}));
    let outputs = [
        prompt(vec![1, 2, 3]),
        Output::Text("hello".to_owned()),
        tokens(vec![7, 8]),
        finished("stop", Some(Stop::Text("!".to_owned())), 3, 2),
        done(3, 2),
    ];
    let document = json_body(&Completions.respond(&request, &outputs).bytes);

    assert_eq!(
        keys(&document),
        names(&["id", "object", "created", "model", "choices", "usage"])
    );
    assert_eq!(document["object"], "text_completion");
    assert_eq!(document["model"], MODEL);
    assert_eq!(document["created"], 1_700_000_000);
    assert!(document["id"].as_str().unwrap().starts_with("cmpl-"));

    let choice = &document["choices"][0];
    assert_eq!(
        keys(choice),
        names(&[
            "index",
            "text",
            "logprobs",
            "finish_reason",
            "stop_reason",
            "token_ids",
            "prompt_logprobs",
            "prompt_token_ids",
        ])
    );
    assert_eq!(choice["index"], 0);
    assert_eq!(choice["text"], "hello");
    assert_eq!(choice["finish_reason"], "stop");
    assert_eq!(choice["stop_reason"], "!");
    assert!(choice["logprobs"].is_null());
    assert!(choice["token_ids"].is_null());
    assert!(choice["prompt_token_ids"].is_null());

    assert_eq!(
        document["usage"],
        json!({
            "prompt_tokens": 3,
            "completion_tokens": 2,
            "total_tokens": 5,
            "prompt_tokens_details": {"cached_tokens": 2},
        })
    );
}

/// A streamed response is one `text_completion` chunk per step, the step's text and its end in
/// one; with `stream_options.include_usage` a chunk of no choices states the usage, and
/// `[DONE]` ends the stream.
#[test]
fn stream_chunks_carry_text_finish_then_usage_and_done() {
    let request = accept(&json!({
        "model": MODEL,
        "prompt": [1, 2, 3],
        "stream": true,
        "stream_options": {"include_usage": true},
        "return_token_ids": true,
    }));
    assert!(request.is_streamed());

    let head = String::from_utf8(Completions.respond(&request, &[]).bytes).unwrap();
    assert!(head.starts_with("HTTP/1.1 200 OK\r\n"), "{head}");
    assert!(head.contains("text/event-stream"), "{head}");

    let first = events(
        &Completions
            .respond(
                &request,
                &[
                    prompt(vec![1, 2, 3]),
                    Output::Text("hel".to_owned()),
                    tokens(vec![7]),
                ],
            )
            .bytes,
    );
    assert_eq!(first.len(), 1, "{first:?}");
    let chunk: Value = serde_json::from_str(&first[0]).unwrap();
    assert_eq!(
        keys(&chunk),
        names(&["id", "object", "created", "model", "choices"])
    );
    assert_eq!(chunk["object"], "text_completion");
    let choice = &chunk["choices"][0];
    assert_eq!(
        keys(choice),
        names(&[
            "index",
            "text",
            "logprobs",
            "finish_reason",
            "stop_reason",
            "prompt_token_ids",
            "token_ids",
        ])
    );
    assert_eq!(choice["text"], "hel");
    assert!(choice["finish_reason"].is_null());
    assert_eq!(choice["prompt_token_ids"], json!([1, 2, 3]));
    assert_eq!(choice["token_ids"], json!([7]));

    let last = events(
        &Completions
            .respond(
                &request,
                &[
                    Output::Text("lo".to_owned()),
                    tokens(vec![8]),
                    finished("length", None, 3, 2),
                    done(3, 2),
                ],
            )
            .bytes,
    );
    assert_eq!(last.len(), 3, "{last:?}");
    let chunk: Value = serde_json::from_str(&last[0]).unwrap();
    assert_eq!(chunk["choices"][0]["text"], "lo");
    assert_eq!(chunk["choices"][0]["finish_reason"], "length");
    assert!(chunk["choices"][0]["stop_reason"].is_null());
    assert!(chunk["choices"][0]["prompt_token_ids"].is_null());

    let usage: Value = serde_json::from_str(&last[1]).unwrap();
    assert_eq!(
        keys(&usage),
        names(&["id", "object", "created", "model", "choices", "usage"])
    );
    assert_eq!(usage["choices"], json!([]));
    assert_eq!(usage["usage"]["prompt_tokens"], 3);
    assert_eq!(usage["usage"]["completion_tokens"], 2);
    assert_eq!(usage["usage"]["total_tokens"], 5);
    assert_eq!(usage["usage"]["prompt_tokens_details"]["cached_tokens"], 2);
    assert_eq!(last[2], "[DONE]");
}

/// `logprobs: k` lists each token with its offset, its log probability and its `k + 1` most
/// likely candidates; an echo lists the prompt's positions first, the first unscored, and
/// prepends the prompt's text.
#[test]
fn echo_with_logprobs_lists_prompt_positions_then_generated_ones() {
    let request = accept(&json!({
        "model": MODEL,
        "prompt": "ab",
        "echo": true,
        "logprobs": 1,
    }));
    let outputs = [
        Output::Prompt {
            token_ids: vec![10, 11],
            logprobs: Some(vec![vec![
                candidate(11, "b", -0.5, 2),
                candidate(12, "c", -0.25, 1),
                candidate(13, "d", -3.0, 3),
            ]]),
            echo: Some(Echo {
                text: "ab".to_owned(),
                tokens: vec!["a".to_owned(), "b".to_owned()],
            }),
            prompt_tokens: 2,
            cached_tokens: 0,
        },
        Output::Text("é!".to_owned()),
        Output::Tokens {
            ids: vec![20, 21],
            logprobs: Some(vec![
                vec![candidate(20, "é", -0.1, 1), candidate(22, "x", -2.0, 2)],
                vec![candidate(21, "!", f32::NEG_INFINITY, 9)],
            ]),
            reasoning: false,
            offset: 2,
        },
        finished("length", None, 2, 2),
        done(2, 2),
    ];
    let document = json_body(&Completions.respond(&request, &outputs).bytes);
    let choice = &document["choices"][0];

    assert_eq!(choice["text"], "abé!");
    assert_eq!(
        choice["logprobs"],
        json!({
            "text_offset": [0, 1, 2, 3],
            "token_logprobs": [null, -0.5, -0.1, -9999.0],
            "tokens": ["a", "b", "é", "!"],
            "top_logprobs": [
                null,
                {"b": -0.5, "c": -0.25},
                {"é": -0.1, "x": -2.0},
                {"!": -9999.0},
            ],
        })
    );
    // The prompt's scores, by token identifier, as vLLM's choice states them.
    assert_eq!(choice["prompt_logprobs"][0], Value::Null);
    assert_eq!(
        choice["prompt_logprobs"][1]["12"],
        json!({"logprob": -0.25, "rank": 1, "decoded_token": "c"})
    );
}

/// `echo` with `max_tokens: 0` responds with the prompt alone: the token computed for it is
/// neither in the text nor listed.
#[test]
fn echo_with_no_max_tokens_responds_with_the_prompt_alone() {
    let request = accept(&json!({
        "model": MODEL,
        "prompt": "ab",
        "echo": true,
        "max_tokens": 0,
    }));
    let outputs = [
        Output::Prompt {
            token_ids: vec![10, 11],
            logprobs: None,
            echo: Some(Echo {
                text: "ab".to_owned(),
                tokens: Vec::new(),
            }),
            prompt_tokens: 2,
            cached_tokens: 0,
        },
        Output::Text("zz".to_owned()),
        tokens(vec![30]),
        finished("length", None, 2, 1),
        done(2, 1),
    ];
    let document = json_body(&Completions.respond(&request, &outputs).bytes);
    assert_eq!(document["choices"][0]["text"], "ab");
    assert_eq!(document["usage"]["completion_tokens"], 1);
}

/// A failure responds with OpenAI's error document and its status, and ends a stream with the
/// document and `[DONE]`.
#[test]
fn failure_responds_with_error_document() {
    let failed = Failure {
        status: 400,
        code: "invalid_request_error".to_owned(),
        message: "max_tokens must be at least 1, got 0.".to_owned(),
        param: Some("max_tokens".to_owned()),
    };

    let request = accept(&json!({"model": MODEL, "prompt": "hi"}));
    let wire = Completions
        .respond(&request, &[Output::Failed(failed.clone())])
        .bytes;
    assert!(wire.starts_with(b"HTTP/1.1 400 Bad Request\r\n"));
    let document = json_body(&wire);
    assert_eq!(document["error"]["param"], "max_tokens");
    assert_eq!(document["error"]["type"], "invalid_request_error");

    let streamed = accept(&json!({"model": MODEL, "prompt": "hi", "stream": true}));
    let stream = events(
        &Completions
            .respond(&streamed, &[Output::Failed(failed)])
            .bytes,
    );
    assert_eq!(stream.len(), 2, "{stream:?}");
    assert!(stream[0].contains("\"error\""), "{stream:?}");
    assert_eq!(stream[1], "[DONE]");
}

/// A request the endpoint refuses before computing: a method other than `POST` (405), a body
/// that is not JSON (400) and a model the deployment does not serve (404).
#[test]
fn malformed_requests_are_refused_before_computing() {
    let refused = |request: http::Request| {
        Completions
            .accept_http_with(&request, &served(), 1)
            .expect_err("the request is refused")
    };

    let method = refused(http::Request::new(
        "GET",
        "/v1/completions",
        Vec::new(),
        Vec::new(),
    ));
    assert_eq!(method.status(), 405);

    let json = refused(http::Request::new(
        "POST",
        "/v1/completions",
        Vec::new(),
        b"{not json".to_vec(),
    ));
    assert_eq!(json.status(), 400);

    let model = refused(http_request(&json!({"model": "other", "prompt": "hi"})));
    assert_eq!(model.status(), 404);
    let document: Value = serde_json::from_slice(model.bytes()).unwrap();
    assert_eq!(document["error"]["code"], "model_not_found");
}

/// A completion is named `cmpl-` and the request's `x-request-id`, else the `request_id` its
/// body states, else a generated identifier unique to it.
#[test]
fn completion_ids_follow_header_then_body_then_generated() {
    let id = |headers: Vec<(String, String)>, body: Value, request_id: u64| {
        let request = Completions
            .accept_http_with(
                &http::Request::new(
                    "POST",
                    "/v1/completions",
                    headers,
                    body.to_string().into_bytes(),
                ),
                &served(),
                7,
            )
            .unwrap();
        assert!(
            request.extras().is_empty(),
            "built-in completions handler must keep internal fields in Request::state, not extras"
        );
        let mut assigned = Request::new(hlse::request::RequestId(request_id), None);
        assigned.keep(request.state().to_vec());
        Fields::read(&assigned).unwrap().id
    };

    let header = vec![("x-request-id".to_owned(), "req-1".to_owned())];
    assert_eq!(
        id(header, json!({"prompt": "hi", "request_id": "body-1"}), 1),
        "cmpl-req-1"
    );
    assert_eq!(
        id(
            Vec::new(),
            json!({"prompt": "hi", "request_id": "body-1"}),
            2
        ),
        "cmpl-body-1"
    );
    let first = id(Vec::new(), json!({"prompt": "hi"}), 3);
    let second = id(Vec::new(), json!({"prompt": "hi"}), 4);
    assert!(first.starts_with("cmpl-") && first.len() > "cmpl-".len());
    assert_ne!(first, second);
}

/// A request of two prompts and two samples has four choices, `prompt * n + sample`: a stream
/// interleaves their chunks by index as their steps come and ends once all four finished, with
/// the usage over them; a document lists them in index order.
#[test]
fn several_choices_interleave_in_a_stream_and_merge_in_a_document() {
    let body = json!({"model": MODEL, "prompt": ["a", "b"], "n": 2, "max_tokens": 2});
    let step = |index: u32, text: &str, end: bool| {
        let mut outputs = vec![
            Output::Choice(index),
            Output::Text(text.to_owned()),
            tokens(vec![index]),
        ];
        if end {
            outputs.push(finished("length", None, 1, 2));
        }
        outputs
    };

    let mut stream_body = body.clone();
    stream_body["stream"] = json!(true);
    stream_body["stream_options"] = json!({"include_usage": true});
    let streamed = accept(&stream_body);
    let mut indices = Vec::new();
    for (index, end) in [(2, false), (0, true), (3, true), (1, true)] {
        let wire = Completions.respond(&streamed, &step(index, "x", end)).bytes;
        for payload in events(&wire) {
            let chunk: Value = serde_json::from_str(&payload).unwrap();
            indices.push(chunk["choices"][0]["index"].as_u64().unwrap());
        }
        assert!(
            !String::from_utf8_lossy(&wire).contains("[DONE]"),
            "a stream ends only once every choice finished"
        );
    }
    assert_eq!(indices, [2, 0, 3, 1]);
    let mut last = step(2, "y", true);
    last.push(done(2, 8));
    let end = events(&Completions.respond(&streamed, &last).bytes);
    assert_eq!(end.len(), 3, "{end:?}");
    let usage: Value = serde_json::from_str(&end[1]).unwrap();
    assert_eq!(usage["usage"]["prompt_tokens"], 2);
    assert_eq!(usage["usage"]["completion_tokens"], 8);
    assert_eq!(end[2], "[DONE]");

    let request = accept(&body);
    let mut outputs: Vec<Output> = [3, 1, 0, 2]
        .into_iter()
        .flat_map(|index| step(index, &index.to_string(), true))
        .collect();
    outputs.push(done(2, 8));
    let document = json_body(&Completions.respond(&request, &outputs).bytes);
    let choices = document["choices"].as_array().unwrap();
    assert_eq!(choices.len(), 4);
    for (position, choice) in choices.iter().enumerate() {
        assert_eq!(choice["index"], position);
        assert_eq!(choice["text"], position.to_string());
    }
    assert_eq!(document["usage"]["total_tokens"], 10);
}

/// A completion with stop strings answers each choice from its own earlier steps, which the
/// base hands back with the request: a stop string the choices' step texts complete together
/// ends that choice before it, and the document lists every choice once all of them ended.
#[test]
fn stop_strings_across_steps_end_each_choice_before_them() {
    let mut request = accept(&json!({
        "model": MODEL,
        "prompt": "hi",
        "n": 2,
        "stop": ["END"],
    }));
    assert!(request.is_streamed(), "stop criteria are read step by step");
    let mut respond = |outputs: &[Output]| {
        let response = Completions.respond(&request, outputs);
        request.keep(response.state.clone());
        response
    };

    let head = respond(&[]);
    assert!(
        !head.finished && head.bytes.is_empty(),
        "a document waits for its end"
    );

    let first = respond(&[
        Output::Choice(0),
        prompt(vec![1, 2]),
        Output::Text("say EN".to_owned()),
        tokens(vec![3, 4]),
        Output::Choice(1),
        prompt(vec![1, 2]),
        Output::Text("other".to_owned()),
        tokens(vec![5]),
    ]);
    assert!(!first.finished && first.bytes.is_empty());

    let ended = respond(&[
        Output::Choice(0),
        Output::Text("D more".to_owned()),
        tokens(vec![6, 7]),
        Output::Choice(1),
        Output::Text(" END".to_owned()),
        tokens(vec![8]),
    ]);
    assert!(ended.finished);
    assert!(ended.state.is_empty(), "a finished response keeps nothing");

    let document = json_body(&ended.bytes);
    let choices = document["choices"].as_array().unwrap();
    assert_eq!(choices.len(), 2);
    assert_eq!(choices[0]["text"], "say ");
    assert_eq!(choices[1]["text"], "other ");
    for choice in choices {
        assert_eq!(choice["finish_reason"], "stop");
        assert_eq!(choice["stop_reason"], "END");
    }
    assert_eq!(document["usage"]["completion_tokens"], 6);
}

/// A request that leaves `max_tokens` out completes at most 16 tokens, OpenAI's default for the
/// endpoint; one that states it, `null` included, reaches the base as it came.
#[test]
fn an_unstated_max_tokens_is_openais_default() {
    let max_tokens = |body: &Value| {
        let request = accept(body);
        let Some(hlse::request::Action::Generate(generate)) = request.action() else {
            panic!("a generation");
        };
        generate.params.max_tokens
    };

    assert_eq!(
        max_tokens(&json!({"model": MODEL, "prompt": "hi"})),
        TokenBound::Stated(16)
    );
    assert_eq!(
        max_tokens(&json!({"model": MODEL, "prompt": "hi", "max_tokens": null})),
        TokenBound::Remaining { cap: None }
    );
    assert_eq!(
        max_tokens(&json!({"model": MODEL, "prompt": "hi", "max_tokens": 4})),
        TokenBound::Stated(4)
    );
}
