//! State-machine boundary tests for the decomposed `ChatFormatSession` subsystems:
//! scheduling admission, logprob policies, bounded streaming decode windows, prompt payload
//! retirement, absorbing finish states, and multi-choice error isolation.

use super::*;

#[test]
fn probe_clock_admission_is_once_only_and_advances_emitted_at() {
    let mut clock = ProbeClock::new(7, 0, 1_000);
    assert_eq!(clock.admission(), Admission::Queued);
    assert_eq!(clock.cached_tokens(), 0);
    assert_eq!(clock.emitted_at(), 1_000);

    clock.record_scheduled(2_500, 12);
    assert_eq!(
        clock.admission(),
        Admission::Scheduled {
            admitted_at: 2_500,
            cached_tokens: 12,
        }
    );
    assert_eq!(clock.cached_tokens(), 12);

    // Subsequent scheduling notices must not overwrite the initial admission timestamp or count.
    clock.record_scheduled(9_999, 99);
    assert_eq!(
        clock.admission(),
        Admission::Scheduled {
            admitted_at: 2_500,
            cached_tokens: 12,
        }
    );

    clock.close_token_span(None, 32, 1, 3_200, vec![42]);
    assert_eq!(clock.emitted_at(), 3_200);
}

#[test]
fn logprob_policy_encodes_all_four_modes_and_token_naming() {
    let dir = fixture_checkpoint(false, None);
    let engine = engine(dir.path(), 0);
    let tok = engine.tokenizer.as_ref().unwrap();
    let hi_ids = tok.encode("hi", false).unwrap();

    let disabled = LogprobPolicy::new(false, false, true);
    assert_eq!(disabled, LogprobPolicy::Disabled);
    assert!(!disabled.wants_generated() && !disabled.wants_prompt());
    assert!(disabled.fallback_entry(hi_ids[0], Some(-0.5)).is_none());
    assert!(disabled.echo_tokens(&engine, &hi_ids).is_empty());

    let gen_by_id = LogprobPolicy::new(true, false, true);
    assert_eq!(gen_by_id, LogprobPolicy::Generated(TokenNaming::TokenId));
    assert!(gen_by_id.wants_generated() && !gen_by_id.wants_prompt());
    assert_eq!(
        gen_by_id.echo_tokens(&engine, &hi_ids),
        hi_ids
            .iter()
            .map(|id| format!("token_id:{id}"))
            .collect::<Vec<_>>()
    );

    let prompt_only = LogprobPolicy::new(false, true, false);
    assert_eq!(prompt_only, LogprobPolicy::Prompt(TokenNaming::Text));
    assert!(!prompt_only.wants_generated() && prompt_only.wants_prompt());
    assert!(prompt_only.echo_tokens(&engine, &hi_ids).is_empty());

    let both_text = LogprobPolicy::new(true, true, false);
    assert_eq!(both_text, LogprobPolicy::Both(TokenNaming::Text));
    assert!(both_text.wants_generated() && both_text.wants_prompt());
    assert_eq!(both_text.echo_tokens(&engine, &hi_ids), vec!["h", "i"]);
}

#[test]
fn streaming_window_holds_incomplete_utf8_and_compacts_to_o1() {
    let dir = tempdir().unwrap();
    // No tokenizer.json: `decode_tokens` decodes raw UTF-8 bytes directly, ideal for testing
    // multi-byte UTF-8 boundary holdback and rolling window compaction deterministically.
    let engine = ChatEngine::load(dir.path(), None, false, 128, &Default::default());
    let policy = SpecialTokens::KeepAll;
    let mut window = StreamingWindow::default();

    // `é` is UTF-8 bytes `[0xC3, 0xA9]`: lead byte alone is held back until trail byte arrives.
    window.push(0xC3);
    assert_eq!(
        window.advance(&engine, &policy, false),
        DecodeStep::Unchanged
    );
    window.push(0xA9);
    assert_eq!(
        window.advance(&engine, &policy, false),
        DecodeStep::Delta("é".to_owned())
    );

    // Push 30 ASCII tokens one by one: the window compacts so retained tokens stay bounded.
    let mut emitted = String::new();
    for _ in 0..30 {
        window.push(u32::from(b'a'));
        if let DecodeStep::Delta(delta) = window.advance(&engine, &policy, false) {
            emitted.push_str(&delta);
        }
    }
    assert_eq!(emitted, "a".repeat(30));
    assert_eq!(window.total_tokens(), 32);
    assert!(
        window.window_len() <= 6,
        "window must stay bounded to rolling context, got {}",
        window.window_len()
    );
    assert!(window.trimmed_tokens() >= 26);

    // A dangling incomplete UTF-8 lead byte is held back while active, then flushed on `finished`.
    window.push(0xC3);
    assert_eq!(
        window.advance(&engine, &policy, false),
        DecodeStep::Unchanged
    );
    assert_eq!(
        window.advance(&engine, &policy, true),
        DecodeStep::Delta("\u{FFFD}".to_owned())
    );
}

#[test]
fn streamed_zero_token_finish_and_duplicate_finish_transitions() {
    let dir = fixture_checkpoint(false, None);
    let engine = engine(dir.path(), 128);
    let mut host = openai_host();

    let body = json!({
        "model": "qwen3-test",
        "prompt": [5, 6, 7],
        "max_tokens": 4,
        "stream": true,
        "echo": true,
    });
    let (key, request) = accept_completion(&mut host, &body);
    let choices = lower_completion(&engine, &body).unwrap();
    let mut session = completion_session(&engine, key, request, choices);
    assert!(!session.choice_prompt_emitted(0));
    assert!(!session.choice_finished(0));

    // Empty event batch on a streamed session produces a keep-alive without emitting the prompt
    // or ending the stream.
    let idle = format(&engine, &mut host, &mut session, Vec::new());
    assert!(!idle.finished && !idle.failed);
    assert!(!session.choice_prompt_emitted(0));
    assert!(!session.choice_finished(0));

    // Finishing with zero generated tokens still emits the pending prompt once and transitions
    // the choice into its absorbing `Finished` state.
    let finished = format(
        &engine,
        &mut host,
        &mut session,
        vec![
            (
                0,
                1_500,
                Event::Scheduled {
                    cached_tokens: 2,
                    queued_at: 1_000.0,
                    scheduled_at: 1_500.0,
                },
            ),
            (
                0,
                2_000,
                Event::Finished {
                    reason: FinishReason::Eos,
                    stop_reason: None,
                    prompt_tokens: 3,
                    completion_tokens: 0,
                },
            ),
        ],
    );
    assert!(finished.finished && !finished.failed);
    assert!(session.choice_prompt_emitted(0));
    assert!(session.choice_finished(0));
    assert_eq!(
        sse(&finished.response).last().map(String::as_str),
        Some("[DONE]")
    );

    // Msgpack round-trip preserves the finished state, and a duplicate `Finished` or stray token
    // is cleanly ignored by the absorbing `StreamState::Finished` state.
    let encoded = service::msgpack::encode(&session).unwrap();
    let mut decoded: ChatFormatSession = service::msgpack::decode(&encoded).unwrap();
    assert!(decoded.choice_finished(0));
    let dup = format(
        &engine,
        &mut host,
        &mut decoded,
        vec![
            (
                0,
                2_500,
                Event::TextToken {
                    id: 5,
                    logprob: None,
                },
            ),
            (
                0,
                3_000,
                Event::Finished {
                    reason: FinishReason::Eos,
                    stop_reason: None,
                    prompt_tokens: 3,
                    completion_tokens: 0,
                },
            ),
        ],
    );
    assert!(dup.response.is_empty());
    assert!(!dup.failed);
}

#[test]
fn streamed_prompt_state_retires_echo_and_prompt_ids_on_first_token() {
    let dir = fixture_checkpoint(false, None);
    let engine = engine(dir.path(), 4096);
    let tok = engine.tokenizer.as_ref().unwrap();
    let mut host = openai_host();

    let long_prompt = "hello ".repeat(400);
    let body = json!({
        "model": "qwen3-test",
        "prompt": long_prompt,
        "max_tokens": 4,
        "echo": true,
        "stream": true,
    });
    let (key, request) = accept_completion(&mut host, &body);
    let choices = lower_completion(&engine, &body).unwrap();
    let mut session = completion_session(&engine, key, request, choices);

    let before_first_token = service::msgpack::encode(&session).unwrap().len();
    let id = tok.encode("x", false).unwrap()[0];
    let step = format(
        &engine,
        &mut host,
        &mut session,
        vec![(0, 2_000, Event::TextToken { id, logprob: None })],
    );
    assert!(!step.failed);
    assert!(session.choice_prompt_emitted(0));

    // Once `PromptState::Pending` transitions to `PromptState::Emitted`, the echoed prompt text
    // and prompt token IDs are dropped from the serialized session.
    let after_first_token = service::msgpack::encode(&session).unwrap().len();
    assert!(
        after_first_token + 2_000 < before_first_token,
        "expected prompt payload retirement to shrink session: before={before_first_token}, after={after_first_token}"
    );
}

#[test]
fn multi_choice_session_preserves_siblings_when_respond_errors() {
    let dir = fixture_checkpoint(false, None);
    let engine = engine(dir.path(), 128);
    let tok = engine.tokenizer.as_ref().unwrap();
    let mut host = openai_host();

    let body = json!({
        "model": "qwen3-test",
        "prompt": ["a", "b"],
        "max_tokens": 2,
        "stream": true,
    });
    let (key, request) = accept_completion(&mut host, &body);
    let choices = lower_completion(&engine, &body).unwrap();
    let mut session = completion_session(&engine, key, request, choices);
    session.request_id = Some("req-multi-1".to_owned());

    let ids = tok.encode("ok", false).unwrap();
    // Simulate a transient `respond_fn` error while formatting choice 0: sibling choice 1 must
    // remain intact on the session (previously `std::mem::take(&mut session.others)` dropped it).
    let err = engine.format_events(
        &mut session,
        Some(&modules()),
        None,
        |_, _, _| Err("transient handler failure".to_owned()),
        vec![(
            0,
            2_000,
            Event::TextToken {
                id: ids[0],
                logprob: None,
            },
        )],
    );
    assert!(err.is_err());

    // Round-trip via msgpack and finish both choices cleanly.
    let encoded = service::msgpack::encode(&session).unwrap();
    let mut session: ChatFormatSession = service::msgpack::decode(&encoded).unwrap();
    assert_eq!(session.request_id.as_deref(), Some("req-multi-1"));

    let c1 = format(
        &engine,
        &mut host,
        &mut session,
        generated(1, 1, &ids, FinishReason::Eos),
    );
    assert!(!c1.finished && !c1.failed);
    assert!(session.choice_finished(1));

    let c0 = format(
        &engine,
        &mut host,
        &mut session,
        vec![(
            0,
            9_000,
            Event::Finished {
                reason: FinishReason::Eos,
                stop_reason: None,
                prompt_tokens: 1,
                completion_tokens: 1,
            },
        )],
    );
    assert!(c0.finished && !c0.failed);
    assert!(session.choice_finished(0));
}
