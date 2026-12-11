//! Requests with inputs: a context keyed by content that an encoder writes, beside one keyed
//! by prefix.

use super::*;

/// A serving machine whose model declares a context keyed by prefix (`kv`) and one keyed by
/// content that its encoder writes (`rows`), as a vision-language model does.
fn multimodal() -> Serving {
    let budget = Budget {
        tokens: 64,
        requests: 8,
        queue_depth: 2,
        call_window: 2,
    };
    Serving::try_new(ServingConfig {
        groups: 1,
        budget,
        stall: 1000,
        block_size: B,
        max_len: 64,
        max_bound: 16,
        decls: vec![
            ContextDecl::new("kv", Kind::Append, 0, false),
            ContextDecl::new("rows", Kind::Append, 0, true),
        ],
        snapshots: Vec::new(),
        computation: Key([1; 32]),
    })
    .expect("valid parameters")
}

/// An image of four rows at positions 2..6, computed by function 1, whose content digest is
/// `digest` repeated.
fn image(digest: u8) -> Placeholder {
    Placeholder {
        function: 1,
        offset: 2,
        length: 4,
        digest: Key([digest; 32]),
    }
}

/// The prompt of `multimodal` requests: text, the image's four placeholder tokens, text.
const IMAGE_PROMPT: [Token; 9] = [1, 2, 7, 7, 7, 7, 3, 4, 5];

fn arrive_with(s: &mut Serving, request: RequestId, inputs: Vec<Placeholder>) -> Vec<Output> {
    s.take(Input::Arrived(Arrival {
        request,
        seed: 0,
        stop: stop(2),
        context: NewRequest {
            home: 0,
            prompt: IMAGE_PROMPT.to_vec(),
            inputs,
            salt: Vec::new(),
            skip_reading_prefix_cache: false,
            no_write: false,
            chain: None,
        },
        continues: false,
        import: None,
    }));
    settled(s)
}

/// The prefix a request was admitted at.
pub(super) fn mapped_prefix(outputs: &[Output]) -> usize {
    outputs
        .iter()
        .find_map(|output| match output {
            Output::Map(map) => Some(map.prefix()),
            _ => None,
        })
        .expect("the admission's map")
}

/// A request whose prompt holds an image: the model is told the image's rows, the step that
/// reaches them computes the image, and the blocks holding its rows are keyed by its digest. A
/// prompt of the same text with another image maps none of them; one with the same image maps
/// every filled block.
#[test]
fn an_input_reaches_the_step_over_its_rows_and_keys_their_blocks() {
    let mut s = multimodal();
    let out = arrive_with(&mut s, RequestId(1), vec![image(5)]);
    let inputs = out
        .iter()
        .find_map(|output| match output {
            Output::Next(next) => Some(next.inputs().clone()),
            _ => None,
        })
        .expect("asked");
    assert_eq!(inputs, vec![image(5)]);

    // The prompt's first chunk stops before the image: its row computes no input.
    let _ = answer_next(&mut s, out, 2);
    let out = decide(&mut s, &[(RequestId(1), 2)]);
    let mut out = place(&mut s, out);
    let launch = launches(&mut out).pop_front().expect("launched");
    assert!(launch.rows()[0].encodes.is_empty());
    let _ = finish(&mut s, launch, &[&[]]);

    // The rest of the prompt, asked of the model once the first chunk was in flight, reaches the
    // image's rows: its row computes the image.
    let _ = answer_next(&mut s, out, 7);
    let out = decide(&mut s, &[(RequestId(1), 7)]);
    let mut out = place(&mut s, out);
    let launch = launches(&mut out).pop_front().expect("launched");
    assert_eq!(launch.rows()[0].base, 2);
    assert_eq!(launch.rows()[0].encodes, vec![image(5)]);
    let out = finish(&mut s, launch, &[&[10]]);
    for output in out {
        if let Output::Publish(publish) = output {
            let ids = (0..publish.blocks().len()).map(|i| 100 + i).collect();
            s.take(publish.learned(ids));
            let _ = settled(&mut s);
        }
    }

    // The same text with another image shares no block: its first block holds image rows.
    let out = arrive_with(&mut s, RequestId(2), vec![image(6)]);
    assert_eq!(mapped_prefix(&out), 0);

    // The same image maps both filled blocks of each context.
    let out = arrive_with(&mut s, RequestId(3), vec![image(5)]);
    assert_eq!(mapped_prefix(&out), 2 * B);
}

/// An arrival whose inputs are not rows of its prompt in order is refused: an input of no rows,
/// one past the prompt's end, and two that overlap.
#[test]
fn an_arrival_whose_inputs_leave_its_prompt_is_refused() {
    let mut s = multimodal();
    let empty = Placeholder {
        length: 0,
        ..image(5)
    };
    let past = Placeholder {
        offset: 7,
        ..image(5)
    };
    let overlapping = Placeholder {
        offset: 4,
        ..image(6)
    };
    for (request, inputs) in [
        (RequestId(1), vec![empty]),
        (RequestId(2), vec![past]),
        (RequestId(3), vec![image(5), overlapping]),
    ] {
        let out = arrive_with(&mut s, request, inputs);
        assert_eq!(told(&out), vec![(request, &Event::End(End::Refused))]);
    }
}
