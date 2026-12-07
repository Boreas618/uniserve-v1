//! Images: a chat request's input images. Each image's block takes record positions of its
//! prompt, one per row of its vision encoder output, and is written whole by one prefill, which
//! encodes the image before its forward: the prefill's batch names the block among its vision
//! rows with the image it encodes. A chunk that cannot hold a block ends before it. The keys of
//! the blocks that hold an image's rows cover the image's encoding digest, which covers the
//! identity of the encoder's weights, so a cached prefix through an image is reused only by a
//! request whose image there was encoded alike.
//!
//! Every chat request here has one image of [`ROWS`] rows at the middle of its prompt
//! ([`chat_image`]), on a deployment of blocks of four positions.

use std::sync::Arc;

use engine::batch::ScheduleOutput;
use proto::request::{GenerationRequest, ImageEncoder, ImageEncoderInput};
use storage::Key;
use storage::runtime::Request;

use crate::harness::{Deployment, Harness, chat_image, row_positions};

/// The rows of every image of these cases.
const ROWS: u32 = 6;

/// The image blocks `batch` names, each as its first token, its rows and its rotary start.
fn blocks(batch: &ScheduleOutput) -> Vec<(u32, u32, u32)> {
    let vision = batch.columns.vision.iter();
    vision
        .map(|block| (block.token, block.rows, block.start))
        .collect()
}

/// The keys of the blocks the buffer pool was asked to commit, by their position in the
/// committing request's table.
fn commits(harness: &Harness) -> Vec<(u32, Key)> {
    let taken = harness.taken().into_iter();
    taken
        .filter_map(|request| match request {
            Request::Commit {
                class: 0, at, key, ..
            } => Some((at, key)),
            _ => None,
        })
        .collect()
}

/// Chat request `id` of a prompt of 12 tokens of request `text`'s, whose image is that of
/// request `image`.
fn showing(id: u64, text: u64, image: u64, max_tokens: usize) -> GenerationRequest {
    let mut request = chat_image(id, 12, ROWS, max_tokens);
    request.prompt_token_ids = chat_image(text, 12, ROWS, 1).prompt_token_ids;
    request.multimodal_inputs.images = chat_image(image, 12, ROWS, 1).multimodal_inputs.images;
    request
}

/// A prompt's image block is written whole by one prefill row, which carries the block among its
/// vision rows with the image it encodes before its forward: the row holds the text before the
/// image, the block's rows and the text after it.
#[test]
fn an_image_block_is_written_whole_by_one_prefill_that_encodes_it() {
    let mut harness = Deployment::tokens().images().build();
    let request = chat_image(1, 12, ROWS, 3);
    let image: Arc<[u8]> = Arc::from(request.multimodal_inputs.images[0].encoded.as_slice());
    let id = harness.submit(request);
    harness.settle(100);

    let prefills = harness.batches_of_function(id, "prefill");
    assert_eq!(prefills.len(), 1);
    assert_eq!(
        row_positions(&prefills[0], id),
        (0..18).collect::<Vec<i32>>()
    );
    assert_eq!(blocks(&prefills[0]), [(6, ROWS, 6)]);
    assert_eq!(prefills[0].columns.vision[0].image, image);
    assert_eq!(harness.tokens(id).len(), 3);
}

/// A chunk that cannot hold an image block whole ends before it, and the block is written whole
/// by the chunk that starts with it; the chunks together write the context in order, none larger
/// than the policy's chunk.
#[test]
fn a_chunk_ends_before_an_image_block_it_cannot_hold() {
    let mut harness = Deployment::tokens().images().chunk(8).build();
    // The image's block lies at positions 6..12 of an 18-position context.
    let id = harness.submit(chat_image(1, 12, ROWS, 2));
    harness.settle(100);

    let prefills = harness.batches_of_function(id, "prefill");
    let chunks: Vec<Vec<i32>> = prefills
        .iter()
        .map(|batch| row_positions(batch, id))
        .collect();
    assert_eq!(chunks[0], (0..6).collect::<Vec<i32>>(), "{chunks:?}");
    assert!(
        chunks[1].starts_with(&(6..12).collect::<Vec<i32>>()),
        "{chunks:?}"
    );
    assert!(chunks.iter().all(|chunk| chunk.len() <= 8), "{chunks:?}");
    assert_eq!(chunks.concat(), (0..18).collect::<Vec<i32>>());
    assert!(blocks(&prefills[0]).is_empty());
    assert_eq!(blocks(&prefills[1]), [(0, ROWS, 6)]);
    assert_eq!(harness.tokens(id).len(), 2);
}

/// Every image a prefill reaches is one of its vision rows, at its place, with its own image:
/// the text up to each image, then its block.
#[test]
fn every_image_a_prefill_reaches_is_one_of_its_blocks() {
    let mut harness = Deployment::tokens().images().build();
    let mut request = chat_image(1, 12, ROWS, 2);
    let mut second = request.multimodal_inputs.images[0].clone();
    second.digest[31] = 1;
    second.encoded = b"second image".to_vec();
    second.position = 9;
    second.num_positions = 4;
    second.encoders = vec![ImageEncoderInput {
        encoder: ImageEncoder::Vision,
        num_cache_tokens: Some(4),
        max_cache_tokens: None,
        height: None,
        width: None,
    }];
    request.multimodal_inputs.images.push(second);
    let id = harness.submit(request);
    harness.settle(100);

    let prefills = harness.batches_of_function(id, "prefill");
    assert_eq!(prefills.len(), 1);
    // The first block at 6..12, the text up to the second image at 15, its block at 15..19.
    assert_eq!(blocks(&prefills[0]), [(6, ROWS, 6), (15, 4, 15)]);
    let images: Vec<&[u8]> = prefills[0]
        .columns
        .vision
        .iter()
        .map(|block| &*block.image)
        .collect();
    assert_eq!(images, [&b"image"[..], &b"second image"[..]]);
    assert_eq!(
        row_positions(&prefills[0], id),
        (0..22).collect::<Vec<i32>>()
    );
    assert_eq!(harness.tokens(id).len(), 2);
}

/// A request whose prompt and image are an earlier request's maps the cached prefix through the
/// image and encodes nothing: its prefill computes the positions past the prefix, which hold no
/// image row. A request of the same text and an image of the same bytes under another digest
/// (another cache partition, other preprocessing) maps only the blocks before its image's and
/// encodes its own.
#[test]
fn a_cached_prefix_through_an_image_skips_its_encode_for_the_same_image_alone() {
    let mut harness = Deployment::tokens().images().build();
    let first = harness.submit(chat_image(1, 12, ROWS, 2));
    harness.settle(100);
    assert_eq!(harness.tokens(first).len(), 2);

    let again = harness.submit(showing(2, 1, 1, 2));
    harness.settle(100);
    let prefills = harness.batches_of_function(again, "prefill");
    assert_eq!(prefills.len(), 1);
    assert!(blocks(&prefills[0]).is_empty());
    assert_eq!(row_positions(&prefills[0], again), [16, 17]);
    assert_eq!(harness.tokens(again).len(), 2);

    // The block at 4..8 holds the image's first rows: the other image's request maps the one
    // block before it.
    let other = harness.submit(showing(3, 1, 3, 2));
    harness.settle(100);
    let prefills = harness.batches_of_function(other, "prefill");
    assert_eq!(prefills.len(), 1);
    assert_eq!(
        row_positions(&prefills[0], other),
        (4..18).collect::<Vec<i32>>()
    );
    assert_eq!(blocks(&prefills[0]), [(2, ROWS, 6)]);
    assert_eq!(harness.tokens(other).len(), 2);
}

/// The keys of the blocks that hold an image's rows cover the identity of the weights of the
/// encoder that computed them, which the group states: the same request under other weights
/// commits the blocks before its image under the same keys, and those that hold its rows under
/// others, so no request maps rows other weights computed.
#[test]
fn an_image_s_blocks_are_keyed_with_the_identity_of_the_weights_that_encoded_it() {
    let request = chat_image(1, 12, ROWS, 2);
    let keys: Vec<Vec<(u32, Key)>> = ["vision-weights-a", "vision-weights-b"]
        .into_iter()
        .map(|identity| {
            let mut harness = Deployment::tokens()
                .images()
                .encoder_identity(identity)
                .build();
            let id = harness.submit(request.clone());
            harness.settle(100);
            assert_eq!(harness.tokens(id).len(), 2);
            commits(&harness)
        })
        .collect();

    let at = |keys: &[(u32, Key)], block: u32| {
        keys.iter()
            .find(|(at, _)| *at == block)
            .map(|(_, key)| *key)
            .unwrap_or_else(|| panic!("no commit of block {block}: {keys:?}"))
    };
    assert_eq!(at(&keys[0], 0), at(&keys[1], 0));
    assert_ne!(at(&keys[0], 1), at(&keys[1], 1));
    assert_ne!(at(&keys[0], 2), at(&keys[1], 2));
}

/// A request whose cached prefix ends inside its image (an earlier request showed the same text
/// and image, and other text after it) computes from there: its prefill's block holds the rows of
/// the image's encoder output past the prefix, which the batch encodes whole and writes from
/// that row on.
#[test]
fn a_prefill_past_a_prefix_that_ends_inside_an_image_writes_the_rest_of_its_block() {
    let mut harness = Deployment::tokens().images().build();
    // The image's 7 rows lie at positions 6..13: blocks of four end at 8 and 12 inside it.
    let first = harness.submit(chat_image(1, 12, 7, 1));
    harness.settle(100);
    assert_eq!(harness.tokens(first).len(), 1);

    let mut request = chat_image(2, 12, 7, 2);
    let mut text = chat_image(1, 12, 7, 1).prompt_token_ids;
    text[6..].copy_from_slice(&request.prompt_token_ids[6..]);
    request.prompt_token_ids = text;
    request.multimodal_inputs.images = chat_image(1, 12, 7, 1).multimodal_inputs.images;
    let second = harness.submit(request);
    harness.settle(100);

    let prefills = harness.batches_of_function(second, "prefill");
    assert_eq!(prefills.len(), 1);
    assert_eq!(
        row_positions(&prefills[0], second),
        (12..19).collect::<Vec<i32>>()
    );
    let vision: Vec<(u32, u32, u32, u32, u32)> = prefills[0]
        .columns
        .vision
        .iter()
        .map(|block| {
            (
                block.token,
                block.rows,
                block.skip,
                block.encoded,
                block.start,
            )
        })
        .collect();
    assert_eq!(vision, [(0, 1, 6, 7, 6)]);
    assert_eq!(harness.tokens(second).len(), 2);
}
