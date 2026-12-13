//! A token request's input images: where each image's block lies in the request's record, the
//! rotary positions around it, the step bounds that keep a block whole, and the placeholder the
//! serving machine keys the block's rows by.
//!
//! # The record of a request with images
//!
//! A request's record is its prompt text with each image's block at the image's prompt position,
//! then the tokens it generated. A block takes one record position per row of the image's vision
//! encoder output (`ImageEncoderInput::num_cache_tokens`); the record holds token 0 there, which
//! no embedding reads: the prefill that writes the block reads the encoder output's rows in its
//! place. A text token rotates from its logical position; every row of a block rotates from the
//! position after the text before the image, and the text after the image continues
//! `num_positions` later (the model turns a block's rows by their own coordinates from that
//! start). A record whose prompt ends with a block, with nothing generated after it, holds the
//! beginning-of-sequence token after the block: the output starts there, and the prompt samples
//! nothing until that token is computed.
//!
//! # The machine's placeholders
//!
//! Each block is an input of the arrival ([`Placeholder`]): its record positions, the function
//! that computes its rows (the group's vision encoder) and its encoding digest, the digest of the
//! client's image digest, the engine build that decodes the image, the identity of the encoder's
//! weights and the numerics the encoder computes with ([`encoding_digest`]). The keys of the
//! blocks that hold its rows cover that digest, so a cached prefix through an image is mapped
//! only by a request whose image there was encoded alike, and a step whose positions reach a
//! block encodes its image before its forward (`LaunchRow::encodes`).
//!
//! # Steps hold a block whole
//!
//! One prefill writes a block whole ([`clip`]): a step whose positions would end inside a block
//! ends before it, and a step that starts at a block holds all of it. Validation keeps every
//! block within a step's token budget, so a step can always hold one.
//!
//! An image's encoder output lives for the step that encodes it: a later request reuses the
//! image only through the cached prefix blocks that hold it. Reusing an encoder output under
//! another prefix needs the serving machine's encoder outputs as rows of a context keyed by the
//! input alone.

use std::collections::HashMap;
use std::num::NonZeroU32;
use std::sync::Arc;

use hlse_core::contexts::Placeholder;
use hlse_core::serving::RequestView;
use proto::request::{GenerationFeatures, GenerationRequest, ImageEncoder, RequestId};
use storage::Key;
use storage::key::{Digest, encoder_output};

use crate::batch::{Capacity, Numerics, VisionRows};

use super::Scheduler;
use super::entry::Entry;

/// One image's block in a request's record.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct ImageBlock {
    /// The record position of the block's first row.
    pub(super) offset: usize,
    /// The block's rows: one record position each.
    pub(super) rows: usize,
    /// The logical position every row of the block rotates from.
    pub(super) start: u32,
    /// The logical positions the image takes: the text after it continues this much later.
    pub(super) positions: u32,
    /// The client's digest of the image (`ImageInput::digest`).
    pub(super) digest: [u8; 32],
    /// The image's encoded file.
    pub(super) image: Arc<[u8]>,
}

impl ImageBlock {
    /// The record position after the block's last row.
    pub(super) fn end(&self) -> usize {
        self.offset + self.rows
    }
}

/// A request's record laid out around its images: the record's prompt and the image blocks in
/// it, in record order.
#[derive(Debug, PartialEq, Eq)]
pub(super) struct Laid {
    pub(super) prompt: Vec<u32>,
    pub(super) blocks: Vec<ImageBlock>,
}

/// The record of `input` with its images' blocks ([module documentation](self)), `bos` the
/// beginning-of-sequence token a prompt that ends with a block is followed by.
///
/// # Errors
///
/// The reason the request is refused: an image of an encoder other than the vision encoder alone,
/// one whose rows are not stated or are none, or images out of prompt order.
pub(super) fn lay_out(input: &GenerationRequest, bos: u32) -> Result<Laid, String> {
    let text = &input.prompt_token_ids;
    let images = &input.multimodal_inputs.images;
    let rows: usize = images
        .iter()
        .flat_map(|image| &image.encoders)
        .map(|encoder| encoder.num_cache_tokens.unwrap_or(0) as usize)
        .sum();
    let mut prompt = Vec::with_capacity(text.len() + rows + input.generated_token_ids.len() + 1);
    let mut blocks = Vec::with_capacity(images.len());

    // The text index the next segment starts at, and the logical position of the next row.
    let (mut written, mut logical) = (0_usize, 0_u32);
    for (index, image) in images.iter().enumerate() {
        let [encoder] = image.encoders.as_slice() else {
            return Err(format!(
                "image {index} names {} encoders: this scheduler encodes an image with its \
                 vision encoder alone",
                image.encoders.len()
            ));
        };
        if encoder.encoder != ImageEncoder::Vision {
            return Err(format!(
                "image {index} is encoded by the {} encoder: this scheduler encodes images with \
                 the vision encoder alone",
                encoder.encoder.as_str()
            ));
        }
        let rows = match encoder.num_cache_tokens {
            Some(rows) if rows > 0 => rows as usize,
            _ => {
                return Err(format!(
                    "image {index} states no rows of its vision encoder output"
                ));
            }
        };
        let at = image.position as usize;
        if at < written || at > text.len() {
            return Err(format!(
                "image {index} lies at prompt position {at}, outside the prompt's text after the \
                 image before it ({written}..={})",
                text.len()
            ));
        }

        // The text before the image, then the image's rows.
        let segment = &text[written..at];
        prompt.extend_from_slice(segment);
        logical = logical.saturating_add(u32::try_from(segment.len()).unwrap_or(u32::MAX));
        blocks.push(ImageBlock {
            offset: prompt.len(),
            rows,
            start: logical,
            positions: image.num_positions,
            digest: image.digest,
            image: Arc::from(image.encoded.as_slice()),
        });
        prompt.resize(prompt.len() + rows, 0);
        logical = logical.saturating_add(image.num_positions);
        written = at;
    }
    prompt.extend_from_slice(&text[written..]);
    prompt.extend_from_slice(&input.generated_token_ids);

    // A prompt that ends with a block starts its output at the beginning-of-sequence token.
    if blocks
        .last()
        .is_some_and(|block| block.end() == prompt.len())
    {
        prompt.push(bos);
    }
    Ok(Laid { prompt, blocks })
}

/// The logical (rotary) position of record position `position` of a record whose image blocks
/// are `blocks`: a block's rows rotate from its start, every other position from its own place
/// less the rows of the blocks before it, plus the logical positions those images take.
pub(super) fn rotary(blocks: &[ImageBlock], position: usize) -> u32 {
    let mut shift: i64 = 0;
    for block in blocks {
        if position < block.offset {
            break;
        }
        if position < block.end() {
            return block.start;
        }
        shift += i64::from(block.positions) - block.rows as i64;
    }
    u32::try_from((position as i64 + shift).max(0)).unwrap_or(u32::MAX)
}

/// The positions a step from record position `base` takes of the `positions` it was offered, so
/// that it holds the rest of every block of `blocks` it reaches: a step that would end inside a
/// block it does not start in ends before it, and one that starts in a block (at its first row,
/// or past a cached prefix that ends inside it) holds the block's rest when that is within
/// `limit`, the most positions the step may take; else it takes none.
pub(super) fn clip(blocks: &[ImageBlock], base: usize, positions: usize, limit: usize) -> usize {
    let end = base.saturating_add(positions);
    for block in blocks {
        // The block's first row the step could write.
        let first = block.offset.max(base);
        if first >= end {
            break;
        }
        if block.end() <= base || block.end() <= end {
            continue;
        }
        // The step ends inside this block.
        let rest = block.end() - base;
        return match first - base {
            0 if rest <= limit => rest,
            0 => 0,
            before => before,
        };
    }
    positions
}

/// The machine's placeholders of `blocks` ([module documentation](self)): each computed by the
/// function numbered `function`, its digest the image's encoding digest under the weights of
/// `identity` and `numerics`.
pub(super) fn placeholders(
    blocks: &[ImageBlock],
    function: u32,
    identity: &str,
    numerics: &Numerics,
) -> Vec<Placeholder> {
    blocks
        .iter()
        .map(|block| Placeholder {
            function,
            offset: block.offset,
            length: block.rows,
            digest: encoding_digest(&block.digest, identity, numerics),
        })
        .collect()
}

/// The digest of the encoder output of the image of client digest `image` by the vision encoder
/// whose weights are of `identity`, under `numerics`: what the keys of the record blocks holding
/// its rows cover. The client's digest already covers the request's cache partition and any
/// preprocessing parameter; the engine build that decodes the image is added here, as main's
/// encoder-output keys did (`storage::key::encoder_output`), and the numerics of the kernels.
pub(super) fn encoding_digest(image: &[u8; 32], identity: &str, numerics: &Numerics) -> Key {
    let mut inputs = Digest::new(b"image-encoding");
    inputs.bytes(image);
    inputs.text(proto::ENGINE_BUILD);
    let content = Key(encoder_output(
        ImageEncoder::Vision.output(),
        identity,
        &inputs.finish(),
    ));
    numerics.key(&content)
}

/// The image blocks a row of record positions `[from, to)` writes, its first token the batch's
/// token `first`: each block in the range, or the rest of one the range starts inside of (past
/// a cached prefix that ends inside it), which a clipped step holds to its end. `None` when the
/// range ends inside a block, which no batch can state.
pub(super) fn vision_rows(
    blocks: &[ImageBlock],
    (from, to): (usize, usize),
    first: u32,
) -> Option<Vec<VisionRows>> {
    let mut vision = Vec::new();
    for block in blocks {
        if block.end() <= from {
            continue;
        }
        if block.offset >= to {
            break;
        }
        if block.end() > to {
            return None;
        }
        let written = block.offset.max(from);
        vision.push(VisionRows {
            token: first.checked_add(u32::try_from(written - from).ok()?)?,
            rows: u32::try_from(block.end() - written).ok()?,
            skip: u32::try_from(written - block.offset).ok()?,
            encoded: u32::try_from(block.rows).ok()?,
            start: block.start,
            image: Arc::clone(&block.image),
        });
    }
    Some(vision)
}

/// Whether a group of `capacity` serves a request's images: it prefills, and its vision encoder
/// computes the images' rows on the prefill's stream.
fn encodes(capacity: &Capacity) -> bool {
    capacity.ingest_function().is_some()
        && capacity.encoder_function(ImageEncoder::Vision).is_some()
}

/// Whether every image block of `entry` lies in the prompt positions another host computed and
/// lends it (P/D's decode side, `Arrival::import`): this scheduler then encodes none of them.
fn imports_images(entry: &Entry) -> bool {
    let imported = entry
        .input
        .lend
        .as_ref()
        .map_or(0, |lend| lend.tokens as usize);
    entry
        .images
        .last()
        .is_none_or(|block| block.end() <= imported)
}

/// What a decision lends of a request with images: the record position its next step starts at,
/// the positions the model stated for that step, and its image blocks (shared via `Arc`).
pub(super) struct Reach {
    issued: usize,
    pending: usize,
    blocks: Arc<[ImageBlock]>,
}

/// The schedule's answer `answered` (per group, the requests it picks by position among `ids`,
/// each with its tokens) with each request's step holding its blocks whole ([`clip`]): a pick
/// that would end inside a block ends before it, and one that starts at a block takes the
/// block's rows when they are within the request's stated positions and the step's `tokens`;
/// a pick left with no tokens is dropped, and the request waits for a step that holds its block.
pub(super) fn hold_whole(
    answered: Vec<(usize, Vec<(usize, NonZeroU32)>)>,
    ids: &[RequestId],
    reach: &HashMap<RequestId, Reach>,
    tokens: u32,
) -> Vec<(usize, Vec<(usize, NonZeroU32)>)> {
    if reach.is_empty() {
        return answered;
    }
    let mut total: u64 = answered
        .iter()
        .flat_map(|(_, work)| work.iter().map(|(_, taken)| u64::from(taken.get())))
        .sum();
    answered
        .into_iter()
        .map(|(group, work)| {
            let work = work
                .into_iter()
                .filter_map(|(request, taken)| {
                    let Some(reach) = ids.get(request).and_then(|id| reach.get(id)) else {
                        return Some((request, taken));
                    };
                    let offered = taken.get() as usize;
                    let mut held = clip(&reach.blocks, reach.issued, offered, reach.pending);
                    // A block the pick starts at takes more tokens than it offered: only within
                    // the step's budget.
                    if held > offered {
                        let more = (held - offered) as u64;
                        if total + more > u64::from(tokens) {
                            held = 0;
                        } else {
                            total += more;
                        }
                    }
                    if held < offered {
                        total -= (offered - held) as u64;
                    }
                    let held = NonZeroU32::new(u32::try_from(held).ok()?)?;
                    Some((request, held))
                })
                .collect();
            (group, work)
        })
        .collect()
}

/// The driver's part of a request's images: its record, its validation, the group that hosts it,
/// its machine inputs and the steps that hold its blocks whole.
impl Scheduler {
    /// Lays `entry`'s record out around its images ([`lay_out`]), the beginning-of-sequence token
    /// of the groups' model after a prompt that ends with one.
    ///
    /// # Errors
    ///
    /// As [`lay_out`].
    pub(super) fn lay_out_images(&self, entry: &mut Entry) -> Result<(), String> {
        if entry.input.multimodal_inputs.images.is_empty() {
            return Ok(());
        }
        let bos = self
            .groups
            .iter()
            .find(|group| group.capacity.ingest_function().is_some())
            .map_or(0, |group| group.capacity.bos_token_id);
        let laid = lay_out(&entry.input, bos)?;
        entry.prompt = laid.prompt;
        entry.images = laid.blocks.into();
        Ok(())
    }

    /// Checks `entry`'s images against the deployment: a group encodes them, unless another host
    /// computed every block and lends them, and a step's tokens hold each block whole.
    ///
    /// # Errors
    ///
    /// The reason the request is refused.
    pub(super) fn validate_images(&self, entry: &Entry) -> Result<(), String> {
        if entry.images.is_empty() || imports_images(entry) {
            return Ok(());
        }
        if !self.groups.iter().any(|group| encodes(&group.capacity)) {
            return Err(
                "a request with input images needs a worker group that prefills and encodes \
                 images with a vision encoder, and none does"
                    .to_owned(),
            );
        }
        let limit = self.policy.budget.tokens as usize;
        for (index, block) in entry.images.iter().enumerate() {
            if block.rows > limit {
                return Err(format!(
                    "image {index} takes {} rows of the context, more than the {limit} tokens of \
                     a step, which writes an image's rows whole",
                    block.rows
                ));
            }
        }
        Ok(())
    }

    /// The generation features `entry` needs of the deployment
    /// (`GenerationRequest::required_features`): none of vision encoding when another host
    /// computed every image block and lends them.
    pub(super) fn required_features(&self, entry: &Entry) -> GenerationFeatures {
        let needs = entry.input.required_features();
        if !entry.images.is_empty() && imports_images(entry) {
            needs - GenerationFeatures::VISION_ENCODE
        } else {
            needs
        }
    }

    /// Whether group `index` may host request `id`: any group may host a request without images
    /// or one whose blocks another host computed and lends, and a group that encodes images one
    /// that encodes them here.
    pub(super) fn hosts_images(&self, index: usize, id: RequestId) -> bool {
        let encoded = self
            .requests
            .get(&id)
            .is_some_and(|entry| !entry.images.is_empty() && !imports_images(entry));
        !encoded || encodes(&self.groups[index].capacity)
    }

    /// The machine's inputs of request `id` hosted by group `home` ([`placeholders`]): its image
    /// blocks, computed by the group's vision encoder under the identity of its weights and the
    /// scheduler's numerics. A group that encodes no image hosts only a request whose blocks it
    /// imports, which it never computes: its blocks are still inputs, named by the vision
    /// encoding's own name, so that no block over an image is keyed as plain text.
    pub(super) fn image_inputs(&mut self, id: RequestId, home: usize) -> Vec<Placeholder> {
        if self
            .requests
            .get(&id)
            .is_none_or(|entry| entry.images.is_empty())
        {
            return Vec::new();
        }
        let capacity = &self.groups[home].capacity;
        let function = capacity
            .encoder_function(ImageEncoder::Vision)
            .unwrap_or(ImageEncoder::Vision.as_str())
            .to_owned();
        let identity = capacity.encoder_identity.clone();
        let function = self.function_number(&function);
        self.requests.get(&id).map_or_else(Vec::new, |entry| {
            placeholders(&entry.images, function, &identity, &self.policy.numerics)
        })
    }

    /// The model's answer `named` (a function and positions) about request `id` over `view`,
    /// fitted to its images: a step from the prompt holds its blocks whole ([`clip`]), and the
    /// beginning-of-sequence token after a prompt that ends with a block is a step of its own of
    /// the group's progress function, so the prompt samples nothing before it.
    pub(super) fn fit_images(
        &self,
        id: RequestId,
        view: RequestView,
        named: (String, u32),
    ) -> (String, u32) {
        let Some(entry) = self
            .requests
            .get(&id)
            .filter(|entry| !entry.images.is_empty())
        else {
            return named;
        };
        let issued = view.computed.saturating_add(view.in_flight);
        if issued >= view.prompt {
            return named;
        }
        let (mut function, positions) = named;
        let mut positions = positions as usize;

        // The record's prompt ends with the first token after a block when its last block ends
        // one position before it.
        let first = entry.prompt.len() - 1;
        let opens = entry.input.generated_token_ids.is_empty()
            && entry
                .images
                .last()
                .is_some_and(|block| block.end() == first);
        if opens && issued == first {
            let home = self.requests.homes.get(&id).copied().unwrap_or(0);
            if let Some(progress) = self
                .groups
                .get(home)
                .and_then(|group| group.capacity.progress_function())
            {
                function = progress.to_owned();
            }
            return (function, 1);
        }
        if opens && issued < first {
            positions = positions.min(first - issued);
        }

        let held = clip(
            &entry.images,
            issued,
            positions,
            self.policy.budget.tokens as usize,
        );
        let held = if held == 0 { positions } else { held };
        (function, u32::try_from(held).unwrap_or(u32::MAX))
    }

    /// What a decision over the ready `requests` lends [`hold_whole`]: for each with images, where
    /// its next step starts, the positions the model stated for it, and its blocks.
    pub(super) fn reaches(&self, requests: &[RequestId]) -> HashMap<RequestId, Reach> {
        requests
            .iter()
            .filter_map(|&id| {
                let entry = self.requests.get(&id)?;
                if entry.images.is_empty() {
                    return None;
                }
                let view = self.serving.view(id)?;
                let reach = Reach {
                    issued: view.computed.saturating_add(view.in_flight),
                    pending: self.serving.stated(id).unwrap_or(0) as usize,
                    blocks: Arc::clone(&entry.images),
                };
                Some((id, reach))
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use proto::request::{ImageEncoderInput, ImageInput};

    use super::*;

    const BOS: u32 = 1;

    /// A request of prompt `text` with an image of `rows` rows taking `positions` logical
    /// positions at each prompt position of `at`.
    fn request(text: &[u32], at: &[(u32, u32, u32)]) -> GenerationRequest {
        let mut request = GenerationRequest {
            request_id: proto::request::RequestId(1),
            trace: 0,
            prompt_token_ids: text.to_vec(),
            multimodal_inputs: Default::default(),
            sampling: Default::default(),
            max_und_tokens: 1,
            priority: 0,
            cache: Default::default(),
            generated_token_ids: Vec::new(),
            adapter: 0,
            transfer: false,
            lend: None,
            extras: Default::default(),
        };
        request.multimodal_inputs.images = at
            .iter()
            .map(|&(position, rows, positions)| ImageInput {
                digest: [position as u8; 32],
                encoded: b"image".to_vec(),
                position,
                num_positions: positions,
                encoders: vec![ImageEncoderInput {
                    encoder: ImageEncoder::Vision,
                    num_cache_tokens: Some(rows),
                    max_cache_tokens: None,
                    height: None,
                    width: None,
                }],
            })
            .collect();
        request
    }

    /// A block's rows stand in the record at the image's prompt position as token 0; the text
    /// after them follows, and the rotary positions continue after the image's logical
    /// positions, every row of the block at the image's start.
    #[test]
    fn a_block_stands_at_its_prompt_position_and_the_text_after_it_rotates_on() {
        let laid = lay_out(&request(&[10, 11, 12, 13], &[(2, 3, 2)]), BOS).unwrap();
        assert_eq!(laid.prompt, [10, 11, 0, 0, 0, 12, 13]);
        let rotary: Vec<u32> = (0..7).map(|at| rotary(&laid.blocks, at)).collect();
        assert_eq!(rotary, [0, 1, 2, 2, 2, 4, 5]);
    }

    /// A prompt that ends with a block is followed by the beginning-of-sequence token, which
    /// rotates from the position after the image.
    #[test]
    fn a_prompt_that_ends_with_a_block_continues_with_the_first_token() {
        let laid = lay_out(&request(&[10, 11], &[(2, 4, 4)]), BOS).unwrap();
        assert_eq!(laid.prompt, [10, 11, 0, 0, 0, 0, BOS]);
        assert_eq!(rotary(&laid.blocks, 6), 6);
    }

    /// A step ends before a block it would cut, holds the rest of a block it starts in, and
    /// takes none when that rest exceeds what it may take.
    #[test]
    fn a_step_holds_each_block_whole_or_ends_before_it() {
        let laid = lay_out(&request(&[0; 12], &[(6, 6, 6)]), BOS).unwrap();
        assert_eq!(clip(&laid.blocks, 0, 8, 8), 6);
        assert_eq!(clip(&laid.blocks, 6, 2, 8), 6);
        assert_eq!(clip(&laid.blocks, 6, 2, 4), 0);
        assert_eq!(clip(&laid.blocks, 0, 18, 64), 18);
        assert_eq!(clip(&laid.blocks, 12, 3, 8), 3);
        // A step past a cached prefix that ends inside the block holds the block's rest.
        assert_eq!(clip(&laid.blocks, 8, 2, 8), 4);
        assert_eq!(clip(&laid.blocks, 8, 2, 3), 0);
    }

    /// An image of the latent encoder, or of no stated rows, is refused.
    #[test]
    fn an_image_the_vision_encoder_does_not_compute_whole_is_refused() {
        let mut latent = request(&[1, 2], &[(1, 2, 2)]);
        latent.multimodal_inputs.images[0].encoders[0].encoder = ImageEncoder::Latent;
        assert!(lay_out(&latent, BOS).unwrap_err().contains("latent"));

        let mut rowless = request(&[1, 2], &[(1, 2, 2)]);
        rowless.multimodal_inputs.images[0].encoders[0].num_cache_tokens = None;
        assert!(lay_out(&rowless, BOS).unwrap_err().contains("no rows"));
    }
}
