//! The probe suite the sandbox computes on every rank: its fixed shape ([`ProbePlan`], built from
//! the deployment's [`ProbeShape`]), the prompt tokens it reads ([`tokenize_probe_passages`]), the
//! columns of its prompt and decode steps, the block tables of its probe slots, and the outputs a
//! rank keeps of each step ([`StepOutputs`], [`SuiteOutputs`]).

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use anyhow::Result;
use hlse::sampling::parameters::PARAMETER_COLUMNS;
use serde::{Deserialize, Serialize};
use sha2::{Digest as _, Sha256};
use storage::runtime::{Completion, GroupId, OwnerId, Request, RequestId};

use crate::batch::philox::DrawAddress;
use crate::batch::{Columns, Row, Rows, StepMode};
use crate::memory::tables::BlockTables;
use crate::process::ranks::probe_placement;
use crate::runner::buckets::Bucket;

/// The tokens of the probe suite's first prompt chunk: two pages of 64 tokens, at which the
/// products of a prompt take their tiled kernels.
const PREFILL_FIRST: u32 = 128;

/// The tokens of the prompt chunk that continues the first: a multiple of neither 16 nor 64, so
/// the tiled kernels of a prompt compute a partial tail, past the first chunk's cached context.
const PREFILL_NEXT: u32 = 61;

/// The tokens of a short prompt (the second slot's, and the verification slots'): shorter than
/// a page and a multiple of no tile.
const SHORT_PROMPT: u32 = 55;

/// The decode steps of one row that follow the prompt: from position 189 they cross the page
/// boundary at 192 and route sixteen hidden states.
pub(super) const DECODE_STEPS: u32 = 16;

/// The decode steps of two rows of different lengths, when the deployment decodes rows together.
const BATCHED_DECODE_STEPS: u32 = 4;

/// The model length from which the suite also prefills a long prompt: a deployment of a long
/// context, whose sparse attention (an indexer's top-k, compressed keys) and multi-block
/// attention only run past the first few hundred keys.
const LONG_CONTEXT: u32 = 2048;

/// The long prompt's two chunks: 767 tokens in all, past an index top-k of 512 keys and a
/// window of 640, its second chunk a partial tail.
const LONG_PROMPT: [u32; 2] = [512, 255];

/// The decode steps that follow the long prompt.
pub(super) const LONG_DECODES: u32 = 2;

/// The model length from which the suite also prefills contexts of one to four thousand tokens
/// for its wide verification: a deployment that serves such contexts, whose verifications attend
/// over many key blocks and whose sparse attention selects among more keys than an index top-k
/// of 2048 holds.
const SERVED_CONTEXT: u32 = 4096;

/// The prompt chunks of the wide verification's longest context: 2303 tokens, past an index
/// top-k of 2048 keys, its last chunk a partial tail. The chunks are the long prompt's sizes, so
/// they add no prompt function to the suite.
const LONGEST_PROMPT: [u32; 5] = [512, 512, 512, 512, 255];

/// The prompt chunks of the wide verification's middle context: 1279 tokens, between the long
/// prompt and the longest, so the wide verification's rows attend over contexts of four
/// different lengths.
const MIDDLE_PROMPT: [u32; 3] = [512, 512, 255];

/// The rows of the wide verification: the concurrency of the greedy check a live server runs
/// beside an update, so the sandbox verifies as many requests together as that check does. A
/// deployment that decodes fewer rows together verifies as many as it decodes.
const VERIFY_ROWS: u32 = 8;

/// The coherent passages the probe suite's prompts read, tokenized with the checkpoint's own
/// tokenizer ([`tokenize_probe_passages`]): technical reasoning and code, text a model's router
/// and attention see in service, where random token ids put a mixture of experts' router in a
/// flat, high-entropy regime that amplifies a legal change of accumulation order.
pub(super) const PASSAGES: [&str; 2] = [
    include_str!("probe_text/reasoning.txt"),
    include_str!("probe_text/code.txt"),
];

/// The smallest vocabulary the passages are tokenized for: a model of fewer tokens (a test
/// fixture of a mock vocabulary) reads the deterministic formula's tokens instead.
const PASSAGE_VOCABULARY: u32 = 1024;

/// One probe step's outputs on the host: each logits row's chosen token, and the logits rows,
/// `[rows, vocabulary]` row-major; and, in a suite that verifies drafts
/// ([`ProbePlan::speculates`]), each slot's next inputs after the step, in the order of the
/// step's slots: the token the slot reads next and the drafts the proposer wrote after it
/// (`StepRunner::probe_state_leases`). Those are what the slot's next step reads, a verification
/// its drafts included, so a candidate's run is forced onto the baseline's ([`super::worker::run_steps`]).
/// Beside them, each slot's committed length after the step: a verification commits the drafts its
/// model agrees with, so where a candidate chose otherwise at a near tie of a verification its
/// slot continues from another length than the baseline's, and its later rows compare with none
/// of the baseline's ([`super::judge::ProbeMetrics::diverged_rows`]).
#[derive(Clone, Default, Serialize, Deserialize)]
pub(super) struct StepOutputs {
    pub(super) rows: usize,
    pub(super) chosen: Vec<u32>,
    pub(super) logits: Vec<f32>,
    pub(super) futures: Vec<Vec<u32>>,
    pub(super) lengths: Vec<u32>,
}

/// A rank's outputs of every step of the probe suite.
#[derive(Clone, Serialize, Deserialize)]
pub(super) struct SuiteOutputs {
    pub(super) steps: Vec<StepOutputs>,
}

/// One step of the probe suite: what it is called in a report, its bucket by index among the
/// plan's, and its columns.
pub(super) struct ProbeStep {
    pub(super) label: String,
    pub(super) bucket: usize,
    pub(super) columns: Columns,
}

impl ProbeStep {
    /// The slot of each of the step's logits rows, of `bucket` (the step's): a decode computes
    /// one logits row per token, row `r`'s tokens being `query_offsets[r]..query_offsets[r + 1]`,
    /// and a prompt chunk one per row, its last token's.
    pub(super) fn logits_slots(&self, bucket: &Bucket) -> Vec<u32> {
        let rows = &self.columns.rows;
        rows.calls
            .iter()
            .flat_map(|call| {
                let offset = |row: u32| rows.query_offsets[row as usize] as usize;
                let tokens: usize = match bucket.is_decode() {
                    true => offset(call.rows.end) - offset(call.rows.start),
                    false => call.rows.len(),
                };
                std::iter::repeat_n(call.slot, tokens)
            })
            .collect()
    }
}

/// The tokens the probe suite's prompts read: the passages as the checkpoint's tokenizer encodes
/// them, or a deterministic formula over the vocabulary when the checkpoint holds no tokenizer
/// its vocabulary covers ([`tokenize_probe_passages`]).
#[derive(Clone, Debug)]
pub(super) enum ProbeText {
    /// One token stream per passage.
    Passages(Vec<Vec<u32>>),
    /// `1 + (position · 131 + seed) mod (vocabulary − 1)`, a seed per slot.
    Formula { vocabulary: u32 },
}

impl ProbeText {
    /// The digest of the suite's prompt tokens: the passages as the checkpoint's tokenizer
    /// encodes them, or the formula's vocabulary. Another tokenizer (or none) changes it.
    pub(super) fn digest(&self) -> [u8; 32] {
        let mut digest = Sha256::new();
        match self {
            Self::Passages(passages) => {
                digest.update([0]);
                for passage in passages {
                    digest.update((passage.len() as u64).to_le_bytes());
                    for token in passage {
                        digest.update(token.to_le_bytes());
                    }
                }
            }
            Self::Formula { vocabulary } => {
                digest.update([1]);
                digest.update(vocabulary.to_le_bytes());
            }
        }
        digest.finalize().into()
    }

    /// The token slot `slot` reads at `position` of its prompt: slot `s` reads passage
    /// `(s − 1) mod n` and then the others in turn, cycling, so the slots' prompts differ and any
    /// prompt length is covered.
    pub(super) fn token(&self, slot: u32, position: u32) -> i32 {
        match self {
            Self::Passages(passages) => {
                let count = passages.len();
                let first = (slot as usize).saturating_sub(1) % count;
                let total: usize = passages.iter().map(Vec::len).sum();
                let mut at = position as usize % total.max(1);
                for passage in passages.iter().cycle().skip(first).take(count) {
                    if at < passage.len() {
                        return passage[at] as i32;
                    }
                    at -= passage.len();
                }
                0
            }
            Self::Formula { vocabulary } => {
                let modulus = vocabulary.saturating_sub(1).max(1);
                let seed = 17 + slot.saturating_sub(1) * 992;
                (1 + position.wrapping_mul(131).wrapping_add(seed) % modulus) as i32
            }
        }
    }
}

/// Raw tokenized passages loaded from a checkpoint's `tokenizer.json`, prior to vocabulary
/// validation ([`finalize_probe_passages`]), so tokenizer file I/O and encoding can overlap with
/// CUDA context and communicator initialization in [`super::worker::Session::load`].
pub(super) enum PreloadedPassages {
    /// No `tokenizer.json` exists in the checkpoint directory.
    Missing,
    /// Passages encoded by `tokenizer.json`.
    Encoded(Vec<Vec<u32>>),
    /// Loading or encoding `tokenizer.json` failed with a diagnostic reason.
    Failed(String),
}

/// Loads `checkpoint/tokenizer.json` and encodes [`PASSAGES`] without touching the model or GPU.
pub(super) fn preload_probe_passages(checkpoint: &Path) -> PreloadedPassages {
    let path = checkpoint.join("tokenizer.json");
    if !path.is_file() {
        return PreloadedPassages::Missing;
    }
    match tokenizers::Tokenizer::from_file(&path)
        .map_err(|error| format!("loading {}: {error}", path.display()))
        .and_then(|tokenizer| {
            PASSAGES
                .iter()
                .map(|passage| {
                    tokenizer
                        .encode(*passage, false)
                        .map(|encoding| encoding.get_ids().to_vec())
                        .map_err(|error| format!("encoding a passage: {error}"))
                })
                .collect::<std::result::Result<Vec<Vec<u32>>, String>>()
        }) {
        Ok(passages) => PreloadedPassages::Encoded(passages),
        Err(reason) => PreloadedPassages::Failed(reason),
    }
}

/// Validates `preloaded` passages against `vocabulary` and produces the suite's [`ProbeText`].
pub(super) fn finalize_probe_passages(
    checkpoint: &Path,
    vocabulary: u32,
    preloaded: PreloadedPassages,
) -> ProbeText {
    let formula = ProbeText::Formula { vocabulary };
    if vocabulary < PASSAGE_VOCABULARY {
        return formula;
    }
    let encoded = match preloaded {
        PreloadedPassages::Missing => {
            tracing::info!(
                checkpoint = %checkpoint.display(),
                "the shadow sandbox's probe prompts are the formula's tokens: the checkpoint holds no \
                 tokenizer.json"
            );
            return formula;
        }
        PreloadedPassages::Failed(reason) => Err(reason),
        PreloadedPassages::Encoded(passages) => {
            match passages.iter().flatten().find(|&&id| id >= vocabulary) {
                Some(id) => Err(format!(
                    "token {id} lies past the vocabulary of {vocabulary}"
                )),
                None if passages.iter().any(Vec::is_empty) => {
                    Err("a passage encodes to no token".into())
                }
                None => Ok(passages),
            }
        }
    };
    match encoded {
        Ok(passages) => {
            let all: Vec<u32> = passages.iter().flatten().copied().collect();
            let digest = all.iter().fold(0xcbf2_9ce4_8422_2325_u64, |hash, &id| {
                (hash ^ u64::from(id)).wrapping_mul(0x0100_0000_01b3)
            });
            tracing::info!(
                tokens = all.len(),
                passages = ?passages.iter().map(Vec::len).collect::<Vec<_>>(),
                head = ?&all[..all.len().min(8)],
                tail = ?&all[all.len().saturating_sub(8)..],
                digest = format!("{digest:016x}"),
                "the shadow sandbox's probe prompts read the passages as the checkpoint's \
                 tokenizer encodes them"
            );
            ProbeText::Passages(passages)
        }
        Err(reason) => {
            tracing::warn!(
                checkpoint = %checkpoint.display(),
                %reason,
                "the shadow sandbox's probe prompts are the formula's tokens"
            );
            formula
        }
    }
}

/// The probe suite's prompt tokens for a model of `vocabulary` tokens: the passages encoded with
/// `checkpoint`'s `tokenizer.json`, or the formula when the checkpoint holds none, it does not
/// load or encode, a token it encodes lies past the vocabulary, or the vocabulary is a mock's
/// (below [`PASSAGE_VOCABULARY`]).
pub(super) fn tokenize_probe_passages(checkpoint: &Path, vocabulary: u32) -> ProbeText {
    if vocabulary < PASSAGE_VOCABULARY {
        return ProbeText::Formula { vocabulary };
    }
    let preloaded = preload_probe_passages(checkpoint);
    finalize_probe_passages(checkpoint, vocabulary, preloaded)
}

/// The probe suite every rank runs (module documentation): its slots, the pages each takes
/// (`pages[s - 1]` those of slot `s`), its buckets and its steps, fixed at the sandbox's start.
pub(super) struct ProbePlan {
    pub(super) slots: u32,
    pub(super) pages: Vec<u32>,
    pub(super) buckets: Vec<Bucket>,
    pub(super) steps: Vec<ProbeStep>,
}

impl ProbePlan {
    /// Whether the suite verifies drafts: a verification reads the drafts the proposer wrote
    /// after its slot's step before, so every step's next inputs are kept and compared
    /// ([`StepOutputs::futures`]).
    pub(super) fn speculates(&self) -> bool {
        self.buckets.iter().any(|bucket| bucket.stride() > 1)
    }

    /// The digest of what the suite's logits rows are of: each step's name, the token ids its
    /// rows read with their slots and positions, which rows compute logits, and whether the
    /// suite verifies drafts. Two deployments whose suites share it compute their logits rows of
    /// the same inputs, row for row, whatever their buckets, page size or capacity, so one's
    /// baseline is compared with the other's (an epoch update's, `super::published`).
    pub(super) fn digest(&self) -> [u8; 32] {
        let mut digest = Sha256::new();
        digest.update([u8::from(self.speculates())]);
        for step in &self.steps {
            let rows = &step.columns.rows;
            // Each field is length-prefixed, so no two suites hash the same bytes.
            let mut field = |bytes: &[u8]| {
                digest.update((bytes.len() as u64).to_le_bytes());
                digest.update(bytes);
            };
            field(step.label.as_bytes());
            for column in [
                &step.columns.input_ids,
                &step.columns.slots,
                &rows.positions,
                &rows.seq_lens,
                &rows.query_offsets,
                &rows.logits_rows,
            ] {
                let bytes: Vec<u8> = column
                    .iter()
                    .flat_map(|value| value.to_le_bytes())
                    .collect();
                field(&bytes);
            }
        }
        digest.finalize().into()
    }
}

/// What a deployment's probe suite covers: the functions its runner computes prompts and
/// decodes with, how many rows it decodes together, and how many draft tokens a verification
/// carries.
#[derive(Clone, Debug)]
pub(super) struct ProbeShape {
    pub(super) max_model_len: u32,
    pub(super) prefill: Cow<'static, str>,
    pub(super) decode: Cow<'static, str>,
    /// The most rows a decode bucket of the deployment holds.
    pub(super) decode_rows: u32,
    /// The draft tokens a verification of the deployment carries per row; zero for a deployment
    /// that does not speculate.
    pub(super) drafts: u32,
}

/// The suite under construction ([`ProbePlan::build`]): its buckets, its steps, and how far each
/// slot has come. A slot a verification computed has come at most that far: the verification
/// commits only the drafts its model agrees with, and the slot's next decode continues from its
/// progress on the device, wherever that is (`crate::batch::StepMode::progress`); such a slot is
/// among `verified`, and its length bounds the positions its later steps reach.
struct PlanBuilder<'a> {
    shape: &'a ProbeShape,
    page: u32,
    text: &'a ProbeText,
    buckets: Vec<Bucket>,
    steps: Vec<ProbeStep>,
    lengths: BTreeMap<u32, u32>,
    verified: BTreeSet<u32>,
}

impl PlanBuilder<'_> {
    /// The index of `bucket` among the suite's, added when it is not yet one of them.
    fn bucket(&mut self, bucket: Bucket) -> usize {
        match self.buckets.iter().position(|held| *held == bucket) {
            Some(index) => index,
            None => {
                self.buckets.push(bucket);
                self.buckets.len() - 1
            }
        }
    }

    /// A prompt chunk of `count` tokens of `slot`, continuing what the slot holds.
    fn prompt(&mut self, slot: u32, count: u32) {
        let start = self.lengths.get(&slot).copied().unwrap_or(0);
        let bucket = self.bucket(Bucket::step(
            self.shape.prefill.clone(),
            StepMode::PREFILL_GREEDY,
            1,
            count,
        ));
        let columns = prefill_columns(
            slot,
            (start, count),
            self.text,
            (self.page, self.shape.max_model_len),
            self.shape.prefill.clone(),
        );
        let label = match start {
            0 => format!("prefill of slot {slot} ({count})"),
            _ => format!("prefill of slot {slot} ({start}..{})", start + count),
        };
        self.steps.push(ProbeStep {
            label,
            bucket,
            columns,
        });
        self.lengths.insert(slot, start + count);
    }

    /// A decode of `slots` together, each row `stride` tokens from where its slot has come: one
    /// token, or a verification's token and drafts. Every token of a row is a logits row.
    fn decode(&mut self, slots: &[u32], stride: u32) {
        let rows: Vec<(u32, u32)> = slots
            .iter()
            .map(|&slot| (slot, self.lengths.get(&slot).copied().unwrap_or(0)))
            .collect();
        let count = slots.len() as u32;
        let bucket = self.bucket(Bucket::step(
            self.shape.decode.clone(),
            StepMode::DECODE_GREEDY,
            count,
            count * stride,
        ));
        let columns = decode_columns(
            &rows,
            stride,
            (self.page, self.shape.max_model_len),
            self.shape.decode.clone(),
        );
        let positions = rows
            .iter()
            .map(|(slot, position)| match self.verified.contains(slot) {
                true => format!("{slot}@≤{position}"),
                false => format!("{slot}@{position}"),
            })
            .collect::<Vec<_>>()
            .join(", ");
        let kind = if stride > 1 { "verification" } else { "decode" };
        self.steps.push(ProbeStep {
            label: format!("{kind} of {count} ({positions})"),
            bucket,
            columns,
        });
        for (slot, position) in rows {
            self.lengths.insert(slot, position + stride);
            if stride > 1 {
                self.verified.insert(slot);
            }
        }
    }

    /// A prompt of `chunks` on `slot`, unless the slot already holds one.
    fn prompt_once(&mut self, slot: u32, chunks: &[u32]) {
        if self.lengths.contains_key(&slot) {
            return;
        }
        for &chunk in chunks {
            self.prompt(slot, chunk);
        }
    }
}

impl ProbePlan {
    /// The suite (module documentation) of a deployment of `shape` whose pages hold `page`
    /// tokens, its prompts reading `text`:
    ///
    /// - slot 1 prefills [`PREFILL_FIRST`] tokens, continues with [`PREFILL_NEXT`] and decodes
    ///   [`DECODE_STEPS`] tokens across a page boundary;
    /// - when the deployment decodes rows together, slot 2 prefills [`SHORT_PROMPT`] tokens and
    ///   both slots decode [`BATCHED_DECODE_STEPS`] tokens together at different lengths;
    /// - from [`LONG_CONTEXT`] tokens of model length, slot 3 prefills the [`LONG_PROMPT`] chunks
    ///   and decodes [`LONG_DECODES`] tokens, past a sparse attention's top-k and window;
    /// - when the deployment speculates, slot 1 verifies its token and drafts in a row of its
    ///   own; then the slots of the wide verification (slots 2 onward, [`VERIFY_ROWS`] of them
    ///   or as many as the deployment decodes together, slot 1 alone when it decodes one row)
    ///   verify together, verify again and decode once. A verification commits the drafts its
    ///   model agrees with, so the second verification and the decode continue from wherever
    ///   the first left each slot, over the state its rejected drafts wrote. From
    ///   [`SERVED_CONTEXT`] tokens of model length, slots 4 and 5 of the wide verification
    ///   prefill the [`LONGEST_PROMPT`] and [`MIDDLE_PROMPT`] chunks; its other new slots
    ///   prefill [`SHORT_PROMPT`] tokens.
    ///
    /// A deployment shorter than 256 tokens prefills half its length, at most 64 tokens, and
    /// decodes what is left, at most [`DECODE_STEPS`] tokens, on slot 1 alone.
    pub(super) fn build(shape: &ProbeShape, (page, text): (u32, &ProbeText)) -> Self {
        let mut builder = PlanBuilder {
            shape,
            page,
            text,
            buckets: Vec::new(),
            steps: Vec::new(),
            lengths: BTreeMap::new(),
            verified: BTreeSet::new(),
        };

        if shape.max_model_len < 256 {
            let first = (shape.max_model_len / 2).clamp(1, 64);
            builder.prompt(1, first);
            for _ in 0..shape.max_model_len.saturating_sub(first).min(DECODE_STEPS) {
                builder.decode(&[1], 1);
            }
        } else {
            builder.prompt(1, PREFILL_FIRST);
            builder.prompt(1, PREFILL_NEXT);
            for _ in 0..DECODE_STEPS {
                builder.decode(&[1], 1);
            }
            if shape.decode_rows >= 2 {
                builder.prompt(2, SHORT_PROMPT);
                for _ in 0..BATCHED_DECODE_STEPS {
                    builder.decode(&[1, 2], 1);
                }
            }
            if shape.max_model_len >= LONG_CONTEXT {
                for chunk in LONG_PROMPT {
                    builder.prompt(3, chunk);
                }
                for _ in 0..LONG_DECODES {
                    builder.decode(&[3], 1);
                }
            }
            if shape.drafts > 0 {
                let stride = 1 + shape.drafts;
                builder.decode(&[1], stride);

                let wide: Vec<u32> = match shape.decode_rows.min(VERIFY_ROWS) {
                    0 | 1 => vec![1],
                    rows => (2..2 + rows).collect(),
                };
                if shape.max_model_len >= SERVED_CONTEXT {
                    for (slot, chunks) in [(4, &LONGEST_PROMPT[..]), (5, &MIDDLE_PROMPT[..])] {
                        if wide.contains(&slot) {
                            builder.prompt_once(slot, chunks);
                        }
                    }
                }
                for &slot in &wide {
                    builder.prompt_once(slot, &[SHORT_PROMPT]);
                }
                builder.decode(&wide, stride);
                builder.decode(&wide, stride);
                builder.decode(&wide, 1);
            }
        }

        // Each slot takes the pages of the furthest position it may reach, at least two.
        let slots = builder.lengths.keys().copied().max().unwrap_or(1);
        let pages = (1..=slots)
            .map(|slot| {
                let reach = builder.lengths.get(&slot).copied().unwrap_or(0);
                reach.div_ceil(page.max(1)).max(2)
            })
            .collect();
        Self {
            slots,
            pages,
            buckets: builder.buckets,
            steps: builder.steps,
        }
    }
}

/// The columns of one prompt chunk of `count` tokens of slot `slot` from position `start`, its
/// tokens the slot's prompt reads there in `text`, sampling its last token.
pub(super) fn prefill_columns(
    slot: u32,
    (start, count): (u32, u32),
    text: &ProbeText,
    (page_size, max_kv_len): (u32, u32),
    function: Cow<'static, str>,
) -> Columns {
    let end = start + count;
    let input_ids: Vec<i32> = (start..end)
        .map(|position| text.token(slot, position))
        .collect();
    let positions: Vec<i32> = (start..end).map(|position| position as i32).collect();
    Columns {
        rows: Rows {
            calls: vec![Row {
                slot,
                function,
                cache_group: 0,
                rows: 0..1,
            }],
            positions: positions.clone(),
            cache_positions: positions,
            seq_lens: vec![end as i32],
            query_offsets: vec![0, count as i32],
            logits_rows: vec![0],
        },
        input_ids,
        slots: vec![slot as i32],
        parameters: vec![0.0; PARAMETER_COLUMNS as usize],
        draws: vec![DrawAddress::default()],
        page_size,
        max_kv_len,
        ..Columns::default()
    }
}

/// The columns of a decode of `stride` tokens per row, each row a `(slot, position)` from which
/// its tokens follow: the tokens a row decodes are its slot's next inputs on the device, the one
/// the step before it chose and, for a verification, the drafts proposed after it.
fn decode_columns(
    rows: &[(u32, u32)],
    stride: u32,
    (page_size, max_kv_len): (u32, u32),
    function: Cow<'static, str>,
) -> Columns {
    let count = rows.len();
    let calls = rows
        .iter()
        .enumerate()
        .map(|(row, &(slot, _))| Row {
            slot,
            function: function.clone(),
            cache_group: 0,
            rows: row as u32..row as u32 + 1,
        })
        .collect();
    let positions: Vec<i32> = rows
        .iter()
        .flat_map(|&(_, position)| (position..position + stride).map(|at| at as i32))
        .collect();
    let tokens = positions.len();
    Columns {
        rows: Rows {
            calls,
            positions: positions.clone(),
            cache_positions: positions,
            seq_lens: rows
                .iter()
                .map(|&(_, position)| (position + stride) as i32)
                .collect(),
            query_offsets: (0..=count as i32).map(|row| row * stride as i32).collect(),
            logits_rows: (0..count as i32).collect(),
        },
        input_ids: vec![-1; tokens],
        slots: rows.iter().map(|&(slot, _)| slot as i32).collect(),
        parameters: vec![0.0; PARAMETER_COLUMNS as usize * count],
        draws: vec![DrawAddress::default(); count],
        page_size,
        max_kv_len,
        ..Columns::default()
    }
}

/// The sandbox's block tables over `layout`'s arena: slots `1..=pages.len()` attached, slot `s`
/// holding the blocks [`probe_placement`] places for `pages[s - 1]` blocks of every appended
/// context, as the buffer pool's `Place` of a step that reaches that far would enter them, every
/// block writable.
///
/// # Errors
///
/// A placement the tables refuse.
pub(super) fn probe_tables(
    layout: &crate::memory::pool::CacheLayout,
    pages: &[u32],
) -> Result<BlockTables> {
    let slots = pages.len() as u32;
    let shapes: Vec<usize> = layout
        .classes
        .iter()
        .map(|class| class.pages().len())
        .collect();
    let mut tables = BlockTables::new(GroupId(0), &[(0, 1)], &shapes);
    let mut request = 1_u64;
    let mut next_request = || {
        let id = RequestId(request);
        request += 1;
        id
    };
    for slot in 1..=slots {
        let attach = Request::Attach {
            owner: OwnerId(u64::from(slot)),
            group: GroupId(0),
        };
        tables.map(
            slot,
            next_request(),
            Some(&attach),
            &Completion::Attached { slot },
        )?;
    }

    // Each slot's blocks enter with one `Grow` that reaches every appended context's last probe
    // position and every overwritten context's live block.
    let (placed, _) = probe_placement(layout, pages);
    for (slot, &taken) in (1..=slots).zip(pages) {
        let through = taken.saturating_mul(layout.positions);
        let reaches = layout
            .appended()
            .map(|(class, _)| (class, through))
            .chain(layout.overwritten().map(|(class, _)| (class, 0)))
            .collect();
        let grow = Request::Grow {
            group: GroupId(0),
            stamp: u64::from(slot),
            items: vec![(OwnerId(u64::from(slot)), reaches)],
        };
        let blocks = placed
            .iter()
            .filter(|(held, ..)| *held == slot)
            .map(|(_, class, position, pages)| (*class, *position, pages.clone()))
            .collect();
        let place = Completion::Place {
            owner: OwnerId(u64::from(slot)),
            through,
            blocks,
        };
        tables.map(slot, next_request(), Some(&grow), &place)?;
    }
    Ok(tables)
}
