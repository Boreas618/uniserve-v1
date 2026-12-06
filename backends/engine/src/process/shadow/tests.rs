//! The probe suite, the judgement and the engine's side of the sandbox, over host-side ranks.

use std::borrow::Cow;
use std::collections::BTreeMap;
use std::os::fd::OwnedFd;
use std::os::unix::net::UnixStream;
use std::path::PathBuf;
use std::process::Command;
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use anyhow::Result;
use proto::config::ShadowBounds;
use service::shared_memory::ChildSection;
use tensor::DType;

use crate::memory::client::StorageLaunch;
use crate::process::ranks::Keys;
use crate::process::ranks::probe_placement;

use super::judge::*;
use super::probes::*;
use super::worker::*;
use super::*;

/// The formula's prompt tokens over a vocabulary of `vocabulary` tokens.
fn formula(vocabulary: u32) -> ProbeText {
    ProbeText::Formula { vocabulary }
}

/// A deployment of `max_model_len` tokens that decodes up to `decode_rows` rows together,
/// each verification row carrying `drafts` drafts.
fn shape(max_model_len: u32, decode_rows: u32, drafts: u32) -> ProbeShape {
    ProbeShape {
        max_model_len,
        prefill: Cow::Borrowed("prefill"),
        decode: Cow::Borrowed("decode"),
        decode_rows,
        drafts,
    }
}

/// A model of a few tokens that computes the probe suite on the host: every row's logits
/// favour the token after the sum of its slot's history, except at the decode of history
/// length `tie_at` ([`ToySide::TIE_AT`] unless stated), where two tokens tie but for `tilt`,
/// the one place a candidate's arithmetic differs from the baseline's.
///
/// Where the suite verifies drafts, a proposer writes each slot's drafts after every step by
/// the same rule, each draft continuing the tokens before it, except at the history length
/// [`ToySide::DRAFT_TIE_AT`], where its two tokens tie but for `draft_tilt`. A verification
/// computes one logits row per token, each over the slot's history through that token, as a
/// verification reads its slot's next token and drafts, and commits, as the standard rule of a
/// greedy step does, each draft its row before chose, up to the first it did not, and then
/// the token its last committed row chose.
struct ToySide {
    tilt: f32,
    draft_tilt: f32,
    tie_at: usize,
    histories: BTreeMap<u32, Vec<u32>>,
    /// Each slot's next inputs: the token it reads next and the drafts after it.
    next: BTreeMap<u32, Vec<u32>>,
}

impl ToySide {
    const VOCABULARY: usize = 8;
    const TIE_AT: usize = 36;
    const DRAFT_TIE_AT: usize = 207;

    fn new(tilt: f32) -> Self {
        Self::drafting(tilt, 0.0)
    }

    fn drafting(tilt: f32, draft_tilt: f32) -> Self {
        Self {
            tilt,
            draft_tilt,
            tie_at: Self::TIE_AT,
            histories: BTreeMap::new(),
            next: BTreeMap::new(),
        }
    }

    /// A side whose tie lies at history length `tie_at`.
    fn tied_at(tilt: f32, tie_at: usize) -> Self {
        Self {
            tie_at,
            ..Self::new(tilt)
        }
    }

    fn logits(&self, history: &[u32]) -> Vec<f32> {
        let favoured = (history.iter().sum::<u32>() as usize + 1) % Self::VOCABULARY;
        let mut logits = vec![0.0_f32; Self::VOCABULARY];
        logits[favoured] = 1.0;
        if history.len() == self.tie_at {
            let other = (favoured + 3) % Self::VOCABULARY;
            logits[other] = 1.0 - 1e-4 + self.tilt;
        }
        logits
    }

    /// The proposer's draft after `history`.
    fn draft(&self, history: &[u32]) -> u32 {
        let favoured = (history.iter().sum::<u32>() as usize + 1) % Self::VOCABULARY;
        let other = (favoured + 3) % Self::VOCABULARY;
        match history.len() == Self::DRAFT_TIE_AT && self.draft_tilt > 1e-4 {
            true => other as u32,
            false => favoured as u32,
        }
    }
}

impl ProbeSide for ToySide {
    fn start(&mut self, _plan: &ProbePlan) -> Result<()> {
        self.histories.clear();
        self.next.clear();
        Ok(())
    }

    fn step(&mut self, plan: &ProbePlan, index: usize) -> Result<Option<StepOutputs>> {
        let step = &plan.steps[index];
        let columns = &step.columns;
        let decode = plan.buckets[step.bucket].is_decode();
        let drafts = plan
            .buckets
            .iter()
            .map(|bucket| bucket.stride().saturating_sub(1) as usize)
            .max()
            .unwrap_or(0);

        let (mut chosen, mut logits) = (Vec::new(), Vec::new());
        for call in &columns.rows.calls {
            let row = call.rows.start as usize;
            let (first, end) = (
                columns.rows.query_offsets[row] as usize,
                columns.rows.query_offsets[row + 1] as usize,
            );
            // A decode's tokens are the slot's next inputs, a prompt's its columns' ids.
            let futures = self.next.get(&call.slot).cloned().unwrap_or_default();
            let before = self.histories.get(&call.slot).map_or(0, Vec::len);
            let (mut inputs, mut row_chosen) = (Vec::new(), Vec::new());
            for (offset, token) in (first..end).enumerate() {
                let input = match columns.input_ids[token] {
                    -1 => futures[offset],
                    id => id as u32,
                };
                inputs.push(input);
                self.histories.entry(call.slot).or_default().push(input);
                if decode || token + 1 == end {
                    let row_logits = self.logits(&self.histories[&call.slot]);
                    row_chosen.push(top_tokens(&row_logits, 1)[0]);
                    logits.extend(row_logits);
                }
            }
            chosen.extend_from_slice(&row_chosen);

            // A verification commits the drafts its rows chose, up to the first they did not,
            // and continues from the token its last committed row chose.
            let top = match decode && inputs.len() > 1 {
                true => {
                    let accepted = (1..inputs.len())
                        .take_while(|&at| row_chosen[at - 1] == inputs[at])
                        .count();
                    if let Some(history) = self.histories.get_mut(&call.slot) {
                        history.truncate(before + 1 + accepted);
                    }
                    row_chosen[accepted]
                }
                false => row_chosen.last().copied().unwrap_or(0),
            };

            // The proposer drafts after the chosen token, each draft after the one before.
            let mut proposed = self.histories[&call.slot].clone();
            proposed.push(top);
            let mut row = vec![top];
            for _ in 0..drafts {
                let draft = self.draft(&proposed);
                proposed.push(draft);
                row.push(draft);
            }
            self.next.insert(call.slot, row);
        }

        let (futures, lengths) = match plan.speculates() {
            true => columns
                .slots
                .iter()
                .map(|&slot| {
                    let slot = slot as u32;
                    (self.next[&slot].clone(), self.histories[&slot].len() as u32)
                })
                .unzip(),
            false => (Vec::new(), Vec::new()),
        };
        Ok(Some(StepOutputs {
            rows: chosen.len(),
            chosen,
            logits,
            futures,
            lengths,
        }))
    }

    fn force(&mut self, slot: u32, futures: &[u32]) -> Result<()> {
        let row = self.next.entry(slot).or_default();
        if row.len() < futures.len() {
            row.resize(futures.len(), 0);
        }
        row[..futures.len()].copy_from_slice(futures);
        Ok(())
    }
}

/// The largest relative difference of `outputs`' logits from `baseline`'s over every step.
fn difference(baseline: &SuiteOutputs, outputs: &SuiteOutputs) -> f64 {
    baseline
        .steps
        .iter()
        .zip(&outputs.steps)
        .map(|(kept, next)| relative_diff(&kept.logits, &next.logits))
        .fold(0.0, combine)
}

#[test]
fn a_committed_flip_refreshes_the_baseline_so_the_same_generation_compares_exactly() {
    let plan = ProbePlan::build(&shape(64, 1, 0), (16, &formula(ToySide::VOCABULARY as u32)));
    let baseline = run_steps(&mut ToySide::new(0.0), &plan, None)
        .unwrap()
        .unwrap();

    // Generation g flips the tie: its comparison run is teacher-forced back onto the
    // baseline's tokens after the flip, so it is no baseline of its own.
    let flipped = run_steps(&mut ToySide::new(2e-4), &plan, Some(&baseline))
        .unwrap()
        .unwrap();
    let kept = [Some(baseline.clone())];
    assert!(refreshes_baseline(&kept, &[Some(flipped.clone())]));

    // The commit computes g's baseline free-running, and g + 1, computing as g does,
    // compares with it exactly.
    let committed = run_steps(&mut ToySide::new(2e-4), &plan, None)
        .unwrap()
        .unwrap();
    let identity = run_steps(&mut ToySide::new(2e-4), &plan, Some(&committed))
        .unwrap()
        .unwrap();
    assert_eq!(difference(&committed, &identity), 0.0);
    assert!(!refreshes_baseline(&[Some(committed)], &[Some(identity)]));

    // The teacher-forced run as a baseline would refuse the same generation.
    let poisoned = run_steps(&mut ToySide::new(2e-4), &plan, Some(&flipped))
        .unwrap()
        .unwrap();
    assert!(difference(&flipped, &poisoned) > 0.5);
}

#[test]
fn a_candidate_that_chooses_every_token_alike_keeps_its_run_as_the_baseline() {
    let plan = ProbePlan::build(&shape(64, 1, 0), (16, &formula(ToySide::VOCABULARY as u32)));
    let baseline = run_steps(&mut ToySide::new(0.0), &plan, None)
        .unwrap()
        .unwrap();
    let candidate = run_steps(&mut ToySide::new(5e-5), &plan, Some(&baseline))
        .unwrap()
        .unwrap();

    assert!(!refreshes_baseline(&[Some(baseline)], &[Some(candidate)]));
}

#[test]
fn a_verification_reads_the_baselines_drafts_when_the_proposer_drafts_otherwise() {
    // A deployment that verifies three drafts per row: slot 1's suite ends with a
    // verification of its token and the three drafts the proposer wrote after its last
    // decode, the second of them at the proposer's near tie.
    let plan = ProbePlan::build(
        &shape(512, 1, 3),
        (16, &formula(ToySide::VOCABULARY as u32)),
    );
    assert!(
        plan.steps
            .iter()
            .any(|step| plan.buckets[step.bucket].stride() == 4)
    );

    let baseline = run_steps(&mut ToySide::drafting(0.0, 0.0), &plan, None)
        .unwrap()
        .unwrap();
    let candidate = run_steps(&mut ToySide::drafting(0.0, 2e-4), &plan, Some(&baseline))
        .unwrap()
        .unwrap();

    // The candidate's model computes as the baseline's: its verification, over the
    // baseline's drafts, computes the baseline's logits, and only the drafts its proposer
    // chose otherwise are counted.
    assert_eq!(difference(&baseline, &candidate), 0.0);
    let metrics = Tally::of(&plan, &[Some(&baseline)], &[Some(candidate.clone())], 0.5).metrics();
    assert_eq!(metrics.flips, 0);
    assert_eq!(metrics.js_max, 0.0);
    assert!(metrics.draft_mismatches > 0);

    // The run read drafts it did not propose, so a commit computes its baseline again.
    assert!(refreshes_baseline(&[Some(baseline)], &[Some(candidate)]));
}

/// A checkpoint directory holding a word-level `tokenizer.json` that encodes `the` as
/// `the`'s id and every other word as the unknown token, 0.
fn checkpoint_with_tokenizer(the: u32) -> tempfile::TempDir {
    use tokenizers::models::wordlevel::WordLevel;
    use tokenizers::pre_tokenizers::whitespace::Whitespace;

    let directory = tempfile::tempdir().unwrap();
    let vocabulary = [("[UNK]".to_owned(), 0), ("the".to_owned(), the)].into();
    let model = WordLevel::builder()
        .vocab(vocabulary)
        .unk_token("[UNK]".to_owned())
        .build()
        .unwrap();
    let mut tokenizer = tokenizers::Tokenizer::new(model);
    tokenizer.with_pre_tokenizer(Some(Whitespace {}));
    tokenizer
        .save(directory.path().join("tokenizer.json"), false)
        .unwrap();
    directory
}

#[test]
fn the_probe_prompts_read_the_passages_as_the_checkpoint_tokenizes_them() {
    let checkpoint = checkpoint_with_tokenizer(7);
    let ProbeText::Passages(passages) = tokenize_probe_passages(checkpoint.path(), 4096) else {
        panic!("a checkpoint with a tokenizer reads the passages");
    };

    assert_eq!(passages.len(), PASSAGES.len());
    assert!(passages.iter().all(|passage| passage.len() > 300));
    assert!(passages.iter().flatten().any(|&id| id == 7));

    // Slots start from different passages, and a prompt past them all cycles.
    let text = ProbeText::Passages(passages.clone());
    assert_eq!(text.token(1, 0), passages[0][0] as i32);
    assert_eq!(text.token(2, 0), passages[1][0] as i32);
    let total = (passages[0].len() + passages[1].len()) as u32;
    assert_eq!(text.token(1, total), text.token(1, 0));
}

#[test]
fn the_probe_prompts_fall_back_to_the_formula_without_a_usable_tokenizer() {
    let formula = |text: ProbeText| matches!(text, ProbeText::Formula { .. });

    // No tokenizer.json.
    let empty = tempfile::tempdir().unwrap();
    assert!(formula(tokenize_probe_passages(empty.path(), 4096)));

    // A mock's vocabulary.
    let checkpoint = checkpoint_with_tokenizer(7);
    assert!(formula(tokenize_probe_passages(checkpoint.path(), 512)));

    // A token past the model's vocabulary.
    let wide = checkpoint_with_tokenizer(5000);
    assert!(formula(tokenize_probe_passages(wide.path(), 4096)));

    // A tokenizer.json that does not load.
    let broken = tempfile::tempdir().unwrap();
    std::fs::write(broken.path().join("tokenizer.json"), "{").unwrap();
    assert!(formula(tokenize_probe_passages(broken.path(), 4096)));
}

#[test]
fn a_long_context_suite_covers_partial_tails_two_rows_and_a_long_prompt() {
    let plan = ProbePlan::build(&shape(1_048_576, 2, 0), (64, &formula(129_280)));

    assert_eq!(plan.slots, 3);
    // Prompts of 128, 61, 55, 512 and 255 tokens, decodes of one and two rows.
    assert_eq!(plan.buckets.len(), 7);
    // Two chunks, 16 decodes, slot 2's prompt and 4 decodes of two rows, the long prompt's
    // two chunks and its 2 decodes.
    assert_eq!(plan.steps.len(), 27);
    // Each slot takes the pages it reaches: slot 1 209 tokens, slot 2 59 (at least two
    // pages), and the long prompt and its decodes 769 tokens, 13 pages of 64.
    assert_eq!(plan.pages, vec![4, 2, 13]);

    // The second chunk continues the first past its 128 cached tokens, ending on a partial
    // tile, and the decodes after it cross the page boundary at 192.
    let next = &plan.steps[1].columns.rows;
    assert_eq!(next.positions.first(), Some(&128));
    assert_eq!(next.positions.last(), Some(&188));
    assert_eq!(next.seq_lens, vec![189]);
    assert_eq!(plan.steps[2].columns.rows.positions, vec![189]);
    assert_eq!(plan.steps[17].columns.rows.positions, vec![204]);
    assert!(
        plan.buckets
            .iter()
            .filter(|bucket| bucket.is_prefill())
            .any(|bucket| bucket.tokens % 16 != 0 && bucket.tokens < 64)
    );

    // The first decode of two rows continues slot 1 after its 16 decodes and slot 2 after
    // its prompt of 55 tokens.
    let together = &plan.steps[19];
    assert_eq!(plan.buckets[together.bucket].rows, 2);
    assert_eq!(together.columns.slots, vec![1, 2]);
    assert_eq!(together.columns.rows.positions, vec![205, 55]);
    assert_eq!(together.columns.rows.seq_lens, vec![206, 56]);

    // The long prompt crosses 512 and 640 keys, and its decodes read all 767.
    let long = &plan.steps[24].columns;
    assert_eq!(long.slots, vec![3]);
    assert_eq!(long.rows.positions.first(), Some(&512));
    assert_eq!(long.rows.seq_lens, vec![767]);
    let decoded = &plan.steps[25].columns.rows;
    assert_eq!(decoded.positions, vec![767]);
    assert_eq!(decoded.seq_lens, vec![768]);
}

#[test]
fn a_speculating_suite_verifies_eight_rows_twice_and_decodes_after_them() {
    let plan = ProbePlan::build(&shape(4096, 8, 3), (64, &formula(129_280)));

    assert_eq!(plan.slots, 9);
    let verifications: Vec<(usize, &ProbeStep)> = plan
        .steps
        .iter()
        .enumerate()
        .filter(|(_, step)| plan.buckets[step.bucket].stride() > 1)
        .collect();
    assert_eq!(verifications.len(), 3);

    // Slot 1's verification of its token and three drafts, after its 16 decodes and 4
    // decodes beside slot 2.
    let (_, one) = verifications[0];
    assert_eq!(plan.buckets[one.bucket].tokens, 4);
    assert_eq!(one.columns.slots, vec![1]);
    assert_eq!(one.columns.rows.positions, vec![209, 210, 211, 212]);
    assert_eq!(one.columns.rows.seq_lens, vec![213]);
    assert_eq!(one.columns.rows.query_offsets, vec![0, 4]);

    // The wide verification holds eight requests, 32 rows, over slots 2 to 9 of contexts of
    // their own: slot 3's long prompt, slots 4 and 5 of two and one thousand tokens.
    let (first, wide) = verifications[1];
    assert_eq!(plan.buckets[wide.bucket].rows, 8);
    assert_eq!(plan.buckets[wide.bucket].tokens, 32);
    let slots: Vec<i32> = (2..=9).collect();
    assert_eq!(wide.columns.slots, slots);
    assert_eq!(
        wide.columns.rows.seq_lens,
        vec![63, 773, 2307, 1283, 59, 59, 59, 59]
    );
    assert_eq!(
        wide.columns.rows.query_offsets,
        (0..=8).map(|row| row * 4).collect::<Vec<_>>()
    );

    // The same slots verify again and then decode, each from wherever the verification
    // before left it: at most the positions full acceptance reaches.
    let (second, again) = verifications[2];
    assert_eq!(second, first + 1);
    assert_eq!(again.columns.slots, slots);
    assert!(again.label.contains("2@≤63"));
    let decode = &plan.steps[second + 1];
    assert_eq!(second + 2, plan.steps.len());
    assert_eq!(plan.buckets[decode.bucket].stride(), 1);
    assert_eq!(decode.columns.slots, slots);
    assert_eq!(decode.columns.rows.seq_lens[2], 2312);

    // Each slot takes the pages of the furthest position it may reach: slot 4's 2312
    // tokens 37 pages of 64, a short slot's 64 tokens two.
    assert_eq!(plan.pages[3], 37);
    assert_eq!(plan.pages[8], 2);
}

/// A candidate that chooses otherwise at a near tie of a verification commits other drafts
/// than the baseline: its slot continues from another length, so its later rows compare with
/// none of the baseline's. They are counted apart and judged by nothing, and the flip itself is
/// judged at its own row, a near tie.
#[test]
fn a_verification_that_commits_otherwise_at_a_near_tie_leaves_its_slot_out_of_the_comparison() {
    let plan = ProbePlan::build(
        &shape(512, 1, 3),
        (16, &formula(ToySide::VOCABULARY as u32)),
    );
    // Slot 1's first verification reads its token and drafts at history lengths 206 to 209:
    // the tie at 207 is the row that decides whether the second draft is committed.
    let baseline = run_steps(&mut ToySide::tied_at(0.0, 207), &plan, None)
        .unwrap()
        .unwrap();
    let candidate = run_steps(&mut ToySide::tied_at(2e-4, 207), &plan, Some(&baseline))
        .unwrap()
        .unwrap();

    // The verification committed one draft where the baseline's committed three, and the
    // slot's later steps continue two positions short of the baseline's.
    let lengths = |suite: &SuiteOutputs| -> Vec<u32> {
        suite
            .steps
            .iter()
            .flat_map(|step| step.lengths.clone())
            .collect()
    };
    let (kept, next) = (lengths(&baseline), lengths(&candidate));
    let departed = kept.iter().zip(&next).position(|(kept, next)| kept != next);
    let departed = departed.expect("the candidate's slot continues from another length");
    assert_eq!(kept[departed] - next[departed], 2);
    assert!(
        kept[departed..]
            .iter()
            .zip(&next[departed..])
            .all(|(kept, next)| kept != next)
    );

    let metrics = Tally::of(&plan, &[Some(&baseline)], &[Some(candidate.clone())], 0.5).metrics();
    assert!(metrics.diverged_rows > 0);
    assert_eq!(metrics.flips, 1);
    assert_eq!(metrics.near_tie_pass, 1.0);
    assert!(metrics.l_inf < 1e-3);
    let judgement = judge(&metrics, None, &ShadowBounds::default(), false);
    assert_eq!(judgement.verdict, Verdict::Strict);

    // The run committed other drafts, so a commit computes its baseline again.
    assert!(refreshes_baseline(&[Some(baseline)], &[Some(candidate)]));
}

#[test]
fn a_suite_that_does_not_batch_decodes_runs_its_slots_alone() {
    let plan = ProbePlan::build(&shape(4096, 1, 0), (64, &formula(1024)));

    assert_eq!(plan.buckets.len(), 5);
    assert_eq!(
        plan.steps.len(),
        2 + DECODE_STEPS as usize + 2 + LONG_DECODES as usize
    );
    assert!(plan.steps.iter().all(|step| step.columns.slots.len() == 1));
}

#[test]
fn a_short_context_suite_stays_within_the_model_length() {
    let plan = ProbePlan::build(&shape(16, 2, 0), (16, &formula(1024)));

    assert_eq!(plan.slots, 1);
    assert_eq!(plan.buckets.len(), 2);
    // A prompt of 8 tokens and 8 decodes.
    assert_eq!(plan.steps.len(), 9);
    let last = &plan.steps.last().unwrap().columns.rows;
    assert_eq!(last.seq_lens, vec![16]);
}

#[test]
fn a_prompt_draws_its_tokens_within_the_vocabulary_and_samples_its_last() {
    let columns = prefill_columns(
        1,
        (0, 128),
        &formula(32),
        (64, 4096),
        Cow::Borrowed("prefill"),
    );

    assert_eq!(columns.input_ids.len(), 128);
    assert!(
        columns
            .input_ids
            .iter()
            .all(|&token| (1..32).contains(&token))
    );
    assert_eq!(columns.rows.query_offsets, vec![0, 128]);
    assert_eq!(columns.rows.logits_rows, vec![0]);
}

/// An arena of an attention context of two layers and a recurrent context of two fields.
fn probe_layout() -> crate::memory::pool::CacheLayout {
    use crate::memory::context::{ContextLayout, StateField};
    let field = |name: &str, dims: &[usize]| StateField {
        name: name.to_owned(),
        dtype: DType::BF16,
        dims: dims.to_vec(),
    };
    let contexts = [
        ContextLayout::appended_planes(
            "kv",
            (0, 0),
            2,
            vec![field("keys", &[1, 64]), field("values", &[1, 64])],
        ),
        ContextLayout::overwritten(
            "conv",
            0,
            vec![vec![field("window", &[2, 128]), field("matrix", &[4, 128])]],
        ),
    ];
    crate::memory::pool::CacheLayout::new(&contexts, 16, DType::BF16).unwrap()
}

/// Every probe slot holds its own writable blocks: its own count of blocks of the attention
/// context and the live block of the recurrent one, each page at its alignment, no two pages
/// overlapping and every page within the bytes the placement states, and no block past
/// them; the slots' blocks of one position lie apart, so a step that read a slot's pages as
/// if consecutive would read another slot's.
#[test]
fn each_probe_slot_holds_writable_blocks_of_its_own_within_the_placement() {
    let layout = probe_layout();
    let (placed, bytes) = probe_placement(&layout, &[3, 2]);
    let tables = probe_tables(&layout, &[3, 2]).unwrap();

    let mut pages: Vec<storage::runtime::Page> = Vec::new();
    for (slot, taken) in [(1, 3), (2, 2)] {
        for position in 0..taken {
            assert!(tables.writable(slot, 0, position));
            // A block is one page, its layers' pages inside it.
            assert_eq!(tables.pages(slot, 0, position).len(), 1);
            pages.extend_from_slice(tables.pages(slot, 0, position));
        }
        assert!(tables.pages(slot, 0, taken).is_empty());
        assert!(tables.writable(slot, 1, 0));
        assert_eq!(tables.pages(slot, 1, 0).len(), 1);
        pages.extend_from_slice(tables.pages(slot, 1, 0));
    }
    assert_eq!(
        pages.len(),
        placed.iter().map(|(.., pages)| pages.len()).sum::<usize>()
    );

    let shapes: Vec<(u64, u64)> = layout
        .classes
        .iter()
        .flat_map(|class| class.pages())
        .collect();
    pages.sort_by_key(|page| page.offset);
    for pair in pages.windows(2) {
        assert!(pair[0].offset + pair[0].bytes <= pair[1].offset, "{pair:?}");
    }
    for page in &pages {
        assert!(page.offset + page.bytes <= bytes);
        let (_, align) = shapes.iter().find(|(size, _)| *size == page.bytes).unwrap();
        assert_eq!(page.offset % align, 0);
    }

    // Slot 1's next block of the attention context is not where its previous one ends.
    let first = tables.pages(1, 0, 0);
    let next = tables.pages(1, 0, 1);
    assert_ne!(first[0].offset + first[0].bytes, next[0].offset);
}

#[test]
fn a_relative_difference_is_scaled_by_the_reference_and_refuses_what_is_not_finite() {
    assert_eq!(relative_diff(&[1.0, 2.0], &[1.0, 2.0]), 0.0);
    assert_eq!(relative_diff(&[1.0, -4.0], &[1.5, -4.0]), 0.125);
    assert!(relative_diff(&[1.0, 2.0], &[1.0, f32::NAN]).is_nan());
    assert!(relative_diff(&[1.0, 2.0], &[1.0, f32::INFINITY]).is_nan());
    assert!(relative_diff(&[f32::INFINITY], &[f32::INFINITY]).is_nan());
    assert!(relative_diff(&[1.0], &[1.0, 2.0]).is_nan());

    // One difference that is not finite is the whole suite's.
    assert!(combine(0.1, f64::NAN).is_nan());
    assert_eq!(combine(0.1, 0.3), 0.3);
}

#[test]
fn the_most_likely_tokens_skip_logits_that_are_not_finite() {
    let logits = [0.5, f32::NAN, 3.0, f32::INFINITY, 2.0, -1.0];

    assert_eq!(top_tokens(&logits, 2), vec![2, 4]);
    assert_eq!(top_tokens(&logits, 8), vec![2, 4, 0, 5]);
}

#[test]
fn a_candidate_of_another_model_changes_only_the_calls_it_launches_otherwise() {
    let entry = |operator: &'static str, entry: &str| (Cow::Borrowed(operator), entry.to_owned());
    let serving: Keys = [
        entry("gemm", "gemm builtin:gemm cuda:aaaa"),
        entry(
            "add_rms_norm",
            "add_rms_norm builtin:add_rms_norm cuda:bbbb",
        ),
    ]
    .into();
    let candidate: Keys = [
        entry("gemm", "gemm builtin:gemm cuda:aaaa"),
        entry(
            "add_rms_norm",
            "add_rms_norm chunked:add_rms_norm triton:cccc",
        ),
        entry(
            "all_reduce_add_rms_norm",
            "all_reduce_add_rms_norm chunked:reduced triton:dddd",
        ),
    ]
    .into();

    assert_eq!(
        changed_paths(&serving, &candidate),
        vec![
            "add_rms_norm".to_owned(),
            "all_reduce_add_rms_norm".to_owned()
        ]
    );
}

/// Metrics in the band between the strict bound and the ceiling whose distributions agree.
fn sound_band() -> ProbeMetrics {
    ProbeMetrics {
        l_inf: 0.1,
        js_mean: 1e-4,
        js_max: 1e-3,
        l1_mean: 0.01,
        top1_dlogp_p50: 0.01,
        top1_dlogp_p95: 0.05,
        top1_dlogp_max: 0.1,
        near_tie_pass: 1.0,
        rows: 40,
        ..ProbeMetrics::default()
    }
}

/// A per-operator comparison whose worst call differs by `largest`.
fn operators(largest: f64) -> OperatorCheck {
    OperatorCheck {
        step: "decode of 1 (1@200)".into(),
        changed: vec!["add_rms_norm".into()],
        calls: 128,
        largest,
        worst: Some("add_rms_norm".into()),
        refused: None,
    }
}

#[test]
fn a_row_s_distributions_compare_by_divergence_distance_and_the_top_token() {
    let kept = [2.0, 1.0, 0.5, -1.0, -3.0, -4.0];
    let same = row_metrics(&kept, &kept, 0.5).unwrap();
    assert_eq!((same.js, same.l1, same.top1_dlogp), (0.0, 0.0, 0.0));
    assert!(!same.flipped && same.near_tie);

    // A shifted row computes the same distribution.
    let shifted: Vec<f32> = kept.iter().map(|logit| logit + 7.0).collect();
    let moved = row_metrics(&kept, &shifted, 0.5).unwrap();
    assert!(moved.js < 1e-12 && moved.l1 < 1e-9);

    // Two leading tokens swap at a near tie, or far apart.
    let tied = row_metrics(&[2.0, 1.99, 0.0], &[1.99, 2.0, 0.0], 0.5).unwrap();
    assert!(tied.flipped && tied.near_tie);
    assert!(tied.js > 0.0 && tied.l1 > 0.0);
    let departed = row_metrics(&[3.0, 0.0, 0.0], &[0.0, 3.0, 0.0], 0.5).unwrap();
    assert!(departed.flipped && !departed.near_tie);
    assert!((departed.top1_dlogp - 3.0).abs() < 1e-9);

    // A value that is not finite has no distribution.
    assert!(row_metrics(&[1.0, f32::NAN], &[1.0, 0.0], 0.5).is_none());
    assert!(row_metrics(&[1.0, 0.0], &[f32::INFINITY, 0.0], 0.5).is_none());
}

#[test]
fn the_metrics_cover_every_row_and_count_flips_and_drafts() {
    let plan = ProbePlan::build(&shape(64, 1, 0), (16, &formula(8)));
    let step = |chosen: u32, logits: Vec<f32>, futures: Vec<u32>| StepOutputs {
        rows: 1,
        chosen: vec![chosen],
        logits,
        futures: vec![futures],
        lengths: Vec::new(),
    };
    let kept = SuiteOutputs {
        steps: vec![
            step(0, vec![2.0, 1.99, 0.0], vec![0, 4, 5]),
            step(0, vec![3.0, 0.0, 0.0], vec![0, 6, 7]),
        ],
    };
    let next = SuiteOutputs {
        steps: vec![
            step(1, vec![1.99, 2.0, 0.0], vec![1, 4, 5]),
            step(0, vec![3.0, 0.0, 0.0], vec![0, 6, 9]),
        ],
    };
    let metrics = Tally::of(&plan, &[Some(&kept)], &[Some(next)], 0.5).metrics();

    assert_eq!(metrics.rows, 2);
    assert_eq!(metrics.flips, 1);
    assert_eq!(metrics.near_tie_pass, 1.0);
    // The first step's flip compares drafts no more; the second's one draft differs.
    assert_eq!(metrics.draft_mismatches, 1);
    assert!(metrics.js_max > 0.0 && metrics.l1_mean > 0.0);
    let (index, _, difference) = metrics.worst_step.clone().unwrap();
    assert_eq!(index, 0);
    assert!((difference - 0.005).abs() < 1e-6);

    // A logit that is not finite, or a suite of other steps, is a difference that is not.
    let broken = SuiteOutputs {
        steps: vec![
            step(0, vec![f32::NAN, 0.0, 0.0], vec![]),
            kept.steps[1].clone(),
        ],
    };
    let metrics = Tally::of(&plan, &[Some(&kept)], &[Some(broken)], 0.5).metrics();
    assert!(metrics.l_inf.is_nan());
    let short = SuiteOutputs {
        steps: vec![kept.steps[0].clone()],
    };
    let metrics = Tally::of(&plan, &[Some(&kept)], &[Some(short)], 0.5).metrics();
    assert!(metrics.l_inf.is_nan());
}

/// A sandbox whose ranks span two hosts tallies each host's ranks in its own process: the merged
/// tallies give the metrics one process holding every rank computes, the worst step included.
#[test]
fn tallies_of_the_hosts_merge_to_the_metrics_of_every_rank() {
    let plan = ProbePlan::build(&shape(64, 1, 0), (16, &formula(8)));
    let step = |chosen: u32, logits: Vec<f32>| StepOutputs {
        rows: 1,
        chosen: vec![chosen],
        logits,
        futures: vec![vec![chosen, 4]],
        lengths: Vec::new(),
    };
    let kept = SuiteOutputs {
        steps: vec![step(0, vec![2.0, 1.0, 0.0]), step(0, vec![3.0, 0.0, 0.0])],
    };
    // The first host's rank differs a little; the second host's rank differs more at the first
    // step and chooses otherwise at the second; a third rank's logit is not a number.
    let first = SuiteOutputs {
        steps: vec![step(0, vec![2.0, 1.01, 0.0]), step(0, vec![3.0, 0.06, 0.0])],
    };
    let second = SuiteOutputs {
        steps: vec![step(0, vec![2.0, 1.12, 0.0]), step(1, vec![1.0, 3.0, 0.0])],
    };
    let third = SuiteOutputs {
        steps: vec![
            step(0, vec![2.0, f32::NAN, 0.0]),
            step(0, vec![3.0, 0.0, 0.0]),
        ],
    };
    let kept = [Some(&kept), Some(&kept), Some(&kept)];

    let ranks = [Some(first.clone()), Some(second.clone())];
    let whole = Tally::of(&plan, &kept[..2], &ranks, 0.5).metrics();
    let mut merged = Tally::of(&plan, &kept[..1], &ranks[..1], 0.5);
    merged.merge(Tally::of(&plan, &kept[1..2], &ranks[1..], 0.5));
    assert_eq!(merged.metrics(), whole);
    assert_eq!(whole.rows, 4);
    assert_eq!(whole.flips, 1);
    assert_eq!(whole.worst_step.as_ref().unwrap().0, 1);

    // A difference that is not a number on a later host is the worst step, and the first one.
    let outputs = [Some(first), Some(second), Some(third)];
    let whole = Tally::of(&plan, &kept, &outputs, 0.5).metrics();
    let mut merged = Tally::of(&plan, &kept[..1], &outputs[..1], 0.5);
    merged.merge(Tally::of(&plan, &kept[1..], &outputs[1..], 0.5));
    let merged = merged.metrics();
    assert!(merged.l_inf.is_nan() && whole.l_inf.is_nan());
    let (index, label, difference) = merged.worst_step.clone().unwrap();
    assert!(difference.is_nan());
    assert_eq!(index, 0);
    assert_eq!(
        Some((index, label)),
        whole.worst_step.map(|(index, label, _)| (index, label))
    );
    assert_eq!(
        (
            merged.rows,
            merged.flips,
            merged.js_max,
            merged.top1_dlogp_p95
        ),
        (whole.rows, whole.flips, whole.js_max, whole.top1_dlogp_p95)
    );
}

#[test]
fn a_candidate_within_the_strict_bound_passes_and_one_not_finite_is_refused() {
    let bounds = ShadowBounds::default();
    let strict = ProbeMetrics {
        l_inf: 0.01,
        ..sound_band()
    };
    assert_eq!(judge(&strict, None, &bounds, true).verdict, Verdict::Strict);

    let broken = ProbeMetrics {
        l_inf: f64::NAN,
        ..sound_band()
    };
    let judged = judge(&broken, Some(&operators(0.001)), &bounds, true);
    assert!(matches!(judged.verdict, Verdict::Refused(_)));
    assert!(!judged.marginal);
}

#[test]
fn a_candidate_in_the_band_passes_only_with_sound_distributions_and_operators() {
    let bounds = ShadowBounds::default();
    let sound = sound_band();
    assert_eq!(
        judge(&sound, Some(&operators(0.01)), &bounds, true).verdict,
        Verdict::Distribution
    );

    // Each distribution bound refuses on its own, and not marginally.
    for metrics in [
        ProbeMetrics {
            js_max: 0.02,
            ..sound_band()
        },
        ProbeMetrics {
            l1_mean: 0.2,
            ..sound_band()
        },
        ProbeMetrics {
            top1_dlogp_p95: 0.5,
            ..sound_band()
        },
        ProbeMetrics {
            near_tie_pass: 39.0 / 40.0,
            ..sound_band()
        },
    ] {
        let judged = judge(&metrics, Some(&operators(0.01)), &bounds, true);
        assert!(matches!(judged.verdict, Verdict::Refused(_)), "{metrics:?}");
        assert!(!judged.marginal, "{metrics:?}");
    }

    // A kernel candidate's operators gate it; another module's gate it when compared.
    let judged = judge(&sound, Some(&operators(0.5)), &bounds, true);
    let Verdict::Refused(reason) = &judged.verdict else {
        panic!("an operator past its bound refuses");
    };
    assert!(reason.contains("add_rms_norm"), "{reason}");
    assert!(matches!(
        judge(&sound, None, &bounds, true).verdict,
        Verdict::Refused(_)
    ));
    assert_eq!(
        judge(&sound, None, &bounds, false).verdict,
        Verdict::Distribution
    );
    let unsupported = OperatorCheck {
        refused: Some("unsupported".into()),
        ..operators(0.0)
    };
    assert_eq!(
        judge(&sound, Some(&unsupported), &bounds, false).verdict,
        Verdict::Distribution
    );
    assert!(matches!(
        judge(&sound, Some(&unsupported), &bounds, true).verdict,
        Verdict::Refused(_)
    ));
}

#[test]
fn a_refusal_just_past_the_ceiling_with_sound_distributions_is_marginal() {
    let bounds = ShadowBounds::default();
    let near = ProbeMetrics {
        l_inf: bounds.logit_ceiling * 1.1,
        ..sound_band()
    };
    let judged = judge(&near, Some(&operators(0.01)), &bounds, true);
    assert!(matches!(judged.verdict, Verdict::Refused(_)));
    assert!(judged.marginal);

    let operator = judge(&sound_band(), Some(&operators(0.022)), &bounds, true);
    assert!(operator.marginal);

    // Far past the ceiling, or with a distribution past its bound, is no marginal refusal.
    let far = ProbeMetrics {
        l_inf: bounds.logit_ceiling * 2.0,
        ..sound_band()
    };
    assert!(!judge(&far, Some(&operators(0.01)), &bounds, true).marginal);
    let unsound = ProbeMetrics {
        js_max: 0.1,
        ..near
    };
    assert!(!judge(&unsound, Some(&operators(0.01)), &bounds, true).marginal);
}

#[test]
fn changing_speculative_options_remodels_the_shadow_candidate() {
    let base = testkit::serving::launch().engine_config.graph_options();
    assert!(same_model_options(&base, &base));

    let mut buckets_only = base.clone();
    buckets_only.max_logprobs = base.max_logprobs.saturating_add(1);
    assert!(same_model_options(&buckets_only, &base));

    let mut with_drafts = base.clone();
    with_drafts.num_draft_tokens = 3;
    assert!(!same_model_options(&with_drafts, &base));

    let mut synthetic = with_drafts.clone();
    synthetic.rejection_sample_method = proto::config::RejectionSampleMethod::Synthetic;
    synthetic.synthetic_acceptance_length = Some(3.25);
    assert!(!same_model_options(&synthetic, &with_drafts));

    let mut other_tau = synthetic.clone();
    other_tau.synthetic_acceptance_length = Some(3.0);
    assert!(!same_model_options(&other_tau, &synthetic));

    let mut probabilistic = with_drafts.clone();
    probabilistic.draft_sample_method = proto::config::DraftSampleMethod::Probabilistic;
    assert!(!same_model_options(&probabilistic, &with_drafts));

    let mut external_drafter = with_drafts.clone();
    external_drafter.drafter = Some("/tmp/drafter".to_owned());
    assert!(!same_model_options(&external_drafter, &with_drafts));
}

/// The sandbox verifies a deployment of the synthetic rule under the standard rule, whose
/// greedy verifications accept the drafts the model chooses, and keeps every other rule: a
/// candidate that only moves between the synthetic and the standard rule computes the serving
/// model.
#[test]
fn the_sandbox_judges_a_synthetic_deployment_under_the_standard_rule() {
    use proto::config::RejectionSampleMethod;

    let mut standard = testkit::serving::launch().engine_config.graph_options();
    standard.num_draft_tokens = 3;
    standard.rejection_sample_method = RejectionSampleMethod::Standard;
    let mut synthetic = standard.clone();
    synthetic.rejection_sample_method = RejectionSampleMethod::Synthetic;
    synthetic.synthetic_acceptance_length = Some(3.25);

    assert_eq!(judged(&synthetic), standard);
    assert_eq!(judged(&standard), standard);
    assert!(same_model_options(&judged(&synthetic), &judged(&standard)));

    let mut block = standard.clone();
    block.rejection_sample_method = RejectionSampleMethod::Block;
    assert_eq!(judged(&block), block);
}

/// An engine's sandbox handle in `slot`, whose sandboxes run `program` and state their NCCL
/// files in `section`.
fn sandbox(slot: Slot, program: PathBuf, section: Option<ChildSection>) -> Arc<ShadowSandbox> {
    let launch = testkit::serving::launch();
    let serving = launch.engine_config.graph_options();
    let storage = StorageLaunch {
        socket: String::new(),
        deployment: launch.deployment.clone(),
        claim: Default::default(),
        tcp: None,
        peers: Vec::new(),
        epoch: launch.epoch,
        standby: false,
        standby_storage: Default::default(),
    };
    Arc::new(ShadowSandbox {
        spec: Mutex::new(ShadowSpec {
            launch,
            storage,
            serving,
            role: Role::Alone,
        }),
        program,
        section: section.map(Arc::new),
        slot: Mutex::new(slot),
        changed: Condvar::new(),
        resolving: Mutex::new(None),
        resolved: Condvar::new(),
        granting: Mutex::default(),
        members: None,
        instances: std::sync::atomic::AtomicU64::new(0),
        failed: Mutex::new(None),
    })
}

/// A sandbox the test serves itself on `ipc`'s other end, beside a finished child process
/// that stands for its process.
fn served_child(ipc: UnixStream) -> ChildState {
    let (lifeline, _) = UnixStream::pair().unwrap();
    ChildState {
        child: Command::new("true").spawn().unwrap(),
        // No process group of its own to kill (`ChildState::kill_and_reap`).
        pid: 0,
        ipc,
        _lifeline: OwnedFd::from(lifeline),
        stderr: Arc::default(),
        section: None,
        members: None,
    }
}

/// An engine's sandbox handle whose sandbox is `ipc`'s other end, ready ([`served_child`]).
fn served_sandbox(ipc: UnixStream) -> Arc<ShadowSandbox> {
    sandbox(Slot::Ready(served_child(ipc)), PathBuf::from("true"), None)
}

/// An engine's sandbox handle whose sandbox is `ipc`'s other end and has just started: the
/// start's thread follows it ([`ShadowSandbox::attend`]) while the engine's schedulers are
/// `idle` or not.
fn starting_sandbox(ipc: UnixStream, idle: bool) -> Arc<ShadowSandbox> {
    let sandbox = sandbox(Slot::Spawning { pid: 0 }, PathBuf::from("true"), None);
    sandbox.serving_idle(idle);
    let attending = Arc::clone(&sandbox);
    std::thread::spawn(move || attending.attend(served_child(ipc)));
    sandbox
}

/// The next frame the engine sent its sandbox within `within`; `None` when it sent none.
fn next_request(ipc: &mut UnixStream, within: Duration) -> Option<ShadowRequest> {
    read_frame_within(ipc, within).ok()
}

/// Waits up to five seconds for the sandbox handle's slot to satisfy `holds`.
fn await_slot(sandbox: &ShadowSandbox, holds: impl Fn(&Slot) -> bool) -> bool {
    let deadline = Instant::now() + Duration::from_secs(5);
    while Instant::now() < deadline {
        if holds(&service::lock(&sandbox.slot)) {
            return true;
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    false
}

/// How long a test waits to see that the engine sends nothing: far longer than a frame takes
/// to cross a socket pair.
const QUIET: Duration = Duration::from_millis(300);

/// A set-up sandbox's baseline is granted the GPUs only while no request runs or waits on
/// the engine, and held again once one does: while the engine serves, the sandbox is told
/// nothing, so its suite starts no step beside served requests.
#[test]
fn a_baseline_is_granted_the_gpus_only_while_the_engine_holds_no_request() {
    let (engine_end, mut sandbox_end) = UnixStream::pair().unwrap();
    let sandbox = starting_sandbox(engine_end, false);
    write_frame(
        &mut sandbox_end,
        &ShadowFrame::Loaded {
            init_ms: 1,
            ranks: 4,
        },
    )
    .unwrap();
    assert!(await_slot(&sandbox, |slot| matches!(
        slot,
        Slot::Baseline { .. }
    )));
    assert!(
        next_request(&mut sandbox_end, QUIET).is_none(),
        "a sandbox was granted the GPUs while requests ran"
    );

    sandbox.serving_idle(true);
    assert!(matches!(
        next_request(&mut sandbox_end, QUIET),
        Some(ShadowRequest::Grant { forced: false })
    ));
    sandbox.serving_idle(true);
    sandbox.serving_idle(false);
    assert!(matches!(
        next_request(&mut sandbox_end, QUIET),
        Some(ShadowRequest::Hold)
    ));
    assert!(
        next_request(&mut sandbox_end, QUIET).is_none(),
        "the engine told the sandbox of a grant that did not change"
    );
    // The sandbox ends: its socket closes, and the start's thread reaps it.
    drop(sandbox_end);
    sandbox.close();
}

/// The sandbox is ready only once its baseline exists: a sandbox that is set up but whose
/// baseline is pending verifies nothing, and becomes ready at its `Ready`.
#[test]
fn a_sandbox_is_ready_only_once_its_baseline_exists() {
    let (engine_end, mut sandbox_end) = UnixStream::pair().unwrap();
    let sandbox = starting_sandbox(engine_end, true);
    write_frame(
        &mut sandbox_end,
        &ShadowFrame::Loaded {
            init_ms: 1,
            ranks: 4,
        },
    )
    .unwrap();
    assert!(matches!(
        next_request(&mut sandbox_end, QUIET),
        Some(ShadowRequest::Grant { forced: false })
    ));
    assert!(matches!(
        *service::lock(&sandbox.slot),
        Slot::Baseline { .. }
    ));

    write_frame(
        &mut sandbox_end,
        &ShadowFrame::Ready {
            suite_ms: 5000,
            held_ms: 0,
        },
    )
    .unwrap();
    assert!(await_slot(&sandbox, |slot| matches!(slot, Slot::Ready(_))));

    // A ready sandbox is told no grant any more: the socket carries the engine's requests.
    sandbox.serving_idle(false);
    assert!(next_request(&mut sandbox_end, QUIET).is_none());
    sandbox.close();
}

/// An update that needs the baseline while requests run grants it the GPUs at once and
/// pays its suite: its verification reaches the sandbox only once the baseline exists, and
/// a later baseline is again granted only while the engine is idle.
#[test]
fn an_update_grants_a_pending_baseline_the_gpus_under_load() {
    let (engine_end, mut sandbox_end) = UnixStream::pair().unwrap();
    let sandbox = starting_sandbox(engine_end, false);
    let options = service::lock(&sandbox.spec).serving.clone();
    write_frame(
        &mut sandbox_end,
        &ShadowFrame::Loaded {
            init_ms: 1,
            ranks: 4,
        },
    )
    .unwrap();
    assert!(await_slot(&sandbox, |slot| matches!(
        slot,
        Slot::Baseline { .. }
    )));
    assert!(next_request(&mut sandbox_end, QUIET).is_none());

    let verifying = {
        let sandbox = Arc::clone(&sandbox);
        std::thread::spawn(move || {
            sandbox.verify(
                2,
                (options.clone(), options),
                (ShadowBounds::default(), MIN_FORWARD_TIMEOUT),
            )
        })
    };
    assert!(matches!(
        next_request(&mut sandbox_end, QUIET),
        Some(ShadowRequest::Grant { forced: true })
    ));
    assert!(
        next_request(&mut sandbox_end, QUIET).is_none(),
        "the verification reached the sandbox before its baseline"
    );

    write_frame(
        &mut sandbox_end,
        &ShadowFrame::Ready {
            suite_ms: 5000,
            held_ms: 0,
        },
    )
    .unwrap();
    assert!(matches!(
        next_request(&mut sandbox_end, Duration::from_secs(5)),
        Some(ShadowRequest::Verify { generation: 2, .. })
    ));
    let outcome = VerifyOutcome {
        metrics: ProbeMetrics::default(),
        operator: None,
        verdict: Verdict::Strict,
        rechecked: false,
        chosen: Vec::new(),
        candidates: Vec::new(),
        baseline_chosen: Vec::new(),
        baseline_candidates: Vec::new(),
        forward_ms: 0,
        opens: 0,
    };
    write_frame(&mut sandbox_end, &ShadowFrame::Executing).unwrap();
    write_frame(&mut sandbox_end, &ShadowFrame::Verified(Box::new(outcome))).unwrap();
    verifying.join().unwrap().unwrap();

    // The update no longer waits: the grant is the engine's load's again.
    assert!(!service::lock(&sandbox.granting).forced);
    sandbox.close();
}

/// A rank's side that computes [`ToySide`]'s steps, meets the other ranks inside every step
/// as a collective does, and counts its starts and steps; at step `hold_at` the engine's
/// `Hold` reaches `grant` while the step computes.
struct RankToy {
    toy: ToySide,
    meeting: Arc<std::sync::Barrier>,
    computed: Arc<std::sync::atomic::AtomicUsize>,
    hold: Option<(usize, Arc<Grant>)>,
}

impl ProbeSide for RankToy {
    fn start(&mut self, plan: &ProbePlan) -> Result<()> {
        self.computed
            .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        self.toy.start(plan)
    }

    fn step(&mut self, plan: &ProbePlan, index: usize) -> Result<Option<StepOutputs>> {
        if let Some((at, grant)) = &self.hold
            && *at == index
        {
            grant.set(false, false);
        }
        self.meeting.wait();
        self.computed
            .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        self.toy.step(plan, index)
    }

    fn force(&mut self, slot: u32, futures: &[u32]) -> Result<()> {
        self.toy.force(slot, futures)
    }
}

/// A baseline's suite starts nothing while the engine holds the GPUs, and a hold that
/// arrives while a step computes stops every rank before the same next step, none inside a
/// step the others do not join; granted again, the suite resumes where it stopped and
/// computes what an unheld suite computes.
#[test]
fn a_held_baseline_starts_no_step_and_every_rank_resumes_where_it_stopped() {
    const RANKS: usize = 2;
    const HOLD_AT: usize = 3;
    let plan = Arc::new(ProbePlan::build(
        &shape(64, 1, 0),
        (16, &formula(ToySide::VOCABULARY as u32)),
    ));
    let unheld = run_steps(&mut ToySide::new(0.0), &plan, None)
        .unwrap()
        .unwrap();

    let grant = Arc::new(Grant::new(Duration::ZERO));
    grant.begin();
    let meeting = Arc::new(std::sync::Barrier::new(RANKS));
    let counts: Vec<Arc<std::sync::atomic::AtomicUsize>> =
        (0..RANKS).map(|_| Arc::default()).collect();
    let ranks: Vec<_> = counts
        .iter()
        .enumerate()
        .map(|(rank, computed)| {
            let side = RankToy {
                toy: ToySide::new(0.0),
                meeting: Arc::clone(&meeting),
                computed: Arc::clone(computed),
                hold: (rank == 0).then(|| (HOLD_AT, Arc::clone(&grant))),
            };
            let (grant, plan) = (Arc::clone(&grant), Arc::clone(&plan));
            std::thread::spawn(move || {
                run_steps(
                    &mut Granted {
                        side,
                        grant: &grant,
                    },
                    &plan,
                    None,
                )
            })
        })
        .collect();
    let computed = || -> Vec<usize> {
        counts
            .iter()
            .map(|count| count.load(std::sync::atomic::Ordering::SeqCst))
            .collect()
    };

    std::thread::sleep(QUIET);
    assert_eq!(computed(), [0; RANKS], "a held suite started");

    // Granted, every rank starts and computes up to the step the hold reached, inclusive.
    grant.set(true, false);
    let held_at = vec![1 + HOLD_AT + 1; RANKS];
    let deadline = Instant::now() + Duration::from_secs(5);
    while computed() != held_at && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(10));
    }
    std::thread::sleep(QUIET);
    assert_eq!(
        computed(),
        held_at,
        "the ranks did not stop before the same step"
    );

    grant.set(true, false);
    for rank in ranks {
        let outputs = rank.join().unwrap().unwrap().unwrap();
        assert_eq!(difference(&unheld, &outputs), 0.0);
        assert_eq!(outputs.steps.len(), unheld.steps.len());
    }
    assert!(grant.held() >= QUIET);
}

/// An unforced grant starts a baseline suite only once the engine has stayed idle for the
/// quiet period, and a grant an update forces starts it at once: a request arriving within a
/// short idle spell finds no probe step under way.
#[test]
fn a_baseline_starts_only_after_the_quiet_period_unless_an_update_forces_it() {
    const QUIET: Duration = Duration::from_millis(600);
    let plan = Arc::new(ProbePlan::build(
        &shape(64, 1, 0),
        (16, &formula(ToySide::VOCABULARY as u32)),
    ));
    let suite = |grant: &Arc<Grant>| {
        let (grant, plan) = (Arc::clone(grant), Arc::clone(&plan));
        std::thread::spawn(move || {
            grant.begin();
            let began = Instant::now();
            let mut side = Granted {
                side: ToySide::new(0.0),
                grant: &grant,
            };
            let outputs = run_steps(&mut side, &plan, None).unwrap().unwrap();
            (began.elapsed(), outputs)
        })
    };

    // An idle spell shorter than the quiet period starts nothing; one that lasts it does.
    let grant = Arc::new(Grant::new(QUIET));
    let unforced = suite(&grant);
    grant.set(true, false);
    std::thread::sleep(QUIET / 3);
    grant.set(false, false);
    std::thread::sleep(QUIET);
    assert!(
        !unforced.is_finished(),
        "a suite started within a short idle spell"
    );
    let granted = Instant::now();
    grant.set(true, false);
    let (_, outputs) = unforced.join().unwrap();
    assert!(granted.elapsed() >= QUIET);
    assert!(!outputs.steps.is_empty());

    // An update's grant does not wait.
    let grant = Arc::new(Grant::new(QUIET));
    grant.set(true, true);
    let (elapsed, _) = suite(&grant).join().unwrap();
    assert!(elapsed < QUIET / 2, "a forced grant waited {elapsed:?}");
}

/// The engine ending while a baseline is held ends the suite: no rank waits for a grant
/// that cannot come.
#[test]
fn a_held_baseline_ends_with_the_engine() {
    let plan = ProbePlan::build(&shape(64, 1, 0), (16, &formula(ToySide::VOCABULARY as u32)));
    let grant = Grant::new(Duration::ZERO);
    grant.begin();
    grant.end();
    let ended = run_steps(
        &mut Granted {
            side: ToySide::new(0.0),
            grant: &grant,
        },
        &plan,
        None,
    );
    assert!(ended.is_err());
}

/// The engine's close ends a sandbox that is still starting, while the start's thread holds
/// the handle as it waits for the sandbox's `Ready`, and leaves none of the NCCL files the
/// sandbox stated as its communicators formed, nor those of a communicator it was forming: a
/// sandbox the close left running would be ended by its daemon's signal to the engine's
/// session, which no sandbox outlives to remove anything. The stand-in states one file it
/// created in the section the engine lent it, as a sandbox's ranks state their proxies'
/// pools, holds another open that it never states, as NCCL holds a file it is creating
/// within a communicator's init, and never becomes ready.
#[test]
fn a_close_ends_a_starting_sandbox_and_removes_the_nccl_files_it_stated() {
    let directory = tempfile::tempdir().unwrap();
    let marker = directory.path().join("stated");
    let segment = PathBuf::from(format!("/dev/shm/nccl-hlse-shadow-{}", std::process::id()));
    let forming = PathBuf::from(format!("/dev/shm/nccl-hlse-forming-{}", std::process::id()));
    let program = directory.path().join("sandbox");
    std::fs::write(
        &program,
        format!(
            "#!/bin/sh\n\
             printf x > {segment}\n\
             printf '%s\\n' {segment} | dd of=/proc/self/fd/${variable} bs={section} \
             seek=1 conv=notrunc status=none\n\
             exec 9<> {forming}\n\
             echo $$ > {marker}.part && mv {marker}.part {marker}\n\
             exec sleep 600\n",
            segment = segment.display(),
            forming = forming.display(),
            variable = service::shared_memory::VARIABLE,
            section = service::shared_memory::SECTION,
            marker = marker.display(),
        ),
    )
    .unwrap();
    std::fs::set_permissions(
        &program,
        std::os::unix::fs::PermissionsExt::from_mode(0o755),
    )
    .unwrap();
    let section = ChildSection::new(service::shared_memory::create().unwrap());
    let sandbox = sandbox(Slot::Empty, program, Some(section));

    ShadowSandbox::start(Arc::clone(&sandbox));
    let deadline = Instant::now() + Duration::from_secs(30);
    while !marker.exists() {
        assert!(
            Instant::now() < deadline,
            "the stand-in did not state its file"
        );
        std::thread::sleep(Duration::from_millis(20));
    }
    let pid: i32 = std::fs::read_to_string(&marker)
        .unwrap()
        .trim()
        .parse()
        .unwrap();
    assert!(segment.exists());
    assert!(matches!(
        *service::lock(&sandbox.slot),
        Slot::Spawning { .. }
    ));

    sandbox.close();
    let left: Vec<&PathBuf> = [&segment, &forming]
        .into_iter()
        .filter(|path| path.exists())
        .collect();
    let _ = std::fs::remove_file(&segment);
    let _ = std::fs::remove_file(&forming);
    assert!(left.is_empty(), "the close left the sandbox's {left:?}");
    // The sandbox was reaped: its id names no process, not even one that exited.
    // SAFETY: signal 0 checks for the process the test started and sends nothing.
    let probed = unsafe { libc::kill(pid, 0) };
    assert_eq!(probed, -1, "the sandbox is not reaped");
    assert!(matches!(*service::lock(&sandbox.slot), Slot::Closed));
}

/// The engine took generation 2's commit, and the preparation of generation 3 asked for its
/// verification before the commit's job ended: the sandbox hears of the commit first, and
/// judges generation 3 against generation 2 as its baseline, not against generation 1.
#[test]
fn a_verification_after_a_commit_is_judged_against_the_committed_generation() {
    let (engine_end, mut sandbox_end) = UnixStream::pair().unwrap();
    let sandbox = served_sandbox(engine_end);
    let options = service::lock(&sandbox.spec).serving.clone();

    // The sandbox's side: its baseline is the generation it last heard committed, and it
    // records which baseline each verification was judged against.
    let sandbox_side = std::thread::spawn(move || {
        let mut baseline = 1;
        let mut judged = Vec::new();
        loop {
            match read_frame::<ShadowRequest>(&mut sandbox_end) {
                Ok(ShadowRequest::Commit { generation, .. }) => {
                    baseline = generation;
                    write_frame(&mut sandbox_end, &ShadowFrame::Ack).unwrap();
                }
                Ok(ShadowRequest::Discard { .. }) => {
                    write_frame(&mut sandbox_end, &ShadowFrame::Ack).unwrap();
                }
                Ok(ShadowRequest::Grant { .. } | ShadowRequest::Hold | ShadowRequest::Diagnose) => {
                }
                Ok(ShadowRequest::Verify { generation, .. }) => {
                    judged.push((generation, baseline));
                    let outcome = VerifyOutcome {
                        metrics: ProbeMetrics::default(),
                        operator: None,
                        verdict: Verdict::Strict,
                        rechecked: false,
                        chosen: Vec::new(),
                        candidates: Vec::new(),
                        baseline_chosen: Vec::new(),
                        baseline_candidates: Vec::new(),
                        forward_ms: 0,
                        opens: 0,
                    };
                    write_frame(&mut sandbox_end, &ShadowFrame::Executing).unwrap();
                    write_frame(&mut sandbox_end, &ShadowFrame::Verified(Box::new(outcome)))
                        .unwrap();
                }
                Ok(ShadowRequest::Succeed { .. } | ShadowRequest::Shutdown) | Err(_) => {
                    return judged;
                }
            }
        }
    });

    // The commit is taken; generation 3's verification starts before its job ends.
    sandbox.committing(2);
    let verifying = {
        let sandbox = Arc::clone(&sandbox);
        let options = options.clone();
        std::thread::spawn(move || {
            sandbox.verify(
                3,
                (options.clone(), options),
                (ShadowBounds::default(), MIN_FORWARD_TIMEOUT),
            )
        })
    };
    // Long enough for a verification that does not wait to reach the sandbox first.
    std::thread::sleep(Duration::from_millis(300));
    assert!(
        !verifying.is_finished(),
        "the verification ran before the commit"
    );

    // The commit's job ends.
    sandbox.commit(2, options);
    verifying.join().unwrap().unwrap();
    drop(sandbox);

    assert_eq!(sandbox_side.join().unwrap(), vec![(3, 2)]);
}

/// A sandbox whose probe forwards send no frame within the forward bound fails the
/// verification with the bound it missed and where its ranks stood, as its reader thread
/// answered the engine's diagnosis before the kill.
#[test]
fn a_silent_sandbox_is_diagnosed_before_it_is_killed() {
    let (engine_end, mut sandbox_end) = UnixStream::pair().unwrap();
    let sandbox = served_sandbox(engine_end);
    let options = service::lock(&sandbox.spec).serving.clone();

    let stalled = progress::Standing {
        rank: 1,
        phase: "computing the probe suite".to_owned(),
        for_ms: 12_000,
        step: Some("probe step 4 (decode)".to_owned()),
        module: Some("model.layers.3.mlp".to_owned()),
        operator: Some("all_reduce".to_owned()),
    };
    let sandbox_side = std::thread::spawn(move || {
        loop {
            match read_frame::<ShadowRequest>(&mut sandbox_end) {
                // The forwards begin, and no frame of theirs follows.
                Ok(ShadowRequest::Verify { .. }) => {
                    write_frame(&mut sandbox_end, &ShadowFrame::Executing).unwrap();
                }
                Ok(ShadowRequest::Diagnose) => {
                    let answer = ShadowFrame::Diagnosis {
                        standings: vec![stalled.clone()],
                        silent: Vec::new(),
                    };
                    write_frame(&mut sandbox_end, &answer).unwrap();
                }
                Ok(_) => {}
                Err(_) => return,
            }
        }
    });

    let error = sandbox
        .verify(
            3,
            (options.clone(), options),
            (ShadowBounds::default(), MIN_FORWARD_TIMEOUT),
        )
        .unwrap_err();
    let report = format!("{error:#}");
    assert!(
        report.contains(&format!(
            "no frame within {}s",
            MIN_FORWARD_TIMEOUT.as_secs()
        )),
        "{report}"
    );
    assert!(
        report.contains(
            "rank 1: computing the probe suite for 12000 ms, probe step 4 (decode), in \
             model.layers.3.mlp, last launched all_reduce"
        ),
        "{report}"
    );
    drop(sandbox);
    sandbox_side.join().unwrap();
}

#[test]
fn collect_rank_results_preserves_order_and_escalates_poisoned_failures() {
    let ok = collect_rank_results(vec![Ok(10_u32), Ok(20), Ok(30)]).unwrap();
    assert_eq!(ok, vec![10, 20, 30]);

    let clean = collect_rank_results::<u32>(vec![
        Ok(1),
        Err(Failure::clean("rank 1 clean")),
        Err(Failure::clean("rank 2 clean")),
    ])
    .unwrap_err();
    assert!(!clean.poisoned);
    assert_eq!(clean.reason, "rank 1 clean");

    // A poisoned failure on a later rank must override an earlier clean failure so the sandbox
    // exits rather than continuing with a faulted device context.
    let poisoned = collect_rank_results::<u32>(vec![
        Err(Failure::clean("rank 0 clean")),
        Err(Failure::poisoned("rank 1 poisoned")),
        Ok(2),
    ])
    .unwrap_err();
    assert!(poisoned.poisoned);
    assert_eq!(poisoned.reason, "rank 1 poisoned");
}

/// A member of a sandbox across hosts, connected to `leader`'s listener at `endpoint` as the
/// member of sandbox `instance` on host `peer` whose first rank is 4, with its grant led by the
/// leader; its losses are recorded in `lost` rather than ending the test's process.
fn connect_member(
    endpoint: &str,
    instance: u64,
    lost: &Arc<Mutex<Vec<String>>>,
) -> (
    group::Member,
    std::sync::mpsc::Receiver<ShadowRequest>,
    Arc<Grant>,
) {
    let grant = Arc::new(Grant::led());
    let recorded = Arc::clone(lost);
    let lost: group::Lost = Arc::new(move |reason| service::lock(&recorded).push(reason));
    let (member, requests) = group::Member::connect(
        endpoint,
        (instance, 4, "peer"),
        Instant::now() + Duration::from_secs(10),
        (&grant, &Arc::default()),
        &lost,
    )
    .unwrap();
    (member, requests, grant)
}

/// The leader of sandbox 7 on `listener`, with one member, its losses recorded in `lost`.
fn accept_leader(
    listener: &std::net::TcpListener,
    lost: &Arc<Mutex<Vec<String>>>,
) -> Arc<group::Leader> {
    let recorded = Arc::clone(lost);
    let lost: group::Lost = Arc::new(move |reason| service::lock(&recorded).push(reason));
    Arc::new(
        group::Leader::accept(
            listener,
            (1, 7),
            Instant::now() + Duration::from_secs(10),
            &lost,
        )
        .unwrap(),
    )
}

/// The processes of a sandbox across hosts act as one: every process returns the decision the
/// leader took from every process's part, a member takes the engine's requests the leader
/// relays in order, and a member's baseline passes a probe point only once the leader's ranks
/// passed it, so a held leader holds the member before the same step and both compute the same
/// suite.
#[test]
fn the_processes_of_a_sandbox_across_hosts_act_on_the_leaders_decisions() {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let endpoint = listener.local_addr().unwrap().to_string();
    let lost = Arc::new(Mutex::new(Vec::new()));

    let (member, requests, member_grant) = connect_member(&endpoint, 7, &lost);
    let leader = accept_leader(&listener, &lost);
    let member = group::Peers::Member(member);
    let leading = group::Peers::Leader(Arc::clone(&leader));

    // Every process states its loaded ranks; each returns the sum over the sandbox.
    let stated = std::thread::spawn(move || {
        let decided = member.agree(4_usize, |parts| parts.into_iter().sum::<usize>());
        (member, decided.unwrap())
    });
    let decided = leading
        .agree(4_usize, |parts| parts.into_iter().sum::<usize>())
        .unwrap();
    let (member, member_decided) = stated.join().unwrap();
    assert_eq!((decided, member_decided), (8, 8));

    leader
        .relay(ShadowRequest::Discard { generation: 9 })
        .unwrap();
    leader
        .relay(ShadowRequest::Commit {
            generation: 10,
            options: testkit::serving::launch().engine_config.graph_options(),
        })
        .unwrap();
    assert!(matches!(
        requests.recv_timeout(Duration::from_secs(5)),
        Ok(ShadowRequest::Discard { generation: 9 })
    ));
    assert!(matches!(
        requests.recv_timeout(Duration::from_secs(5)),
        Ok(ShadowRequest::Commit { generation: 10, .. })
    ));

    // The member's baseline waits for the leader's passes.
    let plan = Arc::new(ProbePlan::build(
        &shape(64, 1, 0),
        (16, &formula(ToySide::VOCABULARY as u32)),
    ));
    let following = {
        let (grant, plan) = (Arc::clone(&member_grant), Arc::clone(&plan));
        std::thread::spawn(move || {
            grant.begin();
            let mut side = Granted {
                side: ToySide::new(0.0),
                grant: &grant,
            };
            run_steps(&mut side, &plan, None).unwrap().unwrap()
        })
    };
    std::thread::sleep(QUIET);
    assert!(
        !following.is_finished(),
        "a member computed a probe step its leader had not passed"
    );
    let leader_grant = Arc::new(Grant::new(Duration::ZERO));
    let announced = Arc::clone(&leader);
    leader_grant.announce_to(Arc::new(move |suite, point| announced.pass(suite, point)));
    leader_grant.begin();
    leader_grant.set(true, true);
    let led = run_steps(
        &mut Granted {
            side: ToySide::new(0.0),
            grant: &leader_grant,
        },
        &plan,
        None,
    )
    .unwrap()
    .unwrap();
    let followed = following.join().unwrap();
    assert_eq!(difference(&led, &followed), 0.0);
    assert_eq!(led.steps.len(), followed.steps.len());

    // A member that fails outside an agreement is the leader's loss, by host.
    let group::Peers::Member(member) = member else {
        unreachable!()
    };
    member.failed("its device faulted");
    let deadline = Instant::now() + Duration::from_secs(5);
    while service::lock(&lost).is_empty() && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(10));
    }
    let lost = service::lock(&lost).clone();
    assert_eq!(lost.len(), 1, "{lost:?}");
    assert!(
        lost[0].contains("host peer") && lost[0].contains("its device faulted"),
        "{lost:?}"
    );
}

/// A process of an ended sandbox that reaches the leader of a later one is closed, and the
/// leader goes on waiting for its own member.
#[test]
fn a_member_of_an_ended_sandbox_is_refused_by_a_later_leader() {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let endpoint = listener.local_addr().unwrap().to_string();
    let lost = Arc::new(Mutex::new(Vec::new()));

    let (_ended, ended_requests, _) = connect_member(&endpoint, 6, &lost);
    let (_member, requests, _) = connect_member(&endpoint, 7, &lost);
    let leader = accept_leader(&listener, &lost);

    leader
        .relay(ShadowRequest::Discard { generation: 3 })
        .unwrap();
    assert!(matches!(
        requests.recv_timeout(Duration::from_secs(5)),
        Ok(ShadowRequest::Discard { generation: 3 })
    ));
    assert!(ended_requests.recv_timeout(QUIET).is_err());
    // The refused process saw its link close.
    let deadline = Instant::now() + Duration::from_secs(5);
    while service::lock(&lost).is_empty() && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(10));
    }
    let lost = service::lock(&lost).clone();
    assert_eq!(lost.len(), 1, "{lost:?}");
    assert!(lost[0].contains("leader ended"), "{lost:?}");
}

/// The peers' side of a sandbox across hosts as a test states it: each start of the sandbox's
/// members is recorded and refused once `refusing`, and each end is recorded.
#[derive(Default)]
struct PeerHosts {
    starts: Mutex<Vec<MemberStart>>,
    ends: Mutex<Vec<u64>>,
    /// The stand-in leader's marker, waited for before a start is refused.
    marker: Mutex<Option<PathBuf>>,
}

impl MemberHosts for PeerHosts {
    fn start_members(&self, start: &MemberStart) -> Result<()> {
        service::lock(&self.starts).push(start.clone());
        if let Some(marker) = service::lock(&self.marker).as_ref() {
            let deadline = Instant::now() + Duration::from_secs(30);
            while !marker.exists() && Instant::now() < deadline {
                std::thread::sleep(Duration::from_millis(20));
            }
        }
        anyhow::bail!("the peer's host is unreachable")
    }

    fn end_members(&self, instance: u64) {
        service::lock(&self.ends).push(instance);
    }
}

/// An update of an engine whose ranks span hosts waits for the sandbox across the hosts, and
/// when its members do not start, the update is refused with why, never passed unverified; the
/// leader that started is killed and reaped, and the members are told to end.
#[test]
fn an_update_whose_sandbox_across_hosts_does_not_start_is_refused() {
    let directory = tempfile::tempdir().unwrap();
    let marker = directory.path().join("leader");
    let program = directory.path().join("sandbox");
    std::fs::write(
        &program,
        format!(
            "#!/bin/sh\necho $$ > {marker}.part && mv {marker}.part {marker}\nexec sleep 600\n",
            marker = marker.display(),
        ),
    )
    .unwrap();
    std::fs::set_permissions(
        &program,
        std::os::unix::fs::PermissionsExt::from_mode(0o755),
    )
    .unwrap();
    let hosts = Arc::new(PeerHosts::default());
    *service::lock(&hosts.marker) = Some(marker.clone());

    let sandbox = sandbox(Slot::Empty, program, None);
    let sandbox = {
        let mut sandbox = Arc::into_inner(sandbox).unwrap();
        sandbox.members = Some(Arc::clone(&hosts) as Arc<dyn MemberHosts>);
        service::lock(&sandbox.spec).launch.world = Some(proto::config::World {
            scheduler: 1,
            channel: "127.0.0.1:1".into(),
            store: "127.0.0.1:1".into(),
            peers: 1,
            inherited: None,
        });
        Arc::new(sandbox)
    };
    let options = service::lock(&sandbox.spec).serving.clone();

    let refused = sandbox
        .verify(
            2,
            (options.clone(), options),
            (ShadowBounds::default(), MIN_FORWARD_TIMEOUT),
        )
        .unwrap_err();
    let report = format!("{refused:#}");
    assert!(
        report.contains("did not start") && report.contains("the peer's host is unreachable"),
        "{report}"
    );

    let starts = service::lock(&hosts.starts).clone();
    assert_eq!(starts.len(), 1);
    assert_eq!(starts[0].instance, 1);
    assert!(starts[0].link.starts_with("127.0.0.1:"), "{:?}", starts[0]);
    assert!(
        starts[0].rendezvous.starts_with("127.0.0.1:"),
        "{:?}",
        starts[0]
    );
    assert_ne!(starts[0].link, starts[0].rendezvous);
    assert_eq!(*service::lock(&hosts.ends), vec![1]);

    // The leader was reaped: its id names no process, not even one that exited.
    let pid: i32 = std::fs::read_to_string(&marker)
        .unwrap()
        .trim()
        .parse()
        .unwrap();
    // SAFETY: signal 0 checks for the process the test started and sends nothing.
    let checked = unsafe { libc::kill(pid, 0) };
    assert_eq!(checked, -1, "the leader is not reaped");
    sandbox.close();
}

/// A suite of `value` in every logit of its one step, as a rank's baseline.
fn constant_suite(value: f32) -> SuiteOutputs {
    SuiteOutputs {
        steps: vec![StepOutputs {
            rows: 1,
            chosen: vec![0],
            logits: vec![value; 4],
            ..StepOutputs::default()
        }],
    }
}

/// The epoch that succeeds an engine's finds, on the host's Storage Server, the baseline the
/// engine's sandbox published last (a commit's replaces its start's), after the predecessor
/// epoch was published and its sandbox gone; an epoch that published none has none.
#[test]
fn a_successor_reads_the_latest_baseline_its_predecessor_published() {
    use storage::Claimant;
    use testkit::serving::{DEPLOYMENT, StorageServer};

    use super::published::{Identity, Publisher};

    let server = StorageServer::start();
    let mut daemon = storage::ClaimClient::connect(&server.socket, DEPLOYMENT).unwrap();
    let scopes = vec![storage::Scope {
        deployment: DEPLOYMENT.into(),
        group: proto::SHADOW_BASELINE_GROUP.into(),
        rank: 0,
    }];
    let launch = |epoch: u64, claim: storage::Claim| StorageLaunch {
        socket: server.socket.to_string_lossy().into_owned(),
        deployment: DEPLOYMENT.into(),
        claim: claim.0,
        tcp: None,
        peers: Vec::new(),
        epoch,
        standby: false,
        standby_storage: Default::default(),
    };
    let identity = Identity {
        checkpoint: "/checkpoints/model".into(),
        tokens: [1; 32],
        suite: [2; 32],
        layout: "Model [text tp4 pp1 Local None]".into(),
    };

    let first = daemon
        .claim(Claimant::Head, 1, scopes.clone(), Vec::new())
        .unwrap();
    let mut predecessor = Publisher::new(launch(1, first), 0);
    predecessor
        .publish(&identity, &constant_suite(1.0))
        .unwrap();
    predecessor
        .publish(&identity, &constant_suite(2.0))
        .unwrap();
    drop(predecessor);
    daemon.publish(vec![1]).unwrap();

    let second = daemon.claim(Claimant::Head, 2, scopes, Vec::new()).unwrap();
    let mut successor = Publisher::new(launch(2, second), 0);
    let read = successor
        .read(1)
        .unwrap()
        .expect("the predecessor's baseline is on the host");
    assert_eq!(read.identity, identity);
    assert_eq!(read.outputs.steps[0].logits, vec![2.0; 4]);
    assert!(successor.read(3).unwrap().is_none());
}

/// Suites compare only when their rows read the same inputs of the same checkpoint: another
/// page size computes the same rows, while another checkpoint, another tokenizer's prompt tokens
/// or another number of rows decoded together each state why the suites are not compared.
#[test]
fn a_suite_of_another_checkpoint_tokenizer_or_steps_is_not_compared() {
    use super::published::Identity;

    let identity = |checkpoint: &str, text: &ProbeText, (page, rows): (u32, u32)| Identity {
        checkpoint: checkpoint.into(),
        tokens: text.digest(),
        suite: ProbePlan::build(&shape(4096, rows, 0), (page, text)).digest(),
        layout: String::new(),
    };
    let text = formula(129_280);
    let ours = identity("/checkpoints/model", &text, (64, 2));

    let paged = identity("/checkpoints/model", &text, (16, 2));
    assert_eq!(ours.uncompared(&paged, 1), None);

    let other = identity("/checkpoints/other", &text, (64, 2));
    let reason = ours.uncompared(&other, 1).unwrap();
    assert!(reason.contains("checkpoint changed"), "{reason}");

    let tokenized = ProbeText::Passages(vec![vec![5, 6, 7, 8], vec![9, 10, 11]]);
    let retokenized = identity("/checkpoints/model", &tokenized, (64, 2));
    let reason = ours.uncompared(&retokenized, 1).unwrap();
    assert!(reason.contains("tokenizer"), "{reason}");

    let fewer_rows = identity("/checkpoints/model", &text, (64, 1));
    let reason = ours.uncompared(&fewer_rows, 1).unwrap();
    assert!(reason.contains("steps differ"), "{reason}");
}

/// Two epochs of other parallel layouts compute the same rows with their reductions in another
/// order: their suites are still compared, and the verdict names the cross-layout reduction
/// order and both layouts. Where the ranks lie and how many data-parallel schedulers repeat the
/// computation are no part of a layout.
#[test]
fn a_suite_of_another_parallel_layout_is_compared_and_names_the_reduction_order() {
    use std::num::NonZeroUsize;

    use proto::config::{DeviceConfig, ParallelConfig, WorkerGroupConfig};

    use super::published::{Identity, layout};

    let parallel = |tensor: usize, data: usize, hosts: &[&str]| {
        let device = DeviceConfig {
            worker_hosts: hosts.iter().map(|host| (*host).to_owned()).collect(),
            ..DeviceConfig::default()
        };
        ParallelConfig {
            tensor_parallel_size: NonZeroUsize::new(tensor).unwrap(),
            data_parallel_size: NonZeroUsize::new(data).unwrap(),
            engine_host: "host-a".into(),
            worker_groups: WorkerGroupConfig::shorthand("host-a", &device, tensor, data).unwrap(),
        }
    };
    let identity = |parallel: &ParallelConfig| Identity {
        checkpoint: "/checkpoints/model".into(),
        tokens: [1; 32],
        suite: [2; 32],
        layout: layout(parallel),
    };
    let four = identity(&parallel(4, 1, &[]));

    // The same tensor-parallel degree over two hosts, or repeated by two schedulers.
    let spread = identity(&parallel(4, 1, &["host-a", "host-b"]));
    let repeated = identity(&parallel(4, 2, &[]));
    assert_eq!(four.reordered(&spread, 1), None);
    assert_eq!(four.reordered(&repeated, 1), None);

    // Twice the tensor-parallel degree: compared, with the reduction order named.
    let eight = identity(&parallel(8, 1, &["host-a", "host-b"]));
    assert_eq!(eight.uncompared(&four, 3), None);
    let reason = eight.reordered(&four, 3).unwrap();
    assert!(
        reason.starts_with("cross-layout reduction order"),
        "{reason}"
    );
    assert!(
        reason.contains("epoch 3 computed the probe suite under"),
        "{reason}"
    );
    assert!(reason.contains("tp4") && reason.contains("tp8"), "{reason}");
}

#[test]
fn published_baseline_uses_compact_binary_format_and_reads_legacy_msgpack() {
    use super::published::{Identity, Published, decode_published, encode_published};

    let identity = Identity {
        checkpoint: "/checkpoints/model".into(),
        tokens: [7; 32],
        suite: [9; 32],
        layout: "Model [text tp2 pp1 Local None]".into(),
    };
    let outputs = SuiteOutputs {
        steps: vec![
            StepOutputs {
                rows: 2,
                chosen: vec![1, 3],
                logits: vec![-0.0_f32, 1.25, -4.5, 3.0e-38, 0.5, -1.0, 2.0, 4.0],
                futures: vec![vec![1, 2], vec![3, 4]],
                lengths: vec![12, 15],
            },
            StepOutputs {
                rows: 1,
                chosen: vec![2],
                logits: vec![-2.0, 0.0, 8.5, 1.0],
                futures: Vec::new(),
                lengths: Vec::new(),
            },
        ],
    };

    let compact = encode_published(&identity, &outputs).unwrap();
    assert!(compact.starts_with(b"HLB2"));
    let decoded = decode_published(&compact).unwrap();
    assert_eq!(decoded.identity, identity);
    assert_eq!(decoded.outputs.steps.len(), outputs.steps.len());
    for (got, want) in decoded.outputs.steps.iter().zip(&outputs.steps) {
        assert_eq!(got.rows, want.rows);
        assert_eq!(got.chosen, want.chosen);
        assert_eq!(got.futures, want.futures);
        assert_eq!(got.lengths, want.lengths);
        let got_bits: Vec<u32> = got.logits.iter().map(|v| v.to_bits()).collect();
        let want_bits: Vec<u32> = want.logits.iter().map(|v| v.to_bits()).collect();
        assert_eq!(got_bits, want_bits);
    }

    // Legacy MessagePack payloads from an older epoch still decode cleanly.
    let legacy = service::msgpack::encode(&Published {
        identity: identity.clone(),
        outputs: outputs.clone(),
    })
    .unwrap();
    assert!(!legacy.starts_with(b"HLB2"));
    assert!(compact.len() <= legacy.len());
    let from_legacy = decode_published(&legacy).unwrap();
    assert_eq!(from_legacy.identity, identity);
    assert_eq!(from_legacy.outputs.steps[0].logits, outputs.steps[0].logits);
}

#[test]
fn parallel_tally_matches_reference_metrics_and_rejects_non_finite() {
    let plan = ProbePlan::build(&shape(64, 1, 0), (16, &formula(ToySide::VOCABULARY as u32)));
    let baseline = run_steps(&mut ToySide::new(0.0), &plan, None)
        .unwrap()
        .unwrap();

    // Identical logits hit the exact finite bitwise fast path with zero divergence.
    let exact = Tally::of_refs(&plan, &[Some(&baseline)], &[Some(&baseline)], 0.5).metrics();
    assert_eq!(exact.l_inf, 0.0);
    assert_eq!(exact.js_max, 0.0);
    assert_eq!(exact.js_mean, 0.0);
    assert_eq!(exact.l1_mean, 0.0);
    assert_eq!(exact.top1_dlogp_max, 0.0);
    assert_eq!(exact.flips, 0);
    assert_eq!(exact.near_tie_pass, 1.0);
    assert_eq!(
        judge(&exact, None, &ShadowBounds::default(), true).verdict,
        Verdict::Strict
    );

    // Small perturbation matches scalar softmax/JS/L1/dlogp calculation.
    let perturbed = run_steps(&mut ToySide::new(5e-5), &plan, Some(&baseline))
        .unwrap()
        .unwrap();
    let metrics = Tally::of_refs(&plan, &[Some(&baseline)], &[Some(&perturbed)], 0.5).metrics();
    assert!(metrics.l_inf > 0.0 && metrics.l_inf < 1e-3);
    assert!(metrics.js_max > 0.0 && metrics.js_max < 1e-6);
    assert_eq!(metrics.flips, 0);
    assert_eq!(metrics.near_tie_pass, 1.0);

    // Non-finite logits (NaN and Inf) must NEVER pass the bitwise fast path and must be refused.
    let mut nan_suite = baseline.clone();
    nan_suite.steps[0].logits[0] = f32::NAN;
    let mut nan_base = baseline.clone();
    nan_base.steps[0].logits[0] = f32::NAN;
    let both_nan = Tally::of_refs(&plan, &[Some(&nan_base)], &[Some(&nan_suite)], 0.5).metrics();
    assert!(both_nan.l_inf.is_nan());
    assert!(matches!(
        judge(&both_nan, None, &ShadowBounds::default(), true).verdict,
        Verdict::Refused(_)
    ));

    let mut inf_suite = baseline.clone();
    inf_suite.steps[0].logits[0] = f32::INFINITY;
    let inf_metrics = Tally::of_refs(&plan, &[Some(&baseline)], &[Some(&inf_suite)], 0.5).metrics();
    assert!(inf_metrics.l_inf.is_nan());
    assert!(matches!(
        judge(&inf_metrics, None, &ShadowBounds::default(), true).verdict,
        Verdict::Refused(_)
    ));
}

#[test]
fn needs_forced_rerun_skips_second_pass_only_when_prior_steps_match() {
    let plan = ProbePlan::build(
        &shape(512, 1, 3),
        (16, &formula(ToySide::VOCABULARY as u32)),
    );
    let baseline = run_steps(&mut ToySide::drafting(0.0, 0.0), &plan, None)
        .unwrap()
        .unwrap();

    // Exact match on steps 0..N-1 needs no forced rerun.
    let same_choices = run_steps(&mut ToySide::drafting(5e-5, 0.0), &plan, None)
        .unwrap()
        .unwrap();
    assert!(!needs_forced_rerun(&plan, &baseline, &same_choices));

    // A difference only on the final step (no subsequent step reads it) needs no forced rerun.
    let mut last_only = same_choices.clone();
    if let Some(last) = last_only.steps.last_mut() {
        last.chosen[0] = last.chosen[0].wrapping_add(1);
    }
    assert!(!needs_forced_rerun(&plan, &baseline, &last_only));

    // A draft mismatch before a verification step requires the teacher-forced rerun.
    let draft_diff = run_steps(&mut ToySide::drafting(0.0, 2e-4), &plan, None)
        .unwrap()
        .unwrap();
    assert!(needs_forced_rerun(&plan, &baseline, &draft_diff));

    // A greedy flip before the final step requires the teacher-forced rerun (tie at length 200
    // falls inside the 16 decode steps after the 189-token prompt).
    let flipped = run_steps(&mut ToySide::tied_at(2e-4, 200), &plan, None)
        .unwrap()
        .unwrap();
    assert!(needs_forced_rerun(&plan, &baseline, &flipped));

    // Non-speculative suites also skip when choices match and rerun on an earlier flip.
    let plain_plan = ProbePlan::build(&shape(64, 1, 0), (16, &formula(ToySide::VOCABULARY as u32)));
    let plain_base = run_steps(&mut ToySide::new(0.0), &plain_plan, None)
        .unwrap()
        .unwrap();
    let plain_same = run_steps(&mut ToySide::new(5e-5), &plain_plan, None)
        .unwrap()
        .unwrap();
    let plain_flip = run_steps(&mut ToySide::new(2e-4), &plain_plan, None)
        .unwrap()
        .unwrap();
    assert!(!needs_forced_rerun(&plain_plan, &plain_base, &plain_same));
    assert!(needs_forced_rerun(&plain_plan, &plain_base, &plain_flip));
}

#[test]
fn same_logits_epoch_chain_preserves_each_epochs_baseline_after_retirement() {
    use storage::Claimant;
    use testkit::serving::{DEPLOYMENT, StorageServer};

    use super::published::{Identity, Publisher};

    let server = StorageServer::start();
    let mut daemon = storage::ClaimClient::connect(&server.socket, DEPLOYMENT).unwrap();
    let scopes = vec![storage::Scope {
        deployment: DEPLOYMENT.into(),
        group: proto::SHADOW_BASELINE_GROUP.into(),
        rank: 0,
    }];
    let launch = |epoch: u64, claim: storage::Claim| StorageLaunch {
        socket: server.socket.to_string_lossy().into_owned(),
        deployment: DEPLOYMENT.into(),
        claim: claim.0,
        tcp: None,
        peers: Vec::new(),
        epoch,
        standby: false,
        standby_storage: Default::default(),
    };
    let identity = Identity {
        checkpoint: "/checkpoints/model".into(),
        tokens: [1; 32],
        suite: [2; 32],
        layout: "Model [text tp4 pp1 Local None]".into(),
    };
    let suite = constant_suite(2.0);

    // Epoch 1 publishes baseline.
    let c1 = daemon
        .claim(Claimant::Head, 1, scopes.clone(), Vec::new())
        .unwrap();
    let mut p1 = Publisher::new(launch(1, c1), 0);
    p1.publish(&identity, &suite).unwrap();
    drop(p1);
    daemon.publish(vec![1]).unwrap();

    // Epoch 2 (same layout, bitwise-identical logits) publishes its own baseline, reads epoch 1,
    // and then epoch 1 is retired.
    let c2 = daemon
        .claim(Claimant::Head, 2, scopes.clone(), Vec::new())
        .unwrap();
    let mut p2 = Publisher::new(launch(2, c2), 0);
    p2.publish(&identity, &suite).unwrap();
    let read_e1 = p2.read(1).unwrap().expect("epoch 1 baseline readable");
    assert_eq!(read_e1.outputs.steps[0].logits, suite.steps[0].logits);
    drop(p2);
    daemon.publish(vec![2]).unwrap();
    let _ = daemon
        .claim(Claimant::Head, 2, scopes.clone(), vec![1])
        .unwrap();

    // Epoch 3 MUST still find epoch 2's baseline under `epoch-2/` after epoch 1's retirement.
    let c3 = daemon.claim(Claimant::Head, 3, scopes, Vec::new()).unwrap();
    let mut p3 = Publisher::new(launch(3, c3), 0);
    let read_e2 = p3
        .read(2)
        .unwrap()
        .expect("epoch 2 baseline must remain discoverable under epoch-2 after epoch 1 retires");
    assert_eq!(read_e2.identity, identity);
    assert_eq!(read_e2.outputs.steps[0].logits, suite.steps[0].logits);
}
