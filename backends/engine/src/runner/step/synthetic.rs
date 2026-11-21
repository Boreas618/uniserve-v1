//! Synthetic batches: the steps an engine computes for a generation update's paired forwards
//! when no running request presents one to shadow (`crate::process::generation::shadow`).
//!
//! A paired forward computes every call of a function a generation changes by both sides on the
//! same inputs ([`Graphs::compare`](crate::runner::graphs::Graphs::compare)). With traffic, its
//! inputs are a served batch's; without, the runner forms batches of its own here, one sequence
//! per kind of bucket the generation's paired forwards compare (a function and its mode: a
//! prompt that writes only, one that samples greedily or draws, one that scores, a decode or a
//! verification of each mode), each filling the smallest such bucket, so every kind of step the
//! changed functions are called in is compared, as traffic of every kind would compare it.
//!
//! ## What a synthetic batch computes
//!
//! Its rows are real steps of the serving model on the device: token ids of the vocabulary,
//! embedded by the model, at the positions a request would hold them. A prompt's rows begin
//! their contexts, so their keys and values are their own tokens' and their recurrent state
//! starts from zero, as a request's first chunk does. A decode or a verification continues a
//! context: its sequence is a prompt of the same rows over a history of `H` tokens, then the
//! step at position `H`, which reads the keys, values and recurrent state that prompt left.
//!
//! ## What it holds
//!
//! No row names a request slot (`Columns::slots` is `-1`): a row of a paired forward on no slot
//! reads and writes the scratch page set the cache lends its runner, and nothing else
//! (`StepRunner::prepare_shadow_inputs`). Each row takes the set's pages in row order from the
//! first (`columns::scratch_spans`) and advances its state in the set's block of its row
//! (`StepRunner::scratch_blocks`), which lies at the same place in every paired forward. `H` is
//! chosen so the history and the step after it take the same pages, one page a row: the step
//! finds its row's history where the prompt wrote it. Every call's slot is past the runner's
//! request slots, which no table and no per-slot buffer holds, the commit table is inert, and
//! the requests are numbered from the top of the request numbers down, which no request of the
//! daemon takes. So a synthetic batch occupies no request slot, KV page, recurrent state block,
//! prefix-cache entry or draft-cache entry, changes no statistic, and its outputs reach no one:
//! a shadow batch's submission completes with no call ([`Graphs::compare`] writes no output).
//!
//! The two batches of a sequence are handed to the group's ranks one after the other under the
//! group's order (`crate::executor::Route::shadow_run`), so no other paired forward rewrites
//! the set between the prompt and the step that continues it.

use std::borrow::Cow;
use std::collections::BTreeMap;

use proto::request::RequestId;
use uniserve::sampling::commit::COMMIT_FIELDS;
use uniserve::sampling::parameters::PARAMETER_COLUMNS;

use crate::batch::philox::DrawAddress;
use crate::batch::{Batch, BatchId, Columns, Row, Shape, StepMode};
use crate::error::{Error, Result};
use crate::runner::buckets::{Bucket, Buckets};

/// What a runner forms synthetic batches of: its page size and key bound, which every captured
/// launch is stated for, the drafts a verification holds (zero for a runner that speculates
/// nothing), its request slots, past which the calls' slots lie, and its vocabulary.
pub(super) struct Runner<'a> {
    pub(super) served: &'a Buckets,
    pub(super) page_size: u32,
    pub(super) max_kv_len: u32,
    pub(super) drafts: u32,
    pub(super) slots: u32,
    pub(super) vocabulary: u32,
}

/// The synthetic sequences of a runner whose paired forwards compare the buckets `compared`: for
/// each kind of token step among them (its function and mode), the batches that fill the
/// smallest such bucket, a prompt alone, or the prompt of a decode's or a verification's history
/// and the step itself, in the order they run. Each batch is numbered and placed on its group by
/// the caller ([`Batch::id`], [`Batch::group`], [`Batch::kernels`]).
///
/// # Errors
///
/// [`Error::Unsupported`] for a decode or verification bucket whose history no prompt bucket of
/// the runner holds, or whose page size cannot hold a history and the step after it: the update
/// cannot compare that kind on the engine's own steps.
pub(super) fn sequences(runner: &Runner<'_>, compared: &[Bucket]) -> Result<Vec<Vec<Batch>>> {
    // The smallest bucket of each kind, by tokens then rows.
    let mut kinds: BTreeMap<(Cow<'static, str>, StepMode), Bucket> = BTreeMap::new();
    for bucket in compared {
        let token_step = bucket.is_prefill() || bucket.is_decode() || bucket.is_verify();
        if !token_step || bucket.mode.host || bucket.capacity > 0 {
            continue;
        }
        let kind = (bucket.function.clone(), bucket.mode);
        let smaller = kinds
            .get(&kind)
            .is_none_or(|held| (bucket.tokens, bucket.rows) < (held.tokens, held.rows));
        if smaller {
            kinds.insert(kind, bucket.clone());
        }
    }

    let mut ids = Ids::new(runner.vocabulary);
    let mut requests = Requests::default();
    let mut sequences = Vec::with_capacity(kinds.len());
    for bucket in kinds.into_values() {
        let sequence = if bucket.is_prefill() {
            let lengths = split(bucket.tokens, bucket.rows);
            vec![prompt(
                runner,
                &bucket.shape(),
                &lengths,
                (&mut ids, &mut requests),
            )]
        } else {
            let history = history(runner, &bucket)?;
            let lengths = vec![history.tokens / history.rows; history.rows as usize];
            vec![
                prompt(runner, &history, &lengths, (&mut ids, &mut requests)),
                step(runner, &bucket, lengths[0], (&mut ids, &mut requests)),
            ]
        };
        sequences.push(sequence);
    }
    Ok(sequences)
}

/// The prompt a decode or a verification bucket's synthetic step continues: as many rows as
/// the bucket, each a history of `H` tokens that writes only, held by a prompt bucket of the
/// runner. `H` is at most a page less the step's tokens, so a row's history and the step after
/// it take one page alike, and at most the tokens a prompt bucket of the bucket's rows holds a
/// row.
fn history(runner: &Runner<'_>, bucket: &Bucket) -> Result<Shape> {
    let rows = bucket.rows;
    let step = match bucket.is_verify() {
        true => runner.drafts + 1,
        false => 1,
    };
    let unsupported = |reason: String| {
        Error::Unsupported(format!(
            "the engine forms no synthetic step of bucket {bucket} to compare the changed \
             functions on: {reason}"
        ))
    };

    let fits_page = runner.page_size.saturating_sub(step);
    let held = runner
        .served
        .iter()
        .filter(|prompt| prompt.is_prefill() && prompt.mode == StepMode::PREFILL_WRITE)
        .filter(|prompt| prompt.rows >= rows && !prompt.mode.host && prompt.capacity == 0)
        .map(|prompt| prompt.tokens / rows)
        .max()
        .unwrap_or(0);
    let tokens = fits_page.min(held);
    if tokens == 0 {
        return Err(unsupported(format!(
            "a history of its {rows} rows needs a page of more than {step} tokens (pages hold \
             {}) and a prompt bucket of at least {rows} rows",
            runner.page_size
        )));
    }
    Ok(Shape::prefill(rows, rows * tokens, StepMode::PREFILL_WRITE))
}

/// `tokens` tokens over `rows` rows, the first rows a token more where they do not divide.
fn split(tokens: u32, rows: u32) -> Vec<u32> {
    let rows = rows.max(1);
    (0..rows)
        .map(|row| tokens / rows + u32::from(row < tokens % rows))
        .collect()
}

/// A prompt batch of `shape` whose row `r` begins its context with `lengths[r]` tokens, every
/// row sampling its last token where the mode samples one and scoring each token's next where
/// the mode scores the prompt.
fn prompt(
    runner: &Runner<'_>,
    shape: &Shape,
    lengths: &[u32],
    (ids, requests): (&mut Ids, &mut Requests),
) -> Batch {
    let mode = shape.mode;
    let mut columns = Columns::default();
    let mut offset = 0_i32;
    columns.rows.query_offsets.push(0);

    for (row, &length) in lengths.iter().enumerate() {
        let tokens: Vec<i32> = (0..length).map(|_| ids.next()).collect();
        for (position, _) in tokens.iter().enumerate() {
            columns.rows.positions.push(position as i32);
            columns.rows.cache_positions.push(position as i32);
        }
        // A scoring prompt scores every token's next one: the row's own, then the token a
        // request would continue with.
        if mode.scores {
            columns.targets.extend(tokens.iter().skip(1));
            columns.targets.push(ids.peek());
        }
        columns.input_ids.extend(&tokens);

        offset += length as i32;
        columns.rows.query_offsets.push(offset);
        columns.rows.seq_lens.push(length as i32);
        columns.rows.logits_rows.push(match mode.outputs {
            true => row as i32,
            false => -1,
        });
        columns.rows.calls.push(call(runner, row, "prefill"));
        row_values(&mut columns, mode, (row, length));
    }

    finish(runner, columns, shape.clone(), requests)
}

/// The step of `bucket`, a decode or a verification bucket, every row of which continues a
/// history of `history` tokens at position `history`: a decode's one token, a verification's
/// token and its `drafts` drafts.
fn step(
    runner: &Runner<'_>,
    bucket: &Bucket,
    history: u32,
    (ids, requests): (&mut Ids, &mut Requests),
) -> Batch {
    let mode = bucket.mode;
    let width = match bucket.is_verify() {
        true => runner.drafts + 1,
        false => 1,
    };
    let mut columns = Columns::default();
    columns.rows.query_offsets.push(0);

    for row in 0..bucket.rows as usize {
        for ahead in 0..width {
            let position = (history + ahead) as i32;
            columns.rows.positions.push(position);
            columns.rows.cache_positions.push(position);
            columns.input_ids.push(ids.next());
        }
        columns
            .rows
            .query_offsets
            .push(((row + 1) as u32 * width) as i32);
        columns.rows.seq_lens.push((history + width) as i32);
        columns.rows.logits_rows.push(row as i32);
        columns.rows.calls.push(call(runner, row, &bucket.function));
        row_values(&mut columns, mode, (row, history + width));
    }

    finish(runner, columns, bucket.shape(), requests)
}

/// Call `row` of a synthetic batch, computing `function`: on a slot past the runner's request
/// slots, distinct for every call, which names no request slot.
fn call(runner: &Runner<'_>, row: usize, function: &str) -> Row {
    Row {
        slot: runner.slots + 1 + row as u32,
        function: Cow::Owned(function.to_owned()),
        cache_group: 0,
        rows: row as u32..row as u32 + 1,
    }
}

/// The per-row values of row `row` of a synthetic batch of `mode`, which samples the token
/// after `seen` tokens: no request slot, and the sampling parameters of a request that states
/// none (temperature one, every candidate kept, no penalty), at temperature zero in a greedy
/// bucket, with a draw of its own.
fn row_values(columns: &mut Columns, mode: StepMode, (row, seen): (usize, u32)) {
    let temperature = match mode.greedy {
        true => 0.0,
        false => 1.0,
    };
    // The scheduler's order: temperature, top-k, top-p, min-p, the repetition, frequency and
    // presence penalties, and an eighth no operator reads (`scheduler::rows`).
    let parameters: [f32; PARAMETER_COLUMNS as usize] =
        [temperature, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0];

    columns.slots.push(-1);
    columns.parameters.extend(parameters);
    columns.draws.push(DrawAddress {
        key: row as u64 + 1,
        position: u64::from(seen),
    });
}

/// The batch of `columns`, whose rows the caller wrote, at `shape`: the runner's page size and
/// key bound, an inert commit table and a request number for each call.
fn finish(
    runner: &Runner<'_>,
    mut columns: Columns,
    shape: Shape,
    requests: &mut Requests,
) -> Batch {
    let calls = columns.rows.calls.len();
    columns.commit = crate::batch::columns::inert_commit(calls);
    debug_assert_eq!(columns.commit.len(), COMMIT_FIELDS * calls);
    columns.page_size = runner.page_size;
    columns.max_kv_len = runner.max_kv_len;

    Batch {
        id: BatchId(0),
        group: storage::runtime::GroupId(0),
        function: shape.function.clone(),
        kernels: 0,
        schedule: 0,
        revision: 0,
        copy_budget: 0,
        shape,
        requests: (0..calls).map(|_| requests.next()).collect(),
        columns,
        media: Vec::new(),
        new_slots: Vec::new(),
    }
}

/// The token ids of synthetic rows: a fixed walk over the vocabulary's first ids, which every
/// tokenizer gives ordinary text pieces rather than the special and padding rows at its end, so
/// every row embeds tokens of the vocabulary and a run of them repeats nothing near.
struct Ids {
    bound: u32,
    next: u32,
}

impl Ids {
    /// The first ids walked over: the vocabulary's first 32768, or all of a smaller one.
    const SPAN: u32 = 1 << 15;
    /// The walk's stride, a prime above every bound the walk takes, so coprime with it: the walk
    /// visits every id of its span before it repeats one.
    const STRIDE: u32 = 65_537;

    fn new(vocabulary: u32) -> Self {
        Self {
            bound: vocabulary.clamp(1, Self::SPAN),
            next: 0,
        }
    }

    fn peek(&self) -> i32 {
        ((u64::from(self.next) * u64::from(Self::STRIDE) + 17) % u64::from(self.bound)) as i32
    }

    fn next(&mut self) -> i32 {
        let id = self.peek();
        self.next = self.next.wrapping_add(1);
        id
    }
}

/// The request numbers of synthetic calls: from the top of the numbers down, which the daemon,
/// numbering its requests from one up, never reaches.
#[derive(Default)]
struct Requests {
    taken: u64,
}

impl Requests {
    fn next(&mut self) -> RequestId {
        self.taken += 1;
        RequestId(u64::MAX - self.taken)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runner::step::columns;

    const PAGE: u32 = 16;
    const DRAFTS: u32 = 3;

    fn served() -> Buckets {
        let mut buckets = Vec::new();
        for rows in [1, 8] {
            buckets.push(Bucket::verify(rows, DRAFTS, true));
            buckets.push(Bucket::verify(rows, DRAFTS, false));
        }
        for tokens in [16, 64] {
            for mode in [
                crate::batch::StepMode::PREFILL_WRITE,
                crate::batch::StepMode::PREFILL_OUTPUT,
                crate::batch::StepMode::PREFILL_GREEDY,
                crate::batch::StepMode::PREFILL_SCORED,
            ] {
                buckets.push(Bucket::prefill(8, tokens, mode));
            }
        }
        Buckets::new(buckets)
    }

    fn runner(served: &Buckets) -> Runner<'_> {
        Runner {
            served,
            page_size: PAGE,
            max_kv_len: 4096,
            drafts: DRAFTS,
            slots: 8,
            vocabulary: 1000,
        }
    }

    /// One sequence per kind of compared bucket, each over the kind's smallest bucket: a prompt
    /// alone for a prompt kind, the history then the step for a verification.
    #[test]
    fn every_kind_of_compared_bucket_is_formed_once_over_its_smallest_bucket() {
        let served = served();
        let compared: Vec<Bucket> = served.iter().cloned().collect();
        let sequences = sequences(&runner(&served), &compared).unwrap();

        let kinds: Vec<(String, StepMode, usize)> = sequences
            .iter()
            .map(|sequence| {
                let last = sequence.last().unwrap();
                (last.function.to_string(), last.shape.mode, sequence.len())
            })
            .collect();
        // Four prompt modes, and a verification greedy and drawn: no draft bucket.
        assert_eq!(kinds.len(), 6, "{kinds:?}");
        for (function, mode, length) in &kinds {
            match function.as_str() {
                "prefill" => assert_eq!(*length, 1, "{mode:?}"),
                "verify" => assert_eq!(*length, 2, "{mode:?}"),
                other => panic!("a synthetic {other} batch"),
            }
        }

        // The smallest verification bucket holds one row of a token and its drafts.
        let verification = sequences
            .iter()
            .find(|sequence| {
                let step = sequence.last().unwrap();
                step.function == "verify" && step.shape.mode == StepMode::VERIFY_GREEDY
            })
            .unwrap();
        assert_eq!(verification[1].shape.rows, 1);
        assert_eq!(verification[1].columns.tokens(), (DRAFTS + 1) as usize);
    }

    /// A synthetic batch is a valid batch on no request slot: every row's slot is none, every
    /// call's slot lies past the runner's, its requests are distinct, its commit is inert and a
    /// greedy bucket's rows take their argmax.
    #[test]
    fn a_synthetic_batch_names_no_request_slot_and_commits_nothing() {
        let served = served();
        let compared: Vec<Bucket> = served.iter().cloned().collect();
        let runner = runner(&served);

        for batch in sequences(&runner, &compared).unwrap().iter().flatten() {
            batch.check().unwrap();
            assert!(batch.columns.slots.iter().all(|slot| *slot == -1));
            assert!(
                batch
                    .columns
                    .rows
                    .calls
                    .iter()
                    .all(|call| call.slot > runner.slots)
            );
            assert!(
                batch
                    .requests
                    .iter()
                    .all(|request| request.0 > u64::MAX / 2)
            );
            let calls = batch.columns.rows.calls.len();
            assert_eq!(
                batch.columns.commit,
                crate::batch::columns::inert_commit(calls)
            );
            assert!(
                batch
                    .columns
                    .input_ids
                    .iter()
                    .all(|id| (0..runner.vocabulary as i32).contains(id))
            );
            if batch.shape.mode.greedy {
                execute_refuses_nothing(batch);
            }
        }
    }

    fn execute_refuses_nothing(batch: &Batch) {
        super::super::execute::refuse_drawn_rows(
            &batch.shape,
            &batch.columns.parameters,
            &batch.columns.rows.logits_rows,
        )
        .unwrap();
    }

    /// The step of a verification continues its history where the history's prompt left it:
    /// each row's history and step take the same pages of the scratch set, and the step's
    /// tokens are written at the positions after the history, reading every key before them.
    #[test]
    fn a_verification_s_step_takes_the_scratch_pages_its_history_wrote() {
        let served = served();
        let compared: Vec<Bucket> = served
            .iter()
            .filter(|bucket| bucket.is_verify() && bucket.rows == 8)
            .cloned()
            .collect();
        let sequences = sequences(&runner(&served), &compared).unwrap();
        let [history, step] = sequences[0].as_slice() else {
            panic!("a verification's sequence is its history and its step");
        };

        let written = columns::scratch_spans(&history.columns.rows, PAGE).unwrap();
        let read = columns::scratch_spans(&step.columns.rows, PAGE).unwrap();
        assert_eq!(written, read);
        assert_eq!(read.len(), 8);
        assert!(read.iter().all(|span| span.len() == 1));

        let length = history.columns.rows.seq_lens[0];
        assert!(
            history
                .columns
                .rows
                .seq_lens
                .iter()
                .all(|seen| *seen == length)
        );
        for row in 0..8 {
            let first = step.columns.rows.query_offsets[row] as usize;
            assert_eq!(step.columns.rows.positions[first], length);
            assert_eq!(
                step.columns.rows.seq_lens[row],
                length + (DRAFTS + 1) as i32
            );
        }
    }

    /// A page that cannot hold a verification's tokens after any history leaves the kind
    /// unformed, and the update is refused rather than passed uncompared.
    #[test]
    fn a_page_too_small_for_a_history_and_its_step_is_refused() {
        let served = served();
        let mut runner = runner(&served);
        runner.page_size = DRAFTS + 1;
        let compared: Vec<Bucket> = served.iter().filter(|b| b.is_verify()).cloned().collect();

        let refused = sequences(&runner, &compared).unwrap_err().to_string();
        assert!(refused.contains("synthetic step"), "{refused}");
    }
}
