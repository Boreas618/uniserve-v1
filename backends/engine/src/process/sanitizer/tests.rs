//! Behavioral tests for the colocated `Sanitizer`, `PoisonPool` (`0x7FC0_0000`), matched-sample
//! self-calibrated `NumericGate`, exact outside-quota memory ledger, and on-demand orderly
//! teardown protocol.

use std::collections::{BTreeMap, BTreeSet};
use std::net::TcpListener;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use anyhow::Result;
use proto::config::{DEFAULT_SANITIZER_TOLERANCE, GraphOptions, SanitizerConfig};
use proto::request::StandbyStorage;
use tensor::DType;

use crate::process::control::host::CancelSignal;
use crate::storage::context::{ContextLayout, StateField};
use crate::storage::pool::CacheLayout;

use super::group::{Leader, Lost, Member, Peers};
use super::numeric_gate::{
    CATASTROPHIC_JS_CAP, CalibrationBaseline, EPS_MIN_NATS, GateMetrics, GateTally, Verdict,
    evaluate_gate, row_jsd,
};
use super::poison::{
    POISON_BYTES, POISON_WORD, PoisonTampering, build_poison_layout, verify_poison_slice,
};
use super::progress::Progress;
use super::published::{Identity, kernel_digest_of, options_digest_of};
use super::replay::{
    BatchLimits, BisectionKind, CalibratedPlan, FOLLOWUP_DECODE_STEPS, ReplayBatch, ReplayFilter,
    ReplayKind, ReplayPlan, ReplayRing, ReplayRow, ReplayShape, StepOutputs, SuiteOutputs,
    batch_digest, calibration_batches, candidate_buckets, is_verbatim_row_prefix,
    select_fitting_batch, shrink_prefix_caps, shrink_row_counts, trim_row_to_cap,
};
use super::worker::{
    ReplaySide, calibrate, evaluate_candidate_tally, merge_calibration_baselines,
    project_forced_for_half, resolve_publish_baseline, run_replay_steps, tally_against_predecessor,
};
use super::*;

fn test_shape(decode_rows: u32) -> ReplayShape {
    ReplayShape {
        max_model_len: 512,
        prefill: std::borrow::Cow::Borrowed("prefill"),
        decode: std::borrow::Cow::Borrowed("decode"),
        decode_rows,
        drafts: 0,
        max_prefill_chunk: 64,
        vocabulary: 16,
        expert_union: false,
        serving_buckets: Vec::new(),
    }
}

fn sample_row(
    id: u64,
    prefix: &[u32],
    step: &[u32],
    followup: &[u32],
    kind: ReplayKind,
) -> ReplayRow {
    ReplayRow {
        request_id: id,
        prefix_tokens: prefix.to_vec(),
        step_tokens: step.to_vec(),
        followup_tokens: followup.to_vec(),
        seed: None,
        kind,
        has_multimodal: false,
    }
}

/// `rows` ordered by request, so two selections of the same rows compare equal whatever order a
/// replay lays them out in.
fn rows_by_request(rows: &[ReplayRow]) -> Vec<ReplayRow> {
    let mut rows = rows.to_vec();
    rows.sort_by_key(|row| row.request_id);
    rows
}

fn sample_multi_row_batch(seq: u64, count: usize) -> ReplayBatch {
    let rows = (0..count)
        .map(|i| {
            let base = (i as u32 % 5) + 1;
            sample_row(
                i as u64 + 1,
                &[base, base + 1, base + 2, base + 3, base + 4, base + 5],
                &[base + 6],
                &[base + 7, base + 8],
                ReplayKind::Decode,
            )
        })
        .collect();
    ReplayBatch { seq, rows }
}

fn test_cache_layout(positions: u32, layers: u32) -> CacheLayout {
    let fields = vec![
        StateField {
            name: "keys".to_owned(),
            dtype: DType::BF16,
            dims: vec![2, 64],
        },
        StateField {
            name: "values".to_owned(),
            dtype: DType::BF16,
            dims: vec![2, 64],
        },
    ];
    let ctx = ContextLayout::appended_planes("kv", (0, 0), layers, fields);
    CacheLayout::new(&[ctx], positions, DType::BF16).unwrap()
}

fn default_graph_options() -> GraphOptions {
    testkit::serving::launch().engine_config.graph_options()
}

/// Deterministic host-side model simulator implementing [`ReplaySide`] with configurable:
/// - batch-size FP jitter (`batch_jitter`: realistic GEMM tiling perturbation between `B` and `B/2`)
/// - additive logit drift (`drift_logit`: models incremental kernel drift or fusion differences)
/// - cross-row contamination (`cross_talk`: mixes logits across slots when `B >= 2`)
/// - bystander poison tampering (`oob_tamper`: overwrites a byte in a `0x7FC0_0000` guard range)
/// - uninitialized poison read (`read_poison_nan`: injects `f32::from_bits(POISON_WORD)` into logits)
#[derive(Clone)]
struct SimulatedModel {
    vocab: usize,
    batch_jitter: f32,
    drift_logit: f32,
    cross_talk: f32,
    oob_tamper: bool,
    read_poison_nan: bool,
    histories: BTreeMap<u32, Vec<u32>>,
    next: BTreeMap<u32, Vec<u32>>,
    bystander_buf: Vec<u8>,
}

impl SimulatedModel {
    fn new(vocab: usize) -> Self {
        Self {
            vocab,
            batch_jitter: 0.0,
            drift_logit: 0.0,
            cross_talk: 0.0,
            oob_tamper: false,
            read_poison_nan: false,
            histories: BTreeMap::new(),
            next: BTreeMap::new(),
            bystander_buf: Vec::new(),
        }
    }

    fn row_logits(&self, history: &[u32], batch_rows: usize, peer_sum: Option<u32>) -> Vec<f32> {
        let sum: u32 = history.iter().copied().sum();
        let fav = (sum as usize + 1) % self.vocab;
        let alt = (fav + 3) % self.vocab;
        let mut logits = vec![0.0_f32; self.vocab];
        for (v, out) in logits.iter_mut().enumerate() {
            let phase = ((sum as usize + v * 7) % 13) as f32 * 0.05;
            *out = phase;
        }
        logits[fav] = 4.0;
        logits[alt] = 2.0;

        // Realistic tiny batch-size FP perturbation proportional to `batch_rows`.
        if self.batch_jitter != 0.0 {
            let delta = self.batch_jitter * (batch_rows as f32);
            logits[fav] += delta;
            logits[alt] -= delta;
        }

        // Systematic candidate drift.
        if self.drift_logit != 0.0 {
            logits[fav] -= self.drift_logit;
            logits[alt] += self.drift_logit;
        }

        // Batch cross-talk: leaks another slot's token sum into this row's logits.
        if self.cross_talk != 0.0
            && let Some(peer) = peer_sum
        {
            let leak_idx = (peer as usize + 5) % self.vocab;
            logits[leak_idx] += self.cross_talk;
        }

        // Uninitialized memory read from a `0x7FC0_0000` poisoned page.
        if self.read_poison_nan {
            logits[0] = f32::from_bits(POISON_WORD);
        }

        logits
    }
}

impl ReplaySide for SimulatedModel {
    fn start(&mut self, _plan: &ReplayPlan) -> Result<()> {
        self.histories.clear();
        self.next.clear();
        // Fill bystander guard slice with `POISON_WORD` (`0x7FC0_0000`), never zero-fill.
        self.bystander_buf = POISON_BYTES.repeat(64);
        Ok(())
    }

    fn step(&mut self, plan: &ReplayPlan, index: usize) -> Result<Option<StepOutputs>> {
        let step = &plan.steps[index];
        let bucket = &plan.buckets[step.bucket];
        let is_decode = bucket.is_decode();
        let batch_rows = step.columns.slots.len();

        let mut step_histories: Vec<(u32, Vec<u32>)> = Vec::with_capacity(batch_rows);
        if is_decode {
            for &slot_i32 in &step.columns.slots {
                let slot = slot_i32 as u32;
                let tok = self
                    .next
                    .get(&slot)
                    .and_then(|v| v.first().copied())
                    .unwrap_or(0);
                let hist = self.histories.entry(slot).or_default();
                hist.push(tok);
                step_histories.push((slot, hist.clone()));
            }
        } else {
            let offsets = &step.columns.rows.query_offsets;
            for (row_idx, &slot_i32) in step.columns.slots.iter().enumerate() {
                let slot = slot_i32 as u32;
                let lo = offsets[row_idx] as usize;
                let hi = offsets[row_idx + 1] as usize;
                let hist = self.histories.entry(slot).or_default();
                for &tok in &step.columns.input_ids[lo..hi] {
                    if tok >= 0 {
                        hist.push(tok as u32);
                    }
                }
                step_histories.push((slot, hist.clone()));
            }
        }

        // Simulate an OOB kernel 4-byte zero write (`0.0_f32`) into a word-aligned offset of a
        // `0x7FC0_0000` bystander guard page (`[0x00, 0x00, 0xC0, 0x7F]` -> `[0x00, 0x00, 0x00, 0x00]`).
        if self.oob_tamper && step.scored && self.bystander_buf.len() >= 20 {
            self.bystander_buf[16..20].copy_from_slice(&0.0_f32.to_le_bytes());
        }

        let mut chosen = Vec::with_capacity(step_histories.len());
        let mut logits = Vec::new();
        for (i, (slot, hist)) in step_histories.iter().enumerate() {
            let peer_sum = if step_histories.len() >= 2 {
                let peer_idx = (i + 1) % step_histories.len();
                Some(step_histories[peer_idx].1.iter().copied().sum())
            } else {
                None
            };
            let row = self.row_logits(hist, batch_rows, peer_sum);
            let best = row
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map_or(0, |(idx, _)| idx as u32);
            chosen.push(best);
            self.next.insert(*slot, vec![best]);
            if step.scored {
                logits.extend_from_slice(&row);
            }
        }

        Ok(Some(StepOutputs {
            rows: chosen.len(),
            chosen,
            logits,
            futures: Vec::new(),
            lengths: Vec::new(),
            scored: step.scored,
            places: Vec::new(),
            inputs: Vec::new(),
        }))
    }

    fn force(&mut self, slot: u32, futures: &[u32]) -> Result<()> {
        self.next.insert(slot, futures.to_vec());
        Ok(())
    }

    fn verify_poison(&mut self) -> Result<Option<PoisonTampering>> {
        Ok(verify_poison_slice(
            4096,
            &self.bystander_buf,
            "bystander_guard_0",
        ))
    }
}

/// Drives `GoldenRef`'s self-calibration on the pinned `plan` and the `further` batches through
/// the real production helpers ([`calibrate`] over [`run_replay_steps`]) on one simulated rank.
fn drive_calibration<G: ReplaySide>(
    golden: &mut G,
    golden_full: Option<&SuiteOutputs>,
    plan: &CalibratedPlan,
    further: &[CalibratedPlan],
) -> Result<CalibrationBaseline> {
    let pinned_full = [golden_full.cloned()];
    let tally = calibrate(plan, &pinned_full, further, |plan, forced, _phase| {
        Ok::<_, anyhow::Error>(vec![run_replay_steps(golden, plan, forced[0].as_ref())?])
    })?;
    Ok(tally.into_calibration())
}

/// Drives candidate verification strictly through production [`run_replay_steps`], [`GateTally`],
/// and [`evaluate_candidate_tally`] (no duplicated `#[cfg(test)]` verification pipeline).
fn drive_candidate_verification<G: ReplaySide, C: ReplaySide>(
    golden: &mut G,
    candidate: &mut C,
    plan: &CalibratedPlan,
    tolerance: f64,
) -> Result<(GateMetrics, Verdict, bool)> {
    let golden_full = run_replay_steps(golden, &plan.full, None)?;
    let cand_full = run_replay_steps(candidate, &plan.full, golden_full.as_ref())?;
    let mut tally = GateTally::of(&plan.full, &[golden_full.as_ref()], &[cand_full]);
    tally.record_poison(candidate.verify_poison()?);
    evaluate_candidate_tally(tally, tolerance, || {
        drive_calibration(golden, golden_full.as_ref(), plan, &[])
    })
}

/// Drives `GoldenRef` publish calibration strictly through production [`resolve_publish_baseline`].
fn drive_publish_calibration<G: ReplaySide>(
    golden: &mut G,
    golden_full: Option<&SuiteOutputs>,
    plan: &CalibratedPlan,
    in_session: CalibrationBaseline,
    published_existing: Option<CalibrationBaseline>,
) -> Result<(CalibrationBaseline, bool)> {
    resolve_publish_baseline(in_session, published_existing, || {
        drive_calibration(golden, golden_full, plan, &[])
    })
}

// =========================================================================
// 1. ReplayBuffer & Real-Traffic Plan Construction
// =========================================================================

#[test]
fn empty_replay_ring_waits_for_real_traffic_and_never_synthesizes() {
    let ring = Arc::new(ReplayRing::new(1024 * 1024));
    let filter = ReplayFilter::default();

    // Waiting on an empty ring times out cleanly rather than fabricating synthetic tokens.
    let err = ring
        .snapshot_or_wait(&filter, Duration::from_millis(40))
        .expect_err("empty replay ring must not synthesize fallback tokens");
    assert!(
        err.to_string().contains("waiting for a real request"),
        "unexpected error: {err:#}"
    );

    // Once real traffic arrives on another thread, the waiting sanitizer wakes up and receives it.
    let producer = Arc::clone(&ring);
    let handle = std::thread::spawn(move || {
        producer.wait_for_waiter();
        producer.record_batch(sample_multi_row_batch(0, 2).rows)
    });
    let batches = ring
        .snapshot_or_wait(&filter, Duration::from_secs(2))
        .expect("sanitizer should wake when real traffic arrives");
    let seq = handle.join().unwrap().expect("recorded batch seq");
    assert_eq!(batches.len(), 1);
    assert_eq!(batches[0].seq, seq);
    assert_eq!(batches[0].rows.len(), 2);
}

#[test]
fn replay_ring_filters_multimodal_prefers_multi_row_and_evicts_by_bytes() {
    let ring = ReplayRing::new(4096);

    // Record a multimodal row: must be excluded by default filter.
    let mut mm_row = sample_row(1, &[1, 2, 3], &[4], &[], ReplayKind::Prefill);
    mm_row.has_multimodal = true;
    ring.record_batch(vec![mm_row]);

    let default_filter = ReplayFilter::default();
    assert!(
        ring.snapshot(&default_filter).is_empty(),
        "multimodal batch must be excluded when exclude_multimodal=true"
    );

    // Record a single-row batch, then a multi-row batch: multi-row must be preferred first.
    let s1 = ring
        .record_batch(vec![sample_row(2, &[1, 2], &[3], &[], ReplayKind::Decode)])
        .unwrap();
    let s2 = ring
        .record_batch(sample_multi_row_batch(0, 3).rows)
        .unwrap();
    let snap = ring.snapshot(&ReplayFilter {
        max_total_tokens: 1024,
        max_row_tokens: Some(64),
        max_batches: 4,
        exclude_multimodal: true,
    });
    assert_eq!(snap.len(), 2);
    assert_eq!(
        snap[0].seq, s2,
        "multi-row batch should be preferred for B/2 calibration"
    );
    assert_eq!(snap[1].seq, s1);

    // FIFO host-RAM eviction keeps `host_bytes <= max_bytes`.
    for i in 0..32 {
        ring.record_batch(vec![sample_row(
            100 + i,
            &vec![1_u32; 64],
            &[2],
            &[],
            ReplayKind::Prefill,
        )]);
    }
    assert!(ring.host_bytes() <= 4096);
}

#[test]
fn calibrated_plan_multi_row_and_single_row_warmup() {
    let shape = test_shape(8);

    // Multi-row B = 4: full plan has 1 captured decode + FOLLOWUP_DECODE_STEPS follow-up decodes,
    // an interleaved bisection (even slots `[1, 3]` against odd slots `[2, 4]`) and a contiguous
    // bisection (the first two slots against the last two), whose halves run their rows in
    // descending order so the first row of the batch also runs second.
    let batch = sample_multi_row_batch(7, 4);
    let plan = CalibratedPlan::build(&batch, &shape, 16).expect("build B=4 calibrated plan");
    assert_eq!(plan.full.slots, 4);
    let halves_of = |plan: &CalibratedPlan| -> Vec<(BisectionKind, Vec<Vec<u32>>)> {
        plan.bisections
            .iter()
            .map(|bisection| {
                let slots = bisection
                    .halves
                    .iter()
                    .map(|half| half.active_slots.clone())
                    .collect();
                (bisection.kind, slots)
            })
            .collect()
    };
    assert_eq!(
        halves_of(&plan),
        vec![
            (
                BisectionKind::RowBit { bit: 0 },
                vec![vec![1, 3], vec![2, 4]],
            ),
            (
                BisectionKind::RowBit { bit: 1 },
                vec![vec![2, 1], vec![4, 3]],
            ),
        ]
    );
    assert_eq!(plan.full.scored_step_count(), 1 + FOLLOWUP_DECODE_STEPS);

    // Three row indices take two bits: the last row is alone on the set side of the high bit. (A
    // deployment whose decode steps run three rows replays the three real rows as they are.)
    let odd = CalibratedPlan::build(&sample_multi_row_batch(9, 3), &test_shape(3), 16).unwrap();
    assert_eq!(
        halves_of(&odd),
        vec![
            (BisectionKind::RowBit { bit: 0 }, vec![vec![1, 3], vec![2]]),
            (BisectionKind::RowBit { bit: 1 }, vec![vec![2, 1], vec![3]]),
        ]
    );

    // Two row indices take one bit, so a two-row batch has a single bisection.
    let pair = CalibratedPlan::build(&sample_multi_row_batch(10, 2), &test_shape(2), 16).unwrap();
    assert_eq!(
        halves_of(&pair),
        vec![(BisectionKind::RowBit { bit: 0 }, vec![vec![1], vec![2]])]
    );

    // Where decode steps run four rows or more, fewer real rows are placed again in four rows,
    // the width the bound is designed for, and divided as a four-row batch is.
    for real in 1..=3 {
        let placed = CalibratedPlan::build(&sample_multi_row_batch(11, real), &shape, 16).unwrap();
        assert_eq!((placed.real_rows(), placed.batch.rows.len()), (real, 4));
        assert_eq!(halves_of(&placed), halves_of(&plan), "{real} real rows");
    }

    // Verify `candidate_buckets` covers every bucket across all halved shrink sizes.
    let (all, max_slots) = candidate_buckets(&[batch], &shape, 16).unwrap();
    assert_eq!(max_slots, 4);
    for bucket in &plan.all_buckets {
        assert!(all.contains(bucket));
    }

    // Single-row B = 1 warmup on a deployment whose decode steps run one row: splits real prefill
    // tokens T/2 + T/2 without synthetic fallback.
    let warmup = ReplayBatch {
        seq: 8,
        rows: vec![sample_row(
            42,
            &[1, 2, 3, 4],
            &[5, 6, 7, 8],
            &[],
            ReplayKind::Prefill,
        )],
    };
    let single_plan = CalibratedPlan::build(&warmup, &test_shape(1), 16).expect("build B=1 plan");
    assert_eq!(single_plan.full.slots, 1);
    assert_eq!(
        halves_of(&single_plan),
        vec![(BisectionKind::Tokens, vec![vec![1]])]
    );
    assert_eq!(
        single_plan.full.scored_step_count(),
        1 + FOLLOWUP_DECODE_STEPS
    );
    // Split prefill emits at least 2 prefill chunks for the 8-token prompt.
    let token_halves = &single_plan.bisections[0].halves[0];
    let half_prefills = token_halves
        .steps
        .iter()
        .filter(|s| !token_halves.buckets[s.bucket].is_decode())
        .count();
    assert!(
        half_prefills >= 2,
        "B=1 self-calibration must split real prefill into >=2 chunks"
    );
}

// =========================================================================
// 2. PoisonPool (`0x7FC0_0000`) & OOB / Uninitialized-Read Hard Gates
// =========================================================================

#[test]
fn poison_word_is_quiet_nan_never_zero_and_layout_guards_every_active_block() {
    assert_eq!(POISON_WORD, 0x7FC0_0000);
    assert!(f32::from_bits(POISON_WORD).is_nan());
    assert_ne!(POISON_WORD, 0);

    let layout = test_cache_layout(16, 2);
    let placed = build_poison_layout(&layout, &[2, 2]);
    assert!(!placed.active_ranges.is_empty());
    assert!(!placed.bystander_ranges.is_empty());

    // Active ranges and bystander ranges must be strictly disjoint.
    for active in &placed.active_ranges {
        for (_, guard) in &placed.bystander_ranges {
            let a_end = active.offset + active.bytes;
            let g_end = guard.offset + guard.bytes;
            assert!(
                a_end <= guard.offset || g_end <= active.offset,
                "active [{}, {a_end}) overlaps guard [{}, {g_end})",
                active.offset,
                guard.offset
            );
        }
    }
}

#[test]
fn oob_write_to_bystander_poison_block_is_refused_with_exact_offset() {
    let shape = test_shape(8);
    let batch = sample_multi_row_batch(1, 4);
    let plan = CalibratedPlan::build(&batch, &shape, 16).unwrap();

    let mut golden = SimulatedModel::new(16);
    golden.batch_jitter = 0.002;

    // Candidate has bit-identical logits to GoldenRef, EXCEPT it writes 1 byte (`0x00`) OOB into
    // a `0x7FC0_0000` bystander guard block.
    let mut candidate = golden.clone();
    candidate.oob_tamper = true;

    let (metrics, verdict, _) = drive_candidate_verification(
        &mut golden,
        &mut candidate,
        &plan,
        DEFAULT_SANITIZER_TOLERANCE,
    )
    .unwrap();
    assert!(metrics.d_max < 1e-12);
    assert_eq!(metrics.poison_tampered_bytes, 2);
    let tampering = metrics
        .poison_tampering
        .as_ref()
        .expect("poison tampering details must be recorded");
    assert_eq!(tampering.first_offset, 4096 + 16);
    assert_eq!(tampering.expected, POISON_WORD);
    assert_eq!(tampering.actual, 0);
    assert!(
        matches!(verdict, Verdict::Refused(ref reason) if reason.contains("poison pool")),
        "expected poison pool refusal, got {verdict:?}"
    );
}

#[test]
fn uninitialized_poison_nan_read_is_refused_by_finite_logits_gate() {
    let shape = test_shape(8);
    let batch = sample_multi_row_batch(2, 2);
    let plan = CalibratedPlan::build(&batch, &shape, 16).unwrap();

    let mut golden = SimulatedModel::new(16);
    let mut candidate = SimulatedModel::new(16);
    candidate.read_poison_nan = true;

    let (metrics, verdict, _) = drive_candidate_verification(
        &mut golden,
        &mut candidate,
        &plan,
        DEFAULT_SANITIZER_TOLERANCE,
    )
    .unwrap();
    assert!(metrics.non_finite_rows > 0);
    assert!(
        matches!(verdict, Verdict::Refused(ref reason) if reason.contains("non-finite")),
        "expected non-finite refusal, got {verdict:?}"
    );
}

// =========================================================================
// 3. Matched-Sample B/2 Self-Calibrated NumericGate
// =========================================================================

#[test]
fn batch_cross_talk_is_caught_by_self_calibrated_numeric_gate() {
    let shape = test_shape(8);
    let batch = sample_multi_row_batch(3, 4);
    let plan = CalibratedPlan::build(&batch, &shape, 16).unwrap();

    // Realistic small batch-size FP jitter on GoldenRef.
    let mut golden = SimulatedModel::new(16);
    golden.batch_jitter = 0.005;

    // Candidate introduces subtle cross-row state/logit contamination across batch rows.
    let mut candidate = golden.clone();
    candidate.cross_talk = 0.8;

    let (metrics, verdict, _) = drive_candidate_verification(
        &mut golden,
        &mut candidate,
        &plan,
        DEFAULT_SANITIZER_TOLERANCE,
    )
    .unwrap();
    assert!(metrics.eps_nat_max > 0.0);
    assert!(metrics.d_max > metrics.max_bound);
    assert!(
        matches!(verdict, Verdict::Refused(ref reason) if reason.contains("d_max")),
        "batch cross-talk must be refused, got {verdict:?} (metrics={metrics:?})"
    );
}

#[test]
fn ten_generation_cumulative_drift_is_caught_against_pinned_gen0() {
    let shape = test_shape(8);
    let batch = sample_multi_row_batch(4, 4);
    let plan = CalibratedPlan::build(&batch, &shape, 16).unwrap();

    // Gen 0 GoldenRef stays permanently pinned (never overwritten when gen 1..k commit).
    let mut golden = SimulatedModel::new(16);
    golden.batch_jitter = 0.005;

    let mut first_refused_gen: Option<usize> = None;
    for generation in 1..=10 {
        // Each generation adds a small incremental drift (+0.045 logit shift per generation).
        let mut candidate = golden.clone();
        candidate.drift_logit = 0.045 * (generation as f32);

        let (metrics, verdict, _) = drive_candidate_verification(
            &mut golden,
            &mut candidate,
            &plan,
            DEFAULT_SANITIZER_TOLERANCE,
        )
        .unwrap();

        if matches!(verdict, Verdict::Refused(_)) {
            first_refused_gen = Some(generation);
            assert!(
                metrics.d_max > metrics.max_bound || metrics.d_mean > metrics.mean_bound,
                "refusal at gen {generation} must be due to numeric gate breach"
            );
            break;
        }
    }

    assert!(
        first_refused_gen.is_some(),
        "10 generations of cumulative drift MUST be refused against pinned Gen 0 GoldenRef"
    );
    // Gen 1 alone should have been small enough to pass while cumulative drift by <= 10 fails.
    assert!(
        first_refused_gen.unwrap() > 1,
        "test setup expects incremental drift to start small and accumulate across generations"
    );
}

#[test]
fn order_and_fusion_equivalence_passes_within_self_calibrated_bound() {
    let shape = test_shape(8);
    let batch = sample_multi_row_batch(5, 4);
    let plan = CalibratedPlan::build(&batch, &shape, 16).unwrap();

    // GoldenRef exhibits small natural FP / MoE-routing sensitivity between full B and B/2.
    let mut golden = SimulatedModel::new(16);
    golden.batch_jitter = 0.02;

    // Candidate represents an algebraic/operator fusion (e.g., Qwen3.6 `route_lin`) with slight
    // FP rounding difference well inside `2.0 * max(eps_nat, 1e-4)` — admitted without requiring
    // per-operator intermediate matching.
    let mut candidate = golden.clone();
    candidate.drift_logit = 0.015;

    let (metrics, verdict, _) = drive_candidate_verification(
        &mut golden,
        &mut candidate,
        &plan,
        DEFAULT_SANITIZER_TOLERANCE,
    )
    .unwrap();
    assert!(
        metrics.d_max > 0.0,
        "fusion perturbation should be non-zero"
    );
    assert!(metrics.d_max <= metrics.max_bound);
    assert!(metrics.d_mean <= metrics.mean_bound);
    assert_eq!(verdict, Verdict::Admitted);
}

#[test]
fn catastrophic_cap_refuses_even_when_eps_nat_is_large() {
    let metrics = GateMetrics {
        eps_nat_max: 0.20,
        eps_nat_mean: 0.20,
        d_max: 0.26,
        d_mean: 0.10,
        max_bound: (DEFAULT_SANITIZER_TOLERANCE * 0.20_f64.max(EPS_MIN_NATS))
            .min(CATASTROPHIC_JS_CAP),
        mean_bound: (DEFAULT_SANITIZER_TOLERANCE * 0.20_f64.max(EPS_MIN_NATS))
            .min(CATASTROPHIC_JS_CAP),
        rows: 16,
        ..GateMetrics::default()
    };
    let verdict = evaluate_gate(&metrics, DEFAULT_SANITIZER_TOLERANCE);
    assert!(
        matches!(verdict, Verdict::Refused(ref reason) if reason.contains("d_max")),
        "catastrophic 0.25 cap must refuse d_max=0.26 even when eps_nat=0.20; got {verdict:?}"
    );
}

#[test]
fn row_jsd_properties_and_settings_validation() {
    let p = [3.0_f32, 1.0, 0.0, -1.0];
    assert!(row_jsd(&p, &p).unwrap().js < 1e-12);
    let q = [-1.0_f32, 0.0, 1.0, 3.0];
    let cmp = row_jsd(&p, &q).unwrap();
    assert!(cmp.js > 0.0 && cmp.js <= std::f64::consts::LN_2 + 1e-6);
    assert!(row_jsd(&p, &[f32::NAN, 0.0, 0.0, 0.0]).is_none());

    let defaults = SanitizerConfig::default();
    assert!(defaults.enabled);
    assert_eq!(defaults.timeout, Duration::from_secs(300));
    assert_eq!(defaults.replay_tokens.get(), 8192);
    assert!((defaults.tolerance - 2.0).abs() < 1e-12);
    assert!(
        (defaults.gpu_budget_fraction - proto::config::DEFAULT_SANITIZER_GPU_BUDGET_FRACTION).abs()
            < 1e-12
    );
    defaults.validate().unwrap();

    let mut bad = defaults;
    bad.tolerance = 0.0;
    assert!(bad.validate().is_err());

    let mut bad_nan = defaults;
    bad_nan.tolerance = f64::NAN;
    assert!(bad_nan.validate().is_err());

    let mut bad_timeout = defaults;
    bad_timeout.timeout = Duration::ZERO;
    assert!(bad_timeout.validate().is_err());

    for invalid_budget in [0.0, -0.1, 1.01, f64::NAN, f64::INFINITY] {
        let mut bad_budget = defaults;
        bad_budget.gpu_budget_fraction = invalid_budget;
        assert!(bad_budget.validate().is_err());
    }
    let mut full_budget = defaults;
    full_budget.gpu_budget_fraction = 1.0;
    full_budget.validate().unwrap();

    // Wire omitting optional `gpu_budget_fraction` defaults cleanly to `DEFAULT_SANITIZER_GPU_BUDGET_FRACTION`.
    let mut legacy_wire = defaults.to_wire();
    legacy_wire.gpu_budget_fraction = None;
    let decoded = SanitizerConfig::from_wire(&legacy_wire).unwrap();
    assert!(
        (decoded.gpu_budget_fraction - proto::config::DEFAULT_SANITIZER_GPU_BUDGET_FRACTION).abs()
            < 1e-12
    );

    let mut bad_budget_wire = defaults.to_wire();
    bad_budget_wire.gpu_budget_fraction = Some(0.0);
    assert!(SanitizerConfig::from_wire(&bad_budget_wire).is_none());

    let mut bad_wire = defaults.to_wire();
    bad_wire.replay_tokens = 0;
    assert!(SanitizerConfig::from_wire(&bad_wire).is_none());
}

// =========================================================================
// 4. Authoritative Outside-Quota Accounting (`DeviceStorage`) & Batch Shrinking
// =========================================================================

#[test]
fn device_storage_enforces_sanitizer_outside_bound_and_clears_on_disconnect() {
    use hlse_core::device_storage::{
        DeviceStorage, Done, Input, Output, ProcIdentity, Refusal, SANITIZER_ITEM,
    };
    use hlse_core::machine::Machine as _;

    let mut storage = DeviceStorage::new(vec![0]);
    let drain = |m: &mut DeviceStorage| -> Vec<Output> {
        let mut out = Vec::new();
        while let Some(item) = m.next() {
            out.push(item);
        }
        out
    };

    // Establish claim + connected sanitizer process on GPU 0 with 100 MiB outside-quota cap.
    storage.take(Input::HeadConnect {
        head: 1,
        deployment: 7,
    });
    drain(&mut storage);
    storage.take(Input::Claim {
        head: 1,
        claimant: 0,
        scopes: vec![1],
        epoch: 1,
        retire: vec![],
        secret: 42,
    });
    drain(&mut storage);
    storage.take(Input::SetOutsideLimit {
        deployment: 7,
        gpu: 0,
        bytes: 100 * 1024 * 1024,
    });
    assert_eq!(
        drain(&mut storage),
        vec![Output::Done(Done::OutsideLimitSet)]
    );
    storage.take(Input::LaunchProc {
        proc_id: 10,
        identity: ProcIdentity {
            deployment: 7,
            scope: 1,
            generation: 1,
        },
        epoch: 1,
        token: Some(42),
    });
    drain(&mut storage);
    storage.take(Input::ConnectProc { proc_id: 10 });
    drain(&mut storage);

    // Exact booking succeeds up to `outside_limits[(7, 0)]` = 100 MiB.
    storage.take(Input::Reserve {
        proc_id: 10,
        gpu: 0,
        limit: None,
        items: vec![(SANITIZER_ITEM, 80 * 1024 * 1024)],
    });
    assert!(matches!(
        drain(&mut storage).as_slice(),
        [Output::Done(Done::Reserved {
            gpu: 0,
            deployment: Some(7)
        })]
    ));
    assert_eq!(storage.outside_usage(7, 0), Some(80 * 1024 * 1024));
    assert_eq!(storage.outside_limit(7, 0), Some(100 * 1024 * 1024));

    // Raising past `outside_limits` is authoritatively refused with `OutsideExceeded`.
    storage.take(Input::Reserve {
        proc_id: 10,
        gpu: 0,
        limit: None,
        items: vec![(SANITIZER_ITEM, 120 * 1024 * 1024)],
    });
    assert_eq!(
        drain(&mut storage),
        vec![Output::Refused {
            reason: Refusal::OutsideExceeded,
        }]
    );
    assert_eq!(storage.outside_usage(7, 0), Some(80 * 1024 * 1024));

    // Disconnecting the sanitizer clears `Item::Sanitizer` without leaking into `lost`
    // (`NoLostOutside`).
    storage.take(Input::DisconnectProc { proc_id: 10 });
    drain(&mut storage);
    assert_eq!(storage.outside_usage(7, 0), Some(0));
    assert!(storage.image().lost.is_empty());
}

#[test]
fn select_fitting_batch_takes_the_widest_form_within_the_replay_tokens() {
    let layout = test_cache_layout(64, 64);
    let page = layout.positions;
    let shape = test_shape(8);
    let batch = sample_multi_row_batch(9, 8);
    let limits = |max_replay_tokens: usize| BatchLimits {
        max_replay_tokens,
        prefer_verbatim: false,
    };

    // No device memory budget narrows the content: every row the replay shapes serve is taken.
    let widest = select_fitting_batch(std::slice::from_ref(&batch), &shape, page, limits(8192))
        .expect("the whole batch fits the replay tokens");
    assert_eq!(widest.rows.len(), 8);

    // A replay token budget of four rows' tokens narrows to four rows (`2 + 2`), verbatim.
    let per_row = batch.rows[0].total_tokens();
    assert!(batch.rows.iter().all(|row| row.total_tokens() == per_row));
    let four = select_fitting_batch(
        std::slice::from_ref(&batch),
        &shape,
        page,
        limits(4 * per_row),
    )
    .expect("four rows fit four rows' tokens");
    // The four rows are a verbatim prefix of the order a plan replays the batch in.
    assert_eq!(four.rows.len(), 4);
    let whole = CalibratedPlan::build(&batch, &shape, page).unwrap();
    assert!(is_verbatim_row_prefix(&four, &whole.batch));

    // A budget below one row's tokens selects nothing.
    assert!(select_fitting_batch(&[batch], &shape, page, limits(per_row - 1)).is_none());

    // Descending power-of-two shrink schedule preserves `upper` and every power of two below it,
    // ensuring narrowing from 5..=7 rows hits 4 (`2 + 2`) rather than dropping straight to 2.
    assert_eq!(shrink_row_counts(9), vec![9, 8, 4, 2, 1]);
    assert_eq!(shrink_row_counts(8), vec![8, 4, 2, 1]);
    assert_eq!(shrink_row_counts(6), vec![6, 4, 2, 1]);
    assert_eq!(shrink_row_counts(5), vec![5, 4, 2, 1]);
    assert_eq!(shrink_row_counts(3), vec![3, 2, 1]);
    assert_eq!(shrink_row_counts(1), vec![1]);

    // The widest batch wins over a narrower one.
    let five_row = sample_multi_row_batch(10, 5);
    let two_row = sample_multi_row_batch(11, 2);
    let wider = select_fitting_batch(&[two_row, five_row], &shape, page, limits(8192))
        .expect("the five-row batch fits");
    assert_eq!(wider.seq, 10);
    assert_eq!(wider.rows.len(), 5);

    // At an equal row count `k = 4`, the batch of fewer tokens wins.
    let long_four = ReplayBatch {
        seq: 20,
        rows: (0..4)
            .map(|i| {
                let prefix: Vec<u32> = (1..=120).map(|t| (t + i as u32) % 15 + 1).collect();
                sample_row(100 + i as u64, &prefix, &[5], &[], ReplayKind::Decode)
            })
            .collect(),
    };
    let short_four = sample_multi_row_batch(21, 4);
    let lighter = select_fitting_batch(&[long_four, short_four], &shape, page, limits(8192))
        .expect("both four-row batches fit");
    assert_eq!(lighter.seq, 21);
    assert_eq!(lighter.rows.len(), 4);
}

#[test]
fn half_batches_preserve_original_poison_pool_slots_for_asymmetric_lengths() {
    // A deployment whose decode steps run two rows replays the two real rows as they are, without
    // placing them again to reach the design width.
    let shape = ReplayShape {
        max_model_len: 4096,
        prefill: std::borrow::Cow::Borrowed("prefill"),
        decode: std::borrow::Cow::Borrowed("decode"),
        decode_rows: 2,
        drafts: 3,
        max_prefill_chunk: 512,
        vocabulary: 1024,
        expert_union: false,
        serving_buckets: Vec::new(),
    };
    let short_prefix: Vec<u32> = (1..=39).collect();
    let long_prefix: Vec<u32> = (100..313).collect();
    let batch = ReplayBatch {
        seq: 42,
        rows: vec![
            sample_row(1, &short_prefix, &[40], &[], ReplayKind::Decode),
            sample_row(2, &long_prefix, &[400], &[], ReplayKind::Decode),
        ],
    };
    let plan = CalibratedPlan::build(&batch, &shape, 64).expect("plan builds");
    assert_eq!(plan.full.active_slots, vec![1, 2]);
    assert_eq!(plan.full.pages, vec![2, 4]);
    let halves = &plan.bisections[0].halves;
    assert_eq!(halves.len(), 2);
    assert_eq!(halves[0].active_slots, vec![1]);
    assert_eq!(halves[1].active_slots, vec![2]);
    assert_eq!(halves[1].pages, vec![4]);
    for step in &halves[1].steps {
        assert!(
            step.columns.slots.iter().all(|&slot| slot == 2),
            "half_1 must stay on slot 2 so it uses slot 2's 4-page PoisonPool allocation"
        );
    }
}

// =========================================================================
// 5. On-Demand Lifecycle, Pinned Gen 0, Cross-Host Shutdown Relay & IPC
// =========================================================================

#[test]
fn on_demand_sandbox_starts_idle_pins_gen0_and_closes_without_stall() {
    let launch = testkit::serving::launch();
    let storage = StorageLaunch {
        socket: "/tmp/unused-sanitizer-test.sock".to_owned(),
        deployment: "sanitizer-test".to_owned(),
        claim: [0; 16],
        tcp: None,
        peers: Vec::new(),
        epoch: 1,
        standby: false,
        standby_storage: StandbyStorage::Auto,
    };
    let mut gen0 = default_graph_options();
    gen0.max_logprobs = 5;
    let sandbox = Sanitizer::spawn(launch, storage, gen0.clone(), None);

    // Steady-state handle holds zero child processes and keeps Gen 0 pinned across commits.
    let mut gen1 = gen0.clone();
    gen1.max_logprobs = 20;
    sandbox.commit(1);
    assert_eq!(
        sandbox.golden_options().max_logprobs,
        5,
        "intermediate generation commits must NEVER overwrite pinned Gen 0 GoldenRef"
    );

    // `close()` on an idle on-demand handle returns immediately (zero `HoldSanitizer` stall).
    let began = Instant::now();
    sandbox.close();
    assert!(
        began.elapsed() < Duration::from_millis(50),
        "idle on-demand sanitizer close must be instant"
    );
}

#[test]
fn verify_fails_fast_when_no_real_batches_exist_and_close_fences_spawn() {
    let launch = testkit::serving::launch();
    let storage = StorageLaunch {
        socket: "/tmp/unused-sanitizer-test.sock".to_owned(),
        deployment: "sanitizer-test".to_owned(),
        claim: [0; 16],
        tcp: None,
        peers: Vec::new(),
        epoch: 1,
        standby: false,
        standby_storage: StandbyStorage::Auto,
    };
    let gen0 = default_graph_options();
    let sandbox = Sanitizer::spawn(launch, storage, gen0.clone(), None);

    // Empty batches fail fast instead of blocking for `sanitizer.timeout`.
    let began = Instant::now();
    let err = sandbox
        .verify(1, gen0.clone(), Vec::new(), None)
        .expect_err("empty batches must fail fast");
    assert!(
        err.to_string().contains("zero real batches"),
        "unexpected error: {err:#}"
    );
    assert!(
        began.elapsed() < Duration::from_secs(1),
        "empty-batch refusal must not wait on a placeholder timeout"
    );

    // Once `close()` sets the closing fence, a racing spawn is refused before spawning a worker.
    sandbox.close();
    assert!(service::lock(&sandbox.core).closing);
    let err = sandbox
        .verify(2, gen0, Vec::new(), None)
        .expect_err("closed sanitizer must refuse new verification runs");
    assert!(
        err.to_string().contains("cannot start"),
        "unexpected error after close: {err:#}"
    );
}

#[test]
fn cross_host_group_relays_shutdown_cleanly_without_triggering_abrupt_lost() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let endpoint = listener.local_addr().unwrap().to_string();

    let leader_lost_fired = Arc::new(AtomicBool::new(false));
    let member_lost_fired = Arc::new(AtomicBool::new(false));
    let leader_lost: Lost = {
        let flag = Arc::clone(&leader_lost_fired);
        Arc::new(move |_| flag.store(true, Ordering::SeqCst))
    };
    let member_lost: Lost = {
        let flag = Arc::clone(&member_lost_fired);
        Arc::new(move |_| flag.store(true, Ordering::SeqCst))
    };

    let progress = Arc::new(Progress::default());
    let progress_member = Arc::clone(&progress);
    let endpoint_member = endpoint.clone();
    let member_cancel = Arc::new(CancelSignal::default());
    let leader_cancel = Arc::new(CancelSignal::default());
    let member_thread = std::thread::spawn(move || {
        let (member, requests) = Member::connect(
            &endpoint_member,
            (1, 4, "peer-host"),
            Instant::now() + Duration::from_secs(5),
            &progress_member,
            &member_lost,
            &member_cancel,
        )
        .expect("member connects to leader");
        let peers = Peers::member(member, Arc::clone(&member_cancel));
        // Collective agreement across leader + member.
        let sum = peers
            .agree(4_usize, |parts| parts.into_iter().sum::<usize>())
            .unwrap();
        assert_eq!(sum, 8);
        // Member receives orderly `Shutdown` relayed by leader.
        let req = requests.recv_timeout(Duration::from_secs(5)).unwrap();
        assert!(matches!(req, SanitizerRequest::Shutdown));
    });

    let leader = Arc::new(
        Leader::accept(
            &listener,
            (1, 1),
            Instant::now() + Duration::from_secs(5),
            &leader_lost,
            &leader_cancel,
        )
        .expect("leader accepts member"),
    );
    let peers = Peers::leader(Arc::clone(&leader), Arc::clone(&leader_cancel));
    let sum = peers
        .agree(4_usize, |parts| parts.into_iter().sum::<usize>())
        .unwrap();
    assert_eq!(sum, 8);

    // Relay `Shutdown` and verify member exits cleanly without firing `lost`.
    leader.relay(SanitizerRequest::Shutdown).unwrap();
    member_thread.join().unwrap();
    assert!(
        !member_lost_fired.load(Ordering::SeqCst),
        "orderly cross-host Shutdown must NOT fire member's abrupt-loss handler"
    );
}

#[test]
fn published_identity_detects_checkpoint_format_batch_and_layout_changes() {
    let base = Identity {
        checkpoint: "/models/qwen36".to_owned(),
        format: "auto:BF16".to_owned(),
        batch_digest: [1; 32],
        layout: "tp4".to_owned(),
        weights_digest: [5; 32],
        config_digest: [6; 32],
        build_digest: [7; 32],
        kernel_digest: [11; 32],
        options_digest: [22; 32],
        speculative: None,
    };
    assert!(base.uncompared(&base, 1).is_none());
    assert!(base.reordered(&base, 1).is_none());

    // Cross-layout TP4 -> TP8 is comparable (same checkpoint/format/batch) with a reorder note.
    let tp8 = Identity {
        layout: "tp8".to_owned(),
        ..base.clone()
    };
    assert!(tp8.uncompared(&base, 1).is_none());
    assert!(tp8.reordered(&base, 1).is_some());

    // Checkpoint, format, or batch change triggers `GoldenRef` rebuild (`uncompared = Some`).
    let new_ckpt = Identity {
        checkpoint: "/models/qwen36-v2".to_owned(),
        ..base.clone()
    };
    assert!(new_ckpt.uncompared(&base, 1).is_some());

    let new_fmt = Identity {
        format: "fp8:BF16".to_owned(),
        ..base.clone()
    };
    assert!(new_fmt.uncompared(&base, 1).is_some());

    let new_batch = Identity {
        batch_digest: [2; 32],
        ..base.clone()
    };
    assert!(new_batch.uncompared(&base, 1).is_some());
}

#[test]
fn compact_binary_reference_round_trips_and_rejects_corrupt_frames() {
    use super::numeric_gate::CalibrationBaseline;
    use super::published::{decode_published, encode_published};
    use super::replay::SuiteOutputs;

    let batch = sample_multi_row_batch(42, 4);
    let identity = Identity {
        checkpoint: "/checkpoints/model".into(),
        format: "auto:BFloat16".into(),
        batch_digest: [7; 32],
        layout: "Model [text tp4 pp1 Local None]".into(),
        weights_digest: [1; 32],
        config_digest: [2; 32],
        build_digest: [5; 32],
        kernel_digest: [3; 32],
        options_digest: [4; 32],
        speculative: None,
    };
    let calibration = CalibrationBaseline {
        eps_nat_max: 0.004982,
        eps_nat_mean: 0.000414,
        rows: 16,
        non_finite_rows: 0,
        ..CalibrationBaseline::default()
    };
    let outputs = SuiteOutputs {
        steps: vec![
            StepOutputs {
                rows: 4,
                chosen: vec![1, 2, 3, 4],
                logits: Vec::new(),
                futures: Vec::new(),
                lengths: Vec::new(),
                scored: false,
                places: Vec::new(),
                inputs: Vec::new(),
            },
            StepOutputs {
                rows: 4,
                chosen: vec![5, 6, 7, 8],
                logits: vec![1.25_f32, -0.5, 3.75, 0.0, 2.0, -1.0, 0.25, 4.5],
                futures: vec![vec![5, 9], vec![6, 10]],
                lengths: vec![12, 13],
                scored: true,
                places: Vec::new(),
                inputs: Vec::new(),
            },
        ],
    };

    let encoded = encode_published(&identity, &batch, &outputs, &calibration).unwrap();
    assert!(encoded.starts_with(b"HSB1"));
    let decoded = decode_published(&encoded).unwrap();
    assert_eq!(decoded.identity, identity);
    assert_eq!(decoded.batch.seq, batch.seq);
    assert_eq!(decoded.batch.rows.len(), batch.rows.len());
    assert_eq!(decoded.calibration, calibration);
    assert_eq!(decoded.outputs.steps.len(), 2);
    assert!(!decoded.outputs.steps[0].scored);
    assert!(decoded.outputs.steps[0].logits.is_empty());
    assert!(decoded.outputs.steps[1].scored);
    assert_eq!(decoded.outputs.steps[1].logits, outputs.steps[1].logits);
    assert_eq!(decoded.outputs.steps[1].futures, outputs.steps[1].futures);
    assert_eq!(decoded.outputs.steps[1].lengths, outputs.steps[1].lengths);

    // Truncated and trailing-byte payloads must be rejected cleanly.
    assert!(decode_published(&encoded[..encoded.len() - 1]).is_err());
    let mut with_trailing = encoded.clone();
    with_trailing.push(0);
    assert!(decode_published(&with_trailing).is_err());
}

#[test]
fn same_logits_epoch_chain_preserves_each_epochs_reference_after_retirement() {
    use storage::Claimant;
    use testkit::serving::{DEPLOYMENT, StorageServer};

    use super::numeric_gate::CalibrationBaseline;
    use super::published::Publisher;
    use super::replay::SuiteOutputs;

    let server = StorageServer::start();
    let mut daemon = storage::ClaimClient::connect(&server.socket, DEPLOYMENT).unwrap();
    let scopes = vec![storage::Scope {
        deployment: DEPLOYMENT.into(),
        group: proto::SANITIZER_BASELINE_GROUP.into(),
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
        standby_storage: StandbyStorage::default(),
    };
    let batch = sample_multi_row_batch(100, 4);
    let identity = Identity {
        checkpoint: "/checkpoints/model".into(),
        format: "auto:BFloat16".into(),
        batch_digest: [3; 32],
        layout: "Model [text tp4 pp1 Local None]".into(),
        weights_digest: [0; 32],
        config_digest: [0; 32],
        build_digest: [0; 32],
        kernel_digest: [0; 32],
        options_digest: [0; 32],
        speculative: None,
    };
    let calibration = CalibrationBaseline {
        eps_nat_max: 0.002,
        eps_nat_mean: 0.0005,
        rows: 4,
        non_finite_rows: 0,
        ..CalibrationBaseline::default()
    };
    let suite = SuiteOutputs {
        steps: vec![StepOutputs {
            rows: 2,
            chosen: vec![1, 2],
            logits: vec![1.0, 2.0, 0.5, -1.0, 0.25, 3.0, -0.5, 0.0],
            futures: Vec::new(),
            lengths: Vec::new(),
            scored: true,
            places: Vec::new(),
            inputs: Vec::new(),
        }],
    };

    // Epoch 1 publishes Gen 0 GoldenRef reference.
    let c1 = daemon
        .claim(Claimant::Head, 1, scopes.clone(), Vec::new())
        .unwrap();
    let mut p1 = Publisher::new(launch(1, c1), 0);
    p1.publish(&identity, &batch, &suite, &calibration).unwrap();
    drop(p1);
    daemon.publish(vec![1]).unwrap();

    // Epoch 2 (same layout, bitwise-identical logits) publishes its own epoch-scoped reference,
    // reads epoch 1, and then epoch 1 is retired.
    let c2 = daemon
        .claim(Claimant::Head, 2, scopes.clone(), Vec::new())
        .unwrap();
    let mut p2 = Publisher::new(launch(2, c2), 0);
    p2.publish(&identity, &batch, &suite, &calibration).unwrap();
    let read_e1 = p2.read(1).unwrap().expect("epoch 1 reference readable");
    assert_eq!(read_e1.outputs.steps[0].logits, suite.steps[0].logits);
    drop(p2);
    daemon.publish(vec![2]).unwrap();
    let _ = daemon
        .claim(Claimant::Head, 2, scopes.clone(), vec![1])
        .unwrap();

    // Epoch 3 MUST still find epoch 2's reference under `epoch-2/` after epoch 1 retires.
    let c3 = daemon.claim(Claimant::Head, 3, scopes, Vec::new()).unwrap();
    let mut p3 = Publisher::new(launch(3, c3), 0);
    let read_e2 = p3
        .read(2)
        .unwrap()
        .expect("epoch 2 reference must remain discoverable under epoch-2 after epoch 1 retires");
    assert_eq!(read_e2.identity, identity);
    assert_eq!(read_e2.calibration, calibration);
    assert_eq!(read_e2.outputs.steps[0].logits, suite.steps[0].logits);
}

#[test]
fn multi_replica_same_and_cross_epoch_reads_preserve_published_reference() {
    use storage::Claimant;
    use testkit::serving::{DEPLOYMENT, StorageServer};

    use super::numeric_gate::CalibrationBaseline;
    use super::published::Publisher;
    use super::replay::SuiteOutputs;

    let server = StorageServer::start();
    let mut daemon = storage::ClaimClient::connect(&server.socket, DEPLOYMENT).unwrap();
    let scopes = vec![storage::Scope {
        deployment: DEPLOYMENT.into(),
        group: proto::SANITIZER_BASELINE_GROUP.into(),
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
        standby_storage: StandbyStorage::default(),
    };
    let batch = sample_multi_row_batch(200, 4);
    let identity = Identity {
        checkpoint: "/checkpoints/model".into(),
        format: "auto:BFloat16".into(),
        batch_digest: [9; 32],
        layout: "Model [model tp2 pp1 Local None]".into(),
        weights_digest: [0; 32],
        config_digest: [0; 32],
        build_digest: [0; 32],
        kernel_digest: [0; 32],
        options_digest: [0; 32],
        speculative: None,
    };
    let calibration = CalibrationBaseline {
        eps_nat_max: 0.004,
        eps_nat_mean: 0.001,
        rows: 136,
        non_finite_rows: 0,
        ..CalibrationBaseline::default()
    };
    let suite = SuiteOutputs {
        steps: vec![StepOutputs {
            rows: 2,
            chosen: vec![4, 5],
            logits: vec![1.0, 2.0, 0.5, -1.0, 0.25, 3.0, -0.5, 0.0],
            futures: Vec::new(),
            lengths: Vec::new(),
            scored: true,
            places: Vec::new(),
            inputs: Vec::new(),
        }],
    };

    // Epoch 1 on a multi-replica host (`DP4xTP2` / `DP8`): sibling replica A publishes epoch 1's
    // reference, then sibling replica B (fresh `Publisher`) reads epoch 1 to dedup calibration and
    // publication. Reading the same epoch must NOT wipe replica A's retained reference.
    let c1 = daemon
        .claim(Claimant::Head, 1, scopes.clone(), Vec::new())
        .unwrap();
    let mut p1_a = Publisher::new(launch(1, c1), 0);
    p1_a.publish(&identity, &batch, &suite, &calibration)
        .unwrap();
    drop(p1_a);
    let mut p1_b = Publisher::new(launch(1, c1), 0);
    let dedup = p1_b
        .read(1)
        .unwrap()
        .expect("sibling replica B sees epoch 1's reference published by replica A");
    assert_eq!(dedup.identity, identity);
    assert_eq!(dedup.calibration, calibration);
    drop(p1_b);
    daemon.publish(vec![1]).unwrap();

    // Epoch 2 (`DP4xTEP2`): replica A reads epoch 1 and publishes epoch 2; THEN replica B (fresh
    // `Publisher` that has not published yet) reads predecessor epoch 1. Replica B's cross-epoch
    // `unretain` must drop ONLY epoch 1's borrowed key without wiping replica A's epoch 2
    // reference, and a same-epoch `verify` read on epoch 2 must preserve epoch 2 as well.
    let c2 = daemon
        .claim(Claimant::Head, 2, scopes.clone(), Vec::new())
        .unwrap();
    let mut p2_a = Publisher::new(launch(2, c2), 0);
    let e1_from_a = p2_a
        .read(1)
        .unwrap()
        .expect("epoch 2 replica A must still see epoch 1 after epoch 1 replica B read it");
    assert_eq!(e1_from_a.batch.seq, batch.seq);
    let identity_e2 = Identity {
        layout: "Model [model tp2 pp1 Local None]; ep=group".into(),
        ..identity.clone()
    };
    p2_a.publish(&identity_e2, &batch, &suite, &calibration)
        .unwrap();
    drop(p2_a);

    let mut p2_b = Publisher::new(launch(2, c2), 0);
    let e1_from_b = p2_b
        .read(1)
        .unwrap()
        .expect("epoch 2 replica B reads epoch 1 after replica A published epoch 2");
    assert_eq!(e1_from_b.batch.seq, batch.seq);
    let e2_verify_read = p2_b
        .read(2)
        .unwrap()
        .expect("same-epoch verify read must see replica A's epoch 2 reference");
    assert_eq!(e2_verify_read.identity, identity_e2);
    drop(p2_b);

    daemon.publish(vec![2]).unwrap();
    let _ = daemon
        .claim(Claimant::Head, 2, scopes.clone(), vec![1])
        .unwrap();

    // Epoch 3 must still read epoch 2's reference, while retired epoch 1's reference must be
    // cleanly released (not pinned by epoch 2's cross-epoch read).
    let c3 = daemon.claim(Claimant::Head, 3, scopes, Vec::new()).unwrap();
    let mut p3 = Publisher::new(launch(3, c3), 0);
    assert!(
        p3.read(1).unwrap().is_none(),
        "retired epoch 1 reference must not remain pinned by epoch 2"
    );
    let read_e2 = p3
        .read(2)
        .unwrap()
        .expect("epoch 2 reference must survive sibling cross-epoch and same-epoch reads");
    assert_eq!(read_e2.identity, identity_e2);
    assert_eq!(read_e2.calibration, calibration);
    assert_eq!(read_e2.outputs.steps[0].logits, suite.steps[0].logits);
}

#[test]
fn needs_forced_rerun_skips_second_pass_only_when_feeding_steps_match() {
    use super::replay::SuiteOutputs;
    use super::worker::needs_forced_rerun;

    let batch = sample_multi_row_batch(7, 2);
    let shape = test_shape(4);
    let plan = CalibratedPlan::build(&batch, &shape, 4).unwrap().full;
    assert!(plan.scored_step_count() >= 2);

    let make_suite = |token: u32, flip_step: Option<usize>| -> SuiteOutputs {
        let steps = plan
            .steps
            .iter()
            .enumerate()
            .map(|(index, step)| {
                let rows = plan.buckets[step.bucket].logits() as usize;
                let chosen = vec![
                    if flip_step == Some(index) {
                        token + 1
                    } else {
                        token
                    };
                    rows
                ];
                StepOutputs {
                    rows,
                    chosen,
                    logits: Vec::new(),
                    futures: Vec::new(),
                    lengths: Vec::new(),
                    scored: step.scored,
                    places: Vec::new(),
                    inputs: Vec::new(),
                }
            })
            .collect();
        SuiteOutputs { steps }
    };

    let first_scored = plan.steps.iter().position(|step| step.scored).unwrap();
    let last_scored = plan.steps.iter().rposition(|step| step.scored).unwrap();
    assert!(first_scored < last_scored);

    let pred = make_suite(5, None);
    let identical = make_suite(5, None);
    let final_step_diff = make_suite(5, Some(last_scored));
    let feeding_step_diff = make_suite(5, Some(first_scored));

    assert!(!needs_forced_rerun(&plan, &pred, &identical));
    assert!(!needs_forced_rerun(&plan, &pred, &final_step_diff));
    assert!(needs_forced_rerun(&plan, &pred, &feeding_step_diff));
}

#[test]
fn parallel_gate_tally_and_agreement_match_sequential_on_large_vocab() {
    use super::numeric_gate::{GateTally, agreement, relative_diff};
    use super::replay::SuiteOutputs;

    let batch = sample_multi_row_batch(19, 4);
    let vocab = 20_000_usize;
    let mut shape = test_shape(4);
    shape.vocabulary = vocab as u32;
    let plan = CalibratedPlan::build(&batch, &shape, 4).unwrap().full;

    // Build a suite with >= 65_536 total logit elements across multiple scored rows so both
    // `GateTally::of_refs` and `agreement` exercise their multi-threaded evaluation paths,
    // including an identical-row fast path on step 0 and perturbed logits on later steps.
    let make_suite = |delta: f32| -> SuiteOutputs {
        let mut scored_idx = 0_usize;
        let steps = plan
            .steps
            .iter()
            .map(|step| {
                let rows = plan.buckets[step.bucket].logits() as usize;
                if !step.scored {
                    return StepOutputs {
                        rows,
                        chosen: vec![0; rows],
                        logits: Vec::new(),
                        futures: Vec::new(),
                        lengths: Vec::new(),
                        scored: false,
                        places: Vec::new(),
                        inputs: Vec::new(),
                    };
                }
                let mut logits = Vec::with_capacity(rows * vocab);
                let mut chosen = Vec::with_capacity(rows);
                for row in 0..rows {
                    let peak = (row * 13 + scored_idx * 7) % vocab;
                    for col in 0..vocab {
                        let base = if col == peak {
                            8.0_f32
                        } else if col == (peak + 1) % vocab {
                            7.2_f32
                        } else {
                            ((col % 17) as f32) * 0.05 - 1.0
                        };
                        let perturb = if scored_idx == 0 && row == 0 {
                            0.0
                        } else if col == (peak + 1) % vocab {
                            delta
                        } else {
                            0.0
                        };
                        logits.push(base + perturb);
                    }
                    chosen.push(peak as u32);
                }
                scored_idx += 1;
                StepOutputs {
                    rows,
                    chosen,
                    logits,
                    futures: Vec::new(),
                    lengths: Vec::new(),
                    scored: true,
                    places: Vec::new(),
                    inputs: Vec::new(),
                }
            })
            .collect();
        SuiteOutputs { steps }
    };

    let reference = make_suite(0.0);
    let candidate = make_suite(0.35);
    let tally = GateTally::of_refs(&plan, &[Some(&reference)], &[Some(&candidate)]);

    let mut expected_js = Vec::new();
    let mut expected_l1 = Vec::new();
    let mut expected_l_inf = 0.0_f64;
    let mut expected_flips = 0_usize;
    for (step, (kept, next)) in plan
        .steps
        .iter()
        .zip(reference.steps.iter().zip(&candidate.steps))
    {
        if !step.scored {
            continue;
        }
        for (kept_row, next_row) in kept
            .logits
            .chunks_exact(vocab)
            .zip(next.logits.chunks_exact(vocab))
        {
            expected_l_inf = expected_l_inf.max(relative_diff(kept_row, next_row));
            let cmp = row_jsd(kept_row, next_row).unwrap();
            expected_js.push(cmp.js);
            expected_l1.push(cmp.l1);
            expected_flips += usize::from(cmp.flipped);
        }
    }

    assert_eq!(tally.js.len(), expected_js.len());
    assert!(tally.js.len() * vocab >= 65_536);
    assert_eq!(tally.js[0], 0.0);
    assert_eq!(tally.flips, expected_flips);
    assert!((tally.l_inf - expected_l_inf).abs() < 1e-12);
    for (got, exp) in tally.js.iter().zip(&expected_js) {
        assert!((got - exp).abs() < 1e-12);
    }
    for (got, exp) in tally.l1.iter().zip(&expected_l1) {
        assert!((got - exp).abs() < 1e-12);
    }

    let (chosen, top) = agreement(std::iter::once(&reference));
    assert_eq!(chosen.len(), expected_js.len());
    assert_eq!(top.len(), expected_js.len());
    for (tok, row_top) in chosen.iter().zip(&top) {
        assert_eq!(row_top[0], *tok);
    }
}

#[test]
fn lazy_b2_skips_only_on_exact_zero_match_and_runs_full_calibration_on_divergence() {
    let shape = test_shape(4);
    let batch = sample_multi_row_batch(70, 4);
    let plan = CalibratedPlan::build(&batch, &shape, 16).unwrap();

    // 1. Exact bitwise match (`d_max == 0.0 && d_mean == 0.0 && flips == 0` with clean PoisonPool)
    //    provably satisfies `0 <= tolerance * max(eps_nat, 1e-4)` and skips `B/2` self-calibration.
    let mut golden = SimulatedModel::new(16);
    golden.batch_jitter = 0.03;
    let mut identical = golden.clone();
    let (metrics, verdict, ran) = drive_candidate_verification(
        &mut golden,
        &mut identical,
        &plan,
        DEFAULT_SANITIZER_TOLERANCE,
    )
    .unwrap();
    assert!(!ran, "exact zero match must skip redundant B/2 passes");
    assert_eq!(verdict, Verdict::Admitted);
    assert_eq!(metrics.d_max, 0.0);
    assert_eq!(metrics.d_mean, 0.0);
    assert_eq!(metrics.flips, 0);
    assert_eq!(metrics.poison_tampered_bytes, 0);

    // 2. Identical logits WITH bystander PoisonPool tampering must still fail the hard gate.
    let mut golden_oob = SimulatedModel::new(16);
    golden_oob.batch_jitter = 0.03;
    let mut oob = golden_oob.clone();
    oob.oob_tamper = true;
    let (metrics, verdict, _) = drive_candidate_verification(
        &mut golden_oob,
        &mut oob,
        &plan,
        DEFAULT_SANITIZER_TOLERANCE,
    )
    .unwrap();
    assert!(
        matches!(verdict, Verdict::Refused(_)),
        "PoisonPool tampering must be refused even when logits match bitwise"
    );
    assert!(metrics.poison_tampered_bytes >= 2);

    // 3. Non-zero divergence triggers full `B/2` self-calibration and enforces exact `tolerance = 2.0`:
    //    within `2 * eps_nat` is admitted, above `2 * eps_nat` is refused.
    let mut golden_ok = SimulatedModel::new(16);
    golden_ok.batch_jitter = 0.08;
    let mut benign = golden_ok.clone();
    benign.drift_logit = 0.05;
    let (metrics_ok, verdict_ok, ran_ok) = drive_candidate_verification(
        &mut golden_ok,
        &mut benign,
        &plan,
        DEFAULT_SANITIZER_TOLERANCE,
    )
    .unwrap();
    assert!(ran_ok, "non-zero d_max must trigger full B/2 calibration");
    assert!(metrics_ok.d_max > 0.0);
    assert!(metrics_ok.eps_nat_max > 0.0);
    assert_eq!(verdict_ok, Verdict::Admitted);

    let mut golden_bad = SimulatedModel::new(16);
    golden_bad.batch_jitter = 0.02;
    let mut broken = golden_bad.clone();
    broken.drift_logit = 0.60;
    let (metrics_bad, verdict_bad, ran_bad) = drive_candidate_verification(
        &mut golden_bad,
        &mut broken,
        &plan,
        DEFAULT_SANITIZER_TOLERANCE,
    )
    .unwrap();
    assert!(ran_bad, "diverging candidate must run full B/2 calibration");
    assert!(metrics_bad.d_max > metrics_bad.max_bound);
    assert!(matches!(verdict_bad, Verdict::Refused(_)));
}

#[test]
fn pre_resolved_toolchain_roundtrip_rebuilds_exact_identities() {
    let original: builder::Toolchain = serde_json::from_value(serde_json::json!({
        "interpreter": "/opt/hlse/.venv/bin/python",
        "driver": "driver-digest",
        "drivers": {
            "triton": "triton-driver",
            "cuda": "cuda-driver"
        },
        "kernels": { "missing": "none" },
        "distributions": { "triton": "3.2.0" },
        "triton": { "available": "3.2.0" },
        "cute_dsl": { "missing": "none" },
        "cuda": { "missing": "none" },
        "cudnn": { "missing": "none" },
        "host_compiler": { "missing": "none" },
        "installed": "installed-digest"
    }))
    .unwrap();
    assert!(!original.identity().is_empty());

    let encoded = service::msgpack::encode(&original).unwrap();
    let decoded: builder::Toolchain = service::msgpack::decode(&encoded).unwrap();
    assert!(
        !decoded.identity().is_empty(),
        "identities are recomputed automatically upon deserialization"
    );
    assert_eq!(decoded.identities(), original.identities());
}

#[test]
fn select_fitting_batch_trims_long_prefix_before_halving_row_count() {
    let shape = ReplayShape {
        max_model_len: 2048,
        prefill: std::borrow::Cow::Borrowed("prefill"),
        decode: std::borrow::Cow::Borrowed("decode"),
        decode_rows: 8,
        drafts: 3,
        max_prefill_chunk: 512,
        vocabulary: 32,
        expert_union: false,
        serving_buckets: Vec::new(),
    };

    let make_long_decode_row = |req_id: u64, prefix_len: usize| -> ReplayRow {
        let prefix: Vec<u32> = (0..prefix_len)
            .map(|pos| ((pos as u32 + req_id as u32) % 30) + 1)
            .collect();
        let step: Vec<u32> = (prefix_len..prefix_len + 4)
            .map(|pos| ((pos as u32 + req_id as u32) % 30) + 1)
            .collect();
        let followup: Vec<u32> = (prefix_len + 4..prefix_len + 8)
            .map(|pos| ((pos as u32 + req_id as u32) % 30) + 1)
            .collect();
        sample_row(req_id, &prefix, &step, &followup, ReplayKind::Decode)
    };

    // A 4-row x 507-token batch whose verbatim tokens exceed the replay token budget, while
    // 4 rows x 256 prefix tokens fit within it exactly.
    let long_batch = ReplayBatch {
        seq: 66310,
        rows: (1..=4).map(|id| make_long_decode_row(id, 507)).collect(),
    };
    assert_eq!(shrink_prefix_caps(507, 64), vec![256, 128, 64]);
    assert!(shrink_prefix_caps(64, 64).is_empty());
    let trimmed_4x256 = ReplayBatch {
        seq: long_batch.seq,
        rows: long_batch
            .rows
            .iter()
            .map(|row| trim_row_to_cap(row, 256))
            .collect(),
    };
    let tokens_4x256 = trimmed_4x256.total_tokens();
    assert!(long_batch.total_tokens() > tokens_4x256);
    let limits = |max_replay_tokens: usize, prefer_verbatim: bool| BatchLimits {
        max_replay_tokens,
        prefer_verbatim,
    };

    // 1. When 4x507 fits verbatim, the batch's rows are returned untouched.
    let verbatim = select_fitting_batch(
        std::slice::from_ref(&long_batch),
        &shape,
        64,
        limits(8192, false),
    )
    .expect("verbatim 4x507 must fit");
    assert_eq!(
        rows_by_request(&verbatim.rows),
        rows_by_request(&long_batch.rows)
    );

    // 2. Under a token budget of 4x256, `select_fitting_batch` with `prefer_verbatim = false`
    //    preserves all 4 rows (`B = 4 -> B/2 = 2`) by trimming contiguous real tokens instead of
    //    degrading `B` to 2.
    let preserved_b4 = select_fitting_batch(
        std::slice::from_ref(&long_batch),
        &shape,
        64,
        limits(tokens_4x256, false),
    )
    .expect("prefix-trimmed 4-row batch must fit");
    assert_eq!(preserved_b4.rows.len(), 4);
    for trimmed in &preserved_b4.rows {
        let orig = long_batch
            .rows
            .iter()
            .find(|row| row.request_id == trimmed.request_id)
            .expect("a trimmed row of the batch");
        assert_eq!(trimmed.prefix_tokens.len(), 256);
        assert_eq!(trimmed.step_tokens, orig.step_tokens);
        assert_eq!(trimmed.followup_tokens, orig.followup_tokens);
        // Verify contiguous trailing real token stream ending at the captured step + follow-up.
        let orig_stream: Vec<u32> = orig
            .prefix_tokens
            .iter()
            .chain(&orig.step_tokens)
            .chain(&orig.followup_tokens)
            .copied()
            .collect();
        let trimmed_stream: Vec<u32> = trimmed
            .prefix_tokens
            .iter()
            .chain(&trimmed.step_tokens)
            .chain(&trimmed.followup_tokens)
            .copied()
            .collect();
        let tail_start = orig_stream.len() - trimmed_stream.len();
        assert_eq!(trimmed_stream.as_slice(), &orig_stream[tail_start..]);
    }

    // 2b. Under the exact same budget with `prefer_verbatim = true` (cross-epoch succession
    //     comparing against a predecessor's published `GoldenRef`), a verbatim row prefix would
    //     beat trimming, but a prefix of fewer than four real rows is still replayed in four
    //     placed rows: two verbatim rows placed twice take as many tokens as all four, which the
    //     budget does not hold. The succession therefore takes the four trimmed rows, as the first
    //     calibration does. The successor selects from the batch its predecessor published, which
    //     a plan lays out in the canonical order of its rows.
    let published = CalibratedPlan::build(&long_batch, &shape, 64)
        .unwrap()
        .batch;
    let succession = select_fitting_batch(
        std::slice::from_ref(&published),
        &shape,
        64,
        limits(tokens_4x256, true),
    )
    .expect("the trimmed four rows fit the succession budget");
    assert_eq!(succession.rows.len(), 4);
    assert!(
        succession
            .rows
            .iter()
            .all(|row| row.prefix_tokens.len() == 256),
        "no verbatim prefix fits once placed at the design width, so the rows are trimmed"
    );

    // Every bucket required by the trimmed 4-row plan must be covered by `candidate_buckets`.
    let (profiled, max_slots) =
        candidate_buckets(std::slice::from_ref(&long_batch), &shape, 64).unwrap();
    let trimmed_plan = CalibratedPlan::build(&preserved_b4, &shape, 64).unwrap();
    assert!(trimmed_plan.full.slots <= max_slots);
    for bucket in &trimmed_plan.all_buckets {
        assert!(
            profiled.contains(bucket),
            "candidate_buckets missed trimmed bucket {bucket:?}"
        );
    }

    // 3. Multi-batch tie at equal `k = 4`: verbatim batch beats a trimmed batch.
    let short_verbatim = ReplayBatch {
        seq: 66311,
        rows: (1..=4).map(|id| make_long_decode_row(id, 200)).collect(),
    };
    assert!(short_verbatim.total_tokens() <= tokens_4x256);
    let prefer_verbatim = select_fitting_batch(
        &[long_batch, short_verbatim.clone()],
        &shape,
        64,
        limits(tokens_4x256, false),
    )
    .expect("verbatim 4-row batch must fit");
    assert_eq!(prefer_verbatim.seq, short_verbatim.seq);
    assert_eq!(
        rows_by_request(&prefer_verbatim.rows),
        rows_by_request(&short_verbatim.rows)
    );

    // 4. Prefill rows keep their contiguous trailing window (preserving the prompt's trailing
    // question and chat turn boundary) and verbatim follow-up tokens.
    let prefill_row = sample_row(
        99,
        &(1..=100).map(|t| (t % 30) + 1).collect::<Vec<_>>(),
        &(101..=300).map(|t| (t % 30) + 1).collect::<Vec<_>>(),
        &[7, 8, 9, 10],
        ReplayKind::Prefill,
    );
    let trimmed_prefill = trim_row_to_cap(&prefill_row, 128);
    assert!(trimmed_prefill.prefix_tokens.is_empty());
    assert_eq!(trimmed_prefill.step_tokens.len(), 128);
    assert_eq!(
        trimmed_prefill.step_tokens.as_slice(),
        &prefill_row.step_tokens[prefill_row.step_tokens.len() - 128..]
    );
    assert_eq!(trimmed_prefill.followup_tokens, vec![7, 8, 9, 10]);

    // When `cap` spans across `prefix_tokens` into `step_tokens`, the trailing slice joins both
    // contiguously without discontinuity.
    let spanning = trim_row_to_cap(&prefill_row, 250);
    assert!(spanning.prefix_tokens.is_empty());
    assert_eq!(spanning.step_tokens.len(), 250);
    assert_eq!(
        &spanning.step_tokens[..50],
        &prefill_row.prefix_tokens[50..]
    );
    assert_eq!(
        &spanning.step_tokens[50..],
        prefill_row.step_tokens.as_slice()
    );
    assert_eq!(spanning.followup_tokens, vec![7, 8, 9, 10]);
}

#[test]
fn publish_calibration_never_emits_zero_baseline_and_reuses_existing_calibrated_reference() {
    use super::numeric_gate::CalibrationBaseline;

    let shape = test_shape(4);
    let batch = sample_multi_row_batch(81, 4);
    let plan = CalibratedPlan::build(&batch, &shape, 16).unwrap();

    let mut golden = SimulatedModel::new(16);
    golden.batch_jitter = 0.05;
    let golden_full = super::worker::run_replay_steps(&mut golden, &plan.full, None).unwrap();

    // 1. Regression for Defect H-1 (`Uncompared` rebuild / `PublishReference` / Gen 0 `exact_zero`
    //    with no prior calibrated publication): must run `B/2` self-calibration before publishing
    //    so `HSB1` never records `rows == 0` (`eps_nat_max = 0.0, eps_nat_mean = 0.0`).
    let (calibrated, ran) = drive_publish_calibration(
        &mut golden,
        golden_full.as_ref(),
        &plan,
        CalibrationBaseline::default(),
        None,
    )
    .unwrap();
    assert!(
        ran,
        "uncalibrated publish must execute B/2 self-calibration"
    );
    assert!(calibrated.rows > 0);
    assert!(calibrated.eps_nat_max > 0.0 && calibrated.eps_nat_max.is_finite());
    assert!(calibrated.eps_nat_mean > 0.0 && calibrated.eps_nat_mean.is_finite());

    // 2. When an in-session baseline or matching published epoch baseline already has `rows > 0`,
    //    reuse it without running redundant `B/2` passes.
    let (reused_in_session, ran_in_session) =
        drive_publish_calibration(&mut golden, golden_full.as_ref(), &plan, calibrated, None)
            .unwrap();
    assert!(!ran_in_session);
    assert_eq!(reused_in_session, calibrated);

    let (reused_published, ran_published) = drive_publish_calibration(
        &mut golden,
        golden_full.as_ref(),
        &plan,
        CalibrationBaseline::default(),
        Some(calibrated),
    )
    .unwrap();
    assert!(!ran_published);
    assert_eq!(reused_published, calibrated);

    // 3. Merging predecessor and target calibrations preserves the conservative `max` baseline
    //    across layouts without relaxing `tolerance = 2.0`, and real corruption stays refused.
    let pred = CalibrationBaseline {
        eps_nat_max: 0.026,
        eps_nat_mean: 0.0024,
        rows: 272,
        non_finite_rows: 0,
        ..CalibrationBaseline::default()
    };
    let target = CalibrationBaseline {
        eps_nat_max: 0.017,
        eps_nat_mean: 0.0012,
        rows: 136,
        non_finite_rows: 0,
        ..CalibrationBaseline::default()
    };
    let merged = merge_calibration_baselines([pred, target]);
    assert_eq!(merged.eps_nat_max, 0.026);
    assert_eq!(merged.eps_nat_mean, 0.0024);
    assert_eq!(merged.rows, 272);

    let make_metrics = |d_max: f64, d_mean: f64, cal: CalibrationBaseline| -> GateMetrics {
        GateMetrics {
            d_max,
            d_mean,
            eps_nat_max: cal.eps_nat_max,
            eps_nat_mean: cal.eps_nat_mean,
            calibration_requests: cal.requests,
            calibration_placements: cal.placements,
            max_bound: (DEFAULT_SANITIZER_TOLERANCE * cal.eps_nat_max.max(EPS_MIN_NATS))
                .min(CATASTROPHIC_JS_CAP),
            mean_bound: (DEFAULT_SANITIZER_TOLERANCE * cal.eps_nat_mean.max(EPS_MIN_NATS))
                .min(CATASTROPHIC_JS_CAP),
            l_inf: 0.0,
            l1_mean: 0.0,
            rows: cal.rows,
            expected_rows: cal.rows,
            flips: 0,
            draft_mismatches: 0,
            diverged_rows: 0,
            non_finite_rows: 0,
            poison_tampered_bytes: 0,
            poison_tampering: None,
            worst_step: None,
            ..GateMetrics::default()
        }
    };

    let ok_cross_layout = make_metrics(0.019, 0.0030, merged);
    assert_eq!(
        evaluate_gate(&ok_cross_layout, DEFAULT_SANITIZER_TOLERANCE),
        Verdict::Admitted
    );

    let broken_candidate = make_metrics(0.080, 0.0100, merged);
    assert!(matches!(
        evaluate_gate(&broken_candidate, DEFAULT_SANITIZER_TOLERANCE),
        Verdict::Refused(_)
    ));
}

#[test]
fn multi_row_calibration_halves_bisect_rows_two_ways_and_split_prefill_chunks() {
    use super::replay::{SuiteOutputs, candidate_buckets};

    // 8-row Decode batch whose prefixes exceed one prefill chunk (mirroring `lossless_tensor2`
    // Gen 5 and `recurrent` Qwen3.6 `B = 8 <= 8`): an unsplit first half would duplicate `full`'s
    // first prefill chunk, and unsplit prefixes with `B <= 8` stay inside `m`-invariant
    // small-batch decode kernels. Both bisections with `T/2 + T/2` prefix splitting must keep
    // every half prefill distinct from `full` while preserving exact `reassemble` alignment.
    let lengths = [54_usize, 238, 119, 233, 24, 83, 229, 232];
    let rows: Vec<ReplayRow> = lengths
        .iter()
        .enumerate()
        .map(|(i, &len)| {
            let prefix: Vec<u32> = (0..len).map(|t| ((i * 3 + t) % 15 + 1) as u32).collect();
            sample_row(
                i as u64 + 1,
                &prefix,
                &[((i % 15) + 1) as u32],
                &[],
                ReplayKind::Decode,
            )
        })
        .collect();
    let batch = ReplayBatch { seq: 8529, rows };
    let shape = test_shape(16);
    let plan = CalibratedPlan::build(&batch, &shape, 64).expect("build 8-row decode plan");

    // Eight row indices take three bits: the lowest parts even rows from odd ones, the highest
    // the first four rows from the last four. The halves of the middle, odd bit run their rows
    // in descending order.
    assert_eq!(plan.bisections.len(), 3);
    let (interleaved, contiguous) = (&plan.bisections[0], &plan.bisections[2]);
    assert_eq!(interleaved.kind, BisectionKind::RowBit { bit: 0 });
    assert_eq!(plan.bisections[1].halves[0].active_slots, vec![6, 5, 2, 1]);
    assert_eq!(plan.bisections[1].halves[1].active_slots, vec![8, 7, 4, 3]);
    assert_eq!(interleaved.halves[0].active_slots, vec![1, 3, 5, 7]);
    assert_eq!(interleaved.halves[1].active_slots, vec![2, 4, 6, 8]);
    assert_eq!(contiguous.kind, BisectionKind::RowBit { bit: 2 });
    assert_eq!(contiguous.halves[0].active_slots, vec![1, 2, 3, 4]);
    assert_eq!(contiguous.halves[1].active_slots, vec![5, 6, 7, 8]);

    let full_first_prefill = &plan.full.steps[0].label;
    let every_half = plan
        .bisections
        .iter()
        .flat_map(|bisection| &bisection.halves);
    for (half_idx, half) in every_half.enumerate() {
        let half_prefills: Vec<&str> = half
            .steps
            .iter()
            .filter(|step| !half.buckets[step.bucket].is_decode())
            .map(|step| step.label.as_str())
            .collect();
        assert!(
            half_prefills.len() >= 2,
            "half {half_idx} must split real prefixes across >= 2 chunked-prefill steps, got {half_prefills:?}"
        );
        assert_ne!(
            half_prefills[0],
            full_first_prefill.as_str(),
            "half {half_idx} must not duplicate full's first 512-token prefill chunk"
        );
        assert_eq!(half.scored_step_count(), plan.full.scored_step_count());
    }

    // Verify `candidate_buckets` covers every bucket emitted by the halves of both bisections.
    let (all, max_slots) = candidate_buckets(std::slice::from_ref(&batch), &shape, 64).unwrap();
    assert_eq!(max_slots, 8);
    for bucket in &plan.all_buckets {
        assert!(
            all.contains(bucket),
            "candidate_buckets missing half-plan bucket {bucket:?}"
        );
    }

    // Verify `reassemble` reconstructs exact `0..8` row order across all scored steps of each
    // bisection.
    let vocab = 4_usize;
    for bisection in &plan.bisections {
        let fake_half_outputs: Vec<Option<SuiteOutputs>> = bisection
            .halves
            .iter()
            .map(|half| {
                let mut decode_ord = 0_usize;
                let steps = half
                    .steps
                    .iter()
                    .map(|step| {
                        if !step.scored {
                            return StepOutputs::default();
                        }
                        let ord = decode_ord;
                        decode_ord += 1;
                        let mut logits = Vec::with_capacity(step.logical_rows.len() * vocab);
                        let mut chosen = Vec::with_capacity(step.logical_rows.len());
                        for &row in &step.logical_rows {
                            let tag = (ord * 100 + row) as f32;
                            logits.extend_from_slice(&[tag, tag + 1.0, tag + 2.0, tag + 3.0]);
                            chosen.push((ord * 100 + row) as u32);
                        }
                        StepOutputs {
                            rows: step.logical_rows.len(),
                            chosen,
                            logits,
                            futures: Vec::new(),
                            lengths: Vec::new(),
                            scored: true,
                            places: Vec::new(),
                            inputs: Vec::new(),
                        }
                    })
                    .collect();
                Some(SuiteOutputs { steps })
            })
            .collect();
        let reassembled = plan
            .reassemble(bisection, &fake_half_outputs)
            .expect("reassemble the bisection's halves");
        let mut decode_ord = 0_usize;
        for (step, out) in plan.full.steps.iter().zip(&reassembled.steps) {
            if !step.scored {
                continue;
            }
            let expected_chosen: Vec<u32> = (0..8).map(|r| (decode_ord * 100 + r) as u32).collect();
            assert_eq!(out.chosen, expected_chosen, "{:?}", bisection.kind);
            decode_ord += 1;
        }
    }

    // Also verify multi-row `Prefill`-kind batches split `step_tokens` at `T/2` into unscored +
    // scored passes and reassemble every row in exact `0..B` order.
    let prefill_batch = ReplayBatch {
        seq: 277,
        rows: (0..6)
            .map(|i| {
                let toks: Vec<u32> = (0..16).map(|t| ((i * 3 + t) % 15 + 1) as u32).collect();
                sample_row(i as u64 + 1, &[], &toks, &[], ReplayKind::Prefill)
            })
            .collect(),
    };
    let prefill_plan =
        CalibratedPlan::build(&prefill_batch, &shape, 64).expect("build 6-row prefill plan");
    let every_prefill_half = prefill_plan
        .bisections
        .iter()
        .flat_map(|bisection| &bisection.halves);
    for (half_idx, half) in every_prefill_half.enumerate() {
        let unscored_prefills = half
            .steps
            .iter()
            .filter(|s| !half.buckets[s.bucket].is_decode() && !s.scored)
            .count();
        let scored_prefills = half
            .steps
            .iter()
            .filter(|s| !half.buckets[s.bucket].is_decode() && s.scored)
            .count();
        assert!(
            unscored_prefills >= 1 && scored_prefills >= 1,
            "prefill half {half_idx} must emit unscored leading half + scored trailing half"
        );
    }
}

#[test]
fn project_published_row_prefix_matches_narrowed_subset_and_detects_fault() {
    use super::numeric_gate::{CalibrationBaseline, GateTally, Verdict, evaluate_gate};
    use super::replay::{ReplayPlan, SuiteOutputs, is_verbatim_row_prefix};
    use super::worker::project_published_row_prefix;

    // Mirror `TP4 (4 rows) -> TP2 (2 rows)` where the successor's replay shapes keep verbatim
    // rows `0..2`: verify both non-speculative Decode and speculative (`width = 4`)
    // Prefill+Verify plans.
    for speculate in [false, true] {
        let mut shape = test_shape(16);
        if speculate {
            shape.decode = std::borrow::Cow::Borrowed("verify");
            shape.drafts = 3;
        }
        let page = 16_u32;
        let vocab = 6_usize;

        let full_batch = ReplayBatch {
            seq: 67_753,
            rows: (0..4_usize)
                .map(|i| {
                    let toks: Vec<u32> = (0..64).map(|t| ((i * 5 + t) % 15 + 1) as u32).collect();
                    if speculate {
                        sample_row(i as u64 + 1, &[], &toks, &[1, 2, 3, 4], ReplayKind::Prefill)
                    } else {
                        sample_row(
                            i as u64 + 1,
                            &toks,
                            &[((i % 15) + 1) as u32],
                            &[2, 3, 4, 5],
                            ReplayKind::Decode,
                        )
                    }
                })
                .collect(),
        };
        let narrowed_batch = ReplayBatch {
            seq: full_batch.seq,
            rows: full_batch.rows[..2].to_vec(),
        };
        assert!(is_verbatim_row_prefix(&narrowed_batch, &full_batch));
        assert!(!is_verbatim_row_prefix(&full_batch, &full_batch));

        let mut mutated = narrowed_batch.clone();
        mutated.rows[1].step_tokens[0] ^= 1;
        assert!(!is_verbatim_row_prefix(&mutated, &full_batch));

        let pred_indices: Vec<usize> = (0..full_batch.rows.len()).collect();
        let pred_plan =
            ReplayPlan::build_subset(&full_batch.rows, &pred_indices, &shape, page, false)
                .expect("build predecessor plan");
        let target_indices: Vec<usize> = (0..narrowed_batch.rows.len()).collect();
        let target_plan =
            ReplayPlan::build_subset(&narrowed_batch.rows, &target_indices, &shape, page, false)
                .expect("build target plan");

        let synth_outputs = |plan: &ReplayPlan, fault_row: Option<usize>| -> SuiteOutputs {
            let mut decode_ord = 0_usize;
            let steps = plan
                .steps
                .iter()
                .map(|step| {
                    if !step.scored {
                        return StepOutputs::default();
                    }
                    let is_decode = plan.buckets[step.bucket].is_decode();
                    let ord = if is_decode {
                        decode_ord += 1;
                        decode_ord
                    } else {
                        0
                    };
                    let mut chosen = Vec::with_capacity(step.logical_rows.len());
                    let mut logits = Vec::with_capacity(step.logical_rows.len() * vocab);
                    let mut per_row_pos = std::collections::BTreeMap::<usize, usize>::new();
                    for &full_row in &step.logical_rows {
                        let pos = per_row_pos.entry(full_row).or_default();
                        let p = *pos;
                        *pos += 1;
                        let peak = (ord + full_row + p) % vocab;
                        let mut row_logits = vec![-2.0_f32; vocab];
                        row_logits[peak] = 6.0;
                        if fault_row == Some(full_row) && ord == 2 && p == 0 {
                            row_logits[peak] = -6.0;
                            row_logits[(peak + 1) % vocab] = 6.0;
                        }
                        logits.extend_from_slice(&row_logits);
                        chosen.push(peak as u32);
                    }
                    let (futures, lengths) = if speculate {
                        let futs = step
                            .columns
                            .slots
                            .iter()
                            .map(|&slot| {
                                let r = plan.slot_to_full_row[(slot as usize) - 1];
                                vec![(r + ord + 1) as u32, (r + ord + 2) as u32]
                            })
                            .collect();
                        let lens = step
                            .columns
                            .slots
                            .iter()
                            .map(|&slot| {
                                let r = plan.slot_to_full_row[(slot as usize) - 1];
                                ((r % 3) + 1) as u32
                            })
                            .collect();
                        (futs, lens)
                    } else {
                        (Vec::new(), Vec::new())
                    };
                    StepOutputs {
                        rows: chosen.len(),
                        chosen,
                        logits,
                        futures,
                        lengths,
                        scored: true,
                        places: Vec::new(),
                        inputs: Vec::new(),
                    }
                })
                .collect();
            SuiteOutputs { steps }
        };

        let pred_out = synth_outputs(&pred_plan, None);
        let projected =
            project_published_row_prefix(&full_batch, &pred_out, &target_plan, &shape, page)
                .expect("project predecessor outputs onto verbatim row prefix");
        let target_clean = synth_outputs(&target_plan, None);

        // Clean target matches projected predecessor bit-for-bit across all scored steps.
        let clean_tally =
            GateTally::of_refs(&target_plan, &[Some(&projected)], &[Some(&target_clean)]);
        let cal = CalibrationBaseline {
            eps_nat_max: 0.005,
            eps_nat_mean: 0.0005,
            rows: 40,
            non_finite_rows: 0,
            ..CalibrationBaseline::default()
        };
        let clean_metrics = clean_tally.into_metrics(cal, 2.0);
        assert_eq!(clean_metrics.d_max, 0.0);
        assert_eq!(clean_metrics.d_mean, 0.0);
        assert_eq!(clean_metrics.flips, 0);
        assert!(clean_metrics.rows > 0);
        assert_eq!(evaluate_gate(&clean_metrics, 2.0), Verdict::Admitted);
        if speculate {
            for (proj_step, tgt_step) in projected.steps.iter().zip(&target_clean.steps) {
                if proj_step.scored {
                    assert_eq!(proj_step.futures, tgt_step.futures);
                    assert_eq!(proj_step.lengths, tgt_step.lengths);
                }
            }
        }

        // Fault injected in retained row 1 is cleanly refused by `evaluate_gate` (`tolerance=2.0`).
        let target_fault = synth_outputs(&target_plan, Some(1));
        let fault_tally =
            GateTally::of_refs(&target_plan, &[Some(&projected)], &[Some(&target_fault)]);
        let fault_metrics = fault_tally.into_metrics(cal, 2.0);
        assert!(matches!(
            evaluate_gate(&fault_metrics, 2.0),
            Verdict::Refused(_)
        ));
        assert!(fault_metrics.d_max > 0.25);

        // Truncated/mismatched predecessor outputs are rejected (`None`) instead of mis-indexing.
        let mut bad_pred = pred_out.clone();
        bad_pred.steps.pop();
        assert!(
            project_published_row_prefix(&full_batch, &bad_pred, &target_plan, &shape, page)
                .is_none()
        );
    }
}

#[test]
fn expert_union_replay_plan_and_candidate_buckets_stamp_exact_per_step_capacity() {
    let union_shape = ReplayShape {
        max_model_len: 2048,
        prefill: std::borrow::Cow::Borrowed("prefill"),
        decode: std::borrow::Cow::Borrowed("verify"),
        decode_rows: 8,
        drafts: 3,
        max_prefill_chunk: 512,
        vocabulary: 32,
        expert_union: true,
        serving_buckets: Vec::new(),
    };
    let batch = ReplayBatch {
        seq: 700,
        rows: (0..4)
            .map(|row| {
                let prefix: Vec<u32> = (0..48).map(|t| ((row + t) % 15 + 1) as u32).collect();
                let step: Vec<u32> = (48..52).map(|t| ((row + t) % 15 + 1) as u32).collect();
                let followup: Vec<u32> = (52..68).map(|t| ((row + t) % 15 + 1) as u32).collect();
                sample_row(
                    row as u64 + 1,
                    &prefix,
                    &step,
                    &followup,
                    ReplayKind::Decode,
                )
            })
            .collect(),
    };

    let (candidates, _) =
        candidate_buckets(std::slice::from_ref(&batch), &union_shape, 16).unwrap();
    let plan = CalibratedPlan::build(&batch, &union_shape, 16).unwrap();

    // Every replay bucket across `full`, the halves of every bisection, `all_buckets`, and
    // `candidate_buckets` must carry its exact per-step exchange capacity (`tokens.max(1)`) and
    // resolve identically in `candidate_buckets` (matching `ModelRunner::forward_step`'s exact
    // 4-tuple lookup).
    let half_buckets = plan
        .bisections
        .iter()
        .flat_map(|bisection| &bisection.halves)
        .flat_map(|half| half.buckets.iter());
    for bucket in plan
        .all_buckets
        .iter()
        .chain(plan.full.buckets.iter())
        .chain(half_buckets)
    {
        assert_eq!(
            bucket.capacity,
            bucket.tokens.max(1),
            "DEP replay bucket {bucket} must carry exact per-step exchange capacity"
        );
        assert!(
            candidates.contains(bucket),
            "DEP replay bucket {bucket} missing from pre-profiled candidate_buckets"
        );
    }
    assert!(
        plan.full.buckets.iter().any(|bucket| !bucket.is_decode()
            && bucket.rows == 4
            && bucket.tokens == 192
            && bucket.capacity == 192),
        "expected prefill_greedy/4 rows/192 tokens/192 expert rows in DEP plan: {:?}",
        plan.full.buckets
    );
    assert!(
        plan.full.buckets.iter().any(|bucket| bucket.is_decode()
            && bucket.rows == 4
            && bucket.tokens == 16
            && bucket.capacity == 16),
        "expected verify_greedy/4 rows/16 tokens/16 expert rows in DEP plan: {:?}",
        plan.full.buckets
    );

    // A single real prefill row of 48 tokens is placed four times to reach the design width, so
    // its prefill step is `prefill_greedy/4 rows/192 tokens`, stamped with its exact 192 expert
    // rows like every other step of an expert union (`capacity == 0` failed `forward_step`).
    let single_row = ReplayBatch {
        seq: 701,
        rows: vec![sample_row(
            1,
            &[],
            &(0..48).map(|t| (t % 15 + 1) as u32).collect::<Vec<u32>>(),
            &[1, 2, 3, 4],
            ReplayKind::Prefill,
        )],
    };
    let (single_candidates, _) =
        candidate_buckets(std::slice::from_ref(&single_row), &union_shape, 16).unwrap();
    let single_plan = CalibratedPlan::build(&single_row, &union_shape, 16).unwrap();
    let expected_prefill = crate::runner::buckets::Bucket::step(
        "prefill",
        crate::batch::StepMode::PREFILL_GREEDY,
        4,
        192,
    )
    .at_capacity(192);
    assert!(
        single_plan.full.buckets.contains(&expected_prefill),
        "expected {expected_prefill} in single-row DEP plan: {:?}",
        single_plan.full.buckets
    );
    assert!(
        single_candidates.contains(&expected_prefill),
        "expected {expected_prefill} in single-row DEP candidate_buckets: {:?}",
        single_candidates
    );

    // Non-union deployments (`TEP` / `TP`) continue to emit un-stamped (`capacity == 0`) buckets.
    let non_union_shape = ReplayShape {
        expert_union: false,
        ..union_shape
    };
    let non_union_plan = CalibratedPlan::build(&batch, &non_union_shape, 16).unwrap();
    assert!(
        non_union_plan
            .all_buckets
            .iter()
            .all(|bucket| bucket.capacity == 0),
        "non-union replay buckets must stay un-stamped: {:?}",
        non_union_plan.all_buckets
    );
}

#[test]
fn reassemble_preserves_speculative_lengths_and_filters_diverged_multi_row_slots() {
    use super::numeric_gate::GateTally;
    use super::replay::SuiteOutputs;

    let shape = ReplayShape {
        drafts: 2,
        ..test_shape(8)
    };
    let batch = sample_multi_row_batch(901, 4);
    let plan = CalibratedPlan::build(&batch, &shape, 16).expect("build 4-row speculative plan");
    assert!(plan.full.speculates());
    assert_eq!(plan.bisections.len(), 2);

    let vocab = 4_usize;
    let build_suite = |replay_plan: &ReplayPlan, is_half: bool| -> SuiteOutputs {
        let mut decode_ord = 0_usize;
        let steps = replay_plan
            .steps
            .iter()
            .map(|step| {
                if !step.scored {
                    return StepOutputs::default();
                }
                let ord = decode_ord;
                decode_ord += 1;

                let mut logits = Vec::with_capacity(step.logical_rows.len() * vocab);
                let mut chosen = Vec::with_capacity(step.logical_rows.len());
                for (pos, &full_row) in step.logical_rows.iter().enumerate() {
                    let row_logits = if is_half && full_row == 1 && ord >= 1 {
                        // Shifted-position logits after speculative accepted-length divergence on
                        // row 1 (slot 2) at step 0; must be filtered out by `GateTally`.
                        [0.0_f32, 0.0, 0.0, 12.0]
                    } else if is_half {
                        // Small benign FP perturbation on all non-diverged rows.
                        let shift = 0.02_f32 * ((pos % 3) as f32 + 1.0);
                        [8.0 - shift, 1.0 + shift, 0.5, 0.2]
                    } else {
                        [8.0_f32, 1.0, 0.5, 0.2]
                    };
                    logits.extend_from_slice(&row_logits);
                    chosen.push(if is_half && full_row == 1 && ord >= 1 {
                        3
                    } else {
                        0
                    });
                }

                let mut futures = Vec::with_capacity(step.columns.slots.len());
                let mut lengths = Vec::with_capacity(step.columns.slots.len());
                for &slot in &step.columns.slots {
                    let full_row = replay_plan.slot_full_row(slot).unwrap();
                    let base_len = 20_u32 + (ord as u32) * 3 + (full_row as u32);
                    // Slot 2 (`full_row == 1`) accepts 1 fewer draft token in `half_1` at step 0.
                    let accepted_len = if is_half && full_row == 1 {
                        base_len - 1
                    } else {
                        base_len
                    };
                    futures.push(vec![
                        full_row as u32,
                        (ord as u32) * 10 + full_row as u32 + 1,
                        (ord as u32) * 10 + full_row as u32 + 2,
                    ]);
                    lengths.push(accepted_len);
                }

                StepOutputs {
                    rows: step.logical_rows.len(),
                    chosen,
                    logits,
                    futures,
                    lengths,
                    scored: true,
                    places: Vec::new(),
                    inputs: Vec::new(),
                }
            })
            .collect();
        SuiteOutputs { steps }
    };

    let golden_full = build_suite(&plan.full, false);
    for bisection in &plan.bisections {
        let half_outputs: Vec<Option<SuiteOutputs>> = bisection
            .halves
            .iter()
            .map(|half| Some(build_suite(half, true)))
            .collect();
        let reassembled = plan
            .reassemble(bisection, &half_outputs)
            .expect("reassemble multi-row speculative halves");

        // Verify exact `step.columns.slots` ordering of `lengths` and `futures` on every scored
        // step.
        let mut decode_ord = 0_usize;
        for (step, out) in plan.full.steps.iter().zip(&reassembled.steps) {
            if !step.scored {
                continue;
            }
            let expected_lengths: Vec<u32> = (0..4_u32)
                .map(|r| {
                    let base = 20 + (decode_ord as u32) * 3 + r;
                    if r == 1 { base - 1 } else { base }
                })
                .collect();
            let expected_futures: Vec<Vec<u32>> = (0..4_u32)
                .map(|r| {
                    vec![
                        r,
                        (decode_ord as u32) * 10 + r + 1,
                        (decode_ord as u32) * 10 + r + 2,
                    ]
                })
                .collect();
            assert_eq!(out.lengths, expected_lengths, "{:?}", bisection.kind);
            assert_eq!(out.futures, expected_futures, "{:?}", bisection.kind);
            decode_ord += 1;
        }

        // `GateTally` must mark slot 2 (`full_row == 1`) diverged after step 0 and skip its
        // shifted follow-up logits on steps 1..=4, keeping `eps_nat_max` within the benign FP
        // perturbation.
        let tally = GateTally::of(&plan.full, &[Some(&golden_full)], &[Some(reassembled)]);
        assert_eq!(
            tally.diverged_rows,
            FOLLOWUP_DECODE_STEPS * shape.stride() as usize,
            "diverged slot must be excluded on all {FOLLOWUP_DECODE_STEPS} follow-up decode steps"
        );
        let cal = tally.into_calibration(1, 1, 1, 1);
        assert!(
            cal.eps_nat_max < 1e-3,
            "diverged slot's shifted logits leaked into multi-row eps_nat_max: {}",
            cal.eps_nat_max
        );
    }

    // Also verify prefill-kind multi-row halves preserve prefill `lengths` and `futures`.
    let prefill_batch = ReplayBatch {
        seq: 902,
        rows: (0..4_u64)
            .map(|i| {
                let toks: Vec<u32> = (0..12)
                    .map(|t| ((i as usize * 3 + t) % 15 + 1) as u32)
                    .collect();
                sample_row(i + 1, &[], &toks, &[], ReplayKind::Prefill)
            })
            .collect(),
    };
    let prefill_plan =
        CalibratedPlan::build(&prefill_batch, &shape, 16).expect("build 4-row prefill plan");
    for bisection in &prefill_plan.bisections {
        let prefill_halves: Vec<Option<SuiteOutputs>> = bisection
            .halves
            .iter()
            .map(|half| Some(build_suite(half, true)))
            .collect();
        let reassembled_prefill = prefill_plan
            .reassemble(bisection, &prefill_halves)
            .expect("reassemble multi-row prefill speculative halves");
        let first_scored = prefill_plan
            .full
            .steps
            .iter()
            .zip(&reassembled_prefill.steps)
            .find(|(s, _)| s.scored && !prefill_plan.full.buckets[s.bucket].is_decode())
            .map(|(_, o)| o)
            .expect("scored prefill step");
        assert_eq!(first_scored.lengths, vec![20, 20, 22, 23]);
        assert_eq!(first_scored.futures.len(), 4);
    }
}

#[test]
fn published_layout_distinguishes_expert_parallel_and_expert_union_topologies() {
    use std::num::NonZeroUsize;

    use proto::config::WorkerGroupConfig;

    let make_identity = |tp: usize, dp: usize, expert_parallel: bool| -> Identity {
        let mut cfg = testkit::serving::launch().engine_config;
        cfg.device.devices = (0..(tp * dp) as u32).collect();
        cfg.parallel.tensor_parallel_size = NonZeroUsize::new(tp).unwrap();
        cfg.parallel.data_parallel_size = NonZeroUsize::new(dp).unwrap();
        cfg.parallel.worker_groups =
            WorkerGroupConfig::shorthand("host-0", &cfg.device, tp, dp).unwrap();
        cfg.moe.expert_parallel = expert_parallel;
        Identity {
            checkpoint: "/models/qwen36".to_owned(),
            format: "auto:BF16".to_owned(),
            batch_digest: [7; 32],
            layout: super::published::layout(&cfg),
            weights_digest: [0; 32],
            config_digest: [0; 32],
            build_digest: [0; 32],
            kernel_digest: [0; 32],
            options_digest: [0; 32],
            speculative: None,
        }
    };

    let tp8 = make_identity(8, 1, false);
    let tep8 = make_identity(8, 1, true);
    let dp2_tp4 = make_identity(4, 2, false);
    let dp2_tep4 = make_identity(4, 2, true);
    let dp4 = make_identity(1, 4, false);
    let dep4 = make_identity(1, 4, true);
    let dep8 = make_identity(1, 8, true);

    // Identical topologies stay un-reordered (`None`).
    assert!(tp8.reordered(&tp8, 1).is_none());
    assert!(tep8.reordered(&tep8, 1).is_none());
    assert!(dp2_tep4.reordered(&dp2_tep4, 1).is_none());
    assert!(dep4.reordered(&dep4, 1).is_none());

    // Toggling `moe.expert_parallel` or changing expert-union width marks `reordered = Some(...)`.
    assert!(
        tep8.reordered(&tp8, 1).is_some(),
        "TP8 -> TEP8 must report cross-layout reduction order: tp8={}, tep8={}",
        tp8.layout,
        tep8.layout
    );
    assert!(
        dp2_tep4.reordered(&dp2_tp4, 1).is_some(),
        "DP2xTP4 -> DP2xTEP4 must report cross-layout reduction order: dp2_tp4={}, dp2_tep4={}",
        dp2_tp4.layout,
        dp2_tep4.layout
    );
    assert!(
        dep4.reordered(&dp4, 1).is_some(),
        "DP4 -> DEP4 must report cross-layout reduction order: dp4={}, dep4={}",
        dp4.layout,
        dep4.layout
    );
    assert!(
        dep8.reordered(&dep4, 1).is_some(),
        "DEP4 -> DEP8 must report cross-layout reduction order: dep4={}, dep8={}",
        dep4.layout,
        dep8.layout
    );
}

#[test]
fn isomorphic_fingerprints_skip_identical_updates_and_never_skip_divergent_or_zero_digests() {
    let mut entries_a = BTreeSet::new();
    entries_a.insert("launch:rmsnorm:k1".to_owned());
    entries_a.insert("module:abc".to_owned());
    let mut entries_b = entries_a.clone();
    entries_b.insert("module:def".to_owned());

    let k_a = kernel_digest_of(&entries_a);
    let k_b = kernel_digest_of(&entries_b);
    assert_ne!(k_a, [0; 32]);
    assert_ne!(k_a, k_b);
    assert_eq!(kernel_digest_of(&BTreeSet::new()), [0; 32]);

    // Bare unpopulated GraphOptions produce [0; 32] (never skip verification).
    let mut bare = default_graph_options();
    Arc::make_mut(&mut bare.builtins).digest.clear();
    Arc::make_mut(&mut bare.builtins).kernels.clear();
    bare.package = None;
    assert_eq!(options_digest_of(&bare), [0; 32]);

    // Populated builtins digest changes when code/drafting changes, ignores cuda_graph/max_logprobs.
    let mut gen0 = default_graph_options();
    Arc::make_mut(&mut gen0.builtins).digest = "a".repeat(64);
    gen0.max_logprobs = 4;
    let mut runtime_only = gen0.clone();
    runtime_only.max_logprobs = 16;
    assert_eq!(options_digest_of(&gen0), options_digest_of(&runtime_only));

    let mut kernel_edited = gen0.clone();
    Arc::make_mut(&mut kernel_edited.builtins)
        .kernels
        .entry("hlse".to_owned())
        .or_default()
        .insert("rmsnorm.cu".to_owned(), "b".repeat(64));
    assert_ne!(options_digest_of(&gen0), options_digest_of(&kernel_edited));

    let base = Identity {
        checkpoint: "/models/qwen36".to_owned(),
        format: "auto:BF16".to_owned(),
        batch_digest: [1; 32],
        layout: "tp4".to_owned(),
        weights_digest: [8; 32],
        config_digest: [9; 32],
        build_digest: [10; 32],
        kernel_digest: k_a,
        options_digest: options_digest_of(&gen0),
        speculative: None,
    };
    assert!(base.isomorphic_to(&base));
    assert!(!base.isomorphic_to(&Identity {
        layout: "tp8".to_owned(),
        ..base.clone()
    }));
    assert!(!base.isomorphic_to(&Identity {
        kernel_digest: k_b,
        ..base.clone()
    }));
    assert!(!base.isomorphic_to(&Identity {
        kernel_digest: [0; 32],
        ..base.clone()
    }));
    assert!(!base.isomorphic_to(&Identity {
        options_digest: [0; 32],
        ..base.clone()
    }));

    // End-to-end Tier 1 same-epoch isomorphic skip on `Sanitizer::verify` returns `Admitted` in
    // `< 5 ms` with zero GPU session spawn when only non-numerical options changed.
    let launch = testkit::serving::launch();
    let storage = StorageLaunch {
        socket: "/tmp/unused-iso-test.sock".to_owned(),
        deployment: "iso-test".to_owned(),
        claim: [0; 16],
        tcp: None,
        peers: Vec::new(),
        epoch: 1,
        standby: false,
        standby_storage: StandbyStorage::Auto,
    };
    let sanitizer = Sanitizer::spawn(launch, storage, gen0.clone(), None);
    let batch = sample_multi_row_batch(1, 2);
    let began = Instant::now();
    let outcome = sanitizer
        .verify(1, runtime_only, vec![batch], None)
        .expect("isomorphic same-epoch update skips GPU replay cleanly");
    assert_eq!(outcome.verdict, Verdict::Admitted);
    assert_eq!(outcome.forward_ms, 0);
    assert!(
        began.elapsed() < Duration::from_millis(50),
        "isomorphic skip must complete immediately, took {:?}",
        began.elapsed()
    );
}

#[test]
fn hold_of_a_published_epoch_returns_immediately() {
    let launch = testkit::serving::launch();
    let storage = StorageLaunch {
        socket: "/tmp/unused-published-hold-test.sock".to_owned(),
        deployment: "published-hold-test".to_owned(),
        claim: [0; 16],
        tcp: None,
        peers: Vec::new(),
        epoch: 1,
        standby: false,
        standby_storage: StandbyStorage::Auto,
    };
    let gen0 = default_graph_options();
    let sanitizer = Sanitizer::spawn(launch, storage, gen0, None);
    sanitizer.mark_published_for_test();
    assert!(sanitizer.has_published());

    // An earlier update of the epoch published the reference: `hold()` computes nothing.
    let batch = sample_multi_row_batch(7, 2);
    let began = Instant::now();
    sanitizer.hold(vec![batch], None);
    assert!(
        began.elapsed() < Duration::from_millis(50),
        "hold() of an epoch that published its GoldenRef must return immediately, took {:?}",
        began.elapsed()
    );
    sanitizer.release_hold();
}

/// A predecessor's reference that replayed other steps than the target (another speculative
/// stride verifies four positions of a slot per decode step where the target verifies one) is
/// compared row by row where both computed the same prediction: the same slot and position in
/// the same context. A row the reference computed only in another context diverged; a position
/// the reference never computed is no row of the comparison.
#[test]
fn a_reference_of_other_replay_steps_is_compared_by_the_place_each_row_predicts() {
    use super::numeric_gate::{CalibrationBaseline, GateTally};
    use super::replay::{RowPlace, SuiteOutputs};

    let page = 16_u32;
    let vocab = 64_usize;
    let rows: Vec<ReplayRow> = (0..2_u64)
        .map(|id| {
            let prefix: Vec<u32> = (0..100_u32).map(|k| (id as u32 * 7 + k) % 50 + 1).collect();
            sample_row(
                id + 1,
                &prefix,
                &[10 + id as u32],
                &[
                    20 + id as u32,
                    30 + id as u32,
                    40 + id as u32,
                    50 + id as u32,
                ],
                ReplayKind::Decode,
            )
        })
        .collect();
    let all: Vec<usize> = (0..rows.len()).collect();
    let mut shape = test_shape(4);
    shape.vocabulary = vocab as u32;
    let plan = ReplayPlan::build_subset(&rows, &all, &shape, page, false).expect("target plan");

    // A row's logits are a function of the context it is conditioned on alone, as a model's
    // are: one-hot at an argmax the context names.
    let context = |slot: u32, position: u32, diverged: bool| -> u64 {
        u64::from(slot) << 40 | u64::from(position) << 1 | u64::from(diverged)
    };
    let logits_of = |context: u64| -> Vec<f32> {
        (0..vocab)
            .map(|v| {
                if v == (context % vocab as u64) as usize {
                    5.0
                } else {
                    0.0
                }
            })
            .collect()
    };

    // The target: one row per slot and scored step, at consecutive positions from 1000. Slot 2
    // chose another token at its third scored row, so its later rows are in another context.
    let mut next_position: BTreeMap<u32, u32> = BTreeMap::new();
    let mut target_places = Vec::new();
    let steps = plan
        .steps
        .iter()
        .map(|step| {
            let slots = step.logits_slots(&plan.buckets[step.bucket]);
            let mut places = Vec::with_capacity(slots.len());
            let mut logits = Vec::with_capacity(slots.len() * vocab);
            for &slot in &slots {
                // The unscored prefix chunks predict nothing the comparison reads.
                if !step.scored {
                    places.push(super::replay::RowPlace {
                        slot,
                        position: 0,
                        context: 0,
                    });
                    continue;
                }
                let position = next_position.entry(slot).or_insert(1000);
                let diverged = slot == 2 && *position >= 1002;
                let place = RowPlace {
                    slot,
                    position: *position,
                    context: context(slot, *position, diverged),
                };
                *position += 1;
                logits.extend(logits_of(place.context));
                places.push(place);
            }
            if step.scored {
                target_places.extend(places.iter().copied());
            }
            StepOutputs {
                rows: slots.len(),
                chosen: vec![0; slots.len()],
                logits: if step.scored { logits } else { Vec::new() },
                futures: Vec::new(),
                lengths: Vec::new(),
                scored: step.scored,
                places,
                inputs: Vec::new(),
            }
        })
        .collect();
    let target = SuiteOutputs { steps };

    // The reference: decode steps of stride 4 over every slot the target scored, covering the
    // positions 1000 to 1003 in the undiverged contexts, and position 1001 once more in a
    // rejected draft's context, which pairs with nothing.
    let slots: BTreeSet<u32> = target_places.iter().map(|place| place.slot).collect();
    let mut places = Vec::new();
    for &slot in &slots {
        for position in 1000..1004 {
            places.push(RowPlace {
                slot,
                position,
                context: context(slot, position, false),
            });
        }
        places.push(RowPlace {
            slot,
            position: 1001,
            context: context(slot, 1001, false) ^ 0xff,
        });
    }
    let reference = SuiteOutputs {
        steps: vec![StepOutputs {
            rows: places.len(),
            chosen: vec![0; places.len()],
            logits: places
                .iter()
                .flat_map(|place| logits_of(place.context))
                .collect(),
            futures: Vec::new(),
            lengths: Vec::new(),
            scored: true,
            places,
            inputs: Vec::new(),
        }],
    };

    let tally = GateTally::of_refs(&plan, &[Some(&reference)], &[Some(&target)]);
    let covered = |place: &RowPlace| (1000..1004).contains(&place.position);
    let expected = target_places.iter().filter(|place| covered(place)).count();
    let diverged = target_places
        .iter()
        .filter(|place| covered(place) && place.slot == 2 && place.position >= 1002)
        .count();
    assert!(expected > diverged && diverged > 0);
    assert!(!tally.suite_mismatch);
    assert_eq!(tally.non_finite_rows, 0);
    assert_eq!(tally.diverged_rows, diverged);
    assert_eq!(tally.js.len(), expected - diverged);
    let metrics = tally.into_metrics(
        CalibrationBaseline {
            eps_nat_max: 0.0,
            eps_nat_mean: 0.0,
            rows: expected,
            non_finite_rows: 0,
            ..CalibrationBaseline::default()
        },
        DEFAULT_SANITIZER_TOLERANCE,
    );
    assert_eq!(metrics.d_max, 0.0);
    assert_eq!(metrics.expected_rows, expected);
    assert_eq!(
        evaluate_gate(&metrics, DEFAULT_SANITIZER_TOLERANCE),
        Verdict::Admitted
    );

    // The same reference with its places left out, as a build before row places published it,
    // replayed other steps than the target and is refused as such, never compared out of step.
    let mut unplaced = reference.clone();
    unplaced.steps[0].places.clear();
    let tally = GateTally::of_refs(&plan, &[Some(&unplaced)], &[Some(&target)]);
    assert!(tally.suite_mismatch);
    assert!(tally.l_inf.is_nan());
}

/// Cross-epoch replay comparing a predecessor captured at `chunked_prefill_size = 1024`
/// (2 unscored prefill chunks + 5 scored decode steps = 7 steps) against a target captured at
/// `chunked_prefill_size = 512` (4 unscored prefill chunks + 5 scored decode steps = 9 steps)
/// must align semantically on all 5 scored decode steps across `GateTally::of_refs`,
/// `needs_forced_rerun`, `run_replay_steps` teacher-forcing, and `project_published_row_prefix`,
/// while strictly rejecting any mismatch in scored step count as `Malformed`.
#[test]
fn cross_chunk_scored_step_alignment_passes_gate_forced_replay_and_rejects_scored_mismatch() {
    use super::numeric_gate::{CalibrationBaseline, GateTally};
    use super::replay::SuiteOutputs;
    use super::worker::{needs_forced_rerun, project_published_row_prefix, run_replay_steps};

    let page = 16_u32;
    let vocab = 128_usize;
    let rows: Vec<ReplayRow> = (0..4_u64)
        .map(|id| {
            let prefix: Vec<u32> = (0..507_u32)
                .map(|k| ((id as u32) * 31 + k) % 97 + 1)
                .collect();
            sample_row(
                id + 1,
                &prefix,
                &[10 + id as u32],
                &[
                    20 + id as u32,
                    30 + id as u32,
                    40 + id as u32,
                    50 + id as u32,
                ],
                ReplayKind::Decode,
            )
        })
        .collect();
    let batch = ReplayBatch {
        seq: 98_401,
        rows: rows.clone(),
    };
    let all_indices: Vec<usize> = (0..rows.len()).collect();

    let mut pred_shape = test_shape(4);
    pred_shape.max_model_len = 2048;
    pred_shape.max_prefill_chunk = 1024;
    pred_shape.vocabulary = vocab as u32;

    let mut cand_shape = pred_shape.clone();
    cand_shape.max_prefill_chunk = 512;

    let pred_plan = ReplayPlan::build_subset(&rows, &all_indices, &pred_shape, page, false)
        .expect("build predecessor plan (chunk=1024)");
    let cand_plan = ReplayPlan::build_subset(&rows, &all_indices, &cand_shape, page, false)
        .expect("build candidate plan (chunk=512)");

    // Reproduce the exact step counts observed on live `E01 -> E02`: 7 steps (2 unscored + 5
    // scored) vs 9 steps (4 unscored + 5 scored).
    assert_eq!(pred_plan.steps.len(), 7);
    assert_eq!(pred_plan.scored_step_count(), 5);
    assert_eq!(cand_plan.steps.len(), 9);
    assert_eq!(cand_plan.scored_step_count(), 5);

    // Deterministic synthetic outputs indexed by semantic scored ordinal `0..5` and row `0..4`.
    let synth = |plan: &ReplayPlan, token_offset: u32| -> SuiteOutputs {
        let mut ord = 0_usize;
        let steps = plan
            .steps
            .iter()
            .map(|step| {
                if !step.scored {
                    return StepOutputs {
                        rows: step.logical_rows.len(),
                        chosen: vec![0; step.logical_rows.len()],
                        logits: Vec::new(),
                        futures: Vec::new(),
                        lengths: Vec::new(),
                        scored: false,
                        places: Vec::new(),
                        inputs: Vec::new(),
                    };
                }
                let scored_ord = ord;
                ord += 1;
                let mut chosen = Vec::with_capacity(step.logical_rows.len());
                let mut logits = Vec::with_capacity(step.logical_rows.len() * vocab);
                for &full_row in &step.logical_rows {
                    let argmax = ((scored_ord + full_row + token_offset as usize) % 8) as u32;
                    chosen.push(argmax);
                    for v in 0..vocab {
                        logits.push(if v == argmax as usize { 5.0 } else { 0.0 });
                    }
                }
                StepOutputs {
                    rows: step.logical_rows.len(),
                    chosen,
                    logits,
                    futures: Vec::new(),
                    lengths: Vec::new(),
                    scored: true,
                    places: Vec::new(),
                    inputs: Vec::new(),
                }
            })
            .collect();
        SuiteOutputs { steps }
    };

    let ref_out = synth(&pred_plan, 0);
    let cand_out = synth(&cand_plan, 0);

    // 1. `GateTally::of_refs` aligns all 5 scored decode steps across 7-step ref vs 9-step cand.
    let tally = GateTally::of_refs(&cand_plan, &[Some(&ref_out)], &[Some(&cand_out)]);
    assert!(!tally.suite_mismatch);
    assert_eq!(tally.js.len(), 20);
    assert_eq!(tally.flips, 0);
    let metrics = tally.into_metrics(
        CalibrationBaseline {
            eps_nat_max: 0.0,
            eps_nat_mean: 0.0,
            rows: 20,
            non_finite_rows: 0,
            ..CalibrationBaseline::default()
        },
        DEFAULT_SANITIZER_TOLERANCE,
    );
    assert_eq!(metrics.d_max, 0.0);
    assert_eq!(
        evaluate_gate(&metrics, DEFAULT_SANITIZER_TOLERANCE),
        Verdict::Admitted
    );

    // 2. `needs_forced_rerun` skips rerun when all feeding scored steps agree across chunk sizes,
    // and triggers rerun when a feeding scored step (scored ordinal 0) differs.
    assert!(!needs_forced_rerun(&cand_plan, &ref_out, &cand_out));
    let mut feeding_diff = cand_out.clone();
    let first_scored = cand_plan.steps.iter().position(|s| s.scored).unwrap();
    feeding_diff.steps[first_scored].chosen[0] ^= 1;
    assert!(needs_forced_rerun(&cand_plan, &ref_out, &feeding_diff));

    // 3. `run_replay_steps` teacher-forces candidate's scored steps `4..8` from predecessor's
    // scored steps `2..6` rather than mis-indexing by raw step index.
    type ForcedUpdates = Vec<(u32, Vec<u32>)>;
    struct RecordingSide {
        vocab: usize,
        forced_by_step: Vec<(usize, ForcedUpdates)>,
        current_step: usize,
    }
    impl ReplaySide for RecordingSide {
        fn start(&mut self, _plan: &ReplayPlan) -> Result<()> {
            self.forced_by_step.clear();
            self.current_step = 0;
            Ok(())
        }
        fn step(&mut self, plan: &ReplayPlan, index: usize) -> Result<Option<StepOutputs>> {
            self.current_step = index;
            let step = &plan.steps[index];
            if !step.scored {
                return Ok(Some(StepOutputs {
                    rows: step.logical_rows.len(),
                    chosen: vec![0; step.logical_rows.len()],
                    logits: Vec::new(),
                    futures: Vec::new(),
                    lengths: Vec::new(),
                    scored: false,
                    places: Vec::new(),
                    inputs: Vec::new(),
                }));
            }
            // Emit deliberately different chosen tokens `(99)` so every scored step forces
            // predecessor's chosen tokens into the next step.
            let chosen = vec![99_u32; step.logical_rows.len()];
            let logits = vec![0.0_f32; step.logical_rows.len() * self.vocab];
            Ok(Some(StepOutputs {
                rows: chosen.len(),
                chosen,
                logits,
                futures: Vec::new(),
                lengths: Vec::new(),
                scored: true,
                places: Vec::new(),
                inputs: Vec::new(),
            }))
        }
        fn force(&mut self, slot: u32, futures: &[u32]) -> Result<()> {
            self.forced_by_step
                .push((self.current_step, vec![(slot, futures.to_vec())]));
            Ok(())
        }
        fn force_batch(&mut self, updates: &[(u32, &[u32])]) -> Result<()> {
            self.forced_by_step.push((
                self.current_step,
                updates
                    .iter()
                    .map(|&(slot, f)| (slot, f.to_vec()))
                    .collect(),
            ));
            Ok(())
        }
        fn verify_poison(&mut self) -> Result<Option<PoisonTampering>> {
            Ok(None)
        }
    }

    let mut side = RecordingSide {
        vocab,
        forced_by_step: Vec::new(),
        current_step: 0,
    };
    let replayed = run_replay_steps(&mut side, &cand_plan, Some(&ref_out))
        .unwrap()
        .expect("replayed candidate outputs");
    assert_eq!(replayed.steps.len(), 9);
    // Extract only the post-step teacher-forcing calls (whose forced tokens come from `ref_out`,
    // i.e. values in `0..vocab`, excluding `force_before` captured/followup tokens >= 10).
    let ref_scored = ref_out.scored_steps();
    let teacher_forced: Vec<(usize, Vec<u32>)> = side
        .forced_by_step
        .iter()
        .filter(|(_, updates)| {
            updates
                .iter()
                .all(|(_, toks)| toks.len() == 1 && toks[0] < 10)
        })
        .map(|(step_idx, updates)| (*step_idx, updates.iter().map(|(_, t)| t[0]).collect()))
        .collect();
    assert_eq!(teacher_forced.len(), 5);
    for (ord, (step_idx, forced_toks)) in teacher_forced.iter().enumerate() {
        assert_eq!(*step_idx, 4 + ord);
        assert_eq!(forced_toks, &ref_scored[ord].chosen);
    }

    // 4. `project_published_row_prefix` handles simultaneous row-prefix narrowing (`4 -> 2`) and
    // chunk change (`1024 -> 512`).
    let narrow_indices = vec![0_usize, 1_usize];
    let narrow_plan =
        ReplayPlan::build_subset(&rows[..2], &narrow_indices, &cand_shape, page, false)
            .expect("build narrowed target plan");
    let projected = project_published_row_prefix(&batch, &ref_out, &narrow_plan, &cand_shape, page)
        .expect("cross-chunk row-prefix projection must succeed");
    let narrow_out = synth(&narrow_plan, 0);
    let narrow_tally = GateTally::of_refs(&narrow_plan, &[Some(&projected)], &[Some(&narrow_out)]);
    assert!(!narrow_tally.suite_mismatch);
    assert_eq!(narrow_tally.js.len(), 10);
    assert!(narrow_tally.js.iter().all(|&js| js == 0.0));

    // 5. Dropping one scored step from `ref_out` (4 scored vs 5 scored) MUST still be rejected as
    // `Malformed` (`suite_mismatch = true`).
    let mut truncated_ref = ref_out.clone();
    truncated_ref.steps.pop();
    assert_eq!(truncated_ref.scored_steps().len(), 4);
    let bad_tally = GateTally::of_refs(&cand_plan, &[Some(&truncated_ref)], &[Some(&cand_out)]);
    assert!(bad_tally.suite_mismatch);
    let bad_metrics = bad_tally.into_metrics(
        CalibrationBaseline {
            eps_nat_max: 0.0,
            eps_nat_mean: 0.0,
            rows: 20,
            non_finite_rows: 0,
            ..CalibrationBaseline::default()
        },
        DEFAULT_SANITIZER_TOLERANCE,
    );
    assert!(matches!(
        evaluate_gate(&bad_metrics, DEFAULT_SANITIZER_TOLERANCE),
        Verdict::Refused(_)
    ));
}

/// A rank that holds no logits (the experts-only rank of a dedicated expert group) returns no
/// outputs from a step. It must still execute every step of the plan, with the inputs each step
/// states, because the other ranks of the replay meet it at each step; its suite has no outputs.
/// A rank that returns outputs for some steps only is refused, since its outputs would not align
/// with the plan.
#[test]
fn a_rank_without_logits_executes_every_step_of_the_replay() {
    use super::worker::run_replay_steps;

    /// A side that records the steps it is asked to execute and the inputs forced before each,
    /// and returns outputs only for the steps in `with_outputs`.
    struct SilentSide {
        with_outputs: std::ops::Range<usize>,
        executed: Vec<usize>,
        forced_before: Vec<usize>,
    }

    impl ReplaySide for SilentSide {
        fn start(&mut self, _plan: &ReplayPlan) -> Result<()> {
            Ok(())
        }

        fn step(&mut self, plan: &ReplayPlan, index: usize) -> Result<Option<StepOutputs>> {
            self.executed.push(index);
            if !self.with_outputs.contains(&index) {
                return Ok(None);
            }
            let step = &plan.steps[index];
            Ok(Some(StepOutputs {
                rows: step.logical_rows.len(),
                chosen: vec![0; step.logical_rows.len()],
                logits: Vec::new(),
                futures: Vec::new(),
                lengths: Vec::new(),
                scored: false,
                places: Vec::new(),
                inputs: Vec::new(),
            }))
        }

        fn force(&mut self, _slot: u32, _futures: &[u32]) -> Result<()> {
            Ok(())
        }

        fn force_batch(&mut self, _updates: &[(u32, &[u32])]) -> Result<()> {
            // The step these inputs precede is the one executed next.
            self.forced_before.push(self.executed.len());
            Ok(())
        }

        fn verify_poison(&mut self) -> Result<Option<PoisonTampering>> {
            Ok(None)
        }
    }

    let batch = sample_multi_row_batch(7, 2);
    let indices: Vec<usize> = (0..batch.rows.len()).collect();
    let plan = ReplayPlan::build_subset(&batch.rows, &indices, &test_shape(2), 16, false)
        .expect("build a plan of a captured step and its follow-up decodes");
    let every_step: Vec<usize> = (0..plan.steps.len()).collect();
    assert!(plan.steps.len() > 1);
    let forced_steps: Vec<usize> = every_step
        .iter()
        .copied()
        .filter(|&index| !plan.steps[index].force_before.is_empty())
        .collect();

    let mut silent = SilentSide {
        with_outputs: 0..0,
        executed: Vec::new(),
        forced_before: Vec::new(),
    };
    let outputs = run_replay_steps(&mut silent, &plan, None).expect("a rank without logits");
    assert!(outputs.is_none());
    assert_eq!(silent.executed, every_step);
    assert_eq!(silent.forced_before, forced_steps);

    let mut partial = SilentSide {
        with_outputs: 0..1,
        executed: Vec::new(),
        forced_before: Vec::new(),
    };
    let refused = run_replay_steps(&mut partial, &plan, None)
        .expect_err("outputs for the first step only do not align with the plan");
    assert!(refused.to_string().contains("none for the other"));
}

/// Both `Sanitizer::build_spec` (after `apply_engine_config`) and `SanitizerMember::build_spec`
/// (from `MemberStart.engine_config`) must carry the tuned `chunked_prefill_size` rather than the
/// cold-start launch value.
#[test]
fn sanitizer_and_member_specs_adopt_tuned_chunked_prefill_size() {
    use std::num::NonZeroUsize;

    let mut launch = testkit::serving::launch();
    launch.engine_config.scheduler.chunked_prefill_size = NonZeroUsize::new(1024);
    let storage = crate::storage::client::StorageLaunch {
        socket: "/tmp/test-storage.sock".to_owned(),
        deployment: launch.deployment.clone(),
        claim: [0; 16],
        tcp: None,
        peers: Vec::new(),
        epoch: launch.epoch,
        standby: false,
        standby_storage: StandbyStorage::Auto,
    };

    let sanitizer = Sanitizer::spawn(
        launch.clone(),
        storage.clone(),
        launch.engine_config.graph_options(),
        None,
    );
    // Peer member still holds the cold-start `1024` launch snapshot.
    let member = SanitizerMember::new(launch.clone(), storage, 4);

    let mut tuned_config = launch.engine_config.clone();
    tuned_config.scheduler.chunked_prefill_size = NonZeroUsize::new(512);
    tuned_config.sanitizer.tolerance = 2.5;
    sanitizer.apply_engine_config(&tuned_config);

    let spec = sanitizer.build_spec(&sanitizer.settings(), Vec::new(), None);
    assert_eq!(
        spec.launch.engine_config.scheduler.chunked_prefill_size,
        NonZeroUsize::new(512)
    );
    assert_eq!(spec.launch.engine_config.sanitizer.tolerance, 2.5);

    let room_maker: crate::storage::client::RoomMaker = Arc::new(|_| Ok(()));
    member.take_room_through(room_maker);

    let start = MemberStart {
        instance: 1,
        link: "127.0.0.1:10001".to_owned(),
        rendezvous: "127.0.0.1:10002".to_owned(),
        engine_config: Box::new(spec.launch.engine_config.clone()),
        golden: Box::new(spec.golden.clone()),
        batches: Vec::new(),
        replay_tokens: spec.replay_tokens,
        own_room: true,
    };
    let member_spec = member.build_spec(&start);
    assert!(
        member_spec.room.is_some(),
        "a serving epoch's peer member must carry the peer's own-room maker"
    );
    assert_eq!(
        member_spec
            .launch
            .engine_config
            .scheduler
            .chunked_prefill_size,
        NonZeroUsize::new(512)
    );
    assert_eq!(
        member.launch_config().scheduler.chunked_prefill_size,
        NonZeroUsize::new(512)
    );

    let succession_start = MemberStart {
        own_room: false,
        ..start
    };
    assert!(
        member.build_spec(&succession_start).room.is_none(),
        "a starting epoch's succession member must not ask the scheduler node for own-epoch room"
    );
}

#[test]
fn storage_read_error_fails_golden_ref_instead_of_downgrading_to_uncompared() {
    // 1. Corrupt or truncated `HSB1` payloads must error explicitly.
    assert!(published::decode_published(b"HSB1\x01\x00").is_err());
    assert!(published::decode_published(b"BAD!payload").is_err());

    // 2. Storage/I/O error reading a predecessor's `GoldenRef` in `Sanitizer::succeed` MUST fail
    //    the update (`Err`), never downgrade to `Ok(Succession::Uncompared(..))`.
    let launch = testkit::serving::launch();
    let storage = crate::storage::client::StorageLaunch {
        socket: "/tmp/hlse-nonexistent-sanitizer-storage-test.sock".to_owned(),
        deployment: launch.deployment.clone(),
        claim: [0; 16],
        tcp: None,
        peers: Vec::new(),
        epoch: launch.epoch + 1,
        standby: false,
        standby_storage: StandbyStorage::Auto,
    };
    let sanitizer = Sanitizer::for_start(
        launch.clone(),
        storage,
        default_graph_options(),
        None,
        StartKind::EpochTarget {
            early_eligible: false,
            comparison_required: true,
        },
    );
    sanitizer.weights_published();
    let err = sanitizer
        .succeed(launch.epoch)
        .expect_err("storage I/O failure reading predecessor GoldenRef must fail succeed()");
    assert!(
        format!("{err:#}").contains("published Gen 0 reference"),
        "expected published Gen 0 reference read error, got: {err:#}"
    );
}

#[test]
fn incomplete_replay_coverage_and_zero_row_calibration_are_refused() {
    let shape = test_shape(4);
    let batch = sample_multi_row_batch(1080, 4);
    let plan = CalibratedPlan::build(&batch, &shape, 16).unwrap();

    let mut golden = SimulatedModel::new(16);
    let ref_out = run_replay_steps(&mut golden, &plan.full, None)
        .unwrap()
        .expect("golden replay outputs");
    let valid_cal = CalibrationBaseline {
        eps_nat_max: 0.01,
        eps_nat_mean: 0.005,
        rows: 16,
        non_finite_rows: 0,
        ..CalibrationBaseline::default()
    };

    // 1. Missing candidate output on one rank `(Some, None)` MUST NOT admit on the remaining rank.
    let missing_rank = GateTally::of_refs(
        &plan.full,
        &[Some(&ref_out), Some(&ref_out)],
        &[Some(&ref_out), None],
    );
    assert!(missing_rank.suite_mismatch);
    assert!(!missing_rank.is_exact_zero_match(false));
    let missing_metrics = missing_rank.into_metrics(valid_cal, DEFAULT_SANITIZER_TOLERANCE);
    assert!(missing_metrics.d_max.is_nan());
    assert!(matches!(
        evaluate_gate(&missing_metrics, DEFAULT_SANITIZER_TOLERANCE),
        Verdict::Refused(_)
    ));

    // 2. Rank-count mismatch (`2` vs `1`) must be marked `suite_mismatch` and refused.
    let rank_mismatch = GateTally::of_refs(
        &plan.full,
        &[Some(&ref_out), Some(&ref_out)],
        &[Some(&ref_out)],
    );
    assert!(rank_mismatch.suite_mismatch);
    let mismatch_metrics = rank_mismatch.into_metrics(valid_cal, DEFAULT_SANITIZER_TOLERANCE);
    assert!(matches!(
        evaluate_gate(&mismatch_metrics, DEFAULT_SANITIZER_TOLERANCE),
        Verdict::Refused(_)
    ));

    // 3. Truncated scored step rows (`next.rows < expected_rows`) must fail coverage and refuse.
    let mut truncated_cand = ref_out.clone();
    if let Some(step) = truncated_cand.steps.iter_mut().find(|step| step.scored) {
        step.rows = step.rows.saturating_sub(1);
        step.chosen.pop();
        step.logits.truncate(step.rows * 16);
    }
    let truncated_tally =
        GateTally::of_refs(&plan.full, &[Some(&ref_out)], &[Some(&truncated_cand)]);
    assert!(truncated_tally.suite_mismatch);
    assert!(!truncated_tally.is_exact_zero_match(false));
    let truncated_metrics = truncated_tally.into_metrics(valid_cal, DEFAULT_SANITIZER_TOLERANCE);
    assert!(truncated_metrics.d_max.is_nan());
    assert!(matches!(
        evaluate_gate(&truncated_metrics, DEFAULT_SANITIZER_TOLERANCE),
        Verdict::Refused(_)
    ));

    // 4. Zero-row and incomplete calibrations MUST produce `NaN` (never `0.0` noise), survive
    //    `merge_calibration_baselines`, and be refused by `evaluate_gate`.
    let zero_cal = GateTally::default().into_calibration(1, 1, 1, 1);
    assert_eq!(zero_cal.rows, 0);
    assert!(zero_cal.eps_nat_max.is_nan());
    assert!(zero_cal.eps_nat_mean.is_nan());

    let merged_with_nan = merge_calibration_baselines([valid_cal, zero_cal]);
    assert!(merged_with_nan.eps_nat_max.is_nan());
    assert!(merged_with_nan.eps_nat_mean.is_nan());

    let exact_tally = GateTally::of_refs(&plan.full, &[Some(&ref_out)], &[Some(&ref_out)]);
    let bad_cal_metrics = exact_tally.into_metrics(merged_with_nan, DEFAULT_SANITIZER_TOLERANCE);
    assert!(matches!(
        evaluate_gate(&bad_cal_metrics, DEFAULT_SANITIZER_TOLERANCE),
        Verdict::Refused(ref reason) if reason.contains("self-calibration")
    ));
}

/// Verifies P0-4: cross-epoch isomorphic skip (Tier 1 & Tier 2) rejects EVERY weight- and
/// numerical-config change (`lora_path`, `base`, `locks`, `kv_cache.{dtype,dtypes,block_size}`,
/// `max_model_len`, `moe.{beside_rows,expert_order}`, `executable`, `builder.read_only_roots`,
/// `build_digest`), fails closed on `Some(empty_package)` alongside populated `builtins`, and
/// normalizes checkpoint paths identically across Tier 1 and `Identity`.
#[test]
fn cross_epoch_isomorphic_skip_rejects_every_weight_numerical_config_package_and_build_change() {
    use std::num::{NonZeroU32, NonZeroUsize};

    use proto::config::{ContextKind, Package};
    use proto::request::PrefixCacheDtype;

    use super::numeric_gate::CalibrationBaseline;
    use super::published::{
        Published, build_digest_of, checkpoint_of, config_digest_of, format_of,
        is_tier1_isomorphic, layout, weights_digest_of,
    };
    use super::replay::{StepOutputs, SuiteOutputs, batch_digest};

    let mut cfg = testkit::serving::launch().engine_config;
    cfg.executable = "hlse-engine-build-v1".to_owned();
    cfg.model.model = "/models/qwen36".to_owned();
    cfg.model.max_model_len = 8192;

    let mut golden = default_graph_options();
    Arc::make_mut(&mut golden.builtins).digest = "a".repeat(64);
    golden.package = None;

    // 1. Fail-closed `options_digest_of` when `package` is `Some(empty_pkg)` alongside populated
    //    `builtins`: MUST return `[0; 32]`, NEVER skip verification!
    let mut with_empty_pkg = golden.clone();
    with_empty_pkg.package = Some(Arc::new(Package::default()));
    assert_eq!(
        options_digest_of(&with_empty_pkg),
        [0; 32],
        "Some(empty_package) alongside populated builtins must fail closed with [0; 32]"
    );

    // Populated `package` alongside populated `builtins` produces a distinct non-zero digest.
    let mut with_pop_pkg = golden.clone();
    with_pop_pkg.package = Some(Arc::new(Package {
        directory: "/pkg".to_owned(),
        digest: "c".repeat(64),
        kernels: Default::default(),
    }));
    assert_ne!(options_digest_of(&with_pop_pkg), [0; 32]);
    assert_ne!(options_digest_of(&with_pop_pkg), options_digest_of(&golden));

    let build = builder::Build::new("toolchain-v1", "sm_100a", "NVIDIA GB200");
    let build_digest = build_digest_of(&build);
    assert_ne!(build_digest, [0; 32]);
    assert_eq!(
        build_digest_of(&builder::Build::new("", "sm_100a", "NVIDIA GB200")),
        [0; 32]
    );

    let batch = sample_multi_row_batch(77, 2);
    let make_identity =
        |c: &proto::config::EngineConfig, g: &GraphOptions, bd: [u8; 32]| Identity {
            checkpoint: checkpoint_of(c),
            format: format_of(c),
            batch_digest: batch_digest(&batch),
            layout: layout(c),
            weights_digest: weights_digest_of(c),
            config_digest: config_digest_of(c),
            build_digest: bd,
            kernel_digest: [0x42; 32],
            options_digest: options_digest_of(g),
            speculative: None,
        };

    let base_id = make_identity(&cfg, &golden, build_digest);
    let pred = Published {
        identity: base_id.clone(),
        batch: batch.clone(),
        outputs: SuiteOutputs {
            steps: vec![StepOutputs {
                rows: 2,
                chosen: vec![1, 2],
                logits: vec![0.1, 0.2],
                futures: Vec::new(),
                lengths: Vec::new(),
                scored: true,
                places: Vec::new(),
                inputs: Vec::new(),
            }],
        },
        calibration: CalibrationBaseline {
            eps_nat_max: 0.004,
            eps_nat_mean: 0.001,
            rows: 8,
            non_finite_rows: 0,
            ..CalibrationBaseline::default()
        },
    };

    // Identical config (plus pure capacity / runtime-only knob changes and lexically equivalent
    // checkpoint path `"/models/qwen36/./"`) MUST pass BOTH Tier 1 and Tier 2.
    assert!(is_tier1_isomorphic(&cfg, &golden, build_digest, &pred));
    assert!(base_id.isomorphic_to(&pred.identity));

    let mut capacity_and_path_norm = cfg.clone();
    capacity_and_path_norm.model.model = "/models/qwen36/./".to_owned();
    capacity_and_path_norm.mem_fraction_static = 0.72;
    capacity_and_path_norm.max_running_requests = NonZeroUsize::new(64).unwrap();
    let mut runtime_golden = golden.clone();
    runtime_golden.max_logprobs = 12;
    assert!(is_tier1_isomorphic(
        &capacity_and_path_norm,
        &runtime_golden,
        build_digest,
        &pred
    ));

    // Weight-determining changes MUST break BOTH isomorphic skip AND `Identity::uncompared` /
    // `same_weights` so `GoldenRef` is rebuilt instead of cross-compared or skipped!
    let mut lora_changed = cfg.clone();
    lora_changed.model.lora_path = Some("/adapters/student-v2".to_owned());
    let lora_id = make_identity(&lora_changed, &golden, build_digest);
    assert!(!is_tier1_isomorphic(
        &lora_changed,
        &golden,
        build_digest,
        &pred
    ));
    assert!(!lora_id.isomorphic_to(&base_id));
    assert!(!lora_id.same_weights(&base_id));
    assert!(lora_id.uncompared(&base_id, 1).is_some());

    let mut base_changed = cfg.clone();
    base_changed.model.base = Some("/models/base-v2".to_owned());
    let base_mod_id = make_identity(&base_changed, &golden, build_digest);
    assert!(!is_tier1_isomorphic(
        &base_changed,
        &golden,
        build_digest,
        &pred
    ));
    assert!(!base_mod_id.isomorphic_to(&base_id));
    assert!(!base_mod_id.same_weights(&base_id));
    assert!(base_mod_id.uncompared(&base_id, 1).is_some());

    let mut locks_changed = cfg.clone();
    locks_changed.model.locks.model = Some("hf://org/model@commit-2".to_owned());
    let locks_id = make_identity(&locks_changed, &golden, build_digest);
    assert!(!is_tier1_isomorphic(
        &locks_changed,
        &golden,
        build_digest,
        &pred
    ));
    assert!(!locks_id.isomorphic_to(&base_id));
    assert!(!locks_id.same_weights(&base_id));
    assert!(locks_id.uncompared(&base_id, 1).is_some());

    // Every numerical-execution config field change MUST break BOTH Tier 1 and Tier 2!
    type ConfigMutator = fn(&mut proto::config::EngineConfig);
    let numerical_mutations: [(&str, ConfigMutator); 8] = [
        ("kv_cache.dtype", |c| {
            c.kv_cache.dtype = Some(PrefixCacheDtype::Float8E4m3Fn);
        }),
        ("kv_cache.dtypes", |c| {
            c.kv_cache
                .dtypes
                .insert(ContextKind::SlidingWindow, PrefixCacheDtype::BFloat16);
        }),
        ("kv_cache.block_size", |c| {
            c.kv_cache.block_size = Some(NonZeroU32::new(32).unwrap());
        }),
        ("model.max_model_len", |c| {
            c.model.max_model_len = 16384;
        }),
        ("moe.beside_rows", |c| {
            c.moe.beside_rows = NonZeroU32::new(512).unwrap();
        }),
        ("moe.expert_order", |c| {
            c.moe
                .expert_order
                .insert("layers.0.mlp".to_owned(), vec![1, 0]);
        }),
        ("executable", |c| {
            c.executable = "hlse-engine-build-v2".to_owned();
        }),
        ("builder.read_only_roots", |c| {
            c.builder.read_only_roots.push("/opt/prebuilt-v2".into());
        }),
    ];
    for (field, mutate) in numerical_mutations {
        let mut mutated = cfg.clone();
        mutate(&mut mutated);
        let mutated_id = make_identity(&mutated, &golden, build_digest);
        assert!(
            !is_tier1_isomorphic(&mutated, &golden, build_digest, &pred),
            "Tier 1 must reject changed `{field}`"
        );
        assert!(
            !mutated_id.isomorphic_to(&base_id),
            "Tier 2 must reject changed `{field}`"
        );
    }

    // Missing or divergent `build_digest` MUST fail closed at Tier 1 and Tier 2.
    let other_build_digest = build_digest_of(&builder::Build::new(
        "toolchain-v2",
        "sm_100a",
        "NVIDIA GB200",
    ));
    assert!(!is_tier1_isomorphic(&cfg, &golden, [0; 32], &pred));
    assert!(!is_tier1_isomorphic(
        &cfg,
        &golden,
        other_build_digest,
        &pred
    ));
    assert!(!make_identity(&cfg, &golden, other_build_digest).isomorphic_to(&base_id));

    // `Some(empty_pkg)` MUST fail closed at Tier 1.
    assert!(!is_tier1_isomorphic(
        &cfg,
        &with_empty_pkg,
        build_digest,
        &pred
    ));
}

/// `hold()` cancels an active `verify()` that holds `run_lock` and returns promptly: it never
/// stalls for `sanitizer_config.timeout` behind the run it cancels.
#[test]
fn hold_cancels_an_active_verify_and_returns_without_waiting_for_the_timeout() {
    use std::sync::mpsc;

    use hlse_core::sanitizer::RunKind;

    use crate::process::control::host::CancelSignal;

    let mut launch = testkit::serving::launch();
    launch.engine_config.sanitizer.timeout = Duration::from_secs(30);
    let storage = StorageLaunch {
        socket: "/tmp/unused-hold-race-test.sock".to_owned(),
        deployment: "hold-race-test".to_owned(),
        claim: [0; 16],
        tcp: None,
        peers: Vec::new(),
        epoch: 1,
        standby: false,
        standby_storage: StandbyStorage::Auto,
    };
    let sanitizer = Sanitizer::spawn(launch, storage, default_graph_options(), None);

    let verify_cancel = Arc::new(CancelSignal::default());
    let (active_tx, active_rx) = mpsc::channel();
    let verify_san = Arc::clone(&sanitizer);
    let verify_cancel_bg = Arc::clone(&verify_cancel);
    let verify_thread = std::thread::spawn(move || {
        let _run_guard = service::lock(&verify_san.run_lock);
        verify_san.acquire_run(RunKind::Verify, 1).unwrap();
        {
            let mut state = service::lock(&verify_san.core);
            state.active_cancel = Some(Arc::clone(&verify_cancel_bg));
            verify_san.changed.notify_all();
        }
        active_tx.send(()).unwrap();
        // Stay blocked holding `run_lock` until `hold()` triggers `verify_cancel_bg`.
        let deadline = Instant::now() + Duration::from_secs(5);
        while !verify_cancel_bg.is_cancelled() && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(2));
        }
        verify_san.complete_run(false, false, false);
        verify_cancel_bg.is_cancelled()
    });

    active_rx.recv().unwrap();

    let began = Instant::now();
    sanitizer.hold(Vec::new(), None);
    let elapsed = began.elapsed();
    let was_cancelled = verify_thread.join().unwrap();

    assert!(was_cancelled, "hold() must cancel the active Verify");
    assert!(
        elapsed < Duration::from_millis(500),
        "hold() must return promptly instead of stalling on 30s timeout, took {elapsed:?}"
    );
    assert!(service::lock(&sanitizer.core).machine.is_held());
    sanitizer.close();
}

#[test]
fn replay_plan_aligns_buckets_to_serving_tiers_preserving_chunk_cap_and_b2_reassembly() {
    use crate::batch::StepMode;
    use crate::runner::buckets::Bucket;

    let serving_buckets = vec![
        Bucket::step("step", StepMode::DECODE_GREEDY, 1, 1),
        Bucket::step("step", StepMode::DECODE_GREEDY, 2, 2),
        Bucket::step("step", StepMode::DECODE_GREEDY, 4, 4),
        Bucket::step("step", StepMode::DECODE_GREEDY, 8, 8),
        Bucket::step("step", StepMode::DECODE_GREEDY, 1, 4),
        Bucket::step("step", StepMode::DECODE_GREEDY, 2, 8),
        Bucket::step("step", StepMode::DECODE_GREEDY, 4, 16),
        Bucket::step("step", StepMode::DECODE_GREEDY, 8, 32),
        Bucket::step("step", StepMode::PREFILL_GREEDY, 16, 16),
        Bucket::step("step", StepMode::PREFILL_GREEDY, 32, 32),
        Bucket::step("step", StepMode::PREFILL_GREEDY, 64, 64),
        Bucket::step("step", StepMode::PREFILL_GREEDY, 64, 128),
        Bucket::step("step", StepMode::PREFILL_GREEDY, 64, 256),
    ];

    let shape = ReplayShape {
        max_model_len: 4096,
        prefill: std::borrow::Cow::Borrowed("step"),
        decode: std::borrow::Cow::Borrowed("step"),
        decode_rows: 8,
        drafts: 0,
        max_prefill_chunk: 64,
        vocabulary: 32,
        expert_union: false,
        serving_buckets: serving_buckets.clone(),
    };

    // 3-row stride-1 batch: raw decode would be (3 rows, 3 tokens); alignment must snap to the
    // exact same-stride serving tier (4 rows, 4 tokens) — never mis-snapping to stride-4 (4, 16) —
    // and prefill chunks snap to serving tiers <= max_prefill_chunk (64) while preserving B/2.
    let batch = sample_multi_row_batch(77, 3);
    let plan = CalibratedPlan::build(&batch, &shape, 16).expect("serving-aligned plan builds");
    assert!(
        plan.all_buckets
            .contains(&Bucket::step("step", StepMode::DECODE_GREEDY, 4, 4)),
        "3-row stride-1 decode must align to serving tier (4, 4), got {:?}",
        plan.all_buckets
    );
    assert!(
        !plan
            .all_buckets
            .contains(&Bucket::step("step", StepMode::DECODE_GREEDY, 4, 16)),
        "stride-1 decode must never align to a stride-4 speculative tier"
    );

    for bucket in &plan.all_buckets {
        assert!(
            serving_buckets.contains(bucket),
            "every sanitizer replay bucket must match a serving tier so kernels/cubins stay cached, got {bucket:?}"
        );
        if matches!(
            bucket.mode,
            StepMode::PREFILL_GREEDY | StepMode::PREFILL_SCORED
        ) {
            assert!(
                bucket.tokens <= shape.max_prefill_chunk,
                "prefill bucket {bucket:?} must stay bounded by max_prefill_chunk={}",
                shape.max_prefill_chunk
            );
        }
    }

    // Scored decode steps preserve active row counts (`<= bucket.rows`) and exact B/2 parity in
    // both bisections of the 3-row batch.
    assert!(plan.full.scored_step_count() >= 1);
    assert_eq!(
        plan.bisections.len(),
        2,
        "3-row batch produces 2 bisections"
    );
    let scored_slots = |replay_plan: &ReplayPlan| -> usize {
        replay_plan
            .steps
            .iter()
            .filter(|s| s.scored)
            .map(|s| s.columns.slots.len())
            .sum()
    };
    let active_full = scored_slots(&plan.full);
    for bisection in &plan.bisections {
        assert_eq!(bisection.halves.len(), 2, "{:?}", bisection.kind);
        for half in &bisection.halves {
            assert_eq!(
                half.scored_step_count(),
                plan.full.scored_step_count(),
                "every half of {:?} must preserve exact scored step count",
                bisection.kind
            );
        }
        let active_halves: usize = bisection.halves.iter().map(scored_slots).sum();
        assert_eq!(active_full, active_halves, "{:?}", bisection.kind);
    }
}

/// Regression for the `fig2` 128K `GoldenRef B/2` self-calibration failure (`rows=0, eps_nat=NaN`):
/// when `align_bucket` snaps replay steps onto larger padded serving buckets (such as
/// `decode_batch_sizes = [1, 8, 16, 32, 64]` padding a 4-row `stride = 4` decode onto
/// `8 rows / 32 tokens` and padding 4-row prefill onto `64 rows / 256 tokens`), GPU readback
/// slices logits to `step.active_logits_rows(bucket)` (excluding padding rows). `GateTally` must
/// validate and count `active_logits_rows` — never the padded `bucket.logits()` — so `B/2`
/// calibration and candidate evaluation produce complete finite baselines while still rejecting
/// truncated active rows. Also verifies mixed-`step_tokens` speculative decode batches keep
/// `step.logical_rows.len() == step.active_logits_rows(bucket)`.
#[test]
fn serving_aligned_padded_buckets_calibrate_and_evaluate_active_rows() {
    use crate::batch::StepMode;
    use crate::runner::buckets::Bucket;

    use super::replay::ReplayKind;

    let serving_buckets = vec![
        Bucket::step("step", StepMode::DECODE_GREEDY, 1, 4),
        Bucket::step("step", StepMode::DECODE_GREEDY, 8, 32),
        Bucket::step("step", StepMode::DECODE_GREEDY, 16, 64),
        Bucket::step("step", StepMode::PREFILL_GREEDY, 64, 256),
    ];
    let shape = ReplayShape {
        max_model_len: 4096,
        prefill: std::borrow::Cow::Borrowed("step"),
        decode: std::borrow::Cow::Borrowed("step"),
        decode_rows: 64,
        drafts: 3,
        max_prefill_chunk: 256,
        vocabulary: 32,
        expert_union: false,
        serving_buckets,
    };

    // Exact `fig2` structure: 4 real prefill rows (508 tokens each -> 1 scored prefill + 4
    // speculative `stride = 4` followup decodes) aligned onto padded serving tiers `(64, 256)`
    // and `(8, 32)` where every scored step has `active_logits_rows < bucket.logits()`.
    let rows: Vec<ReplayRow> = (0..4)
        .map(|row| ReplayRow {
            request_id: (row + 1) as u64,
            prefix_tokens: Vec::new(),
            step_tokens: (0..508).map(|t| ((t + row * 7) % 29 + 1) as u32).collect(),
            followup_tokens: Vec::new(),
            seed: Some(row as u64),
            kind: ReplayKind::Prefill,
            has_multimodal: false,
        })
        .collect();
    let batch = ReplayBatch { seq: 0, rows };
    let plan = CalibratedPlan::build(&batch, &shape, 64).expect("padded serving plan builds");
    assert_eq!(plan.bisections.len(), 2);

    let vocab = 16_usize;
    let synth_suite = |rp: &ReplayPlan, noise: f32, require_padded: bool| -> SuiteOutputs {
        let steps = rp
            .steps
            .iter()
            .enumerate()
            .map(|(step_idx, step)| {
                let bucket = &rp.buckets[step.bucket];
                let active_rows = step.active_logits_rows(bucket);
                assert_eq!(
                    active_rows,
                    step.logical_rows.len(),
                    "step {step_idx} active_logits_rows must equal logical_rows.len()"
                );
                if !step.scored {
                    return StepOutputs {
                        rows: active_rows,
                        chosen: vec![0; active_rows],
                        logits: Vec::new(),
                        futures: Vec::new(),
                        lengths: Vec::new(),
                        scored: false,
                        places: Vec::new(),
                        inputs: Vec::new(),
                    };
                }
                if require_padded {
                    assert!(
                        active_rows < bucket.logits() as usize,
                        "test must exercise strictly padded serving bucket: active={active_rows}, bucket_logits={}",
                        bucket.logits()
                    );
                }
                let mut logits = Vec::with_capacity(active_rows * vocab);
                let mut chosen = Vec::with_capacity(active_rows);
                for (pos, &full_row) in step.logical_rows.iter().enumerate() {
                    let peak = (full_row + pos) % vocab;
                    for v in 0..vocab {
                        let base = if v == peak { 6.0_f32 } else { -1.0_f32 };
                        logits.push(base + if v == (peak + 1) % vocab { noise } else { 0.0 });
                    }
                    chosen.push(peak as u32);
                }
                let slot_count = step.columns.slots.len();
                StepOutputs {
                    rows: active_rows,
                    chosen,
                    logits,
                    futures: vec![vec![1, 2, 3, 4]; slot_count],
                    lengths: vec![512; slot_count],
                    scored: true,
                    places: Vec::new(),
                    inputs: Vec::new(),
                }
            })
            .collect();
        SuiteOutputs { steps }
    };

    let golden_full = synth_suite(&plan.full, 0.0, true);

    let cal_tally = calibrate(
        &plan,
        &[Some(golden_full.clone())],
        &[],
        |half, _forced, _phase| Ok::<_, anyhow::Error>(vec![Some(synth_suite(half, 0.02, true))]),
    )
    .unwrap();
    assert!(
        !cal_tally.rows.suite_mismatch,
        "padded serving buckets must not trigger suite_mismatch"
    );
    let cal = cal_tally.into_calibration();
    // 4 active prefill rows + 4 followup decode steps * (4 rows * stride 4) = 68 active rows of
    // the batch, scored once by each of its two bisections.
    assert_eq!((cal.batches, cal.bisections), (1, 2));
    assert_eq!(cal.rows, 2 * 68);
    assert_eq!(cal.non_finite_rows, 0);
    assert!(cal.eps_nat_max.is_finite() && cal.eps_nat_max > 0.0);
    assert!(cal.eps_nat_mean.is_finite() && cal.eps_nat_mean > 0.0);

    // Candidate with noise inside calibrated baseline must be Admitted with exact active coverage.
    let candidate = synth_suite(&plan.full, 0.01, true);
    let cand_tally = GateTally::of(&plan.full, &[Some(&golden_full)], &[Some(candidate)]);
    let metrics = cand_tally.into_metrics(cal, 2.0);
    assert_eq!(metrics.rows, 68);
    assert_eq!(metrics.expected_rows, 68);
    assert_eq!(evaluate_gate(&metrics, 2.0), Verdict::Admitted);

    // Truncating a scored step below `active_logits_rows` must still be rejected as malformed.
    let mut truncated = synth_suite(&plan.full, 0.0, true);
    let first_scored = truncated
        .steps
        .iter_mut()
        .find(|s| s.scored)
        .expect("at least one scored step");
    first_scored.rows -= 1;
    first_scored.chosen.pop();
    first_scored.logits.truncate(first_scored.rows * vocab);
    let bad_tally = GateTally::of(&plan.full, &[Some(&golden_full)], &[Some(truncated)]);
    assert!(bad_tally.suite_mismatch);
    let bad_metrics = bad_tally.into_metrics(cal, 2.0);
    assert!(matches!(
        evaluate_gate(&bad_metrics, 2.0),
        Verdict::Refused(_)
    ));

    // Mixed-`step_tokens` speculative decode batch: row 0 has 1 step token while row 1 has 4.
    // Both execute at uniform `max_stride = 4`, so `logical_rows` must stay 1-to-1 with
    // `active_logits_rows` and calibrate cleanly.
    let mixed_decode = ReplayBatch {
        seq: 1,
        rows: vec![
            ReplayRow {
                request_id: 10,
                prefix_tokens: vec![1, 2, 3, 4],
                step_tokens: vec![5],
                followup_tokens: Vec::new(),
                seed: Some(10),
                kind: ReplayKind::Decode,
                has_multimodal: false,
            },
            ReplayRow {
                request_id: 11,
                prefix_tokens: vec![6, 7, 8, 9],
                step_tokens: vec![10, 11, 12, 13],
                followup_tokens: Vec::new(),
                seed: Some(11),
                kind: ReplayKind::Decode,
                has_multimodal: false,
            },
        ],
    };
    let mixed_plan = CalibratedPlan::build(&mixed_decode, &shape, 64).expect("mixed decode builds");
    let mixed_full = synth_suite(&mixed_plan.full, 0.0, true);
    let mixed_h0 = synth_suite(&mixed_plan.bisections[0].halves[0], 0.02, false);
    let mixed_h1 = synth_suite(&mixed_plan.bisections[0].halves[1], 0.02, false);
    // Note: in half_0 (row 0 alone), captured decode has stride 1 while in full it has stride 4;
    // verify full's captured decode step itself matches `active_logits_rows == logical_rows.len()`.
    for (idx, step) in mixed_plan.full.steps.iter().enumerate() {
        assert_eq!(
            step.active_logits_rows(&mixed_plan.full.buckets[step.bucket]),
            step.logical_rows.len(),
            "mixed full step {idx} active_logits_rows must equal logical_rows.len()"
        );
    }
    let _ = (mixed_full, mixed_h0, mixed_h1);
}

/// A decode batch of `count` real rows whose tokens depend on `seq`, so batches of different
/// sequence numbers carry different traffic.
fn distinct_decode_batch(seq: u64, count: usize) -> ReplayBatch {
    let rows = (0..count)
        .map(|row| {
            let base = ((seq as usize * 3 + row * 2) % 7) as u32 + 1;
            sample_row(
                seq * 100 + row as u64,
                &[base, base + 2, base + 1, base + 4, base + 3],
                &[base + 5],
                &[],
                ReplayKind::Decode,
            )
        })
        .collect();
    ReplayBatch { seq, rows }
}

/// Self-calibration states the natural noise of every scored row of real traffic it replays: the
/// baseline's maximum and mean run over each row of the pinned batch and of every further batch,
/// once per bisection of that batch.
#[test]
fn self_calibration_takes_maximum_and_mean_over_every_row_of_every_batch_and_bisection() {
    let shape = test_shape(8);
    let pinned = CalibratedPlan::build(&distinct_decode_batch(1, 4), &shape, 16).unwrap();
    let further = [
        CalibratedPlan::build(&distinct_decode_batch(2, 4), &shape, 16).unwrap(),
        CalibratedPlan::build(&distinct_decode_batch(3, 3), &shape, 16).unwrap(),
    ];

    // A row's logits depend on how many rows share its step and on which row follows it there,
    // so each bisection of each batch perturbs its rows differently.
    let mut golden = SimulatedModel::new(shape.vocabulary as usize);
    golden.batch_jitter = 0.002;
    golden.cross_talk = 0.05;

    // The expectation, derived row by row without the calibration helpers: each scored row of a
    // batch is replayed once more inside each half that holds it, and compared with the same row
    // of the full batch. Every scored step of these decode batches emits its rows in row order.
    let vocab = shape.vocabulary as usize;
    let mut expected: Vec<(u64, BisectionKind, f64)> = Vec::new();
    for plan in std::iter::once(&pinned).chain(&further) {
        let full = run_replay_steps(&mut golden, &plan.full, None)
            .unwrap()
            .unwrap();
        let full_scored = full.scored_steps();

        for bisection in &plan.bisections {
            for half in &bisection.halves {
                let forced = project_forced_for_half(&plan.full, half, &full).unwrap();
                let replayed = run_replay_steps(&mut golden, half, Some(&forced))
                    .unwrap()
                    .unwrap();
                let half_scored = half
                    .steps
                    .iter()
                    .zip(&replayed.steps)
                    .filter(|(step, _)| step.scored);

                for (ordinal, (step, outputs)) in half_scored.enumerate() {
                    for (position, &row) in step.logical_rows.iter().enumerate() {
                        let in_half = &outputs.logits[position * vocab..(position + 1) * vocab];
                        let in_full = &full_scored[ordinal].logits[row * vocab..(row + 1) * vocab];
                        let divergence = row_jsd(in_full, in_half).unwrap().js;
                        expected.push((plan.batch.seq, bisection.kind, divergence));
                    }
                }
            }
        }
    }
    let divergences: Vec<f64> = expected.iter().map(|&(_, _, js)| js).collect();
    let largest = divergences.iter().copied().fold(0.0, f64::max);
    let mean = divergences.iter().sum::<f64>() / divergences.len() as f64;

    // One captured decode step and `D` follow-up steps score every row of a batch; each of the
    // two bisections of a batch scores them once. The three-row batch is placed in four rows,
    // the width the bound is designed for.
    let scored_steps = 1 + FOLLOWUP_DECODE_STEPS;
    assert_eq!(divergences.len(), 2 * scored_steps * (4 + 4 + 4));

    let pinned_full = run_replay_steps(&mut golden, &pinned.full, None).unwrap();
    let calibration =
        drive_calibration(&mut golden, pinned_full.as_ref(), &pinned, &further).unwrap();

    assert_eq!(calibration.batches, 3);
    assert_eq!(calibration.bisections, 6);
    assert_eq!(calibration.rows, divergences.len());
    assert_eq!(calibration.non_finite_rows, 0);
    assert_eq!(calibration.eps_nat_max, largest);
    assert!(
        (calibration.eps_nat_mean - mean).abs() <= 1e-12 * mean,
        "mean {} differs from the mean {mean} of every scored row",
        calibration.eps_nat_mean
    );

    // The scenario separates the samples: the largest divergence lies outside the interleaved
    // bisection of the pinned batch, so an estimate from that bisection alone would be smaller.
    let pinned_interleaved = expected
        .iter()
        .filter(|&&(seq, kind, _)| {
            seq == pinned.batch.seq && kind == BisectionKind::RowBit { bit: 0 }
        })
        .map(|&(_, _, js)| js)
        .fold(0.0, f64::max);
    assert!(
        pinned_interleaved < largest,
        "the pinned batch's interleaved bisection alone already holds the largest divergence \
         {largest}"
    );

    // The same batch alone yields the rows of its own two bisections only.
    let alone = drive_calibration(&mut golden, pinned_full.as_ref(), &pinned, &[]).unwrap();
    assert_eq!((alone.batches, alone.bisections), (1, 2));
    assert_eq!(alone.rows, 2 * scored_steps * 4);
    assert!(alone.eps_nat_max <= calibration.eps_nat_max);
}

/// Calibration replays, beside the pinned batch, every other real batch in its widest form that
/// the pinned plan's slots and pages, the caller's activation memory and the replay token budget
/// hold; it leaves out what none of them holds.
#[test]
fn calibration_batches_join_in_their_widest_form_the_pinned_ranks_hold() {
    let shape = test_shape(8);
    let page = 16;
    let pinned = CalibratedPlan::build(&distinct_decode_batch(1, 4), &shape, page).unwrap();
    assert_eq!(pinned.full.pages, vec![2, 2, 2, 2]);

    // Sequence 4: rows whose contexts need more pages than a pinned slot holds, even with their
    // prefixes trimmed to the shortest window.
    let long_prefix: Vec<u32> = (0..100).map(|token| token % 15 + 1).collect();
    let long = ReplayBatch {
        seq: 4,
        rows: (0..2)
            .map(|row| sample_row(400 + row, &long_prefix, &[3], &[], ReplayKind::Decode))
            .collect(),
    };
    let batches = [
        distinct_decode_batch(2, 4),
        // The pinned batch's own sequence number: it is already calibrated as the pinned batch.
        distinct_decode_batch(1, 4),
        // More rows than the pinned plan has slots: joins as the widest prefix of its rows, in the
        // order a plan replays them, that fits.
        distinct_decode_batch(3, 8),
        long,
        distinct_decode_batch(5, 4),
    ];
    let everything = |_: &CalibratedPlan| true;
    let chosen = |plans: &[CalibratedPlan]| -> Vec<(u64, usize)> {
        plans
            .iter()
            .map(|plan| (plan.batch.seq, plan.batch.rows.len()))
            .collect()
    };

    let unbounded = calibration_batches(&batches, &pinned, &shape, page, usize::MAX, everything);
    assert_eq!(chosen(&unbounded), vec![(2, 4), (3, 4), (5, 4)]);
    assert_eq!(unbounded[0].batch.seq, batches[0].seq);
    assert_eq!(
        rows_by_request(&unbounded[0].batch.rows),
        rows_by_request(&batches[0].rows)
    );
    let widest = CalibratedPlan::build(&batches[2], &shape, page).unwrap();
    assert!(is_verbatim_row_prefix(&unbounded[1].batch, &widest.batch));

    // The calibrated batches stay within the replay token budget together: once the pinned
    // batch and sequences 2 and 3 are counted, sequence 5 has room for two of its rows only, and
    // fewer than four real rows are still replayed in four placed rows, so it stays out.
    let row_tokens = batches[0].rows[0].total_tokens();
    let budget = 14 * row_tokens;
    let bounded = calibration_batches(&batches, &pinned, &shape, page, budget, everything);
    assert_eq!(chosen(&bounded), vec![(2, 4), (3, 4)]);
    let replayed: usize = std::iter::once(&pinned)
        .chain(&bounded)
        .map(|plan| plan.batch.total_tokens())
        .sum();
    assert!(replayed <= budget);

    // A batch whose buckets the ranks' activation memory does not hold stays out: memory that
    // holds steps of two rows only holds no form, since every form replays four placed rows.
    let small_steps_only = |plan: &CalibratedPlan| plan.all_buckets.iter().all(|b| b.rows <= 2);
    let narrow = calibration_batches(
        &batches,
        &pinned,
        &shape,
        page,
        usize::MAX,
        small_steps_only,
    );
    assert!(chosen(&narrow).is_empty());

    // A session started with its pinned batch alone calibrates that batch only.
    let only_pinned = calibration_batches(
        &batches[1..2],
        &pinned,
        &shape,
        page,
        usize::MAX,
        everything,
    );
    assert!(only_pinned.is_empty());
}

/// A published reference states the sample its calibration was measured on, and a later session
/// of the epoch or a successor epoch reuses that calibration with its sample instead of measuring
/// a smaller one.
#[test]
fn published_calibration_states_its_sample_and_is_reused_with_it() {
    use super::published::{decode_published, encode_published};

    let batch = distinct_decode_batch(11, 4);
    let identity = Identity {
        checkpoint: "/checkpoints/model".into(),
        format: "auto:BFloat16".into(),
        batch_digest: batch_digest(&batch),
        layout: "Model [text tp4 pp1 Local None]".into(),
        weights_digest: [1; 32],
        config_digest: [2; 32],
        build_digest: [3; 32],
        kernel_digest: [4; 32],
        options_digest: [5; 32],
        speculative: None,
    };
    let outputs = SuiteOutputs {
        steps: vec![StepOutputs {
            rows: 1,
            chosen: vec![2],
            logits: vec![0.5, 1.5, 4.0, 0.25],
            futures: Vec::new(),
            lengths: Vec::new(),
            scored: true,
            places: Vec::new(),
            inputs: Vec::new(),
        }],
    };
    let measured = CalibrationBaseline {
        eps_nat_max: 0.0014,
        eps_nat_mean: 0.00003,
        rows: 320,
        batches: 2,
        bisections: 4,
        requests: 4,
        placements: 4,
        non_finite_rows: 0,
    };

    let encoded = encode_published(&identity, &batch, &outputs, &measured).unwrap();
    let published = decode_published(&encoded).unwrap().calibration;
    assert_eq!(published, measured);

    // A later session of the epoch takes the published calibration and replays nothing.
    let (reused, ran) = resolve_publish_baseline(
        CalibrationBaseline::default(),
        Some(published),
        || -> Result<CalibrationBaseline> { anyhow::bail!("the published calibration is reused") },
    )
    .unwrap();
    assert!(!ran);
    assert_eq!(reused, measured);

    // A successor epoch, which replays the predecessor's pinned batch alone, keeps the
    // predecessor's larger sample and noise beside its own.
    let successor = CalibrationBaseline {
        eps_nat_max: 0.0007,
        eps_nat_mean: 0.00002,
        rows: 160,
        batches: 1,
        bisections: 2,
        requests: 2,
        placements: 4,
        non_finite_rows: 0,
    };
    let merged = merge_calibration_baselines([published, successor]);
    assert_eq!(merged, measured);

    // A reference published by a build that recorded no sample still yields its noise baseline.
    #[derive(serde::Serialize)]
    struct WithoutSample {
        eps_nat_max: f64,
        eps_nat_mean: f64,
        rows: usize,
        non_finite_rows: usize,
    }
    let earlier = service::msgpack::encode(&WithoutSample {
        eps_nat_max: 0.0009,
        eps_nat_mean: 0.00004,
        rows: 80,
        non_finite_rows: 0,
    })
    .unwrap();
    let decoded: CalibrationBaseline = service::msgpack::decode(&earlier).unwrap();
    assert_eq!(
        decoded,
        CalibrationBaseline {
            eps_nat_max: 0.0009,
            eps_nat_mean: 0.00004,
            rows: 80,
            batches: 0,
            bisections: 0,
            requests: 0,
            placements: 0,
            non_finite_rows: 0,
        }
    );
}

/// Abandoning the handle, as an epoch ending on a sticky device fault does, cancels the active
/// run and admits no further one, and returns without waiting for the run to unwind: its thread
/// may wait for a device kernel that never completes.
#[test]
fn abandon_cancels_the_active_run_and_returns_without_waiting_for_it() {
    let mut launch = testkit::serving::launch();
    let timeout = Duration::from_secs(20);
    launch.engine_config.sanitizer.timeout = timeout;
    let storage = StorageLaunch {
        socket: "/tmp/unused-abandon-test.sock".to_owned(),
        deployment: "abandon-test".to_owned(),
        claim: [0; 16],
        tcp: None,
        peers: Vec::new(),
        epoch: 1,
        standby: false,
        standby_storage: StandbyStorage::Auto,
    };
    let sanitizer = Sanitizer::spawn(launch, storage, default_graph_options(), None);

    // A run that does not unwind.
    let run_cancel = sanitizer.begin_unfinished_run_for_test(1);

    let began = Instant::now();
    sanitizer.abandon();
    let elapsed = began.elapsed();
    assert!(
        elapsed < timeout,
        "abandon waited {elapsed:?} for a run that never unwinds"
    );
    assert!(run_cancel.is_cancelled());

    // The handle admits no further publish: it returns without starting one, where an open
    // handle would refuse to start a run beside the live one.
    sanitizer
        .publish_reference(vec![sample_multi_row_batch(950, 2)], None, false)
        .expect("an abandoned handle starts no publish");
    assert!(!sanitizer.has_published());

    // Let the handle's drop, which closes it, find nothing to wait for.
    sanitizer.complete_run(false, false, false);
}

/// A verification that waits for a generation to finish resolving ends when the sanitizer
/// closes: the epoch may end before that generation reports its resolution.
#[test]
fn verify_waiting_for_a_resolving_generation_ends_when_the_sanitizer_closes() {
    let launch = testkit::serving::launch();
    let storage = StorageLaunch {
        socket: "/tmp/unused-resolving-test.sock".to_owned(),
        deployment: "resolving-test".to_owned(),
        claim: [0; 16],
        tcp: None,
        peers: Vec::new(),
        epoch: 1,
        standby: false,
        standby_storage: StandbyStorage::Auto,
    };
    let gen0 = default_graph_options();
    let sanitizer = Sanitizer::spawn(launch, storage, gen0.clone(), None);
    sanitizer.committing(1);

    let (ended_tx, ended_rx) = std::sync::mpsc::channel();
    let verifying = {
        let sanitizer = Arc::clone(&sanitizer);
        std::thread::spawn(move || {
            let outcome = sanitizer.verify(2, gen0, vec![sample_multi_row_batch(960, 2)], None);
            let _ = ended_tx.send(outcome.map(|_| ()));
        })
    };
    assert!(
        ended_rx.recv_timeout(Duration::from_millis(100)).is_err(),
        "the verification started beside a resolving generation"
    );

    sanitizer.close();
    let outcome = ended_rx
        .recv_timeout(Duration::from_secs(20))
        .expect("the verification must end once the sanitizer closed");
    outcome.expect_err("a closed sanitizer verifies nothing");
    verifying.join().unwrap();
}

/// A target whose layout spans a host its predecessor did not (a tensor group widened from one
/// host to two) is compared on the logits of the replayed batch by the host that holds the
/// predecessor's reference. The host that holds none scores no row, so it neither refuses the
/// target as a mismatch nor loosens the verdict of the host that compares; its ranks are still
/// held to the hard gates, and the bounds are those of every other comparison.
#[test]
fn a_host_without_the_predecessors_reference_scores_nothing_and_keeps_the_hard_gates() {
    let shape = test_shape(4);
    let batch = sample_multi_row_batch(1090, 4);
    let plan = CalibratedPlan::build(&batch, &shape, 16).unwrap();
    let mut model = SimulatedModel::new(16);
    let reference = run_replay_steps(&mut model, &plan.full, None)
        .unwrap()
        .expect("the predecessor's reference");
    let calibration = CalibrationBaseline {
        eps_nat_max: 0.01,
        eps_nat_mean: 0.005,
        rows: 16,
        non_finite_rows: 0,
        ..CalibrationBaseline::default()
    };
    let verdict_of = |hosts: Vec<GateTally>| {
        let mut hosts = hosts.into_iter();
        let mut merged = hosts.next().unwrap();
        for later in hosts {
            merged.merge(later);
        }
        let metrics = merged.into_metrics(calibration, DEFAULT_SANITIZER_TOLERANCE);
        (
            evaluate_gate(&metrics, DEFAULT_SANITIZER_TOLERANCE),
            metrics,
        )
    };
    // Each host of the target: two ranks that compute the logits of the same batch.
    let host = |outputs: &SuiteOutputs, holds_reference: bool| {
        tally_against_predecessor(
            &plan.full,
            holds_reference.then_some(&reference),
            &[(true, Some(outputs)), (true, Some(outputs))],
        )
    };

    // The same logits on both hosts: the comparing host's rows alone are scored, and admitted.
    let (_, compared) = verdict_of(vec![host(&reference, true)]);
    assert!(compared.rows > 0);
    let joined = host(&reference, false);
    assert!(!joined.suite_mismatch);
    let (verdict, metrics) = verdict_of(vec![host(&reference, true), joined]);
    assert!(matches!(verdict, Verdict::Admitted));
    assert_eq!(metrics.rows, compared.rows);

    // A divergence the comparing host measures refuses the target as it does on one host.
    let mut diverged = reference.clone();
    for step in diverged.steps.iter_mut().filter(|step| step.scored) {
        for logit in step.logits.iter_mut().step_by(3) {
            *logit += 4.0;
        }
    }
    let (alone, _) = verdict_of(vec![host(&diverged, true)]);
    let (widened, _) = verdict_of(vec![host(&diverged, true), host(&reference, false)]);
    assert!(matches!(alone, Verdict::Refused(_)));
    assert!(matches!(widened, Verdict::Refused(_)));

    // The host without the reference still fails the hard gates: non-finite logits, and a rank
    // that computes logits and produced none.
    let mut non_finite = reference.clone();
    let scored = non_finite
        .steps
        .iter_mut()
        .find(|step| step.scored)
        .expect("a scored step");
    scored.logits[0] = f32::NAN;
    let (verdict, metrics) = verdict_of(vec![host(&reference, true), host(&non_finite, false)]);
    assert!(metrics.non_finite_rows > 0);
    assert!(matches!(verdict, Verdict::Refused(_)));

    let absent = tally_against_predecessor(&plan.full, None, &[(true, None)]);
    assert!(absent.suite_mismatch);
    let (verdict, _) = verdict_of(vec![host(&reference, true), absent]);
    assert!(matches!(verdict, Verdict::Refused(_)));

    // No host holds the reference: nothing was compared, which is refused, never admitted.
    let (verdict, _) = verdict_of(vec![host(&reference, false), host(&reference, false)]);
    assert!(matches!(verdict, Verdict::Refused(_)));
}

/// The divisions a batch is calibrated over part every two of its rows, with the fewest
/// divisions that can: one for each bit of a row index. Every row is therefore replayed both
/// beside and apart from each other row, wherever the batch placed them, so which rows happen
/// to be neighbours no longer decides whether a row's variation with its batch is measured.
#[test]
fn calibration_divisions_part_every_two_rows_whatever_their_order() {
    use super::replay::row_bit_halves;

    for rows in 2_usize..=65 {
        let divisions = row_bit_halves(rows);
        let fewest = (0_u32..).find(|bits| 1_usize << bits >= rows).unwrap();
        assert_eq!(divisions.len(), fewest as usize, "{rows} rows");

        for halves in &divisions {
            // Each division replays every row once, and neither half is empty.
            assert!(halves.iter().all(|half| !half.is_empty()), "{rows} rows");
            let mut replayed: Vec<usize> = halves.iter().flatten().copied().collect();
            replayed.sort_unstable();
            assert_eq!(replayed, (0..rows).collect::<Vec<_>>(), "{rows} rows");
        }
        for first in 0..rows {
            for second in first + 1..rows {
                assert!(
                    divisions.iter().any(|halves| halves[0].contains(&first)
                        != halves[1].contains(&first)
                        && halves[0].contains(&first) != halves[0].contains(&second)),
                    "rows {first} and {second} of {rows} are never parted"
                );
            }
        }
    }

    // A discrete deviation that one row shows only apart from one particular other row (two
    // near-tied logits that move one step of the output dtype). Whatever places the two rows
    // take in the batch, a calibration over these divisions replays the row apart from the
    // other and measures the step; over the even/odd and first/second halves alone it measured
    // it for some orders only.
    let step = 0.004359_f64;
    let rows = 16_usize;
    let measured = |divisions: &[[Vec<usize>; 2]], row: usize, other: usize| {
        divisions
            .iter()
            .filter(|halves| halves[0].contains(&row) != halves[0].contains(&other))
            .map(|_| step)
            .fold(0.0, f64::max)
    };
    let two_ways = [
        [
            (0..rows).step_by(2).collect::<Vec<_>>(),
            (1..rows).step_by(2).collect::<Vec<_>>(),
        ],
        [(0..rows / 2).collect(), (rows / 2..rows).collect()],
    ];
    let by_bit = row_bit_halves(rows);
    let mut two_ways_estimates = BTreeSet::new();
    for row in 0..rows {
        for other in (0..rows).filter(|&other| other != row) {
            assert_eq!(measured(&by_bit, row, other), step, "rows {row}, {other}");
            two_ways_estimates.insert(measured(&two_ways, row, other).to_bits());
        }
    }
    assert_eq!(
        two_ways_estimates.len(),
        2,
        "the two fixed divisions measured the step for some row orders and missed it for others"
    );

    // The plans of a real batch are those divisions, in the batch's own slots, with the halves of
    // odd bits running their rows in descending order.
    let plan = CalibratedPlan::build(&sample_multi_row_batch(1100, 5), &test_shape(8), 16).unwrap();
    let slots: Vec<Vec<Vec<u32>>> = plan
        .bisections
        .iter()
        .map(|bisection| {
            bisection
                .halves
                .iter()
                .map(|half| half.active_slots.clone())
                .collect()
        })
        .collect();
    assert_eq!(
        slots,
        vec![
            vec![vec![1, 3, 5], vec![2, 4]],
            vec![vec![5, 2, 1], vec![4, 3]],
            vec![vec![1, 2, 3, 4], vec![5]],
        ]
    );
}

/// Real rows of different prompt lengths, two of them with the same content, whose prefill
/// tokens exceed one 64-token chunk of [`test_shape`] together, so the order of the rows decides
/// how a batched prefill packs them.
fn prompts_of_mixed_lengths() -> Vec<ReplayRow> {
    let mut rows: Vec<ReplayRow> = (0..11_u32)
        .map(|prompt| {
            let len = 5 + (prompt * 7) % 13;
            let tokens: Vec<u32> = (0..len).map(|t| (prompt * 3 + t * 7) % 15 + 1).collect();
            sample_row(
                u64::from(prompt) + 1,
                &[],
                &tokens,
                &[],
                ReplayKind::Prefill,
            )
        })
        .collect();
    let mut repeated = rows[4].clone();
    repeated.request_id = 12;
    rows.push(repeated);
    rows
}

/// Deterministic arrival orders of `count` rows: as recorded, reversed, rotated, even positions
/// before odd ones, and a Fisher-Yates shuffle driven by a fixed linear congruential sequence.
fn arrival_orders(count: usize) -> Vec<Vec<usize>> {
    let recorded: Vec<usize> = (0..count).collect();
    let reversed: Vec<usize> = recorded.iter().rev().copied().collect();
    let rotated: Vec<usize> = (0..count).map(|index| (index + 5) % count).collect();
    let interleaved: Vec<usize> = (0..count).step_by(2).chain((1..count).step_by(2)).collect();
    let mut shuffled = recorded.clone();
    let mut state = 0x2545_f491_4f6c_dd1d_u64;
    for index in (1..count).rev() {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        shuffled.swap(index, (state >> 33) as usize % (index + 1));
    }
    vec![recorded, reversed, rotated, interleaved, shuffled]
}

/// The verdict on a candidate depends on the rows of real traffic the sanitizer replays, not on
/// the order their requests arrived in: the same rows, recorded in any order, are selected,
/// narrowed, replayed, calibrated and judged alike, to the bit. The simulated model's logits of
/// a row depend on the rows beside it in each step and on how many rows a step holds, as a real
/// kernel's rounding does, so a replay laid out in arrival order would calibrate a different
/// bound for each order.
#[test]
fn the_same_rows_are_judged_alike_whatever_order_they_arrived_in() {
    let shape = test_shape(16);
    let page = 64;
    let rows = prompts_of_mixed_lengths();

    let mut golden = SimulatedModel::new(16);
    golden.batch_jitter = 0.002;
    golden.cross_talk = 0.03;
    let mut candidate = golden.clone();
    candidate.drift_logit = 0.01;

    let mut judged = BTreeSet::new();
    let mut replayed = BTreeSet::new();
    for order in arrival_orders(rows.len()) {
        let batch = ReplayBatch {
            seq: 40,
            rows: order.iter().map(|&index| rows[index].clone()).collect(),
        };
        // A token budget below the batch's 122 tokens narrows it, so which rows are kept is part
        // of the verdict.
        let selected = select_fitting_batch(
            std::slice::from_ref(&batch),
            &shape,
            page,
            BatchLimits {
                max_replay_tokens: 90,
                prefer_verbatim: false,
            },
        )
        .expect("a narrowed form fits");
        assert!(
            selected.rows.len() < rows.len(),
            "the budget narrows the batch"
        );
        let plan = CalibratedPlan::build(&selected, &shape, page).unwrap();
        replayed.insert(batch_digest(&plan.batch));

        let (metrics, verdict, calibrated) = drive_candidate_verification(
            &mut golden,
            &mut candidate,
            &plan,
            DEFAULT_SANITIZER_TOLERANCE,
        )
        .unwrap();
        assert!(calibrated, "a drifting candidate is calibrated against");
        assert!(
            metrics.eps_nat_max > 0.0,
            "calibration measured natural noise"
        );
        judged.insert((
            metrics.d_max.to_bits(),
            metrics.d_mean.to_bits(),
            metrics.eps_nat_max.to_bits(),
            metrics.eps_nat_mean.to_bits(),
            format!("{verdict:?}"),
        ));
    }
    assert_eq!(replayed.len(), 1, "every order replays the same rows");
    assert_eq!(judged.len(), 1, "every order is judged alike: {judged:?}");
}

/// A [`ReplaySide`] that records, for each row of the full batch, every position it takes among
/// the rows of the decode steps it runs in.
struct PositionRecorder {
    model: SimulatedModel,
    positions: BTreeMap<usize, BTreeSet<usize>>,
}

impl ReplaySide for PositionRecorder {
    fn start(&mut self, plan: &ReplayPlan) -> Result<()> {
        self.model.start(plan)
    }

    fn step(&mut self, plan: &ReplayPlan, index: usize) -> Result<Option<StepOutputs>> {
        let step = &plan.steps[index];
        if plan.buckets[step.bucket].is_decode() {
            for (position, &slot) in step.columns.slots.iter().enumerate() {
                let row = plan.slot_full_row(slot).expect("a slot of the plan");
                self.positions.entry(row).or_default().insert(position);
            }
        }
        self.model.step(plan, index)
    }

    fn force(&mut self, slot: u32, futures: &[u32]) -> Result<()> {
        self.model.force(slot, futures)
    }

    fn verify_poison(&mut self) -> Result<Option<PoisonTampering>> {
        self.model.verify_poison()
    }
}

/// A row's logits vary with its position in a step, so calibration replays every row of a batch
/// at two different positions at least: the full batch and its halves together never pin a row
/// to one place. A batch of fewer real rows than the design width places them in that width
/// first, so even a single real row runs at several positions.
#[test]
fn calibration_runs_every_row_at_two_positions_at_least() {
    let shape = test_shape(32);
    for rows in 1..=17 {
        let plan = CalibratedPlan::build(&sample_multi_row_batch(50, rows), &shape, 16).unwrap();
        let mut golden = PositionRecorder {
            model: SimulatedModel::new(16),
            positions: BTreeMap::new(),
        };
        golden.model.batch_jitter = 0.002;
        let mut candidate = golden.model.clone();
        candidate.drift_logit = 0.01;

        let (_, _, calibrated) = drive_candidate_verification(
            &mut golden,
            &mut candidate,
            &plan,
            DEFAULT_SANITIZER_TOLERANCE,
        )
        .unwrap();
        assert!(
            calibrated,
            "{rows} rows: a drifting candidate is calibrated against"
        );
        // A batch of one or two real rows places them in the design width.
        assert_eq!(golden.positions.len(), rows.max(4), "{rows} rows");
        for (row, positions) in &golden.positions {
            assert!(
                positions.len() >= 2,
                "row {row} of {rows} runs only at positions {positions:?}"
            );
        }
    }
}

/// A real batch of fewer rows than the natural-noise bound is designed for is calibrated at the
/// design width: its real rows are placed again at other positions and beside other companions,
/// so one real row calibrates exactly the bound that four real requests with its tokens do, and
/// the baseline states one real request in four placed rows.
#[test]
fn a_single_real_row_is_calibrated_at_the_design_width() {
    let shape = test_shape(8);
    let row = sample_multi_row_batch(60, 1).rows.remove(0);
    let single = ReplayBatch {
        seq: 60,
        rows: vec![row.clone()],
    };
    // Four real requests that happened to carry the same tokens.
    let four = ReplayBatch {
        seq: 61,
        rows: (0..4)
            .map(|request| ReplayRow {
                request_id: 100 + request,
                ..row.clone()
            })
            .collect(),
    };

    let mut golden = SimulatedModel::new(16);
    golden.batch_jitter = 0.002;
    golden.cross_talk = 0.03;
    let mut calibrated = |batch: &ReplayBatch| {
        let plan = CalibratedPlan::build(batch, &shape, 16).unwrap();
        let full = run_replay_steps(&mut golden, &plan.full, None).unwrap();
        let calibration = drive_calibration(&mut golden, full.as_ref(), &plan, &[]).unwrap();
        (plan.real_rows(), calibration)
    };

    let (single_real, single_cal) = calibrated(&single);
    let (four_real, four_cal) = calibrated(&four);
    assert_eq!((single_real, four_real), (1, 4));
    assert!(
        single_cal.eps_nat_max > 0.0,
        "the placements measured noise"
    );
    assert_eq!(
        single_cal.eps_nat_max.to_bits(),
        four_cal.eps_nat_max.to_bits()
    );
    assert_eq!(
        single_cal.eps_nat_mean.to_bits(),
        four_cal.eps_nat_mean.to_bits()
    );
    assert_eq!(single_cal.rows, four_cal.rows);
    assert_eq!((single_cal.requests, single_cal.placements), (1, 4));
    assert_eq!((four_cal.requests, four_cal.placements), (4, 4));

    // Calibrating the same real row again measures the same bound.
    let (_, again) = calibrated(&single);
    assert_eq!(again, single_cal);
}

/// A replay side whose logits are a fixed function of each row's context, as a model's are, and
/// which verifies speculative drafts greedily: a draft is accepted while it equals the token the
/// row before it chose, the slot commits through its last accepted draft, and the next step's
/// first input is the token chosen after it. It proposes as many drafts as the replayed plan's
/// verification steps carry. Its choices lie in the upper half of the vocabulary and its drafter
/// proposes tokens of the lower half, as the replayed rows' recorded tokens are, so every draft it
/// verifies is rejected.
struct ContextModel {
    vocab: u32,
    /// Tokens fed to each slot by absolute position.
    fed: BTreeMap<u32, Vec<u32>>,
    /// Each slot's next inputs `[token, draft_1, ...]`.
    next: BTreeMap<u32, Vec<u32>>,
}

impl ContextModel {
    fn new(vocab: u32) -> Self {
        Self {
            vocab,
            fed: BTreeMap::new(),
            next: BTreeMap::new(),
        }
    }

    /// The token the model chooses after `context`, always in the upper half of the vocabulary.
    fn choose(&self, context: &[u32]) -> u32 {
        let half = self.vocab / 2;
        let digest = context.iter().fold(17_u32, |digest, &token| {
            digest.wrapping_mul(31).wrapping_add(token + 1)
        });
        half + digest % half
    }
}

impl ReplaySide for ContextModel {
    fn start(&mut self, _plan: &ReplayPlan) -> Result<()> {
        self.fed.clear();
        self.next.clear();
        Ok(())
    }

    fn step(&mut self, plan: &ReplayPlan, index: usize) -> Result<Option<StepOutputs>> {
        let step = &plan.steps[index];
        let decode = plan.buckets[step.bucket].is_decode();
        let drafts = plan
            .buckets
            .iter()
            .map(|bucket| bucket.stride())
            .max()
            .unwrap_or(1)
            - 1;
        let rows = &step.columns.rows;
        let mut outputs = StepOutputs {
            scored: step.scored,
            ..StepOutputs::default()
        };
        for call in &rows.calls {
            let first = rows.query_offsets[call.rows.start as usize] as usize;
            let end = rows.query_offsets[call.rows.end as usize] as usize;
            let next = self.next.get(&call.slot).cloned().unwrap_or_default();
            let mut fed = self.fed.remove(&call.slot).unwrap_or_default();
            let mut chosen = Vec::new();
            for token in first..end {
                let id = u32::try_from(step.columns.input_ids[token])
                    .unwrap_or_else(|_| next[token - first]);
                fed.truncate(rows.positions[token] as usize);
                fed.push(id);
                // A decode row emits logits on every token, a prefill row on its last one.
                if decode || token + 1 == end {
                    chosen.push(self.choose(&fed));
                }
            }
            self.fed.insert(call.slot, fed);

            // Greedy verification: inputs after the first are drafts of the tokens chosen before.
            let accepted = match decode {
                true => (1..end - first)
                    .take_while(|&draft| next.get(draft) == chosen.get(draft - 1))
                    .count(),
                false => 0,
            };
            let committed = match decode {
                true => rows.positions[first] as u32 + accepted as u32 + 1,
                false => rows.positions[end - 1] as u32 + 1,
            };
            let bonus = if decode {
                chosen[accepted]
            } else {
                chosen[chosen.len() - 1]
            };
            let half = self.vocab / 2;
            let future: Vec<u32> = std::iter::once(bonus)
                .chain((1..=drafts).map(|draft| (bonus + draft) % half))
                .collect();
            self.next.insert(call.slot, future.clone());

            for &token in &chosen {
                if step.scored {
                    outputs
                        .logits
                        .extend((0..self.vocab).map(|v| if v == token { 5.0_f32 } else { 0.0 }));
                }
            }
            outputs.rows += chosen.len();
            outputs.chosen.extend(chosen);
            if drafts > 0 {
                outputs.futures.push(future);
                outputs.lengths.push(committed);
            }
        }
        Ok(Some(outputs))
    }

    fn force(&mut self, slot: u32, futures: &[u32]) -> Result<()> {
        let next = self.next.entry(slot).or_default();
        if next.len() < futures.len() {
            next.resize(futures.len(), 0);
        }
        next[..futures.len()].copy_from_slice(futures);
        Ok(())
    }

    fn verify_poison(&mut self) -> Result<Option<PoisonTampering>> {
        Ok(None)
    }
}

/// The same replayed rows run once without speculative decoding and once verifying three drafts
/// per step, each in turn the reference the other is teacher-forced onto. Every position both
/// replays computed for a slot is an expected row; the candidate is fed the reference's token at
/// every position, so each such row is compared, except a row after a verification step that
/// rejected a draft, whose recurrent state rolled back to another commit length than the other
/// replay's: that row diverged and is not compared.
#[test]
fn replays_of_other_speculative_strides_compare_every_position_both_computed() {
    use super::replay::RowPlace;

    let vocab = 64_u32;
    // Two decode rows captured on a speculative server (the step carries three drafts), whose
    // recorded tokens lie in the lower half of the vocabulary the model never chooses.
    let rows: Vec<ReplayRow> = (0..2_u32)
        .map(|row| {
            let prefix: Vec<u32> = (0..100).map(|k| (row * 7 + k) % 30 + 1).collect();
            sample_row(
                u64::from(row) + 1,
                &prefix,
                &[1 + row, 2 + row, 3 + row, 4 + row],
                &[10 + row, 11 + row, 12 + row, 13 + row],
                ReplayKind::Decode,
            )
        })
        .collect();
    let all: Vec<usize> = (0..rows.len()).collect();
    let plan = |drafts: u32| {
        let mut shape = test_shape(4);
        shape.vocabulary = vocab;
        shape.drafts = drafts;
        ReplayPlan::build_subset(&rows, &all, &shape, 16, false).expect("replay plan")
    };

    // The first input position at which a run's rows of a slot follow a draft rejection: the end
    // of the slot's first verification step that committed short of the positions it fed.
    let rejections = |plan: &ReplayPlan, outputs: &SuiteOutputs| -> BTreeMap<u32, u32> {
        let mut first = BTreeMap::new();
        for (step, out) in plan.steps.iter().zip(&outputs.steps) {
            for (index, &slot) in step.columns.slots.iter().enumerate() {
                let slot = slot as u32;
                let end = out
                    .places
                    .iter()
                    .filter(|place| place.slot == slot)
                    .map(|place| place.position)
                    .max();
                if let (Some(end), Some(&committed)) = (end, out.lengths.get(index))
                    && committed < end
                {
                    first.entry(slot).or_insert(end);
                }
            }
        }
        first
    };

    for (reference_drafts, candidate_drafts) in [(0, 3), (3, 0)] {
        let reference_plan = plan(reference_drafts);
        let candidate_plan = plan(candidate_drafts);
        let reference = run_replay_steps(&mut ContextModel::new(vocab), &reference_plan, None)
            .expect("reference replay")
            .expect("reference outputs");
        let candidate = run_replay_steps(
            &mut ContextModel::new(vocab),
            &candidate_plan,
            Some(&reference),
        )
        .expect("candidate replay")
        .expect("candidate outputs");

        // Expected rows: the candidate's scored rows at a slot and position the reference scored.
        let computed: BTreeSet<(u32, u32)> = reference
            .scored_steps()
            .iter()
            .flat_map(|step| step.places.iter().map(|place| (place.slot, place.position)))
            .collect();
        let shared: Vec<RowPlace> = candidate
            .scored_steps()
            .iter()
            .flat_map(|step| step.places.iter().copied())
            .filter(|place| computed.contains(&(place.slot, place.position)))
            .collect();
        // Diverged rows: those after a rejection in either replay.
        let rejected = [
            rejections(&reference_plan, &reference),
            rejections(&candidate_plan, &candidate),
        ];
        let after_rejection = |place: &RowPlace| {
            rejected.iter().any(|first| {
                first
                    .get(&place.slot)
                    .is_some_and(|&end| place.position > end)
            })
        };
        let diverged = shared.iter().filter(|place| after_rejection(place)).count();

        let tally = GateTally::of_refs(&candidate_plan, &[Some(&reference)], &[Some(&candidate)]);
        let case =
            format!("{reference_drafts} reference drafts, {candidate_drafts} candidate drafts");
        assert!(diverged > 0 && shared.len() > diverged, "{case}");
        assert!(!tally.suite_mismatch, "{case}");
        assert_eq!(tally.non_finite_rows, 0, "{case}");
        assert_eq!(tally.expected_rows, shared.len(), "{case}");
        assert_eq!(tally.diverged_rows, diverged, "{case}");
        assert_eq!(tally.js.len(), shared.len() - diverged, "{case}");
        assert!(tally.js.iter().all(|&js| js == 0.0), "{case}");
    }
}

/// A target whose speculative decoding differs from the predecessor's reference replays its
/// cross-epoch comparison under the speculative decoding the reference states, so both run the
/// same steps: every row the target computes is a row of the reference in the same context, and
/// identical computations compare with zero divergence in both directions (a plain target against
/// a reference of three drafts, and the reverse). A reference that states no speculative decoding
/// is replayed under the target's own and aligned by step order: equal speculative decoding
/// compares every row, another one is refused.
#[test]
fn a_target_replays_under_the_speculative_decoding_its_reference_states() {
    use super::published::{Speculation, decode_published, encode_published};
    use super::replay::RowPlace;

    let vocab = 64_u32;
    let rows: Vec<ReplayRow> = (0..2_u32)
        .map(|row| {
            let prefix: Vec<u32> = (0..100).map(|k| (row * 7 + k) % 30 + 1).collect();
            sample_row(
                u64::from(row) + 1,
                &prefix,
                &[1 + row, 2 + row, 3 + row, 4 + row],
                &[10 + row, 11 + row, 12 + row, 13 + row],
                ReplayKind::Decode,
            )
        })
        .collect();
    let batch = ReplayBatch { seq: 0, rows };
    let all: Vec<usize> = (0..batch.rows.len()).collect();
    let shape = |drafts: u32| ReplayShape {
        vocabulary: vocab,
        drafts,
        ..test_shape(4)
    };
    let plan = |shape: &ReplayShape| {
        ReplayPlan::build_subset(&batch.rows, &all, shape, 16, false).expect("replay plan")
    };
    let speculation = |drafts: u32| Speculation {
        drafts,
        rejection: hlse::progress::Rule::Standard,
        drafting: hlse::progress::Drafting::Argmax,
        acceptance_length: None,
        drafter: None,
    };
    // The reference an epoch of `drafts` drafts publishes, as its successor reads it back.
    let published = |drafts: u32, speculative: Option<Speculation>| {
        let outputs = run_replay_steps(&mut ContextModel::new(vocab), &plan(&shape(drafts)), None)
            .expect("reference replay")
            .expect("reference outputs");
        let identity = Identity {
            checkpoint: "/checkpoints/model".into(),
            format: "auto:BFloat16".into(),
            batch_digest: batch_digest(&batch),
            layout: "Model [text tp1 pp1 Local None]".into(),
            weights_digest: [1; 32],
            config_digest: [2; 32],
            build_digest: [3; 32],
            kernel_digest: [4; 32],
            options_digest: [5; 32],
            speculative,
        };
        let encoded =
            encode_published(&identity, &batch, &outputs, &CalibrationBaseline::default())
                .expect("encoded reference");
        decode_published(&encoded).expect("decoded reference")
    };
    let scored_places = |outputs: &SuiteOutputs| -> Vec<Vec<RowPlace>> {
        outputs
            .scored_steps()
            .iter()
            .map(|step| step.places.clone())
            .collect()
    };

    for (reference_drafts, target_drafts) in [(3, 0), (0, 3)] {
        let case = format!("{reference_drafts} reference drafts, {target_drafts} target drafts");
        let reference = published(reference_drafts, Some(speculation(reference_drafts)));
        let stated = reference.identity.speculative.as_ref().expect("stated");
        assert_eq!(stated, &speculation(reference_drafts), "{case}");

        // The target replays under the reference's speculative decoding.
        let replayed = ReplayShape {
            drafts: stated.drafts,
            ..shape(target_drafts)
        };
        let target_plan = plan(&replayed);
        let target = run_replay_steps(
            &mut ContextModel::new(vocab),
            &target_plan,
            Some(&reference.outputs),
        )
        .expect("target replay")
        .expect("target outputs");
        assert_eq!(
            scored_places(&target),
            scored_places(&reference.outputs),
            "{case}"
        );

        let tally = GateTally::of_refs(&target_plan, &[Some(&reference.outputs)], &[Some(&target)]);
        let rows: usize = target.scored_steps().iter().map(|step| step.rows).sum();
        assert!(rows > 0, "{case}");
        assert!(!tally.suite_mismatch, "{case}");
        assert_eq!(tally.non_finite_rows, 0, "{case}");
        assert_eq!(tally.expected_rows, rows, "{case}");
        assert_eq!(tally.diverged_rows, 0, "{case}");
        if reference_drafts > 0 {
            assert!(
                tally.rejected_draft_rows > 0,
                "{case}: doubly-rejected drafts must be accounted in rejected_draft_rows"
            );
        } else {
            assert_eq!(tally.rejected_draft_rows, 0, "{case}");
        }
        assert!(!tally.js.is_empty(), "{case}");
        assert_eq!(tally.js.len() + tally.rejected_draft_rows, rows, "{case}");
        assert!(tally.js.iter().all(|&js| js == 0.0), "{case}");
        assert!(tally.is_exact_zero_match(false), "{case}");

        // A reference that states no speculative decoding is replayed under the target's own:
        // aligned by step order, compared when both ran the same steps and refused otherwise.
        let unstated = published(reference_drafts, None);
        assert!(
            unstated
                .outputs
                .steps
                .iter()
                .all(|step| step.places.is_empty()),
            "{case}"
        );
        for drafts in [reference_drafts, target_drafts] {
            let own_plan = plan(&shape(drafts));
            let own = run_replay_steps(
                &mut ContextModel::new(vocab),
                &own_plan,
                Some(&unstated.outputs),
            )
            .expect("target replay")
            .expect("target outputs");
            let tally = GateTally::of_refs(&own_plan, &[Some(&unstated.outputs)], &[Some(&own)]);
            assert_eq!(
                tally.suite_mismatch,
                drafts != reference_drafts,
                "{case}, {drafts}"
            );
            if drafts == reference_drafts {
                assert!(tally.js.iter().all(|&js| js == 0.0), "{case}");
            }
        }
    }
}

#[test]
fn single_request_calibration_adds_real_causal_prefix_batch_without_synthetic_tokens() {
    use super::replay::distinct_content_rows;

    let shape = test_shape(8);
    let page = 16;
    // A single 34-token prefill request with 4 real follow-up decode tokens (matching the
    // low-load single-request serving case).
    let prompt: Vec<u32> = (0..34_u32).map(|i| (i % 15) + 1).collect();
    let followup = vec![2, 5, 9, 13];
    let single_batch = ReplayBatch {
        seq: 0,
        rows: vec![sample_row(7, &[], &prompt, &followup, ReplayKind::Prefill)],
    };
    let pinned = CalibratedPlan::build(&single_batch, &shape, page).expect("pinned plan");
    assert_eq!(pinned.real_rows(), 1);
    assert_eq!(pinned.batch.rows.len(), 4);
    assert_eq!(distinct_content_rows(&pinned.batch), 1);

    // `candidate_buckets` pre-profiles every bucket used by both `pinned` and the causal-prefix
    // calibration batch.
    let (profiled, _) =
        candidate_buckets(std::slice::from_ref(&single_batch), &shape, page).expect("buckets");

    let further = calibration_batches(&[single_batch], &pinned, &shape, page, 8192, |plan| {
        plan.all_buckets.iter().all(|b| profiled.contains(b))
    });
    assert_eq!(
        further.len(),
        1,
        "low-diversity single-request session must append one real causal-prefix calibration batch"
    );
    let causal = &further[0];
    assert_eq!(causal.batch.rows.len(), 4);
    assert_eq!(
        distinct_content_rows(&causal.batch),
        4,
        "causal-prefix calibration batch must supply 4 distinct real content rows"
    );
    // Real-request reporting stays honest: all 4 rows came from the 1 real request.
    assert_eq!(causal.real_rows(), 1);

    // Every token in every derived row is a contiguous causal prefix of the real served stream.
    let full_stream: Vec<u32> = prompt.iter().chain(&followup).copied().collect();
    for row in &causal.batch.rows {
        assert_eq!(row.request_id, 7);
        let row_stream: Vec<u32> = row
            .prefix_tokens
            .iter()
            .chain(&row.step_tokens)
            .chain(&row.followup_tokens)
            .copied()
            .collect();
        assert!(
            full_stream.starts_with(&row_stream),
            "derived row tokens {row_stream:?} must be an exact causal prefix of real traffic"
        );
    }
    let mut lengths: Vec<usize> = causal
        .batch
        .rows
        .iter()
        .map(|row| row.prefix_tokens.len() + row.step_tokens.len())
        .collect();
    lengths.sort_unstable();
    assert_eq!(lengths, vec![8, 17, 25, 34]);
}

#[test]
fn forced_cross_epoch_calibration_measures_target_noise_on_predecessor_trajectory() {
    use super::worker::{
        calibrate, calibrate_forced_pinned, merge_calibration_baselines, needs_forced_rerun,
    };

    /// Deterministic mock whose free-running argmax can flip on prefill and whose batch-size
    /// (`B=4` vs `B=2`) logit perturbation depends on the exact token context conditioned on.
    struct TrajectorySensitiveModel {
        vocab: u32,
        /// Token chosen on the prefill step of row 0 (differs between predecessor and target so
        /// `T_target != T_prev` and `needs_forced_rerun` is true).
        row0_prefill_choice: u32,
        /// Context token that triggers elevated `B/2` batch-size sensitivity (models a razor-edge
        /// MoE router tie on a specific continuation token present in `T_prev` but not `T_target`).
        sensitive_context_token: u32,
        /// Logit shift applied when `batch_width < 4` on `sensitive_context_token`.
        half_batch_shift: f32,
        /// Additional cross-layout logit shift on `sensitive_context_token` (between pred and
        /// target at full batch width).
        layout_shift: f32,
        fed: BTreeMap<u32, Vec<u32>>,
        next: BTreeMap<u32, Vec<u32>>,
    }

    impl TrajectorySensitiveModel {
        fn logits_for(&self, fed: &[u32], batch_slots: usize) -> Vec<f32> {
            let mut logits = vec![0.0_f32; self.vocab as usize];
            let last = *fed.last().unwrap_or(&0);
            let is_row0_prefill = fed.len() == 6 && fed[0] == 1;
            if is_row0_prefill {
                // Genuine greedy near-tie between tokens 9 and 11 (JS ~ 1e-5 across pred/target,
                // yet argmax flips 9 -> 11 so `T_target != T_prev`).
                let other = if self.row0_prefill_choice == 9 { 11 } else { 9 };
                logits[self.row0_prefill_choice as usize] = 2.01;
                logits[other as usize] = 2.00;
                return logits;
            }
            let primary = (last + 3) % self.vocab;
            let runner_up = (primary + 1) % self.vocab;
            logits[primary as usize] = 2.0;
            logits[runner_up as usize] = 1.8;
            if fed.get(6) == Some(&self.sensitive_context_token) && fed.len() > 6 {
                logits[runner_up as usize] += self.layout_shift;
                if batch_slots < 4 {
                    logits[runner_up as usize] += self.half_batch_shift;
                }
            }
            logits
        }
    }

    impl ReplaySide for TrajectorySensitiveModel {
        fn start(&mut self, _: &ReplayPlan) -> Result<()> {
            self.fed.clear();
            self.next.clear();
            Ok(())
        }

        fn step(&mut self, plan: &ReplayPlan, index: usize) -> Result<Option<StepOutputs>> {
            let step = &plan.steps[index];
            let bucket = &plan.buckets[step.bucket];
            let decode = bucket.is_decode();
            let drafts = plan
                .buckets
                .iter()
                .map(|bucket| bucket.stride())
                .max()
                .unwrap_or(1)
                - 1;
            let rows = &step.columns.rows;
            let batch_slots = rows.calls.len();
            let mut outputs = StepOutputs {
                scored: step.scored,
                ..StepOutputs::default()
            };
            for call in &rows.calls {
                let first = rows.query_offsets[call.rows.start as usize] as usize;
                let end = rows.query_offsets[call.rows.end as usize] as usize;
                let next = self.next.get(&call.slot).cloned().unwrap_or_default();
                let mut fed = self.fed.remove(&call.slot).unwrap_or_default();
                let mut chosen = Vec::new();
                for token in first..end {
                    let id = u32::try_from(step.columns.input_ids[token])
                        .unwrap_or_else(|_| next[token - first]);
                    fed.truncate(rows.positions[token] as usize);
                    fed.push(id);
                    if decode || token + 1 == end {
                        let row_logits = self.logits_for(&fed, batch_slots);
                        let best = row_logits
                            .iter()
                            .enumerate()
                            .max_by(|(_, a), (_, b)| a.total_cmp(b))
                            .map_or(0, |(idx, _)| idx as u32);
                        chosen.push(best);
                        if step.scored {
                            outputs.logits.extend(row_logits);
                        }
                    }
                }
                self.fed.insert(call.slot, fed);
                let bonus = *chosen.last().unwrap_or(&0);
                let future: Vec<u32> = std::iter::once(bonus)
                    .chain((1..=drafts).map(|d| (bonus + d) % self.vocab))
                    .collect();
                self.next.insert(call.slot, future.clone());
                outputs.rows += chosen.len();
                outputs.chosen.extend(chosen);
                if drafts > 0 {
                    outputs.futures.push(future);
                    // Matches production `judged()` (`synthetic_acceptance_length = Some(drafts)`).
                    outputs.lengths.push(rows.positions[end - 1] as u32 + 1);
                }
            }
            Ok(Some(outputs))
        }

        fn force(&mut self, slot: u32, futures: &[u32]) -> Result<()> {
            let next = self.next.entry(slot).or_default();
            if next.len() < futures.len() {
                next.resize(futures.len(), 0);
            }
            next[..futures.len()].copy_from_slice(futures);
            Ok(())
        }

        fn verify_poison(&mut self) -> Result<Option<PoisonTampering>> {
            Ok(None)
        }
    }

    let vocab = 16_u32;
    let pred_choice = 9_u32;
    let target_choice = 11_u32;
    let batch = ReplayBatch {
        seq: 6,
        rows: vec![
            sample_row(1, &[], &[1, 2, 3, 4, 5, 6], &[], ReplayKind::Prefill),
            sample_row(2, &[], &[2], &[], ReplayKind::Prefill),
            sample_row(3, &[], &[3], &[], ReplayKind::Prefill),
            sample_row(4, &[], &[4], &[], ReplayKind::Prefill),
        ],
    };

    for drafts in [0_u32, 3] {
        let mut shape = test_shape(8);
        shape.drafts = drafts;
        let plan = CalibratedPlan::build(&batch, &shape, 16).expect("calibrated plan");

        let make_pred = || TrajectorySensitiveModel {
            vocab,
            row0_prefill_choice: pred_choice,
            sensitive_context_token: pred_choice,
            half_batch_shift: 0.05,
            layout_shift: 0.0,
            fed: BTreeMap::new(),
            next: BTreeMap::new(),
        };
        let make_target = || TrajectorySensitiveModel {
            vocab,
            row0_prefill_choice: target_choice,
            sensitive_context_token: pred_choice,
            half_batch_shift: 0.35,
            layout_shift: 0.45,
            fed: BTreeMap::new(),
            next: BTreeMap::new(),
        };

        // Predecessor runs free-running (`T_prev`) and calibrates its own small `B/2` baseline.
        let pred_full = run_replay_steps(&mut make_pred(), &plan.full, None)
            .expect("pred full")
            .expect("pred outputs");
        let pred_cal = calibrate(&plan, &[Some(pred_full.clone())], &[], |p, forced, _| {
            Ok::<_, anyhow::Error>(vec![run_replay_steps(
                &mut make_pred(),
                p,
                forced[0].as_ref(),
            )?])
        })
        .expect("pred calibration")
        .into_calibration();

        // Target runs free-running (`T_target != T_prev` because row 0 flipped `9 -> 11`).
        let target_free = run_replay_steps(&mut make_target(), &plan.full, None)
            .expect("target free")
            .expect("target free outputs");
        assert!(
            needs_forced_rerun(&plan.full, &pred_full, &target_free),
            "drafts={drafts}: target must diverge from predecessor so forced rerun triggers"
        );

        // Build the exact teacher-forcing skeleton broadcast by `Session::succeed`.
        let forced_skeleton = SuiteOutputs {
            steps: pred_full
                .steps
                .iter()
                .map(|step| StepOutputs {
                    chosen: step.chosen.clone(),
                    logits: Vec::new(),
                    rows: step.rows,
                    scored: step.scored,
                    futures: step.futures.clone(),
                    lengths: step.lengths.clone(),
                    places: step.places.clone(),
                    inputs: step.inputs.clone(),
                })
                .collect(),
        };

        // Target replays teacher-forced onto `T_prev` (`succeed_cross_epoch`).
        let forced_full = run_replay_steps(&mut make_target(), &plan.full, Some(&forced_skeleton))
            .expect("target forced")
            .expect("target forced outputs");
        let cross_tally =
            GateTally::of_refs(&plan.full, &[Some(&pred_full)], &[Some(&forced_full)]);
        assert_eq!(cross_tally.diverged_rows, 0, "drafts={drafts}");

        // Calibrating target ONLY on its own free-running `T_target` misses the sensitive token
        // `pred_choice` altogether (`eps_nat_max == 0.0`), causing a false refusal on `T_prev`.
        let target_free_cal = calibrate(&plan, &[Some(target_free)], &[], |p, forced, _| {
            Ok::<_, anyhow::Error>(vec![run_replay_steps(
                &mut make_target(),
                p,
                forced[0].as_ref(),
            )?])
        })
        .expect("target free calibration")
        .into_calibration();
        assert_eq!(
            target_free_cal.eps_nat_max, 0.0,
            "drafts={drafts}: target free trajectory never visits sensitive token {pred_choice}"
        );
        let unmatched_cal = merge_calibration_baselines([pred_cal, target_free_cal]);
        let unmatched_metrics = cross_tally.clone().into_metrics(unmatched_cal, 2.0);
        assert!(
            matches!(evaluate_gate(&unmatched_metrics, 2.0), Verdict::Refused(_)),
            "drafts={drafts}: unmatched calibration must reproduce the false refusal"
        );

        // Matched-sample calibration on `forced_full` under `forced_skeleton` (`T_prev`) runs
        // every bisection half with zero diverged rows and captures target's true `B/2` variance
        // on `T_prev`, admitting the exact same cross-epoch tally without relaxing `alpha = 2.0`.
        let forced_tally = calibrate_forced_pinned(
            &plan,
            &[Some(forced_full)],
            &forced_skeleton,
            |p, forced, _| {
                Ok::<_, anyhow::Error>(vec![run_replay_steps(
                    &mut make_target(),
                    p,
                    forced[0].as_ref(),
                )?])
            },
        )
        .expect("forced calibration");
        assert_eq!(
            forced_tally.rows.diverged_rows, 0,
            "drafts={drafts}: every forced calibration half row must match RowPlace bit-for-bit"
        );
        let forced_cal = forced_tally.into_calibration();
        assert_eq!(forced_cal.rows, target_free_cal.rows, "drafts={drafts}");
        assert!(
            forced_cal.eps_nat_max > pred_cal.eps_nat_max,
            "drafts={drafts}: forced calibration must measure target's true B/2 noise on T_prev"
        );

        let matched_cal = merge_calibration_baselines([pred_cal, target_free_cal, forced_cal]);
        let matched_metrics = cross_tally.into_metrics(matched_cal, 2.0);
        assert_eq!(
            evaluate_gate(&matched_metrics, 2.0),
            Verdict::Admitted,
            "drafts={drafts}: matched-sample forced calibration must admit under alpha = 2.0"
        );
    }
}

#[test]
fn gate_metrics_records_top3_distinct_worst_rows_and_percentiles_with_speculative_acceptance() {
    let batch = ReplayBatch {
        seq: 11,
        rows: vec![
            ReplayRow {
                request_id: 1,
                prefix_tokens: Vec::new(),
                step_tokens: vec![1, 2, 3, 4],
                followup_tokens: Vec::new(),
                seed: Some(1),
                kind: ReplayKind::Prefill,
                has_multimodal: false,
            },
            ReplayRow {
                request_id: 2,
                prefix_tokens: Vec::new(),
                step_tokens: vec![5, 6, 7, 8],
                followup_tokens: Vec::new(),
                seed: Some(2),
                kind: ReplayKind::Prefill,
                has_multimodal: false,
            },
        ],
    };
    let mut shape = test_shape(8);
    shape.drafts = 3;
    let plan = CalibratedPlan::build(&batch, &shape, 16).expect("speculative plan");

    // Build identical reference and candidate speculative outputs with `stride = 4` across all
    // slots in `plan.full` (4 placements):
    // - Prefill commits length 4 on every slot.
    // - `followup decode 1`: slot 1 accepts only 1 token (`delta = 1`, so `t_in_stride = 1..3`
    //   are doubly-rejected drafts) while slots 2..=4 accept all 4 tokens (`delta = 4`).
    // - Inject 5 perturbations on `followup decode 1`:
    //   0. slot 1, `t_in_stride = 2` (doubly-rejected draft, `t >= max(1, 1)`): huge JS (> 0.30)
    //      that MUST be excluded from JSD / `worst_rows` and counted in `rejected_draft_rows`.
    //   1. slot 2, `t_in_stride = 1` (accepted draft, `t < 4`): largest active JS (with flip)
    //   2. slot 2, `t_in_stride = 2` (accepted draft, `t < 4`): 2nd largest active JS
    //   3. slot 1, `t_in_stride = 0` (committed root, `t < 1`): 3rd largest active JS
    //   4. slot 2, `t_in_stride = 3` (accepted draft, `t < 4`): 4th smaller active JS (>5% of
    //      active rows so `p95 > 0`, while `worst_rows` truncates strictly to top 3).
    let vocab = 8_usize;
    let base_logits = [4.0_f32, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    let make_suite = |perturb: bool| -> SuiteOutputs {
        let mut steps = Vec::with_capacity(plan.full.steps.len());
        let mut prev_len: BTreeMap<u32, u32> = BTreeMap::new();
        let mut decode_idx = 0_usize;
        for step in &plan.full.steps {
            let bucket = &plan.full.buckets[step.bucket];
            let active = step.active_logits_rows(bucket);
            if !step.scored {
                steps.push(StepOutputs::default());
                continue;
            }
            let mut logits = Vec::with_capacity(active * vocab);
            let mut places = Vec::with_capacity(active);
            let mut inputs = Vec::with_capacity(active);
            let mut chosen = Vec::with_capacity(active);
            let row_inputs = step.logits_inputs(bucket);
            for (row_idx, &(slot, token)) in row_inputs.iter().enumerate() {
                let mut row_logits = base_logits;
                if perturb && bucket.is_decode() && decode_idx == 0 {
                    // Row layout for 4 slots x stride 4: slot 1 -> 0..4, slot 2 -> 4..8.
                    match row_idx {
                        2 => {
                            // slot 1, t_in_stride = 2 (doubly-rejected draft): must NOT be scored.
                            row_logits[0] = 0.0;
                            row_logits[1] = 4.0;
                        }
                        5 => {
                            // slot 2, t_in_stride = 1 (accepted draft): #1 active divergence.
                            row_logits[0] = 2.0;
                            row_logits[1] = 2.5;
                        }
                        6 => {
                            // slot 2, t_in_stride = 2 (accepted draft): #2 active divergence.
                            row_logits[0] = 2.8;
                            row_logits[1] = 1.6;
                        }
                        0 => {
                            // slot 1, t_in_stride = 0 (committed root): #3 active divergence.
                            row_logits[0] = 3.2;
                            row_logits[1] = 1.0;
                        }
                        7 => {
                            // slot 2, t_in_stride = 3 (accepted draft): #4 smaller active shift.
                            row_logits[0] = 3.7;
                            row_logits[1] = 0.5;
                        }
                        _ => {}
                    }
                }
                logits.extend_from_slice(&row_logits);
                let pos = step.columns.rows.positions[token] as u32 + 1;
                places.push(super::replay::RowPlace {
                    slot,
                    position: pos,
                    context: u64::from(slot) * 1000 + u64::from(pos),
                });
                inputs.push(token as u32);
                let argmax = row_logits
                    .iter()
                    .enumerate()
                    .max_by(|(_, a), (_, b)| a.total_cmp(b))
                    .map_or(0, |(idx, _)| idx as u32);
                chosen.push(argmax);
            }
            let mut lengths = Vec::with_capacity(step.columns.slots.len());
            for &slot_i32 in &step.columns.slots {
                let slot = slot_i32 as u32;
                let next_len = if !bucket.is_decode() {
                    4
                } else {
                    let delta = if decode_idx == 0 && slot == 1 { 1 } else { 4 };
                    prev_len.get(&slot).copied().unwrap_or(4) + delta
                };
                prev_len.insert(slot, next_len);
                lengths.push(next_len);
            }
            if bucket.is_decode() {
                decode_idx += 1;
            }
            steps.push(StepOutputs {
                rows: active,
                chosen,
                logits,
                futures: vec![vec![0; 4]; step.columns.slots.len()],
                lengths,
                scored: true,
                places,
                inputs,
            });
        }
        SuiteOutputs { steps }
    };

    let reference = make_suite(false);
    let candidate = make_suite(true);

    // Evaluate across 2 TP ranks and merge across 2 hosts to verify per-row deduplication keeps 3
    // distinct active `(slot, pos, t_in_stride)` rows rather than repeating #1 across ranks.
    let mut host0 = GateTally::of_refs(
        &plan.full,
        &[Some(&reference), Some(&reference)],
        &[Some(&candidate), Some(&candidate)],
    );
    let host1 = GateTally::of_refs(
        &plan.full,
        &[Some(&reference), Some(&reference)],
        &[Some(&candidate), Some(&candidate)],
    );
    host0.merge(host1);

    let metrics = host0.into_metrics(CalibrationBaseline::default(), 2.0);
    // 3 rejected draft positions on slot 1 x 4 ranks across 2 hosts = 12 rejected draft rows.
    assert_eq!(metrics.rejected_draft_rows, 12);
    assert_eq!(
        metrics.rows + metrics.diverged_rows + metrics.rejected_draft_rows,
        metrics.expected_rows
    );
    assert_eq!(metrics.worst_rows.len(), 3);
    assert_eq!(metrics.js_p50, 0.0, "bulk active rows are exact zero");
    assert!(
        metrics.js_p95 > 0.0 && metrics.js_p95 < metrics.d_max,
        "p95={} must sit strictly below single-row spike d_max={}",
        metrics.js_p95,
        metrics.d_max
    );

    // #1: slot 2, t_in_stride = 1, accepted_len = Some(4) (doubly-rejected slot 1 t=2 excluded).
    let r0 = &metrics.worst_rows[0];
    assert_eq!(
        (r0.slot, r0.pos, r0.t_in_stride, r0.accepted_len),
        (2, 6, 1, Some(4))
    );
    assert!(r0.flipped);
    assert!((r0.js - metrics.d_max).abs() < 1e-12);
    assert!(
        metrics.d_max < 0.25,
        "doubly-rejected draft spike (>0.30) must not leak into d_max={}",
        metrics.d_max
    );

    // #2: slot 2, t_in_stride = 2, accepted_len = Some(4).
    let r1 = &metrics.worst_rows[1];
    assert_eq!(
        (r1.slot, r1.pos, r1.t_in_stride, r1.accepted_len),
        (2, 7, 2, Some(4))
    );
    assert!(!r1.flipped);
    assert!(r0.js > r1.js && r1.js > 0.0);

    // #3: slot 1, t_in_stride = 0, accepted_len = Some(1) -> committed root token.
    let r2 = &metrics.worst_rows[2];
    assert_eq!(
        (r2.slot, r2.pos, r2.t_in_stride, r2.accepted_len),
        (1, 5, 0, Some(1))
    );
    assert!(!r2.flipped);
    assert!(r1.js > r2.js && r2.js > 0.0);

    let formatted = metrics.format_worst_rows();
    assert!(formatted.contains("slot=2 pos=6 t_in_stride=1 accepted_len=4"));
    assert!(formatted.contains("slot=2 pos=7 t_in_stride=2 accepted_len=4"));
    assert!(formatted.contains("slot=1 pos=5 t_in_stride=0 accepted_len=1"));
}

/// Builds a deterministic speculative (`stride = 4`) [`SuiteOutputs`] for `plan` with explicit
/// per-step slot accepted lengths (`1..=stride`) and optional per-row logit customizer
/// `customize(decode_step_idx, slot, t_in_stride, logits)`.
fn build_speculative_test_suite(
    plan: &ReplayPlan,
    vocab: usize,
    with_places: bool,
    accepted_for: impl Fn(usize, u32) -> u32,
    customize: impl Fn(usize, u32, u32, &mut [f32]),
) -> SuiteOutputs {
    let mut steps = Vec::with_capacity(plan.steps.len());
    let mut prev_len: BTreeMap<u32, u32> = BTreeMap::new();
    let mut decode_idx = 0_usize;

    for step in &plan.steps {
        let bucket = &plan.buckets[step.bucket];
        let active = step.active_logits_rows(bucket);
        if !step.scored {
            steps.push(StepOutputs::default());
            continue;
        }
        let mut logits = Vec::with_capacity(active * vocab);
        let mut places = Vec::with_capacity(if with_places { active } else { 0 });
        let mut inputs = Vec::with_capacity(if with_places { active } else { 0 });
        let mut chosen = Vec::with_capacity(active);
        let mut slot_offsets: BTreeMap<u32, u32> = BTreeMap::new();
        for &(slot, token) in &step.logits_inputs(bucket) {
            let t_in_stride = if bucket.is_decode() {
                let entry = slot_offsets.entry(slot).or_insert(0);
                let cur = *entry;
                *entry += 1;
                cur
            } else {
                0
            };
            let mut row = vec![0.0_f32; vocab];
            row[0] = 4.0;
            if bucket.is_decode() {
                customize(decode_idx, slot, t_in_stride, &mut row);
            }
            let argmax = row
                .iter()
                .enumerate()
                .max_by(|(_, a), (_, b)| a.total_cmp(b))
                .map_or(0, |(idx, _)| idx as u32);
            chosen.push(argmax);
            logits.extend_from_slice(&row);
            if with_places {
                let pos = step.columns.rows.positions[token] as u32 + 1;
                places.push(super::replay::RowPlace {
                    slot,
                    position: pos,
                    context: u64::from(slot) * 10_000 + u64::from(pos),
                });
                inputs.push(token as u32);
            }
        }
        let mut lengths = Vec::with_capacity(step.columns.slots.len());
        for &slot_i32 in &step.columns.slots {
            let slot = slot_i32 as u32;
            let next_len = if !bucket.is_decode() {
                step.columns
                    .rows
                    .calls
                    .iter()
                    .find(|c| c.slot == slot)
                    .map_or(4, |c| {
                        let last_tok =
                            step.columns.rows.query_offsets[c.rows.end as usize] as usize - 1;
                        step.columns.rows.positions[last_tok] as u32 + 1
                    })
            } else {
                let base = prev_len.get(&slot).copied().unwrap_or_else(|| {
                    step.columns
                        .rows
                        .calls
                        .iter()
                        .find(|c| c.slot == slot)
                        .map_or(4, |c| {
                            let first_tok =
                                step.columns.rows.query_offsets[c.rows.start as usize] as usize;
                            step.columns.rows.positions[first_tok] as u32
                        })
                });
                base + accepted_for(decode_idx, slot)
            };
            prev_len.insert(slot, next_len);
            lengths.push(next_len);
        }
        if bucket.is_decode() {
            decode_idx += 1;
        }
        steps.push(StepOutputs {
            rows: active,
            chosen,
            logits,
            futures: vec![vec![0; 4]; step.columns.slots.len()],
            lengths,
            scored: true,
            places,
            inputs,
        });
    }
    SuiteOutputs { steps }
}

#[test]
fn doubly_rejected_speculative_drafts_are_excluded_from_jsd_and_b2_calibration() {
    let batch = ReplayBatch {
        seq: 21,
        rows: (0..4_u64)
            .map(|i| {
                let toks: Vec<u32> = (0..8).map(|t| (i as u32 * 3 + t) % 15 + 1).collect();
                sample_row(i + 1, &[], &toks, &[], ReplayKind::Prefill)
            })
            .collect(),
    };
    let mut shape = test_shape(8);
    shape.drafts = 3;
    let plan = CalibratedPlan::build(&batch, &shape, 16).expect("speculative plan");
    let vocab = 8_usize;
    // Slot 1 accepts 1 token on every decode step (`t = 1..3` rejected); slots 2..=4 accept 2
    // tokens (`t = 2..3` rejected).
    let accepted_for = |_d: usize, slot: u32| if slot == 1 { 1 } else { 2 };

    let golden_full =
        build_speculative_test_suite(&plan.full, vocab, true, accepted_for, |_, _, _, _| {});

    // B/2 halves carry tiny natural noise on active tokens (`t < accepted_len`) AND a huge 0.36+
    // JSD argmax-flip spike strictly on doubly-rejected draft positions (`t >= accepted_len`).
    let cal_tally = calibrate(
        &plan,
        &[Some(golden_full.clone())],
        &[],
        |half, _forced, _phase| {
            let half_out = build_speculative_test_suite(
                half,
                vocab,
                true,
                accepted_for,
                |decode_idx, slot, t_in_stride, row| {
                    let k = accepted_for(decode_idx, slot);
                    if t_in_stride >= k {
                        // Catastrophic spike on doubly-rejected draft: must NOT inflate B/2!
                        row[0] = 0.0;
                        row[1] = 4.5;
                    } else if decode_idx == 0 && t_in_stride == 0 {
                        // Benign natural FP noise (~0.002 nats) on committed root token.
                        row[1] = 0.35;
                    }
                },
            );
            Ok::<_, anyhow::Error>(vec![Some(half_out)])
        },
    )
    .expect("B/2 calibration");

    // 4 followups * (3 rejected on slot 1 + 3*2 rejected on slots 2..4) = 36 rejected drafts per
    // bisection; 2 bisections = 72 rejected draft rows.
    assert_eq!(cal_tally.rows.rejected_draft_rows, 2 * 36);
    assert_eq!(cal_tally.rows.non_finite_rows, 0);
    assert_eq!(
        cal_tally.rows.js.len() + cal_tally.rows.diverged_rows + cal_tally.rows.rejected_draft_rows,
        cal_tally.rows.expected_rows
    );
    let cal = cal_tally.into_calibration();
    assert!(
        cal.eps_nat_max > 0.0 && cal.eps_nat_max < 0.01,
        "B/2 calibration must stay tight on active tokens instead of inflating to rejected-draft \
         spike: eps_nat_max={}",
        cal.eps_nat_max
    );

    // Candidate with identical natural noise on active tokens + massive 0.36+ spike strictly on
    // doubly-rejected draft positions (`t >= max(k_ref, k_cand)`) must be Admitted under alpha=2.0.
    let good_cand = build_speculative_test_suite(
        &plan.full,
        vocab,
        true,
        accepted_for,
        |decode_idx, slot, t_in_stride, row| {
            let k = accepted_for(decode_idx, slot);
            if t_in_stride >= k {
                row[0] = 0.0;
                row[1] = 5.0;
            } else if decode_idx == 0 && t_in_stride == 0 {
                row[1] = 0.35;
            }
        },
    );
    let good_tally = GateTally::of_refs(&plan.full, &[Some(&golden_full)], &[Some(&good_cand)]);
    assert_eq!(good_tally.rejected_draft_rows, 36);
    assert_eq!(good_tally.flips, 0);
    assert_eq!(
        good_tally.js.len() + good_tally.diverged_rows + good_tally.rejected_draft_rows,
        good_tally.expected_rows
    );
    let good_metrics = good_tally.into_metrics(cal, 2.0);
    assert_eq!(evaluate_gate(&good_metrics, 2.0), Verdict::Admitted);
    assert!(good_metrics.d_max < 0.01);

    // Because B/2 calibration was NOT inflated by rejected-draft spikes, a real ~0.05-nat bug on a
    // committed token (`t = 0 < k`) is now strictly REFUSED under alpha = 2.0!
    let bad_cand = build_speculative_test_suite(
        &plan.full,
        vocab,
        true,
        accepted_for,
        |decode_idx, slot, t_in_stride, row| {
            if decode_idx == 0 && slot == 1 && t_in_stride == 0 {
                row[0] = 2.4;
                row[1] = 2.0;
            }
        },
    );
    let bad_metrics = GateTally::of_refs(&plan.full, &[Some(&golden_full)], &[Some(&bad_cand)])
        .into_metrics(cal, 2.0);
    assert!(
        matches!(evaluate_gate(&bad_metrics, 2.0), Verdict::Refused(_)),
        "tightened B/2 bound ({}) must catch real committed-token divergence ({})",
        bad_metrics.max_bound,
        bad_metrics.d_max
    );
}

#[test]
fn single_side_speculative_acceptance_mismatch_is_scored_and_gated() {
    let batch = ReplayBatch {
        seq: 22,
        rows: (0..4_u64)
            .map(|i| {
                let toks: Vec<u32> = (0..8).map(|t| (i as u32 * 5 + t) % 15 + 1).collect();
                sample_row(i + 1, &[], &toks, &[], ReplayKind::Prefill)
            })
            .collect(),
    };
    let mut shape = test_shape(8);
    shape.drafts = 3;
    let plan = CalibratedPlan::build(&batch, &shape, 16).expect("speculative plan");
    let vocab = 8_usize;

    // Test both placed-row (`with_places = true`) and legacy step-order (`with_places = false`),
    // and both mismatch directions `(k_ref = 1, k_cand = 3)` and `(k_ref = 3, k_cand = 1)`.
    for with_places in [true, false] {
        for (k_ref_slot1, k_cand_slot1) in [(1_u32, 3_u32), (3_u32, 1_u32)] {
            let ref_suite = build_speculative_test_suite(
                &plan.full,
                vocab,
                with_places,
                |d, slot| if d == 0 && slot == 1 { k_ref_slot1 } else { 4 },
                |_, _, _, _| {},
            );
            let cand_suite = build_speculative_test_suite(
                &plan.full,
                vocab,
                with_places,
                |d, slot| if d == 0 && slot == 1 { k_cand_slot1 } else { 4 },
                |d, slot, t_in_stride, row| {
                    if d == 0 && slot == 1 {
                        if t_in_stride == 2 {
                            // Active on the side with k = 3 (`t = 2 < max(1, 3)`): MUST be scored!
                            row[0] = 0.0;
                            row[1] = 4.5;
                        } else if t_in_stride == 3 {
                            // Rejected by BOTH sides (`t = 3 >= max(1, 3)`): MUST be excluded!
                            row[0] = 0.0;
                            row[2] = 6.0;
                        }
                    }
                },
            );

            let tally = GateTally::of_refs(&plan.full, &[Some(&ref_suite)], &[Some(&cand_suite)]);
            assert_eq!(
                tally.rejected_draft_rows, 1,
                "only slot 1 t=3 is doubly rejected (with_places={with_places}, \
                 k_ref={k_ref_slot1}, k_cand={k_cand_slot1})"
            );
            assert_eq!(tally.non_finite_rows, 0);
            assert_eq!(
                tally.js.len() + tally.diverged_rows + tally.rejected_draft_rows,
                tally.expected_rows
            );
            let metrics = tally.into_metrics(CalibrationBaseline::default(), 2.0);
            assert!(
                metrics.d_max > 0.25,
                "single-side accepted position t=2 must be scored and caught (d_max={})",
                metrics.d_max
            );
            assert_eq!(metrics.flips, 1);
            assert_eq!(metrics.worst_rows[0].slot, 1);
            assert_eq!(metrics.worst_rows[0].t_in_stride, 2);
            assert_eq!(metrics.worst_rows[0].accepted_len, Some(3));
            assert!(matches!(evaluate_gate(&metrics, 2.0), Verdict::Refused(_)));
        }
    }
}

#[test]
fn non_finite_logits_in_rejected_speculative_draft_still_refuses_hard_gate() {
    let batch = ReplayBatch {
        seq: 23,
        rows: (0..4_u64)
            .map(|i| {
                let toks: Vec<u32> = (0..8).map(|t| (i as u32 * 7 + t) % 15 + 1).collect();
                sample_row(i + 1, &[], &toks, &[], ReplayKind::Prefill)
            })
            .collect(),
    };
    let mut shape = test_shape(8);
    shape.drafts = 3;
    let plan = CalibratedPlan::build(&batch, &shape, 16).expect("speculative plan");
    let vocab = 8_usize;
    let accepted_for = |d: usize, slot: u32| if d == 0 && slot == 1 { 1 } else { 4 };

    let clean_ref =
        build_speculative_test_suite(&plan.full, vocab, true, accepted_for, |_, _, _, _| {});

    // 1. Candidate has NaN or +Inf strictly inside a doubly-rejected draft (`slot 1, t = 2 >= 1`).
    for bad_value in [f32::NAN, f32::INFINITY] {
        for with_places in [true, false] {
            let ref_suite = build_speculative_test_suite(
                &plan.full,
                vocab,
                with_places,
                accepted_for,
                |_, _, _, _| {},
            );
            let bad_cand = build_speculative_test_suite(
                &plan.full,
                vocab,
                with_places,
                accepted_for,
                |d, slot, t_in_stride, row| {
                    if d == 0 && slot == 1 && t_in_stride == 2 {
                        row[3] = bad_value;
                    }
                },
            );
            let tally = GateTally::of_refs(&plan.full, &[Some(&ref_suite)], &[Some(&bad_cand)]);
            assert_eq!(tally.non_finite_rows, 1);
            // Slot 1 had 3 rejected drafts (t=1,2,3): t=1,3 are finite rejected, t=2 is non-finite.
            assert_eq!(tally.rejected_draft_rows, 2);
            let metrics = tally.into_metrics(CalibrationBaseline::default(), 2.0);
            assert!(metrics.d_max.is_nan());
            assert!(metrics.d_mean.is_nan());
            assert_eq!(metrics.worst_rows[0].slot, 1);
            assert_eq!(metrics.worst_rows[0].t_in_stride, 2);
            assert_eq!(metrics.worst_rows[0].accepted_len, Some(1));
            assert!(metrics.worst_rows[0].js.is_nan());
            match evaluate_gate(&metrics, 2.0) {
                Verdict::Refused(reason) => assert!(
                    reason.contains("non-finite"),
                    "unexpected refusal reason: {reason}"
                ),
                Verdict::Admitted => {
                    panic!("non-finite logit {bad_value} in rejected draft must be refused")
                }
            }
        }
    }

    // 2. NaN in a doubly-rejected draft during B/2 self-calibration also invalidates calibration.
    let bad_cal = calibrate(&plan, &[Some(clean_ref)], &[], |half, _forced, _phase| {
        let out = build_speculative_test_suite(
            half,
            vocab,
            true,
            accepted_for,
            |d, slot, t_in_stride, row| {
                if d == 0 && slot == 1 && t_in_stride == 2 {
                    row[1] = f32::NAN;
                }
            },
        );
        Ok::<_, anyhow::Error>(vec![Some(out)])
    })
    .expect("calibrate returns tally")
    .into_calibration();
    assert!(bad_cal.non_finite_rows >= 1);
    assert!(bad_cal.eps_nat_max.is_nan());
    assert!(bad_cal.eps_nat_mean.is_nan());
}
