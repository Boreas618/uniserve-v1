//! Reproducible scheduler-thread per-step latency benchmark (`StepLoop` + `uniserve-core` hot path).
//!
//! Run in release mode to record pre-/post-replacement timings:
//! `cargo test --release -p engine --test scheduler_step_perf -- --ignored --nocapture`

#![allow(clippy::unwrap_used)]

use std::collections::BTreeMap;
use std::time::Instant;

use engine::memory::tier::TierRegistry;
use engine::scheduler::step_loop::{AcceptOp, NextCall, SampleOp, StepLoop, StepModel, StepOutputs};
use uniserve_core::contexts::{ContextDecl, Kind};
use uniserve_core::handles::{Access, Handles};
use uniserve_core::registry::Registry;
use uniserve_core::scheduler::{Batch, Budget, Input as SchedInput, Scheduler, Work};
use uniserve_core::Machine;

struct BenchModel {
    max_gen: usize,
}

impl StepModel for BenchModel {
    fn contexts(&self) -> Vec<ContextDecl> {
        vec![ContextDecl::new("kv", Kind::Append, 0, false)]
    }

    fn next(
        &self,
        _request: u64,
        committed: usize,
        prompt_len: usize,
        generated: usize,
    ) -> Option<NextCall> {
        if generated >= self.max_gen {
            return None;
        }
        let pending = (prompt_len + generated).saturating_sub(committed);
        let tokens = pending.max(1) as u32;
        Some(NextCall {
            function: if committed < prompt_len {
                "forward".to_owned()
            } else {
                "decode".to_owned()
            },
            tokens,
            drafts: Vec::new(),
        })
    }

    fn forward(
        &self,
        request: u64,
        call: &NextCall,
        _tokens: u32,
        sample: &dyn SampleOp,
        _accept: &dyn AcceptOp,
    ) -> std::result::Result<StepOutputs, engine::worker::Error> {
        if call.function == "forward" {
            return Ok(StepOutputs::committed(Vec::new()));
        }
        let tok = sample.sample(request, &[0.1, 0.9, 0.2]);
        Ok(StepOutputs::committed(vec![tok]))
    }
}

fn summarize_ns(mut samples: Vec<u128>) -> (f64, u128, u128, u128, u128) {
    samples.sort_unstable();
    let n = samples.len().max(1);
    let sum: u128 = samples.iter().sum();
    let mean = sum as f64 / n as f64;
    let p50 = samples[n / 2];
    let p95 = samples[(n * 95) / 100];
    let p99 = samples[(n * 99) / 100];
    let max = *samples.last().unwrap_or(&0);
    (mean, p50, p95, p99, max)
}

fn bench_step_loop(batch_size: usize, steps: usize) -> (f64, u128, u128, u128, u128) {
    let model = BenchModel { max_gen: steps + 4 };
    let tiers = TierRegistry::with_host(64 * 1024 * 1024);
    let mut loop_ = StepLoop::new(
        1,
        2,
        Budget {
            tokens: (batch_size as u32).max(1) * 4,
            requests: (batch_size as u32).max(1),
        },
        16,
        model.contexts(),
        4,
        steps + 16,
        (batch_size * ((steps + 16) / 4 + 4)).max(256),
        tiers,
    );
    for id in 1..=(batch_size as u64) {
        loop_.admit(id, vec![10, 20, 30, 40], id, &model).unwrap();
    }
    // Warmup prefill + 10 decode steps.
    for _ in 0..12 {
        let faults = loop_.step(&model).unwrap();
        assert!(faults.is_empty(), "warmup faults: {faults:?}");
    }
    let mut samples = Vec::with_capacity(steps);
    for _ in 0..steps {
        let t0 = Instant::now();
        let faults = loop_.step(&model).unwrap();
        let dt = t0.elapsed().as_nanos();
        assert!(faults.is_empty());
        samples.push(dt);
    }
    summarize_ns(samples)
}

fn bench_core_scheduler_direct(batch_size: usize, steps: usize) -> (f64, u128, u128, u128, u128) {
    let mut sched = Scheduler::new(
        1,
        Budget {
            tokens: batch_size as u32,
            requests: batch_size as u32,
        },
        8,
    );
    for id in 1..=(batch_size as u64) {
        sched.take(SchedInput::Arrived {
            request: id,
            pending: (steps + 100) as u32,
        });
    }
    let work: Vec<Work> = (1..=(batch_size as u64))
        .map(|id| Work {
            request: id,
            tokens: 1,
        })
        .collect();
    let batch = vec![Batch { group: 0, work }];
    // Warmup.
    for _ in 0..20 {
        sched.take(SchedInput::Picked(batch.clone()));
        while sched.next().is_some() {}
        sched.take(SchedInput::Finished { group: 0 });
        while sched.next().is_some() {}
    }
    let mut samples = Vec::with_capacity(steps);
    for _ in 0..steps {
        let t0 = Instant::now();
        sched.take(SchedInput::Picked(batch.clone()));
        while sched.next().is_some() {}
        sched.take(SchedInput::Finished { group: 0 });
        while sched.next().is_some() {}
        samples.push(t0.elapsed().as_nanos());
    }
    summarize_ns(samples)
}

fn bench_handles_and_registry(iters: usize) -> (f64, u128, u128, u128, u128) {
    let mut reg = Registry::new();
    reg.register("Kernel", "gated_delta_rule", 1u32).unwrap();
    reg.register("Kernel", "gated_delta_rule/prefill", 2u32).unwrap();
    reg.register("Schedule", "schedule", 3u32).unwrap();
    reg.seal();

    let mut handles = Handles::new();
    let w1 = handles.adopt("Tensor", 1u64, Access::Read);
    let w2 = handles.adopt("Tensor", 2u64, Access::Read);

    let mut samples = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t0 = Instant::now();
        let out = handles.lend("Tensor", 3u64, Access::Write);
        let _ = reg.resolve("Kernel", "gated_delta_rule/prefill");
        handles
            .borrow(
                "Tensor",
                &[(w1, Access::Read), (w2, Access::Read), (out, Access::Write)],
            )
            .unwrap();
        handles.end_call();
        samples.push(t0.elapsed().as_nanos());
    }
    summarize_ns(samples)
}

#[test]
#[ignore]
fn bench_scheduler_step_latency() {
    let mut results = BTreeMap::new();
    for &(label, batch, steps) in &[
        ("step_loop_b1", 1usize, 500usize),
        ("step_loop_b16", 16, 400),
        ("step_loop_b64", 64, 300),
    ] {
        let (mean, p50, p95, p99, max) = bench_step_loop(batch, steps);
        results.insert(
            label,
            serde_json::json!({
                "batch": batch, "steps": steps,
                "mean_ns": mean, "p50_ns": p50, "p95_ns": p95, "p99_ns": p99, "max_ns": max,
            }),
        );
    }
    for &(label, batch, steps) in &[
        ("core_sched_b1", 1usize, 5000usize),
        ("core_sched_b16", 16, 5000),
        ("core_sched_b64", 64, 2000),
        ("core_sched_b256", 256, 1000),
    ] {
        let (mean, p50, p95, p99, max) = bench_core_scheduler_direct(batch, steps);
        results.insert(
            label,
            serde_json::json!({
                "batch": batch, "steps": steps,
                "mean_ns": mean, "p50_ns": p50, "p95_ns": p95, "p99_ns": p99, "max_ns": max,
            }),
        );
    }
    {
        let (mean, p50, p95, p99, max) = bench_handles_and_registry(10_000);
        results.insert(
            "handles_registry_call",
            serde_json::json!({
                "iters": 10_000,
                "mean_ns": mean, "p50_ns": p50, "p95_ns": p95, "p99_ns": p99, "max_ns": max,
            }),
        );
    }
    let json = serde_json::to_string_pretty(&results).unwrap();
    println!("BENCH_JSON_START\n{json}\nBENCH_JSON_END");
    if let Ok(path) = std::env::var("BENCH_OUT") {
        if let Some(parent) = std::path::Path::new(&path).parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        std::fs::write(&path, json).unwrap();
    }
}
