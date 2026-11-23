//! The probe packages' observations, closed through the base's side of the probes: the built-in
//! module's probes (`request-probes`, `step-probes`) attached by the probe runtime, and the probes
//! of the standalone packages (`latency`, `agreement`) closed natively ([`registry::close_probe`]).
//!
//! The tests live with the base rather than in the packages: a package's development dependency
//! is part of every module built from it (cargo loads it to resolve the module's workspace), so a
//! package that reached the base's runtime would carry the base's sources into each module.

#![cfg(test)]

use registry::{Budget, Closed, Kind, Record, Runtime, Sample, Unread, close_probe};
use evoserve::probe::{Batch, Function, Probe, Work};
use evoserve::request::{Request, RequestId};
use evoserve::schedule::{Group, Queue};
use evoserve::time::Instant;

const MS: u64 = 1_000_000;

/// The built-in module's probes attached to `functions`.
fn builtins(functions: &[Function]) -> Runtime {
    Runtime::new(
        registry::tree_builtins().expect("the built-in packages build"),
        None,
        functions,
        std::sync::Arc::new(Unread),
        std::sync::Arc::new(registry::Unreachable),
        Budget::MODEL,
    )
    .expect("the probes attach")
}

fn sample(kind: Kind, name: &str, value: f64) -> Sample {
    Sample {
        kind,
        name: name.to_owned(),
        labels: Vec::new(),
        value,
    }
}

fn histogram(name: &str, value: f64) -> Sample {
    sample(Kind::Histogram, name, value)
}

fn counter(name: &str, value: f64) -> Sample {
    sample(Kind::Counter, name, value)
}

mod request_probes {
    use super::*;

    fn runtime() -> Runtime {
        builtins(&[Function::new("Handler::respond", false)])
    }

    /// A write of `tokens` at `at` ms of a request that arrived at 0, was admitted at 5 ms,
    /// last emitted at `emitted` ms and has generated `generated` tokens with `pending` waiting.
    fn respond(at: u64, tokens: Vec<u32>, emitted: u64, generated: u32, pending: u32) -> Closed {
        let mut closed = Closed::new(
            Function::new("Handler::respond", false),
            at * MS,
            at * MS,
            0,
        );
        closed.request = Some(7);
        closed.tokens = tokens;
        closed.records = vec![Record {
            id: 7,
            arrived_at: 0,
            admitted_at: 5 * MS,
            emitted_at: emitted * MS,
            prompt: 12,
            generated,
            pending,
            ..Record::default()
        }];
        closed
    }

    #[test]
    fn the_first_write_is_the_time_to_first_token_and_later_ones_the_gaps() {
        let mut probes = runtime();
        probes.close(respond(40, vec![1], 0, 1, 9)).expect("closes");
        probes
            .close(respond(50, vec![2, 3], 40, 3, 7))
            .expect("closes");

        assert_eq!(
            probes.take(),
            [
                histogram("time_to_first_token_seconds", 0.040),
                histogram("inter_token_latency_seconds", 0.010),
            ]
        );
    }

    #[test]
    fn a_request_s_end_states_its_times_and_tokens() {
        let mut probes = runtime();
        probes
            .close(respond(90, Vec::new(), 80, 4, 0))
            .expect("closes");

        assert_eq!(
            probes.take(),
            [
                histogram("e2e_request_latency_seconds", 0.090),
                histogram("request_queue_time_seconds", 0.005),
                histogram("request_inference_time_seconds", 0.085),
                histogram("request_prompt_tokens", 12.0),
                histogram("request_generation_tokens", 4.0),
                counter("prompt_tokens_total", 12.0),
                counter("generation_tokens_total", 4.0),
                counter("request_success_total", 1.0),
            ]
        );
    }
}

mod step_probes {
    use super::*;

    fn runtime() -> Runtime {
        builtins(&[
            Function::new("Schedule::pick", false),
            Function::new("Runner::run", false),
        ])
    }

    #[test]
    fn a_pick_states_the_running_and_waiting_requests() {
        let mut probes = runtime();
        let request = |id| Request::new(RequestId(id), None);
        let mut pick = Closed::new(Function::new("Schedule::pick", false), 0, 1_000, 3);
        pick.queue = Some(Queue::new(
            vec![request(1)],
            vec![request(2), request(3)],
            vec![Group::new(0, 4096, Vec::new())],
            Instant::from_nanos(0),
        ));
        probes.close(pick).expect("closes");

        assert_eq!(
            probes.take(),
            [
                sample(Kind::Gauge, "num_requests_running", 1.0),
                sample(Kind::Gauge, "num_requests_waiting", 2.0),
            ]
        );
    }

    #[test]
    fn a_run_states_its_batch_s_tokens() {
        let mut probes = runtime();
        let work = |request, tokens| Work {
            request: RequestId(request),
            tokens,
        };
        let mut run = Closed::new(Function::new("Runner::run", false), 0, 5_000_000, 3);
        run.batch = Some(Batch::computed(0, vec![work(1, 1), work(2, 512)], 512));
        probes.close(run).expect("closes");

        assert_eq!(probes.take(), [histogram("iteration_tokens_total", 513.0)]);
    }
}

mod latency {
    use ::latency::{KernelTime, Latency, QueueLength};

    use super::*;

    #[test]
    fn each_kernel_s_device_time_is_a_histogram_labelled_by_the_kernel() {
        let functions = [
            Function::new("Handler::respond", false),
            Function::new("Schedule::pick", false),
            registry::kernel_function("gemm"),
        ];
        assert!(Latency.enabled(&functions[0]));
        assert!(QueueLength.enabled(&functions[1]));
        assert!(KernelTime.enabled(&functions[2]));
        assert!(!KernelTime.enabled(&functions[0]));

        let samples = close_probe(
            &mut KernelTime,
            Closed::new(registry::kernel_function("gemm"), 1_000, 1_000 + 250_000, 9),
        );
        assert_eq!(
            samples,
            [Sample {
                kind: Kind::Histogram,
                name: "kernel_seconds".to_owned(),
                labels: vec![("kernel".to_owned(), "kernel::gemm".to_owned())],
                value: 250e-6,
            }]
        );
    }
}

mod agreement {
    use ::agreement::Agreement;

    use super::*;

    fn forward(tokens: Vec<u32>, candidates: Vec<Vec<u32>>) -> Closed {
        let mut closed = Closed::new(Function::new("Model::forward", false), 0, 1, 4);
        closed.tokens = tokens;
        closed.candidates = candidates;
        closed
    }

    #[test]
    fn a_paired_call_counts_its_positions_the_ones_chosen_otherwise_and_those_past_a_near_tie() {
        assert!(Agreement.enabled(&Function::new("Model::forward", false)));

        // At position 2 the candidate chose 7 where the reference chose 9, each among the
        // other's most likely tokens: a near tie. At position 3 it chose 8 where the reference
        // chose 4, which is not among the candidate's: it departs.
        let mut candidate = forward(
            vec![5, 6, 7, 8],
            vec![vec![5], vec![6], vec![7, 9], vec![8, 1, 2, 3, 0, 4]],
        );
        candidate.reference = Some(Box::new(forward(
            vec![5, 6, 9, 4],
            vec![vec![5], vec![6], vec![9, 7], vec![4, 8]],
        )));
        let mut samples = close_probe(&mut Agreement, candidate);
        // A call no other side computed is not judged.
        samples.extend(close_probe(&mut Agreement, forward(vec![1, 2], Vec::new())));

        assert_eq!(
            samples,
            [
                counter("compared_tokens_total", 4.0),
                counter("differing_tokens_total", 2.0),
                counter("departed_tokens_total", 1.0),
            ]
        );
    }

    #[test]
    fn a_differing_choice_of_no_stated_candidates_departs() {
        let mut candidate = forward(vec![3], Vec::new());
        candidate.reference = Some(Box::new(forward(vec![4], Vec::new())));
        let samples = close_probe(&mut Agreement, candidate);

        assert_eq!(
            samples,
            [
                counter("compared_tokens_total", 1.0),
                counter("differing_tokens_total", 1.0),
                counter("departed_tokens_total", 1.0),
            ]
        );
    }
}
