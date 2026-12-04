//! The request interface's wire form of a scheduler's statistics (`request.proto`'s
//! `SchedulerStats` and the messages it holds), and the one conversion between it and the
//! snapshot types of this module.

use crate::request::wire;

use super::{
    BaseCacheStats, BlockingCall, DomainSchedulerStats, ForwardStats, KernelLaunch, Pages,
    PrefixCacheStats, Sample, SchedulerStats, StreamTime,
};

impl From<&SchedulerStats> for wire::SchedulerStats {
    fn from(stats: &SchedulerStats) -> Self {
        Self {
            revision: stats.revision,
            num_running_reqs: stats.num_running_reqs,
            num_waiting_reqs: stats.num_waiting_reqs,
            step_counter: stats.step_counter,
            current_wave: stats.current_wave,
            prefix_cache_usage: stats.prefix_cache_usage,
            num_admitted_reqs: stats.num_admitted_reqs,
            avg_queue_wait_us: stats.avg_queue_wait_us,
            queue_wait_us_total: stats.queue_wait_us_total,
            max_queue_wait_us: stats.max_queue_wait_us,
            prefix_cache_stats: Some((&stats.prefix_cache_stats).into()),
            worker_forward_stats: stats.worker_forward_stats.as_ref().map(Into::into),
            worker_exec_us: stats.worker_exec_us,
            batch_roundtrip_us: stats.batch_roundtrip_us,
            batch_count: stats.batch_count,
            batch_tokens: stats.batch_tokens,
            numerical_faults: stats.numerical_faults,
            domain_stats: stats.domain_stats.iter().map(Into::into).collect(),
            calls_without_blocks: stats.calls_without_blocks,
            imports: stats.imports,
            failed_imports: stats.failed_imports,
            imported_blocks: stats.imported_blocks,
            resumed_tokens: stats.resumed_tokens,
            recomputed_tokens: stats.recomputed_tokens,
            schedule_refusals: stats.schedule_refusals,
            preempted_requests: stats.preempted_requests,
            evicted_blocks: stats.evicted_blocks,
            given_up_draft_blocks: stats.given_up_draft_blocks,
            steps: stats.steps,
            schedule_calls: stats.schedule_calls,
            queued_tokens: stats.queued_tokens,
            batches_in_flight: stats.batches_in_flight,
            peak_batches_in_flight: stats.peak_batches_in_flight,
            device_pages: Some(stats.device_pages.into()),
            host_pages: Some(stats.host_pages.into()),
            samples: stats
                .samples
                .iter()
                .map(|sample| wire::Sample {
                    kind: sample.kind,
                    name: sample.name.clone(),
                    labels: sample.labels.clone().into_iter().collect(),
                    value: sample.value,
                })
                .collect(),
        }
    }
}

impl From<Pages> for wire::Pages {
    fn from(pages: Pages) -> Self {
        Self {
            used: pages.used,
            capacity: pages.capacity,
            reclaimable: pages.reclaimable,
            positions: pages.positions,
        }
    }
}

impl From<wire::Pages> for Pages {
    fn from(pages: wire::Pages) -> Self {
        Self {
            used: pages.used,
            capacity: pages.capacity,
            reclaimable: pages.reclaimable,
            positions: pages.positions,
        }
    }
}

impl From<wire::SchedulerStats> for SchedulerStats {
    fn from(stats: wire::SchedulerStats) -> Self {
        Self {
            revision: stats.revision,
            num_running_reqs: stats.num_running_reqs,
            num_waiting_reqs: stats.num_waiting_reqs,
            step_counter: stats.step_counter,
            current_wave: stats.current_wave,
            prefix_cache_usage: stats.prefix_cache_usage,
            num_admitted_reqs: stats.num_admitted_reqs,
            avg_queue_wait_us: stats.avg_queue_wait_us,
            queue_wait_us_total: stats.queue_wait_us_total,
            max_queue_wait_us: stats.max_queue_wait_us,
            // An absent message is the empty snapshot of its counters, as Protobuf states every
            // absent scalar as zero.
            prefix_cache_stats: stats.prefix_cache_stats.unwrap_or_default().into(),
            worker_forward_stats: stats.worker_forward_stats.map(Into::into),
            worker_exec_us: stats.worker_exec_us,
            batch_roundtrip_us: stats.batch_roundtrip_us,
            batch_count: stats.batch_count,
            batch_tokens: stats.batch_tokens,
            numerical_faults: stats.numerical_faults,
            domain_stats: stats.domain_stats.into_iter().map(Into::into).collect(),
            calls_without_blocks: stats.calls_without_blocks,
            imports: stats.imports,
            failed_imports: stats.failed_imports,
            imported_blocks: stats.imported_blocks,
            resumed_tokens: stats.resumed_tokens,
            recomputed_tokens: stats.recomputed_tokens,
            schedule_refusals: stats.schedule_refusals,
            preempted_requests: stats.preempted_requests,
            evicted_blocks: stats.evicted_blocks,
            given_up_draft_blocks: stats.given_up_draft_blocks,
            steps: stats.steps,
            schedule_calls: stats.schedule_calls,
            queued_tokens: stats.queued_tokens,
            batches_in_flight: stats.batches_in_flight,
            peak_batches_in_flight: stats.peak_batches_in_flight,
            // An absent message states no page, as Protobuf states every absent scalar as zero.
            device_pages: stats.device_pages.unwrap_or_default().into(),
            host_pages: stats.host_pages.unwrap_or_default().into(),
            samples: stats
                .samples
                .into_iter()
                .map(|sample| Sample {
                    kind: sample.kind,
                    name: sample.name,
                    labels: sample.labels.into_iter().collect(),
                    value: sample.value,
                })
                .collect(),
        }
    }
}

impl From<&PrefixCacheStats> for wire::PrefixCacheStats {
    fn from(stats: &PrefixCacheStats) -> Self {
        Self {
            requests: stats.base.requests,
            queries: stats.base.queries,
            hits: stats.base.hits,
            host_hits: stats.host_hits,
            preempted_requests: stats.preempted_requests,
            preempted_queries: stats.preempted_queries,
            preempted_hits: stats.preempted_hits,
        }
    }
}

impl From<wire::PrefixCacheStats> for PrefixCacheStats {
    fn from(stats: wire::PrefixCacheStats) -> Self {
        Self {
            base: BaseCacheStats {
                requests: stats.requests,
                queries: stats.queries,
                hits: stats.hits,
            },
            host_hits: stats.host_hits,
            preempted_requests: stats.preempted_requests,
            preempted_queries: stats.preempted_queries,
            preempted_hits: stats.preempted_hits,
        }
    }
}

impl From<&DomainSchedulerStats> for wire::DomainSchedulerStats {
    fn from(stats: &DomainSchedulerStats) -> Self {
        Self {
            domain: stats.domain.clone(),
            active_credits: stats.active_credits,
            peak_credits: stats.peak_credits,
            launched_calls: stats.launched_calls,
            completed_calls: stats.completed_calls,
            predicated_calls: stats.predicated_calls,
            error_calls: stats.error_calls,
            backpressure_events: stats.backpressure_events,
            reclaimed_credits: stats.reclaimed_credits,
            completed_batches: stats.completed_batches,
            queue_us: stats.queue_us,
            launch_us: stats.launch_us,
            device_us: stats.device_us,
            completion_us: stats.completion_us,
        }
    }
}

impl From<wire::DomainSchedulerStats> for DomainSchedulerStats {
    fn from(stats: wire::DomainSchedulerStats) -> Self {
        Self {
            domain: stats.domain,
            active_credits: stats.active_credits,
            peak_credits: stats.peak_credits,
            launched_calls: stats.launched_calls,
            completed_calls: stats.completed_calls,
            predicated_calls: stats.predicated_calls,
            error_calls: stats.error_calls,
            backpressure_events: stats.backpressure_events,
            reclaimed_credits: stats.reclaimed_credits,
            completed_batches: stats.completed_batches,
            queue_us: stats.queue_us,
            launch_us: stats.launch_us,
            device_us: stats.device_us,
            completion_us: stats.completion_us,
        }
    }
}

impl From<&ForwardStats> for wire::ForwardStats {
    fn from(stats: &ForwardStats) -> Self {
        let counts = |map: &std::collections::BTreeMap<String, u64>| {
            map.iter()
                .map(|(name, count)| (name.clone(), *count))
                .collect()
        };
        Self {
            mode_counts: counts(&stats.mode_counts),
            mode_tokens: counts(&stats.mode_tokens),
            mode_us: counts(&stats.mode_us),
            stream_us: stats
                .stream_us
                .iter()
                .map(|(time, &us)| wire::StreamTime {
                    stream: time.stream.clone(),
                    state: time.state.clone(),
                    us,
                })
                .collect(),
            blocking_calls: stats
                .blocking_calls
                .iter()
                .map(|(call, &count)| wire::BlockingCalls {
                    thread: call.thread.clone(),
                    call: call.call.clone(),
                    count,
                })
                .collect(),
            kernel_launches: stats
                .kernel_launches
                .iter()
                .map(|(launch, &count)| wire::KernelLaunches {
                    operator: launch.operator.clone(),
                    kernel: launch.kernel.clone(),
                    count,
                })
                .collect(),
            expert_tokens: stats
                .expert_tokens
                .iter()
                .map(|(layer, tokens)| wire::ExpertTokens {
                    layer: layer.clone(),
                    tokens: tokens.clone(),
                })
                .collect(),
            attention_launches: stats.attention_launches,
            attention_us: stats.attention_us,
            attention_backend_counts: counts(&stats.attention_backend_counts),
            cuda_graph_captures: stats.cuda_graph_captures,
            cuda_graph_replays: stats.cuda_graph_replays,
            cuda_graph_misses: stats.cuda_graph_misses,
            cuda_graph_fallbacks: stats.cuda_graph_fallbacks,
            cuda_graph_unpadded_tokens: stats.cuda_graph_unpadded_tokens,
            cuda_graph_padded_tokens: stats.cuda_graph_padded_tokens,
            cuda_graph_runtime_mode_counts: counts(&stats.cuda_graph_runtime_mode_counts),
            text_decode_token_relay_hits: stats.text_decode_token_relay_hits,
            text_decode_token_relay_misses: stats.text_decode_token_relay_misses,
            text_decode_position_relay_hits: stats.text_decode_position_relay_hits,
            text_decode_position_relay_misses: stats.text_decode_position_relay_misses,
            spec_verify_rows: stats.spec_verify_rows,
            spec_verify_draft_tokens: stats.spec_verify_draft_tokens,
            spec_verify_accepted_tokens: stats.spec_verify_accepted_tokens,
            spec_verify_rejected_tokens: stats.spec_verify_rejected_tokens,
            spec_verify_committed_tokens: stats.spec_verify_committed_tokens,
            spec_verify_path_counts: counts(&stats.spec_verify_path_counts),
            module_crossings: stats.module_crossings,
        }
    }
}

impl From<wire::ForwardStats> for ForwardStats {
    fn from(stats: wire::ForwardStats) -> Self {
        Self {
            mode_counts: stats.mode_counts.into_iter().collect(),
            mode_tokens: stats.mode_tokens.into_iter().collect(),
            mode_us: stats.mode_us.into_iter().collect(),
            stream_us: stats
                .stream_us
                .into_iter()
                .map(|time| {
                    let key = StreamTime {
                        stream: time.stream,
                        state: time.state,
                    };
                    (key, time.us)
                })
                .collect(),
            blocking_calls: stats
                .blocking_calls
                .into_iter()
                .map(|calls| {
                    let key = BlockingCall {
                        thread: calls.thread,
                        call: calls.call,
                    };
                    (key, calls.count)
                })
                .collect(),
            kernel_launches: stats
                .kernel_launches
                .into_iter()
                .map(|launch| {
                    let key = KernelLaunch {
                        operator: launch.operator,
                        kernel: launch.kernel,
                    };
                    (key, launch.count)
                })
                .collect(),
            expert_tokens: stats
                .expert_tokens
                .into_iter()
                .map(|layer| (layer.layer, layer.tokens))
                .collect(),
            attention_launches: stats.attention_launches,
            attention_us: stats.attention_us,
            attention_backend_counts: stats.attention_backend_counts.into_iter().collect(),
            cuda_graph_captures: stats.cuda_graph_captures,
            cuda_graph_replays: stats.cuda_graph_replays,
            cuda_graph_misses: stats.cuda_graph_misses,
            cuda_graph_fallbacks: stats.cuda_graph_fallbacks,
            cuda_graph_unpadded_tokens: stats.cuda_graph_unpadded_tokens,
            cuda_graph_padded_tokens: stats.cuda_graph_padded_tokens,
            cuda_graph_runtime_mode_counts: stats
                .cuda_graph_runtime_mode_counts
                .into_iter()
                .collect(),
            text_decode_token_relay_hits: stats.text_decode_token_relay_hits,
            text_decode_token_relay_misses: stats.text_decode_token_relay_misses,
            text_decode_position_relay_hits: stats.text_decode_position_relay_hits,
            text_decode_position_relay_misses: stats.text_decode_position_relay_misses,
            spec_verify_rows: stats.spec_verify_rows,
            spec_verify_draft_tokens: stats.spec_verify_draft_tokens,
            spec_verify_accepted_tokens: stats.spec_verify_accepted_tokens,
            spec_verify_rejected_tokens: stats.spec_verify_rejected_tokens,
            spec_verify_committed_tokens: stats.spec_verify_committed_tokens,
            spec_verify_path_counts: stats.spec_verify_path_counts.into_iter().collect(),
            module_crossings: stats.module_crossings,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A snapshot crosses the request interface and reads back as itself: every counter, the
    /// domains in order, the worker counters, the probes' samples, and their absence.
    #[test]
    fn a_snapshot_reads_back_as_itself() {
        let forward = ForwardStats {
            mode_counts: [("graph".to_owned(), 7)].into(),
            stream_us: [(
                StreamTime {
                    stream: "device".to_owned(),
                    state: "busy".to_owned(),
                },
                12,
            )]
            .into(),
            blocking_calls: [(
                BlockingCall {
                    thread: "control".to_owned(),
                    call: "synchronize".to_owned(),
                },
                1,
            )]
            .into(),
            kernel_launches: [(
                KernelLaunch {
                    operator: "gemm".to_owned(),
                    kernel: "m128_n256".to_owned(),
                },
                9,
            )]
            .into(),
            expert_tokens: [
                ("layers.0.mlp.experts".to_owned(), vec![4, 0, 7]),
                ("layers.1.mlp.experts".to_owned(), vec![0, 11, 0]),
            ]
            .into(),
            spec_verify_accepted_tokens: 3,
            module_crossings: 5,
            ..ForwardStats::default()
        };
        let stats = SchedulerStats {
            revision: 12,
            num_running_reqs: 4,
            prefix_cache_usage: 0.25,
            prefix_cache_stats: PrefixCacheStats {
                base: BaseCacheStats {
                    requests: 2,
                    queries: 100,
                    hits: 60,
                },
                host_hits: 20,
                ..PrefixCacheStats::default()
            },
            worker_forward_stats: Some(forward),
            domain_stats: vec![
                DomainSchedulerStats {
                    domain: "prefill".to_owned(),
                    launched_calls: 3,
                    ..DomainSchedulerStats::default()
                },
                DomainSchedulerStats {
                    domain: "decode".to_owned(),
                    device_us: 11,
                    ..DomainSchedulerStats::default()
                },
            ],
            schedule_calls: 9,
            ..SchedulerStats::default()
        };

        for stats in [stats.clone(), SchedulerStats::default()] {
            let encoded = prost::Message::encode_to_vec(&wire::SchedulerStats::from(&stats));
            let decoded: wire::SchedulerStats = prost::Message::decode(encoded.as_slice()).unwrap();
            assert_eq!(SchedulerStats::from(decoded), stats);
        }
    }
}
