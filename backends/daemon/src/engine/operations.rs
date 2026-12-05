//! Typed engine control RPC operations (`EngineClient::operate`, `EngineClient::take_program`,
//! and request/response codecs).

use proto::request::wire;

use super::client::{EngineClient, unexpected};
use super::protocol::{EngineOp, EngineReply, Program};

impl EngineClient {
    /// Executes a command-response operation (`op`) on the engine and returns its reply.
    ///
    /// # Errors
    ///
    /// Fails with the engine's refusal reason, an unexpected response kind, a span decoding
    /// error, or when the engine ends before responding.
    pub async fn operate(&self, op: EngineOp) -> Result<EngineReply, String> {
        match op {
            EngineOp::PrepareExperts(order) => self.prepare_experts(order).await,
            EngineOp::StartExperts => self
                .ask(|id| wire::engine_command::Kind::StartExperts(wire::StartExperts { id }))
                .await
                .map(|_| EngineReply::Empty),
            EngineOp::AbortExperts => self
                .ask(|id| wire::engine_command::Kind::AbortExperts(wire::AbortExperts { id }))
                .await
                .map(|_| EngineReply::Empty),
            EngineOp::CommitExperts(order) => self.commit_experts(order).await,
            EngineOp::LoadAdapter { slot, path } => self.load_adapter(slot, path).await,
            EngineOp::UnloadAdapter { slot } => self.unload_adapter(slot).await,
            EngineOp::Tune(tuning) => self.tune(&tuning).await,
            EngineOp::MeasureRoom { recapture, graphs } => {
                self.measure_room(recapture, graphs.as_ref()).await
            }
            EngineOp::ReadSpans { since } => self.read_spans(since).await,
            EngineOp::ReadTargetLost => self.read_target_lost().await,
            EngineOp::HoldShadow { held } => self.hold_shadow(held).await,
            EngineOp::ResizeCache(change) => self.resize_cache(change).await,
            EngineOp::ReserveStorage(devices) => self.reserve_storage(devices).await,
            EngineOp::LowerFractions {
                deployment,
                groups,
                lent,
            } => self.lower_fractions(deployment, groups, lent).await,
            EngineOp::HandleBytes {
                connection,
                input,
                models,
                capabilities,
                stats_json,
                slots,
                is_admin,
                api_key,
                max_request_body,
                max_request_head,
                max_request_id,
                request_id_headers,
                trace,
                store,
                media,
            } => {
                let handle = wire::HandleBytes {
                    id: 0,
                    connection,
                    input,
                    models,
                    capabilities,
                    stats_json,
                    slots,
                    is_admin,
                    api_key,
                    max_request_body,
                    max_request_head,
                    max_request_id,
                    request_id_headers,
                    trace,
                };
                self.handle_bytes(handle, store, media).await
            }
            EngineOp::FormatEvents { session, events } => self.format_events(session, events).await,
            EngineOp::Route {
                request,
                slots,
                waiter,
            } => self.route(request, slots, waiter).await,
            EngineOp::Notify {
                session,
                events_json,
            } => self.notify(session, events_json).await,
            EngineOp::FormatJob {
                session,
                jobs,
                media,
                failure,
            } => self.format_job(session, jobs, media, failure).await,
            EngineOp::Series(metrics) => self.series(metrics).await,
            EngineOp::TuneControllers {
                options,
                trial,
                now_ns,
                events,
            } => {
                self.tune_controllers_op(options, trial, now_ns, events)
                    .await
            }
        }
    }

    async fn route(
        &self,
        request: Vec<u8>,
        slots: Vec<wire::ReplicaSlot>,
        waiter: u64,
    ) -> Result<EngineReply, String> {
        match self
            .ask(move |id| {
                wire::engine_command::Kind::Route(wire::Route {
                    id,
                    request,
                    slots,
                    waiter,
                })
            })
            .await?
        {
            Some(wire::operated::Reports::Routed(routed)) => Ok(EngineReply::Routed {
                prefill: routed.prefill_slot,
                decode: routed.decode_slot,
            }),
            other => Err(unexpected("route", other)),
        }
    }

    async fn format_events(
        &self,
        session: Vec<u8>,
        events: Vec<wire::TimedEvent>,
    ) -> Result<EngineReply, String> {
        match self
            .ask(move |id| {
                wire::engine_command::Kind::FormatEvents(wire::FormatEvents {
                    id,
                    session,
                    events,
                })
            })
            .await?
        {
            Some(wire::operated::Reports::FormattedEvents(formatted)) => {
                let samples = formatted
                    .samples
                    .into_iter()
                    .map(|sample| proto::report::Sample {
                        kind: sample.kind,
                        name: sample.name,
                        labels: sample.labels.into_iter().collect(),
                        value: sample.value,
                    })
                    .collect();
                Ok(EngineReply::FormattedEvents {
                    session: formatted.session,
                    response: formatted.response,
                    finished: formatted.finished,
                    failed: formatted.failed,
                    samples,
                })
            }
            other => Err(unexpected("format_events", other)),
        }
    }

    async fn notify(&self, session: Vec<u8>, events_json: Vec<u8>) -> Result<EngineReply, String> {
        match self
            .ask(move |id| {
                wire::engine_command::Kind::Notify(wire::Notify {
                    id,
                    session,
                    events_json,
                })
            })
            .await?
        {
            Some(wire::operated::Reports::FormattedEvents(formatted)) => {
                Ok(EngineReply::FormattedEvents {
                    session: formatted.session,
                    response: formatted.response,
                    finished: formatted.finished,
                    failed: formatted.failed,
                    samples: Vec::new(),
                })
            }
            other => Err(unexpected("notify", other)),
        }
    }

    async fn format_job(
        &self,
        session: Vec<u8>,
        jobs: Vec<wire::JobRecord>,
        media: Option<wire::JobMedia>,
        failure: Option<wire::JobFailure>,
    ) -> Result<EngineReply, String> {
        if self.interface().is_some_and(|version| version < proto::JOBS) {
            return Err("the engine's interface formats no job records".to_owned());
        }
        match self
            .ask(move |id| {
                wire::engine_command::Kind::FormatJob(wire::FormatJob {
                    id,
                    session,
                    jobs,
                    media,
                    failure,
                })
            })
            .await?
        {
            Some(wire::operated::Reports::FormattedEvents(formatted)) => {
                Ok(EngineReply::FormattedEvents {
                    session: formatted.session,
                    response: formatted.response,
                    finished: formatted.finished,
                    failed: formatted.failed,
                    samples: Vec::new(),
                })
            }
            other => Err(unexpected("format_job", other)),
        }
    }

    async fn prepare_experts(
        &self,
        order: std::collections::HashMap<String, wire::ExpertOrder>,
    ) -> Result<EngineReply, String> {
        match self
            .ask(|id| {
                wire::engine_command::Kind::PrepareExperts(wire::PrepareExperts { id, order })
            })
            .await?
        {
            Some(wire::operated::Reports::ExpertAllocations(allocations)) => {
                Ok(EngineReply::ExpertAllocations(allocations.ranks))
            }
            other => Err(unexpected("prepare_experts", other)),
        }
    }

    async fn load_adapter(&self, slot: u32, path: String) -> Result<EngineReply, String> {
        match self
            .ask(|id| wire::engine_command::Kind::LoadAdapter(wire::LoadAdapter { id, slot, path }))
            .await?
        {
            Some(wire::operated::Reports::AdapterReports(reports)) => {
                Ok(EngineReply::AdapterReports(reports.ranks))
            }
            other => Err(unexpected("load_adapter", other)),
        }
    }

    async fn unload_adapter(&self, slot: u32) -> Result<EngineReply, String> {
        match self
            .ask(|id| wire::engine_command::Kind::UnloadAdapter(wire::UnloadAdapter { id, slot }))
            .await?
        {
            Some(wire::operated::Reports::AdapterReports(reports)) => {
                Ok(EngineReply::AdapterReports(reports.ranks))
            }
            other => Err(unexpected("unload_adapter", other)),
        }
    }

    async fn series(&self, metrics: Vec<wire::SeriesMetric>) -> Result<EngineReply, String> {
        match self
            .ask(|id| wire::engine_command::Kind::Series(wire::Series { id, metrics }))
            .await?
        {
            None => Ok(EngineReply::Empty),
            other => Err(unexpected("series", other)),
        }
    }

    async fn tune(&self, tuning: &proto::config::Tuning) -> Result<EngineReply, String> {
        match self
            .ask(|id| wire::engine_command::Kind::Tune(tuning.command(id)))
            .await?
        {
            None => Ok(EngineReply::Empty),
            other => Err(unexpected("tune", other)),
        }
    }

    /// Has the engine replace the serving generation's packages with `taken`'s at its next step
    /// boundary when their modules differ in host code alone, or report that a module's device
    /// slice or the device probes differ (`swapped = false`), a generation's change; as the
    /// updater's `program` asks of this engine. An engine takes a program only for one the
    /// updater asked for: the effect is handed back with the engine's reply, or with why none
    /// came within `bound`, and its end is made by consuming it.
    ///
    /// A program the updater did not ask for cannot be sent:
    ///
    /// ```compile_fail,E0061
    /// use daemon::engine::client::{EngineClient, Program};
    ///
    /// async fn swap(client: &EngineClient, taken: Program) {
    ///     let _ = client.take_program(taken, std::time::Duration::from_secs(1)).await;
    /// }
    /// ```
    ///
    /// Nor is there an operation of the daemon's own that carries one:
    ///
    /// ```compile_fail,E0599
    /// use daemon::engine::client::{EngineOp, Program};
    ///
    /// fn swap(taken: Program) -> EngineOp {
    ///     EngineOp::ApplyProgram(taken)
    /// }
    /// ```
    pub async fn take_program(
        &self,
        program: hlse_core::updater::Program,
        taken: Program,
        bound: std::time::Duration,
    ) -> (hlse_core::updater::Program, Result<EngineReply, String>) {
        let reply = match tokio::time::timeout(bound, self.apply_program(taken)).await {
            Ok(reply) => reply,
            Err(_) => Err(format!(
                "the engine did not answer within {}s",
                bound.as_secs()
            )),
        };
        (program, reply)
    }

    async fn apply_program(&self, program: Program) -> Result<EngineReply, String> {
        let Program {
            builtins,
            package,
            built,
        } = program;
        let (built_builtins, built) = match built {
            Some((builtins, package)) => (Some(builtins), package),
            None => (None, None),
        };
        let (directory, digest, kernels) = match package {
            Some(package) => {
                let kernels = package.wire_kernels();
                (Some(package.directory), package.digest, kernels)
            }
            None => (None, String::new(), Vec::new()),
        };
        let builtins_kernels = builtins.wire_kernels();
        match self
            .ask(move |id| {
                wire::engine_command::Kind::ApplyProgram(wire::ApplyProgram {
                    id,
                    directory,
                    digest,
                    kernels,
                    builtins: builtins.directory,
                    builtins_digest: builtins.digest,
                    builtins_kernels,
                    built_builtins,
                    built,
                })
            })
            .await?
        {
            Some(wire::operated::Reports::ProgramApplied(applied)) => {
                Ok(EngineReply::ProgramApplied {
                    swapped: applied.swapped,
                    built: (applied.builtins.unwrap_or_default(), applied.package),
                })
            }
            other => Err(unexpected("apply_program", other)),
        }
    }

    async fn tune_controllers_op(
        &self,
        options: Vec<u8>,
        trial: Option<Vec<u8>>,
        now_ns: u64,
        events: Vec<wire::ControllerEvent>,
    ) -> Result<EngineReply, String> {
        let events = if self
            .interface()
            .is_some_and(|version| version < proto::CONTROLLER_EVENTS)
        {
            Vec::new()
        } else {
            events
        };
        match self
            .ask(move |id| {
                wire::engine_command::Kind::TuneControllers(wire::TuneControllers {
                    id,
                    options,
                    trial,
                    now_ns,
                    events,
                })
            })
            .await?
        {
            Some(wire::operated::Reports::ControllerDecision(decision)) => {
                // An engine of a version before `CONTROLLER_ANSWERS` names the first controller
                // that returned options, and no other answer.
                if self
                    .interface()
                    .is_some_and(|version| version < proto::CONTROLLER_ANSWERS)
                {
                    let answers = (!decision.controller.is_empty())
                        .then_some((decision.controller, decision.proposed))
                        .into_iter()
                        .collect();
                    return Ok(EngineReply::ControllerDecision {
                        answers,
                        next_ns: None,
                    });
                }
                Ok(EngineReply::ControllerDecision {
                    answers: decision
                        .answers
                        .into_iter()
                        .map(|answer| (answer.controller, answer.proposed))
                        .collect(),
                    next_ns: decision.next_ns,
                })
            }
            other => Err(unexpected("tune_controllers", other)),
        }
    }

    async fn measure_room(
        &self,
        recapture: bool,
        graphs: Option<&proto::config::GraphOptions>,
    ) -> Result<EngineReply, String> {
        let graphs = graphs.map(wire::GraphOptions::from);
        match self
            .ask(move |id| {
                wire::engine_command::Kind::MeasureRoom(wire::MeasureRoom {
                    id,
                    recapture,
                    graphs,
                })
            })
            .await?
        {
            Some(wire::operated::Reports::Rooms(rooms)) => Ok(EngineReply::Rooms(rooms.devices)),
            other => Err(unexpected("measure_room", other)),
        }
    }

    /// What the engine's controllers state of a target lost once an epoch update's switch began:
    /// `Rollback` from an engine of a version before `TARGET_LOST`, which is not asked.
    async fn read_target_lost(&self) -> Result<EngineReply, String> {
        if self
            .interface()
            .is_some_and(|version| version < proto::TARGET_LOST)
        {
            return Ok(EngineReply::TargetLostStated(wire::TargetLost::Rollback));
        }
        match self
            .ask(|id| wire::engine_command::Kind::ReadTargetLost(wire::ReadTargetLost { id }))
            .await?
        {
            Some(wire::operated::Reports::TargetLostStated(stated)) => {
                Ok(EngineReply::TargetLostStated(stated.target_lost()))
            }
            other => Err(unexpected("read_target_lost", other)),
        }
    }

    /// Holds the engine's shadow sandbox ended, or releases the hold ([`EngineOp::HoldShadow`]):
    /// an engine of a version before `SHADOW_HOLDS` is not asked.
    async fn hold_shadow(&self, held: bool) -> Result<EngineReply, String> {
        if self
            .interface()
            .is_some_and(|version| version < proto::SHADOW_HOLDS)
        {
            return Ok(EngineReply::Empty);
        }
        match self
            .ask(|id| wire::engine_command::Kind::HoldShadow(wire::HoldShadow { id, held }))
            .await?
        {
            None => Ok(EngineReply::Empty),
            other => Err(unexpected("hold_shadow", other)),
        }
    }

    async fn read_spans(&self, since: u64) -> Result<EngineReply, String> {
        let mut read = Vec::new();
        let mut start = since;
        loop {
            let page = match self
                .ask(|id| {
                    wire::engine_command::Kind::ReadSpans(wire::ReadSpans { id, since: start })
                })
                .await?
            {
                Some(wire::operated::Reports::Spans(page)) => page,
                other => return Err(unexpected("read_spans", other)),
            };
            let spans: Vec<service::span::Span> =
                service::msgpack::decode(&page.spans).map_err(|error| {
                    format!("a page of the engine's spans does not decode: {error}")
                })?;
            read.extend(spans);
            match page.next {
                Some(next) => start = next,
                None => {
                    return Ok(EngineReply::Spans {
                        epoch: page.epoch,
                        spans: read,
                    });
                }
            }
        }
    }

    async fn commit_experts(
        &self,
        order: std::collections::HashMap<String, wire::ExpertOrder>,
    ) -> Result<EngineReply, String> {
        match self
            .ask(|id| wire::engine_command::Kind::CommitExperts(wire::CommitExperts { id, order }))
            .await?
        {
            Some(wire::operated::Reports::WeightReports(reports)) => {
                Ok(EngineReply::WeightReports(reports.ranks))
            }
            other => Err(unexpected("commit_experts", other)),
        }
    }

    async fn resize_cache(&self, change: wire::CacheChange) -> Result<EngineReply, String> {
        self.ask(|id| {
            wire::engine_command::Kind::ResizeCache(wire::ResizeCache {
                id,
                change: change as i32,
                ..wire::ResizeCache::default()
            })
        })
        .await
        .map(|_| EngineReply::Empty)
    }

    /// Has the engine give back the tail of its KV cache until the quota of each GPU of
    /// `devices` holds the bytes stated for it.
    async fn reserve_storage(
        &self,
        devices: std::collections::BTreeMap<storage::manifest::Gpu, u64>,
    ) -> Result<EngineReply, String> {
        let device_bytes = devices
            .into_iter()
            .map(|(gpu, bytes)| wire::DeviceBytes {
                gpu: gpu.to_vec(),
                bytes,
            })
            .collect();
        self.ask(|id| {
            wire::engine_command::Kind::ResizeCache(wire::ResizeCache {
                id,
                change: wire::CacheChange::MakeRoom as i32,
                device_bytes,
                ..wire::ResizeCache::default()
            })
        })
        .await
        .map(|_| EngineReply::Empty)
    }

    /// States the engine's shares of its GPUs (`deployment`, each group's in `groups`) and the
    /// fraction an epoch update lends its quota beside them (`lent`). The command states each
    /// limit whole, the share with the lend added, and the lend apart (`ResizeCache::lent`): an
    /// engine that knows the lend keeps its KV cache to the limit less the lend, and one that
    /// knows none reads the limits as its shares, so the command needs no version of the engine
    /// interface. The lend is at most what fits beside the largest share in the whole GPU, so
    /// every share is its limit less the lend exactly.
    async fn lower_fractions(
        &self,
        deployment: f64,
        groups: std::collections::BTreeMap<String, f64>,
        lent: f64,
    ) -> Result<EngineReply, String> {
        let largest = groups.values().copied().fold(deployment, f64::max);
        let lent = lent.min(1.0 - largest).max(0.0);
        let groups: Vec<(String, f64)> = groups
            .into_iter()
            .map(|(group, share)| (group, share + lent))
            .collect();
        let deployment = deployment + lent;
        self.ask(move |id| {
            wire::engine_command::Kind::ResizeCache(wire::ResizeCache {
                id,
                change: wire::CacheChange::Fraction as i32,
                deployment_fraction: deployment,
                group_fractions: groups.into_iter().collect(),
                lent,
                ..wire::ResizeCache::default()
            })
        })
        .await
        .map(|_| EngineReply::Empty)
    }

}
