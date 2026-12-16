//! Step planning stage: arena wiring, expert-parallel union agreement, and microbatch
//! partitioning for [`super::ModelRunner`].

pub(crate) mod experts {
    //! One rank's member of an expert union: the step agreement and the exchange its forwards run
    //! over.
    //!
    //! The members of an expert union run every expert layer together: an exchange launch on one
    //! member waits on its device for the same launch of every other. A member with a batch
    //! therefore needs every other member inside the same step. A member with a batch of its own
    //! runs it in that step, and a member without one **joins**: it runs the forward of one row
    //! that holds no token (vLLM's dummy batch), whose routed layers dispatch no route of its own
    //! and whose experts serve the rows the other members route to them.
    //!
    //! ## The agreement
    //!
    //! Before a step the members agree its capacity, the most tokens any member sends, by one
    //! gather of their token counts over the union's host group ([`Member::enter`]). The gather
    //! blocks each member's worker until every member has entered, which is what keeps a device
    //! from running ahead of the sequence of steps; nothing spins and nothing polls.
    //!
    //! An idle member's worker waits for work, so a member that enters with tokens first asks
    //! the others to join: it submits a join batch (`Shape::expert_join`) to their workers
    //! through the hook the engine gave the union. Steps are numbered, every member takes part in
    //! every step, and a join batch carries the number of the step it asks for in its batch
    //! number. A member that receives one for a step it already took part in, as a member with a
    //! batch of its own does when two members ask each other, finds the step closed and does
    //! nothing ([`Member::join`]).
    //!
    //! ## Capacity classes
    //!
    //! The expert work of a graph is shaped for the rows per member its step holds. The runner's
    //! `Runner::buckets` plans each bucket's capacity classes, and a step runs the smallest class
    //! that holds the agreed capacity. The transport reads the exact capacity from device memory,
    //! where [`Member::write`] puts it ahead of the step's first launch.
    //!
    //! ## Microbatches
    //!
    //! A member whose step is cut into parts (`Bucket::microbatches`, `super::parts`) launches every
    //! exchange once a part, so every member of the step must cut it alike. The members agree the
    //! step's parts with its capacity: a member with tokens states the parts its bucket asks for, a
    //! member that joins states none, and the step is cut when every member with tokens asks for
    //! the same count, and runs whole otherwise ([`step_parts`]). Each member then replays its
    //! bucket at the agreed parts, which the runner captured beside the runner's own count
    //! ([`union_buckets`]): a bucket the runner cuts is also captured whole, and the join
    //! bucket at each count a bucket of the union is cut into.
    //!
    //! ## The exchange
    //!
    //! The base owns the transport (`ops::moe::exchange`). A member creates it once, collectively
    //! with the other members ([`Member::create_transport`]), and lends a forward the regions the
    //! transport laid out as the tensors of an `ops::ExpertExchange`, which the forward's dispatches
    //! and combines move rows through (`collective::dispatch`, `collective::combine`). Before a
    //! transport exists the regions are meta tensors of the extents a transport of the member's
    //! shape lays out, which is what a profile run computes over. The transport's module reaches the
    //! other members through the same host group, for the gathers and barriers of its own startup.
    //!
    //! The group's shape decides the transport (`ops::moe::exchange::Kind`): the all-to-all when
    //! every member holds experts, DeepEP when leading attention ranks hold none. A member of the
    //! leading attention ranks holds no experts and only sends; a member past them holds experts
    //! alone, and every forward of its buckets is the join.

    use std::ffi::c_void;
    use std::sync::Arc;

    use crate::batch::{BatchId, Columns, ScheduleOutput, Shape as BatchShape};
    use ops::ExpertExchange;
    use ops::Generation;
    use ops::moe::ExchangeTransport;
    use ops::moe::exchange::{OwnedHostGroup, Transport, TransportShape};
    use platform::Stream;
    use tensor::Tensor;

    use crate::error::{Error, Result};
    use crate::parallel::HostGroup;
    use crate::process::control::collective_lease::{CollectiveLeaseHolder, StepLeaseGuard};
    use crate::process::control::host::CancelSignal;
    use crate::runner::buckets::{Bucket, Buckets};

    /// Cluster-wide GPU collective lease shared by all in-process members of one expert union.
    ///
    /// Union rank 0 acquires the step lease (`Exclusive` fast path with zero extra RTT, or
    /// `Contended` `AcquireStep` RPC) and publishes one `Arc<StepLeaseGuard>` per round keyed by
    /// `round` so overlapping pipelined rounds never overwrite an unconsumed peer lease. Every
    /// member retains a reference across its own GPU execution (`Flight` -> `land` / `observe`),
    /// and the final member to finish drops the `StepLeaseGuard` automatically.
    pub(crate) struct UnionLease {
        holder: Arc<CollectiveLeaseHolder>,
        cancel: Option<Arc<CancelSignal>>,
        rounds: std::sync::Mutex<std::collections::BTreeMap<u64, (Arc<StepLeaseGuard>, usize)>>,
    }

    impl UnionLease {
        pub(crate) fn new(
            holder: Arc<CollectiveLeaseHolder>,
            cancel: Option<Arc<CancelSignal>>,
        ) -> Arc<Self> {
            Arc::new(Self {
                holder,
                cancel,
                rounds: std::sync::Mutex::new(std::collections::BTreeMap::new()),
            })
        }

        fn publish(&self, round: u64, guard: &Arc<StepLeaseGuard>, peer_count: usize) {
            if peer_count == 0 {
                return;
            }
            let mut rounds = service::lock(&self.rounds);
            rounds.insert(round, (Arc::clone(guard), peer_count));
        }

        fn clear_round(&self, round: u64) {
            let mut rounds = service::lock(&self.rounds);
            rounds.remove(&round);
        }

        fn take_peer(&self, round: u64) -> Option<Arc<StepLeaseGuard>> {
            let mut rounds = service::lock(&self.rounds);
            let (guard, remaining) = rounds.get_mut(&round)?;
            let cloned = Arc::clone(guard);
            *remaining = remaining.saturating_sub(1);
            if *remaining == 0 {
                rounds.remove(&round);
            }
            Some(cloned)
        }
    }

    #[cfg(test)]
    mod union_lease_tests {
        use std::sync::{Arc, OnceLock};

        use proto::process::{
            CollectiveLeaseEvent, CollectiveLeaseRegistered, CollectiveLeaseRequest,
            collective_lease_event, collective_lease_request,
        };

        use super::UnionLease;
        use crate::process::control::collective_lease::{CollectiveLeaseClient, LeaseTransport};

        struct InstantExclusiveTransport(OnceLock<Arc<CollectiveLeaseClient>>);

        impl LeaseTransport for InstantExclusiveTransport {
            fn send(&self, request: CollectiveLeaseRequest) -> std::result::Result<(), String> {
                if let Some(collective_lease_request::Kind::Register(reg)) = request.kind
                    && let Some(client) = self.0.get()
                {
                    let client = Arc::clone(client);
                    std::thread::spawn(move || {
                        client.handle_event(CollectiveLeaseEvent {
                            kind: Some(collective_lease_event::Kind::Registered(
                                CollectiveLeaseRegistered {
                                    holder: reg.holder,
                                    exclusive: true,
                                },
                            )),
                        });
                    });
                }
                Ok(())
            }
        }

        /// Overlapping pipelined rounds on an expert union publish distinct per-round collective
        /// leases so rank 0 entering round `N + 1` never overwrites an unconsumed peer lease for
        /// round `N`, and clearing a failed round never disturbs a sibling round.
        #[test]
        fn union_lease_tracks_overlapping_pipelined_rounds_independently() {
            let transport = Arc::new(InstantExclusiveTransport(OnceLock::new()));
            let client =
                CollectiveLeaseClient::new(Arc::clone(&transport) as Arc<dyn LeaseTransport>);
            let _ = transport.0.set(Arc::clone(&client));
            let holder = client.holder(vec![("h0".to_owned(), 0), ("h0".to_owned(), 1)]);
            holder.activate(None).expect("holder activates exclusive");
            let lease = UnionLease::new(Arc::clone(&holder), None);

            let g0 = Arc::new(holder.try_acquire_fast().expect("fast lease for round 0"));
            let g1 = Arc::new(holder.try_acquire_fast().expect("fast lease for round 1"));
            lease.publish(0, &g0, 2);
            lease.publish(1, &g1, 1);

            let p0_a = lease.take_peer(0).expect("peer A takes round 0");
            assert!(Arc::ptr_eq(&p0_a, &g0));
            let p1 = lease.take_peer(1).expect("peer takes round 1");
            assert!(Arc::ptr_eq(&p1, &g1));
            assert!(lease.take_peer(1).is_none());

            let p0_b = lease.take_peer(0).expect("peer B takes round 0");
            assert!(Arc::ptr_eq(&p0_b, &g0));
            assert!(lease.take_peer(0).is_none());

            let g2 = Arc::new(holder.try_acquire_fast().expect("fast lease for round 2"));
            let g3 = Arc::new(holder.try_acquire_fast().expect("fast lease for round 3"));
            lease.publish(2, &g2, 1);
            lease.publish(3, &g3, 1);
            lease.clear_round(2);
            assert!(lease.take_peer(2).is_none());
            assert!(Arc::ptr_eq(
                &lease.take_peer(3).expect("round 3 survives"),
                &g3
            ));
        }
    }

    /// Flag bit in `record[16..20]` indicating rank 0 acquired the `Exclusive` fast-path lease
    /// (or no collective lease is attached) before `all_gather_fixed`.
    /// Step record flag bit indicating rank 0 acquired the collective lease via the fast path.
    const FLAG_LEASE_FAST: u32 = 1;
    /// Step record flag bit indicating this active member is executing the step eagerly.
    const FLAG_EAGER: u32 = 1 << 1;

    /// Deterministic non-zero 64-bit FNV-1a fallback tag for unprofiled multi-block functions.
    pub(in crate::runner::step) fn function_tag(name: &str) -> u64 {
        let mut hash = 0xcbf2_9ce4_8422_2325_u64;
        for byte in name.as_bytes() {
            hash ^= u64::from(*byte);
            hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        }
        hash | 1
    }

    /// What submits a join batch to the worker of every other member of the union.
    pub(crate) type JoinHook = Arc<dyn Fn(ScheduleOutput) -> Result<()> + Send + Sync>;

    /// What a member of an expert union lends its runner's forwards ([`Member::regions`]): the
    /// transport's regions and the shape of an exchange over them. The runner's forward, and every
    /// instance of it the worker's capture thread computes (`Runner::capturer`), shapes its exchange
    /// from these alone; the member itself, which agrees each step with the others, stays with the
    /// runner.
    #[derive(Clone)]
    pub(crate) struct Regions {
        /// What the member states of the transport: the union's ranks, its own, and the rows.
        shape: TransportShape,
        /// The regions an exchange reads, as [`Member`] holds them.
        regions: [Tensor; 5],
        /// Optional native MXFP8 `(codes, scales)` views over the transport's workspace.
        quantized: Option<[Tensor; 2]>,
    }

    impl Regions {
        /// The exchange of a forward shaped for `step_rows` rows a member.
        ///
        /// # Errors
        ///
        /// What `ops::ExpertExchange::check` refuses: a step of no row, or of more than the
        /// transport holds.
        pub(crate) fn exchange(&self, step_rows: u32) -> Result<ExpertExchange> {
            let [states, ids, weights, combined, live] = self.regions.clone();
            let (codes, scales) = match &self.quantized {
                Some([codes, scales]) => (Some(codes.clone()), Some(scales.clone())),
                None => (None, None),
            };
            let exchange = ExpertExchange {
                ranks: self.shape.ranks,
                attention: self.shape.attention_ranks,
                rank_rows: self.shape.max_tokens,
                step_rows,
                multiprocessors: self.shape.multiprocessors,
                experts: self.shape.experts,
                states,
                codes,
                scales,
                ids,
                weights,
                combined,
                live,
                source_only: self.shape.rank < self.shape.attention_ranks,
            };

            exchange.check()?;
            Ok(exchange)
        }

        /// Whether the member holds experts alone: its forwards are joins, which compute other
        /// members' rows and have no tokens of their own.
        pub(crate) const fn experts_only(&self) -> bool {
            self.shape.attention_ranks > 0 && self.shape.rank >= self.shape.attention_ranks
        }
    }

    /// Lifecycle state of an expert-union member's native `expert_exchange` transport.
    enum MemberTransport {
        /// `create_transport` has not yet run (profile or load-planning member).
        Uncreated,
        /// `create_transport` ran and `kernels` loaded no `expert_exchange` module because the
        /// model uses its own symmetric collectives instead of `collective::dispatch`/`combine`.
        Unused,
        /// Live `expert_exchange` transport created for this epoch; owns its pinned C-ABI
        /// host-group link and retains an `Arc<HostGroup>` clone for as long as the transport or
        /// any view lease lives.
        Live(Box<Transport>),
    }

    /// One rank's member of an expert union (module documentation).
    pub(crate) struct Member {
        /// The union's host group: the agreement's gathers, and the package's own.
        group: Arc<HostGroup>,
        /// What the member states of the transport: the union's ranks, its own, and the rows.
        shape: TransportShape,
        /// What asks the other members to join a step.
        join: JoinHook,
        /// The steps the union has agreed: the number of the next one.
        round: u64,
        /// The members' token counts and asked parts of the step being agreed, [`RECORD`] bytes a
        /// member.
        records: Vec<u8>,
        /// The regions an exchange reads, in the order `TransportShape::regions` states them:
        /// states, ids, weights, combined and live.
        regions: [Tensor; 5],
        /// Optional native MXFP8 `(codes, scales)` views over the transport's workspace.
        quantized: Option<[Tensor; 2]>,
        /// The rows per rank of the union's middle capture class (`moe_config.beside_rows`,
        /// module documentation, capacity classes).
        beside: u32,
        /// The transport lifecycle state for this member.
        transport: MemberTransport,
        /// Optional cluster-wide collective lease covering every GPU in this expert union.
        collective_lease: Option<Arc<UnionLease>>,
        /// Active step lease held from union agreement through GPU completion (`land` / `observe`).
        active_lease: Option<Arc<StepLeaseGuard>>,
    }

    impl Member {
        /// The member of `shape.rank` in the union whose members meet over `group`, before its
        /// transport exists.
        ///
        /// `join` submits a
        /// join batch to the worker of every other member; the batch states the phase the
        /// asking member serves and its group is the hook's to address. `beside` is the rows per
        /// rank of the union's middle capture class (module documentation, capacity classes).
        ///
        /// # Errors
        ///
        /// [`Error::Invalid`] when `group` is not the union's ranks with this member at its rank,
        /// or the shape lays out no region.
        pub(crate) fn new(
            group: Arc<HostGroup>,
            shape: TransportShape,
            join: JoinHook,
            beside: u32,
        ) -> Result<Self> {
            if group.size() != shape.ranks as usize || group.rank() != shape.rank as usize {
                return Err(Error::Invalid(format!(
                    "member {} of a union of {} ranks over a host group of {} members, entered as \
                     member {}",
                    shape.rank,
                    shape.ranks,
                    group.size(),
                    group.rank()
                )));
            }

            // A profile or planning walk computes over regions of the transport's extents and no
            // memory; one alignment unit keeps the meta addresses non-null.
            let mut regions = Vec::with_capacity(5);
            for (dtype, extents) in shape.regions() {
                let dims: Vec<usize> = extents.iter().map(|&extent| extent as usize).collect();
                regions.push(ops::meta_at(ops::allocator::ALIGNMENT, dims, dtype)?);
            }

            let quantized = if shape.kind() == ops::moe::exchange::Kind::Alltoall
                && shape.hidden.is_multiple_of(32)
            {
                let rows = shape.ranks as usize * shape.max_tokens as usize;
                let hidden = shape.hidden as usize;
                let codes = ops::meta_at(
                    ops::allocator::ALIGNMENT,
                    vec![rows, hidden],
                    tensor::DType::F8E4M3,
                )?;
                let scales = ops::meta_at(
                    ops::allocator::ALIGNMENT,
                    vec![rows, hidden / 32],
                    tensor::DType::F8E8M0,
                )?;
                Some([codes, scales])
            } else {
                None
            };

            Ok(Self {
                records: vec![0; RECORD * group.size()],
                group,
                shape,
                join,
                round: 0,
                regions: regions.try_into().map_err(|_| {
                    Error::Invariant("a transport lays out another number of regions".into())
                })?,
                quantized,
                beside,
                transport: MemberTransport::Uncreated,
                collective_lease: None,
                active_lease: None,
            })
        }

        /// Binds the cluster-wide GPU collective lease shared by all members of this union.
        pub(crate) fn set_collective_lease(&mut self, lease: Arc<UnionLease>) {
            self.collective_lease = Some(lease);
        }

        /// Drops this member's handle to the current union step's collective lease once GPU
        /// execution on this rank has completed (or failed).
        pub(crate) fn release_step_lease(&mut self) {
            self.active_lease = None;
        }

        /// Transfers ownership of the active union step's collective lease into an asynchronous
        /// `Flight` so the lease stays alive until GPU execution and readback land on the lander
        /// thread while subsequent pipelined rounds agree and launch on the worker thread.
        pub(crate) fn take_step_lease(&mut self) -> Option<Arc<StepLeaseGuard>> {
            self.active_lease.take()
        }

        /// Resolves the `expert_exchange` module for [`Self::create_transport`], transitioning
        /// `self.transport` from [`MemberTransport::Uncreated`] to [`MemberTransport::Unused`]
        /// when `kernels` never loaded an exchange module for `self.shape`.
        fn resolve_transport_module(
            &mut self,
            kernels: &Generation,
        ) -> Result<Option<Arc<ops::Image>>> {
            if !matches!(self.transport, MemberTransport::Uncreated) {
                return Err(Error::State("the member holds its transport"));
            }
            let module = Transport::loaded_module(kernels, &self.shape).map_err(|error| {
                Error::Invalid(format!("the expert exchange's module: {error}"))
            })?;
            if module.is_none() {
                self.transport = MemberTransport::Unused;
            }
            Ok(module)
        }

        /// Creates the transport with the transport module `kernels` loaded, collectively: every member
        /// of the union calls this at the same point of its startup, each on its worker thread
        /// with the capability its start lends it (`background`), and the call returns once the
        /// members have met. The transport maps and binds memory, so it is made at the load and
        /// lives for the runner's epoch; a step only borrows it ([`Member::transport`]). The
        /// regions the member lends are the transport's from then on.
        ///
        /// When `kernels` loaded no `expert_exchange` module for `self.shape` (for example, a
        /// model whose expert communication runs exclusively through symmetric NVSHMEM/NVSwitch
        /// kernels rather than `collective::dispatch`/`combine`), marks the member's transport as
        /// unused and returns `Ok(())` without allocating any DeepEP workspace.
        ///
        /// # Errors
        ///
        /// [`Error::Invalid`] when `kernels` cannot resolve the exchange module key or the module
        /// refuses; [`Error::State`] for a member whose transport was already initialized.
        pub(crate) fn create_transport(
            &mut self,
            background: &platform::Background,
            kernels: &Generation,
            stream: &Stream,
        ) -> Result<()> {
            let Some(module) = self.resolve_transport_module(kernels)? else {
                return Ok(());
            };
            let abi = ops::moe::exchange::HostGroup {
                handle: Arc::as_ptr(&self.group).cast_mut().cast(),
                communicator: std::ptr::null_mut(),
                ranks: i64::from(self.shape.ranks),
                rank: i64::from(self.shape.rank),
                device: i64::from(self.shape.device),
                all_gather,
                barrier,
                error: [0; 512],
            };
            if self.group.is_aborted() {
                return Err(Error::transport(
                    "host group aborted before creating the expert transport",
                ));
            }
            // SAFETY: `Arc::clone(&self.group)` keeps the `HostGroup` referent of `abi.handle` alive
            // at a fixed heap address for the entire lifetime of `OwnedHostGroup`.
            let owned_group = unsafe { OwnedHostGroup::new(abi, Arc::clone(&self.group)) };
            let transport = Transport::create(background, module, owned_group, self.shape, stream)
                .map_err(|error| {
                    if self.group.is_aborted() {
                        Error::transport(format!(
                            "host group aborted while creating the expert transport: {error}"
                        ))
                    } else {
                        Error::Invalid(format!("creating the expert transport: {error}"))
                    }
                })?;

            let views = transport.views().map_err(|error| {
                Error::Invalid(format!("reading the expert transport: {error}"))
            })?;
            let device = ops::cuda(self.shape.device as usize);
            let quantized = if let Some(scales_view) = views.scales {
                let rows = self.shape.ranks as usize * self.shape.max_tokens as usize;
                let hidden = self.shape.hidden as usize;
                let states_lease = views.states.lease().ok_or(Error::Invariant(
                    "a transport's states view carries no lease of its memory".into(),
                ))?;
                let codes_bytes =
                    (rows as u64)
                        .checked_mul(hidden as u64)
                        .ok_or(Error::Invariant(
                            "quantized codes byte size overflows u64".into(),
                        ))?;
                let codes_lease = states_lease
                    .narrow(views.states.address(), codes_bytes)
                    .map_err(|error| {
                        Error::Invalid(format!("narrowing quantized exchange codes view: {error}"))
                    })?;
                let scales_lease = scales_view.lease().ok_or(Error::Invariant(
                    "a transport's scales view carries no lease of its memory".into(),
                ))?;
                // SAFETY: `codes_lease` aliases the leading `rows * hidden` bytes of the
                // transport's `states` region and stays leased until `Member::release` drops
                // `self.quantized` before `Transport::release`.
                let codes = unsafe {
                    ops::external(
                        &codes_lease,
                        tensor::Shape::from(vec![rows, hidden]),
                        tensor::DType::F8E4M3,
                        &device,
                    )
                }?;
                // SAFETY: `scales_lease` backs the transport's `scales` region and stays leased
                // until `Member::release` drops `self.quantized` before `Transport::release`.
                let scales = unsafe {
                    ops::external(
                        scales_lease,
                        scales_view.shape().clone(),
                        scales_view.dtype,
                        &device,
                    )
                }?;
                Some([codes, scales])
            } else {
                None
            };
            let lent = [
                views.states,
                views.ids,
                views.weights,
                views.combined,
                views.live,
            ];
            for (region, view) in self.regions.iter_mut().zip(lent) {
                let lease = view.lease().ok_or(Error::Invariant(
                    "a transport's view carries no lease of its memory".into(),
                ))?;
                // SAFETY: the region is the transport's own memory, laid out with these extents and
                // leased from it, so the transport's release waits for every tensor and graph over
                // it; the exchange's kernels write it in stream order.
                *region =
                    unsafe { ops::external(lease, view.shape().clone(), view.dtype, &device) }?;
            }
            self.quantized = quantized;

            self.transport = MemberTransport::Live(Box::new(transport));
            Ok(())
        }

        /// The transport shape this member was created for.
        pub(crate) const fn shape(&self) -> TransportShape {
            self.shape
        }

        /// The most rows one member sends in a step: the capacity of the largest class.
        pub(crate) const fn capacity(&self) -> u32 {
            self.shape.max_tokens
        }

        /// The rows per rank of the union's middle capture class (module documentation, capacity
        /// classes).
        pub(crate) const fn beside(&self) -> u32 {
            self.beside
        }

        /// Whether the member holds experts alone: every forward of its buckets is the join.
        pub(crate) const fn experts_only(&self) -> bool {
            self.shape.attention_ranks > 0 && self.shape.rank >= self.shape.attention_ranks
        }

        /// Releases the member's transport, collectively: every member of the union calls this at
        /// the same point of its worker's retirement, each on its worker thread with the
        /// capability its retirement lends it (`background`), once its runner,
        /// the runner's capture instances and every graph they captured are gone, and the call
        /// returns once the members have met (`Transport::release`). The transport owns its pinned
        /// host-group link and retains an `Arc<HostGroup>` clone across release and any surviving
        /// leases; a member without a transport releases nothing.
        ///
        /// # Errors
        ///
        /// [`Error::Invalid`] with the package's refusal; the transport's memory is then left to
        /// the process's exit while any surviving leases keep the module and host-group backing alive
        /// until dropped.
        pub(crate) fn release(self, background: &platform::Background) -> Result<()> {
            // The member's own tensors over the transport's memory hold its leases: drop them
            // first so the transport's release finds none but those of graphs still to be returned.
            let Self {
                regions,
                quantized,
                transport,
                ..
            } = self;
            drop(quantized);
            drop(regions);
            let MemberTransport::Live(transport) = transport else {
                return Ok(());
            };
            (*transport)
                .release(background)
                .map_err(|error| Error::Invalid(format!("releasing the expert transport: {error}")))
        }

        /// The transport's handle, for the context of the member's forwards; `None` before the
        /// transport exists or when the model uses no `expert_exchange` transport.
        pub(crate) fn transport(&self) -> Option<ExchangeTransport> {
            match &self.transport {
                MemberTransport::Live(transport) => Some(transport.handle()),
                MemberTransport::Uncreated | MemberTransport::Unused => None,
            }
        }

        /// Where the union's members in this process meet before each exchange launch of an
        /// eager forward (`ops::Context::set_exchange`); `None` for a union with one member here.
        pub(crate) fn meeting(&self) -> Option<Arc<ops::collective::Meeting>> {
            self.group.meeting()
        }

        /// What the member lends its runner's forwards: the transport's regions and the shape of an
        /// exchange over them, as they stand once the transport exists.
        pub(crate) fn regions(&self) -> Regions {
            Regions {
                shape: self.shape,
                regions: self.regions.clone(),
                quantized: self.quantized.clone(),
            }
        }

        /// Enters the union's next step with `tokens` tokens of this member's own, in a bucket whose
        /// steps are cut into `parts` parts, and returns the step's capacity and parts once every
        /// member has entered: the most tokens any member sends, and the parts every member cuts the
        /// step into ([`step_parts`]).
        ///
        /// The member first asks the others to join, with a batch of the group, phase, kernel and
        /// policy generations and configuration revision of `step`, the step's own batch, numbered by
        /// the union's step. The call blocks the worker thread until the step is agreed.
        ///
        /// # Errors
        ///
        /// [`Error::Invalid`] for no token, more than the transport holds, or no part; what the hook
        /// or the host group fails with; [`Error::Invariant`] for a step no member sends a token in.
        pub(crate) fn enter(
            &mut self,
            tokens: u32,
            parts: u32,
            eager: bool,
            exchange_sig: u64,
            step: &ScheduleOutput,
        ) -> Result<Agreed> {
            if tokens == 0 || tokens > self.shape.max_tokens || parts == 0 {
                return Err(Error::Invalid(format!(
                    "a step of {tokens} tokens in {parts} parts in a union whose members send at \
                     most {}",
                    self.shape.max_tokens
                )));
            }

            // Mark this member as already entering `self.round` before notifying peers so
            // concurrent entering peers skip enqueueing a redundant `expert_join` for it, and
            // skip broadcasting altogether when every peer has already entered or been notified.
            self.group.mark_round_entered(self.round);
            if self.group.any_peer_unnotified(self.round) {
                (self.join)(ScheduleOutput {
                    id: BatchId(self.round),
                    group: step.group,
                    function: step.function.clone(),
                    kernels: step.kernels,
                    schedule: step.schedule,
                    revision: step.revision,
                    copy_budget: step.copy_budget,
                    shape: BatchShape::expert_join_as(step.function.clone()),
                    requests: Vec::new(),
                    columns: Columns::default(),
                    media: Vec::new(),
                    new_slots: Vec::new(),
                })?;
                self.group.mark_all_peers_notified(self.round);
            }
            self.agree(tokens, parts, step.kernels, exchange_sig, eager)
        }

        /// Takes part in the step the join batch `batch` asks for, with no token of this member's
        /// own: the step's capacity and parts, or `None` for a step the member already took part in.
        ///
        /// # Errors
        ///
        /// [`Error::Invariant`] for a step past the union's next one; what the host group fails
        /// with.
        pub(crate) fn join(&mut self, batch: &ScheduleOutput) -> Result<Option<Agreed>> {
            let asked = batch.id.0;
            if asked < self.round {
                return Ok(None);
            }
            if asked > self.round {
                return Err(Error::Invariant(format!(
                    "a join of expert step {asked} reached a member whose union agreed {} steps",
                    self.round
                )));
            }
            self.group.mark_round_entered(self.round);
            self.agree(0, 0, 0, 0, false).map(Some)
        }

        /// Participates in a union quiescence barrier (used by coordinated `Job::SanitizerSlot`
        /// boundaries across independent DP queues sharing one expert union).
        ///
        /// Marks the current round entered and gathers `(0, 0, 0)` with all union members:
        /// - If any peer entered this round with real tokens (`capacity > 0`), advances
        ///   `self.round` and returns `Ok(Some(agreed))` so the caller executes that peer's union
        ///   step as a join forward before looping back into the barrier.
        /// - If every member sent `tokens == 0`, advances `self.round` in lockstep across all
        ///   members (preserving [`HostGroup`] `peer_rounds` alignment for the next real step)
        ///   and returns `Ok(None)` to signal that every union member has drained all pre-barrier
        ///   batches and reached the barrier together.
        pub(crate) fn agree_barrier(&mut self) -> Result<Option<Agreed>> {
            self.group.mark_round_entered(self.round);
            self.gather_round(0, 0, 0, 0, false)
        }

        /// Writes `capacity`, the agreed rows a member of the step, on `stream`, ahead of the
        /// step's first launch. No-op when [`Self::create_transport`] observed that the model
        /// uses no `expert_exchange` transport.
        ///
        /// # Errors
        ///
        /// [`Error::State`] before [`Self::create_transport`] ran; the package's refusal.
        pub(crate) fn write(&mut self, capacity: u32, stream: &Stream) -> Result<()> {
            match &mut self.transport {
                MemberTransport::Live(transport) => {
                    transport.step(capacity, stream).map_err(|error| {
                        Error::Invalid(format!("writing the step's capacity: {error}"))
                    })
                }
                MemberTransport::Unused => Ok(()),
                MemberTransport::Uncreated => {
                    Err(Error::State("an expert step before the transport exists"))
                }
            }
        }

        /// Gathers the members' token counts, asked parts, and kernel generation for a non-empty
        /// step, rejecting a zero-capacity round.
        fn agree(
            &mut self,
            tokens: u32,
            parts: u32,
            kernels: u64,
            fn_tag: u64,
            eager: bool,
        ) -> Result<Agreed> {
            let round = self.round;
            self.gather_round(tokens, parts, kernels, fn_tag, eager)?
                .ok_or_else(|| {
                    Error::Invariant(format!(
                        "expert step {round} was agreed at 0 rows a member, and a member sends \
                         between one and {}",
                        self.shape.max_tokens
                    ))
                })
        }

        /// Gathers every member's `(tokens, parts, kernels, flags, fn_tag)` for `self.round` and
        /// always advances `self.round` by 1 across all members. Returns `Ok(None)` when every
        /// member contributed zero tokens (all members reached a union quiescence barrier together).
        fn gather_round(
            &mut self,
            tokens: u32,
            parts: u32,
            kernels: u64,
            fn_tag: u64,
            eager: bool,
        ) -> Result<Option<Agreed>> {
            let round = self.round;
            let mut fast_guard: Option<Arc<StepLeaseGuard>> = None;
            let mut flags = if eager { FLAG_EAGER } else { 0u32 };
            if self.shape.rank == 0 {
                match self.collective_lease.as_ref() {
                    Some(lease) => {
                        if let Some(guard) = lease.holder.try_acquire_fast() {
                            let arc = Arc::new(guard);
                            lease.publish(round, &arc, self.group.size().saturating_sub(1));
                            fast_guard = Some(arc);
                            flags |= FLAG_LEASE_FAST;
                        }
                    }
                    None => {
                        flags |= FLAG_LEASE_FAST;
                    }
                }
            }

            let mut record = [0u8; RECORD];
            record[..4].copy_from_slice(&tokens.to_le_bytes());
            record[4..8].copy_from_slice(&parts.to_le_bytes());
            record[8..16].copy_from_slice(&kernels.to_le_bytes());
            record[16..20].copy_from_slice(&flags.to_le_bytes());
            record[20..28].copy_from_slice(&fn_tag.to_le_bytes());
            if let Err(error) = self.group.all_gather_fixed(&record, &mut self.records) {
                if self.shape.rank == 0
                    && let Some(lease) = self.collective_lease.as_ref()
                {
                    lease.clear_round(round);
                }
                drop(fast_guard);
                return Err(error);
            }

            // Pass 1: deterministically elect the minimum exchange signature among active ranks
            // (`DeferMismatched`). Compatible phases (e.g. `"prefill"`, `"decode"`, `"verify"` on
            // the same model) share the identical signature and all proceed together; genuinely
            // incompatible exchange sequences deterministically defer non-winning active ranks to
            // participate as 0-token joins on this round and re-enter the next round.
            let mut winner_sig: Option<u64> = None;
            let mut rank0_flags = FLAG_LEASE_FAST;
            for (idx, record) in self.records.as_chunks::<RECORD>().0.iter().enumerate() {
                let rank_tokens = u32::from_le_bytes([record[0], record[1], record[2], record[3]]);
                let rank_flags =
                    u32::from_le_bytes([record[16], record[17], record[18], record[19]]);
                let rank_sig = u64::from_le_bytes([
                    record[20], record[21], record[22], record[23], record[24], record[25],
                    record[26], record[27],
                ]);
                if idx == 0 {
                    rank0_flags = rank_flags;
                }
                if rank_tokens > 0 {
                    winner_sig = Some(match winner_sig {
                        Some(prev) => prev.min(rank_sig),
                        None => rank_sig,
                    });
                }
            }

            // Pass 2: aggregate capacity, microbatch parts, kernel generation, and eager flag
            // across active ranks matching `winner_sig`; deferred ranks contribute `(0, 0)` on
            // this round and run a 0-token join before re-entering on `round + 1`.
            let mut entered: Vec<(u32, u32)> = Vec::with_capacity(self.group.size());
            let mut step_kernels = 0u64;
            let mut step_eager = false;
            for record in self.records.as_chunks::<RECORD>().0 {
                let rank_tokens = u32::from_le_bytes([record[0], record[1], record[2], record[3]]);
                let rank_parts = u32::from_le_bytes([record[4], record[5], record[6], record[7]]);
                let rank_kernels = u64::from_le_bytes([
                    record[8], record[9], record[10], record[11], record[12], record[13],
                    record[14], record[15],
                ]);
                let rank_flags =
                    u32::from_le_bytes([record[16], record[17], record[18], record[19]]);
                let rank_sig = u64::from_le_bytes([
                    record[20], record[21], record[22], record[23], record[24], record[25],
                    record[26], record[27],
                ]);
                if rank_tokens > 0 && Some(rank_sig) == winner_sig {
                    entered.push((rank_tokens, rank_parts));
                    if rank_kernels > step_kernels {
                        step_kernels = rank_kernels;
                    }
                    if rank_flags & FLAG_EAGER != 0 {
                        step_eager = true;
                    }
                } else {
                    entered.push((0, 0));
                }
            }
            let deferred = tokens > 0 && Some(fn_tag) != winner_sig;
            let capacity = entered.iter().map(|(tokens, _)| *tokens).max().unwrap_or(0);
            if capacity > self.shape.max_tokens {
                if self.shape.rank == 0
                    && let Some(lease) = self.collective_lease.as_ref()
                {
                    lease.clear_round(round);
                }
                drop(fast_guard);
                return Err(Error::Invariant(format!(
                    "expert step {} was agreed at {capacity} rows a member, and a member sends \
                     between one and {}",
                    self.round, self.shape.max_tokens
                )));
            }

            self.round += 1;
            if capacity == 0 {
                if self.shape.rank == 0
                    && let Some(lease) = self.collective_lease.as_ref()
                {
                    lease.clear_round(round);
                }
                drop(fast_guard);
                return Ok(None);
            }

            if let Some(lease) = self.collective_lease.as_ref() {
                if rank0_flags & FLAG_LEASE_FAST != 0 {
                    self.active_lease = if self.shape.rank == 0 {
                        fast_guard
                    } else {
                        lease.take_peer(round)
                    };
                } else {
                    let mut rank0_err: Option<String> = None;
                    let mut status = 1u8;
                    if self.shape.rank == 0 {
                        match lease.holder.acquire_step(lease.cancel.as_deref()) {
                            Ok(guard) => {
                                let arc = Arc::new(guard);
                                lease.publish(round, &arc, self.group.size().saturating_sub(1));
                                fast_guard = Some(arc);
                            }
                            Err(error) => {
                                status = 0u8;
                                rank0_err = Some(format!("{error:#}"));
                            }
                        }
                    }
                    let mut statuses = vec![0u8; self.group.size()];
                    if let Err(error) = self.group.all_gather_fixed(&[status], &mut statuses) {
                        if self.shape.rank == 0 {
                            lease.clear_round(round);
                        }
                        drop(fast_guard);
                        return Err(error);
                    }
                    if statuses.first().copied().unwrap_or(0) == 0 {
                        if self.shape.rank == 0 {
                            lease.clear_round(round);
                        }
                        drop(fast_guard);
                        let reason = rank0_err.unwrap_or_else(|| {
                            "expert union rank 0 failed to acquire collective lease".to_owned()
                        });
                        return Err(Error::transport(reason));
                    }
                    self.active_lease = if self.shape.rank == 0 {
                        fast_guard
                    } else {
                        lease.take_peer(round)
                    };
                }
            }

            Ok(Some(Agreed {
                round,
                capacity,
                parts: step_parts(&entered),
                kernels: step_kernels,
                eager: step_eager,
                deferred,
            }))
        }
    }

    /// The bytes one member states of a step it enters: its tokens (`u32`), the parts its bucket
    /// asks for (`u32`), its kernel generation (`u64`), step flags (`u32`), and function tag
    /// (`u64`).
    const RECORD: usize = 28;

    /// The buckets a member of an expert union captures, from those its runner planned at their
    /// capacity classes (`planned`): each of them, a bucket the runner cuts into parts also whole,
    /// and the join bucket at every count a bucket of the union is cut into, so the member replays
    /// its bucket at whatever parts the members agree ([`step_parts`]). The added buckets are the
    /// base's, as the join is: they follow the steps the runner's own buckets serve.
    ///
    /// # Errors
    ///
    /// [`Error::Invalid`] for a shape the runner cuts into other counts at other capacity classes: a
    /// member states the parts it asks for before the step's class is agreed.
    pub(crate) fn union_buckets(planned: &Buckets) -> Result<Buckets> {
        let mut asked: std::collections::BTreeMap<Bucket, u32> = std::collections::BTreeMap::new();
        for bucket in planned.iter() {
            let shape = bucket.at_capacity(0).in_parts(1);
            match asked.insert(shape, bucket.microbatches) {
                Some(other) if other != bucket.microbatches => {
                    return Err(Error::Invalid(format!(
                        "the runner cuts bucket {bucket} into {} parts at one capacity class and \
                         into {other} at another, and a member of an expert union asks for its \
                         parts before the class is agreed",
                        bucket.microbatches
                    )));
                }
                _ => {}
            }
        }

        let counts: std::collections::BTreeSet<u32> = planned
            .iter()
            .map(|bucket| bucket.microbatches)
            .filter(|parts| *parts > 1)
            .collect();
        let mut buckets: Vec<Bucket> = planned.iter().cloned().collect();
        for bucket in planned.iter() {
            if bucket.microbatches > 1 {
                buckets.push(bucket.in_parts(1));
            }
            if bucket.is_expert_join() {
                buckets.extend(counts.iter().map(|&parts| bucket.in_parts(parts)));
            }
        }
        Ok(Buckets::new(buckets))
    }

    /// Validates and returns `configured` directly when every bucket already carries an explicit
    /// expert-exchange capacity (`capacity > 0`), or `Ok(None)` when `configured` is un-stamped
    /// (`capacity == 0`, the serving configuration expanded through `Policy::plan_expert_buckets`).
    ///
    /// Shadow replay callers (such as the sanitizer) stamp every replay bucket with its exact
    /// per-step exchange capacity so `ModelRunner::join_union` preserves exact 4-tuple replay
    /// shapes without rounding rows or inflating the transport window to serving tiers.
    ///
    /// # Errors
    ///
    /// [`Error::Invalid`] if `configured` mixes capacity-stamped (`capacity > 0`) and un-stamped
    /// (`capacity == 0`) buckets, if any explicit capacity exceeds `max_capacity`, or if
    /// [`union_buckets`] refuses its microbatch split.
    pub(crate) fn explicit_union_buckets(
        configured: &Buckets,
        max_capacity: u32,
    ) -> Result<Option<Buckets>> {
        if configured.is_empty() {
            return Ok(None);
        }
        let stamped = configured
            .iter()
            .filter(|bucket| bucket.capacity > 0)
            .count();
        if stamped == 0 {
            return Ok(None);
        }
        if stamped != configured.iter().len() {
            return Err(Error::Invalid(
                "expert union buckets must either all omit capacity or all state an explicit \
                 exchange capacity"
                    .into(),
            ));
        }
        for bucket in configured.iter() {
            if bucket.capacity > max_capacity {
                return Err(Error::Invalid(format!(
                    "bucket {bucket} states exchange capacity {} above the union member's maximum \
                     {max_capacity}",
                    bucket.capacity
                )));
            }
        }
        union_buckets(configured).map(Some)
    }

    /// The parts the runner cuts a step of `bucket`'s shape into: the most any captured bucket of
    /// the shape states, at any capacity class, since a bucket the runner cuts is captured whole
    /// too ([`union_buckets`]).
    pub(crate) fn asked_parts(buckets: &Buckets, bucket: &Bucket) -> u32 {
        let shape = bucket.at_capacity(0).in_parts(1);
        buckets
            .iter()
            .filter(|held| held.at_capacity(0).in_parts(1) == shape)
            .map(|held| held.microbatches)
            .max()
            .unwrap_or(1)
    }

    /// What the members of a union agreed of one step.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) struct Agreed {
        /// The union's monotonic step number (`0, 1, 2, ...`), identical on every entering and
        /// joining member of this step: keys the union's [`LaunchBarrier`] rendezvous.
        pub(crate) round: u64,
        /// The most rows any member sends: the capacity the step's class holds.
        pub(crate) capacity: u32,
        /// The parts every member cuts the step into.
        pub(crate) parts: u32,
        /// The kernel generation carried by active entering peers (0 when unspecified).
        pub(crate) kernels: u64,
        /// Whether any active entering peer requires eager execution for this round.
        pub(crate) eager: bool,
        /// Whether this active rank's exchange signature differed from the deterministically
        /// elected winner and must run a 0-token join on this round before re-entering on the next.
        pub(crate) deferred: bool,
    }

    /// The parts every member cuts a step into, from each member's `(tokens, parts)`: the count the
    /// members with tokens all ask for, or one when they ask for different counts. A member without
    /// tokens joins the step and asks for none (zero), and follows the others.
    pub(crate) fn step_parts(entered: &[(u32, u32)]) -> u32 {
        let mut asked = entered
            .iter()
            .filter(|(tokens, _)| *tokens > 0)
            .map(|(_, parts)| *parts);
        let Some(first) = asked.next() else {
            return 1;
        };

        match asked.all(|parts| parts == first) {
            true => first.max(1),
            false => 1,
        }
    }

    /// The package's gather of `bytes` bytes of every member, in member order
    /// (`HlseGroup::all_gather`).
    unsafe extern "C" fn all_gather(
        handle: *mut c_void,
        mine: *const c_void,
        peers: *mut c_void,
        bytes: i64,
    ) -> i32 {
        // SAFETY: `handle` is the host group the member holds for the transport's life.
        let group = unsafe { &*handle.cast::<HostGroup>() };
        let Ok(bytes) = usize::try_from(bytes) else {
            return 1;
        };

        // SAFETY: the package states `bytes` readable bytes at `mine`.
        let value = unsafe { std::slice::from_raw_parts(mine.cast::<u8>(), bytes) };
        let gathered = match group.all_gather_bytes(value) {
            Ok(gathered) => gathered,
            Err(error) => {
                tracing::warn!(%error, bytes, "expert exchange host-group all_gather failed");
                return 1;
            }
        };

        for (member, value) in gathered.iter().enumerate() {
            if value.len() != bytes {
                tracing::warn!(
                    member,
                    expected = bytes,
                    actual = value.len(),
                    "expert exchange host-group all_gather returned mismatched byte count"
                );
                return 1;
            }

            // SAFETY: the package states `[ranks][bytes]` writable bytes at `peers`.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    value.as_ptr(),
                    peers.cast::<u8>().add(member * bytes),
                    bytes,
                );
            }
        }
        0
    }

    /// Returns once every member has called it (`HlseGroup::barrier`).
    unsafe extern "C" fn barrier(handle: *mut c_void) -> i32 {
        // SAFETY: `handle` is the host group the member holds for the transport's life.
        let group = unsafe { &*handle.cast::<HostGroup>() };

        match group.all_gather_fixed(&[], &mut []) {
            Ok(()) => 0,
            Err(error) => {
                tracing::warn!(%error, "expert exchange host-group barrier failed");
                1
            }
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn a_union_step_is_cut_only_when_every_member_with_tokens_asks_for_the_same_parts() {
            // Members that agree cut the step, and a member that joins follows them.
            assert_eq!(step_parts(&[(64, 2), (40, 2)]), 2);
            assert_eq!(step_parts(&[(64, 2), (0, 0)]), 2);

            // A member whose bucket runs whole keeps every member's step whole.
            assert_eq!(step_parts(&[(64, 2), (8, 1)]), 1);
            assert_eq!(step_parts(&[(8, 1), (0, 0)]), 1);
        }

        #[test]
        fn a_member_captures_its_cut_buckets_whole_and_its_join_cut() {
            let class = |bucket: Bucket| bucket.at_capacity(1024);
            let planned = Buckets::new([
                class(Bucket::decode(64, true).in_parts(2)),
                class(Bucket::decode(8, true)),
                class(Bucket::expert_join()),
            ]);
            let captured = union_buckets(&planned).unwrap();

            // Whatever parts the members agree, each bucket and the join are captured at them.
            for parts in [1, 2] {
                assert!(captured.contains(&class(Bucket::decode(64, true)).in_parts(parts)));
                assert!(captured.contains(&class(Bucket::expert_join()).in_parts(parts)));
            }
            assert!(!captured.contains(&class(Bucket::decode(8, true)).in_parts(2)));

            // A member asks for the runner's parts of its bucket's shape.
            assert_eq!(asked_parts(&captured, &class(Bucket::decode(64, true))), 2);
            assert_eq!(asked_parts(&captured, &class(Bucket::decode(8, true))), 1);
        }

        #[test]
        fn a_member_captures_strided_verify_buckets_cut_and_whole_beside_join() {
            let class = |bucket: Bucket| bucket.at_capacity(1024);
            let verify64 = Bucket::step("verify", crate::batch::StepMode::DECODE_GREEDY, 64, 256);
            let verify8 = Bucket::step("verify", crate::batch::StepMode::DECODE_GREEDY, 8, 32);
            let planned = Buckets::new([
                class(verify64.clone().in_parts(2)),
                class(verify8.clone()),
                class(Bucket::expert_join()),
            ]);
            let captured = union_buckets(&planned).unwrap();

            for parts in [1, 2] {
                assert!(captured.contains(&class(verify64.clone()).in_parts(parts)));
                assert!(captured.contains(&class(Bucket::expert_join()).in_parts(parts)));
            }
            assert!(!captured.contains(&class(verify8.clone()).in_parts(2)));
            assert_eq!(asked_parts(&captured, &class(verify64)), 2);
            assert_eq!(asked_parts(&captured, &class(verify8)), 1);
        }

        #[test]
        fn a_shape_cut_otherwise_at_another_capacity_class_is_refused() {
            let planned = Buckets::new([
                Bucket::decode(64, true).at_capacity(1024).in_parts(2),
                Bucket::decode(64, true).at_capacity(128),
            ]);

            assert!(union_buckets(&planned).is_err());
        }

        #[test]
        fn explicit_union_buckets_preserves_exact_stamped_shapes_and_rejects_invalid_configs() {
            // Serving passes un-stamped buckets (`capacity == 0`): defers to policy expansion.
            let unstamped = Buckets::new([
                Bucket::step("prefill", crate::batch::StepMode::PREFILL_GREEDY, 1, 48),
                Bucket::step("verify", crate::batch::StepMode::DECODE_GREEDY, 4, 16),
            ]);
            assert!(explicit_union_buckets(&unstamped, 48).unwrap().is_none());

            // Shadow replay stamps exact per-step capacities: preserved verbatim without rounding
            // rows or expanding to serving capacity classes.
            let prefill = Bucket::step("prefill", crate::batch::StepMode::PREFILL_GREEDY, 1, 48)
                .at_capacity(48);
            let verify = Bucket::step("verify", crate::batch::StepMode::DECODE_GREEDY, 4, 16)
                .at_capacity(16);
            let stamped = Buckets::new([prefill.clone(), verify.clone()]);
            let resolved = explicit_union_buckets(&stamped, 48)
                .unwrap()
                .expect("explicitly stamped union buckets must resolve directly");
            assert_eq!(resolved.iter().len(), 2);
            assert!(resolved.contains(&prefill));
            assert!(resolved.contains(&verify));

            // Exceeding the union member's maximum transport capacity is rejected.
            assert!(explicit_union_buckets(&stamped, 32).is_err());

            // Mixing stamped and un-stamped buckets is rejected rather than silently dropping
            // capacities or expanding half of the set.
            let mixed = Buckets::new([
                prefill,
                Bucket::step("verify", crate::batch::StepMode::DECODE_GREEDY, 4, 16),
            ]);
            assert!(explicit_union_buckets(&mixed, 48).is_err());
        }

        #[test]
        fn union_agreement_assigns_identical_monotonic_rounds_across_entering_and_joining_members()
        {
            let mut groups = HostGroup::local(2).unwrap().into_iter();
            let g0 = Arc::new(groups.next().unwrap());
            let g1 = Arc::new(groups.next().unwrap());
            let shape = |rank| TransportShape {
                ranks: 2,
                rank,
                experts: 4,
                hidden: 16,
                max_tokens: 32,
                top: 2,
                dtype: tensor::DType::BF16,
                device: rank as i32,
                multiprocessors: 8,
                attention_ranks: 1,
            };

            let (tx, rx) = crossbeam_channel::unbounded::<ScheduleOutput>();
            let join_hook: JoinHook = Arc::new(move |batch| {
                tx.send(batch)
                    .map_err(|_| Error::State("expert join receiver closed"))
            });
            let noop_hook: JoinHook = Arc::new(|_| Ok(()));

            let mut attention = Member::new(g0, shape(0), join_hook, 2).unwrap();
            let mut experts = Member::new(g1, shape(1), noop_hook, 2).unwrap();

            let (attn_rounds, expert_rounds) = std::thread::scope(|scope| {
                let expert_thread = scope.spawn(move || {
                    let mut rounds = Vec::new();
                    for step in 0..3_u64 {
                        let join = rx.recv().unwrap();
                        assert_eq!(join.id, BatchId(step));
                        let agreed = experts.join(&join).unwrap().expect("fresh join must agree");
                        rounds.push(agreed);
                        // Duplicate/stale join for an already-completed round returns None and
                        // leaves `round` untouched for the next step.
                        assert_eq!(experts.join(&join).unwrap(), None);
                    }
                    rounds
                });

                let mut rounds = Vec::new();
                for batch_id in [10_u64, 25, 99] {
                    let step = ScheduleOutput {
                        id: BatchId(batch_id),
                        group: storage::runtime::GroupId(0),
                        function: std::borrow::Cow::Borrowed("prefill_greedy"),
                        kernels: 1,
                        schedule: 1,
                        revision: 1,
                        copy_budget: 0,
                        shape: BatchShape::step(
                            "prefill_greedy",
                            crate::batch::StepMode::PREFILL_GREEDY,
                            1,
                            1,
                        ),
                        requests: Vec::new(),
                        columns: Columns::default(),
                        media: Vec::new(),
                        new_slots: Vec::new(),
                    };
                    rounds.push(attention.enter(1, 1, false, 1, &step).unwrap());
                }
                (rounds, expert_thread.join().unwrap())
            });

            assert_eq!(attn_rounds, expert_rounds);
            assert_eq!(
                attn_rounds.iter().map(|a| a.round).collect::<Vec<_>>(),
                vec![0, 1, 2]
            );
        }

        #[test]
        fn deduplicated_union_joins_never_duplicate_per_peer_and_wake_idle_peers_across_rounds() {
            use std::sync::Barrier;
            use std::sync::atomic::{AtomicUsize, Ordering};

            let make_shape = |rank: u32, ranks: u32| TransportShape {
                ranks,
                rank,
                experts: 4,
                hidden: 16,
                max_tokens: 32,
                top: 2,
                dtype: tensor::DType::BF16,
                device: rank as i32,
                multiprocessors: 8,
                attention_ranks: 0,
            };
            let make_step = |batch_id: u64, group: u8| ScheduleOutput {
                id: BatchId(batch_id),
                group: storage::runtime::GroupId(group),
                function: std::borrow::Cow::Borrowed("decode_greedy"),
                kernels: 1,
                schedule: 1,
                revision: 1,
                copy_budget: 0,
                shape: BatchShape::step(
                    "decode_greedy",
                    crate::batch::StepMode::DECODE_GREEDY,
                    1,
                    1,
                ),
                requests: Vec::new(),
                columns: Columns::default(),
                media: Vec::new(),
                new_slots: Vec::new(),
            };

            // Case 1: All 4 DEP4 ranks enter every round concurrently with peer-claimed join hooks
            // (matching `load::join_hook`). Every peer receives at most 1 join per round (never
            // `4 * 3 = 12`), and all 4 ranks agree on identical `(round, capacity, parts)`.
            let groups: Vec<Arc<HostGroup>> = HostGroup::local(4)
                .unwrap()
                .into_iter()
                .map(Arc::new)
                .collect();
            let per_peer_joins: Arc<Vec<AtomicUsize>> =
                Arc::new((0..4).map(|_| AtomicUsize::new(0)).collect());
            let total_joins = Arc::new(AtomicUsize::new(0));
            let barrier = Arc::new(Barrier::new(4));
            const ROUNDS: u64 = 6;
            let agreed_all: Vec<Vec<Agreed>> = std::thread::scope(|scope| {
                let mut handles = Vec::with_capacity(4);
                for (rank, group) in groups.into_iter().enumerate() {
                    let hook_group = Arc::clone(&group);
                    let per_peer = Arc::clone(&per_peer_joins);
                    let total = Arc::clone(&total_joins);
                    let barrier = Arc::clone(&barrier);
                    let hook: JoinHook = Arc::new(move |batch| {
                        let round = batch.id.0;
                        for peer in 0..4 {
                            if peer == rank || !hook_group.claim_peer_join(peer, round) {
                                continue;
                            }
                            per_peer[peer].fetch_add(1, Ordering::Relaxed);
                            total.fetch_add(1, Ordering::Relaxed);
                        }
                        Ok(())
                    });
                    let mut member =
                        Member::new(group, make_shape(rank as u32, 4), hook, 2).unwrap();
                    handles.push(scope.spawn(move || {
                        let mut out = Vec::with_capacity(ROUNDS as usize);
                        for r in 0..ROUNDS {
                            barrier.wait();
                            let step = make_step(100 + r, rank as u8);
                            out.push(member.enter((rank as u32) + 1, 1, false, 1, &step).unwrap());
                        }
                        out
                    }));
                }
                handles.into_iter().map(|h| h.join().unwrap()).collect()
            });
            for rank in 0..4 {
                assert_eq!(agreed_all[rank], agreed_all[0]);
                assert!(
                    per_peer_joins[rank].load(Ordering::Relaxed) <= ROUNDS as usize,
                    "peer {rank} received duplicate joins: {}",
                    per_peer_joins[rank].load(Ordering::Relaxed)
                );
            }
            // At most `3` joins per round (and 0 whenever peers already entered), never `12`.
            assert!(
                total_joins.load(Ordering::Relaxed) <= (3 * ROUNDS) as usize,
                "redundant joins exceeded bound: {}",
                total_joins.load(Ordering::Relaxed)
            );

            // Case 2: 2 busy DEP4 ranks (0, 1) and 2 idle ranks (2, 3) across 5 rounds. Each idle
            // rank must receive EXACTLY 1 `expert_join` per round (zero duplicates, zero missed
            // wakeups) and all 4 ranks agree on identical monotonic rounds.
            let groups: Vec<Arc<HostGroup>> = HostGroup::local(4)
                .unwrap()
                .into_iter()
                .map(Arc::new)
                .collect();
            let channels: Vec<_> = (0..4)
                .map(|_| crossbeam_channel::unbounded::<ScheduleOutput>())
                .collect();
            let senders: Arc<Vec<_>> =
                Arc::new(channels.iter().map(|(tx, _)| tx.clone()).collect());
            let mut receivers: Vec<Option<_>> =
                channels.into_iter().map(|(_, rx)| Some(rx)).collect();
            let per_peer_sent: Arc<Vec<AtomicUsize>> =
                Arc::new((0..4).map(|_| AtomicUsize::new(0)).collect());
            let busy_barrier = Arc::new(Barrier::new(2));
            const MIXED_ROUNDS: u64 = 5;
            let mixed: Vec<Vec<Agreed>> = std::thread::scope(|scope| {
                let mut handles = Vec::with_capacity(4);
                for (rank, group) in groups.into_iter().enumerate() {
                    let hook_group = Arc::clone(&group);
                    let senders = Arc::clone(&senders);
                    let per_peer_sent = Arc::clone(&per_peer_sent);
                    let hook: JoinHook = Arc::new(move |batch| {
                        let round = batch.id.0;
                        for peer in 0..4 {
                            if peer == rank || !hook_group.claim_peer_join(peer, round) {
                                continue;
                            }
                            per_peer_sent[peer].fetch_add(1, Ordering::Relaxed);
                            senders[peer]
                                .send(batch.clone())
                                .map_err(|_| Error::State("join channel closed"))?;
                        }
                        Ok(())
                    });
                    let mut member =
                        Member::new(group, make_shape(rank as u32, 4), hook, 2).unwrap();
                    let rx = receivers[rank].take().unwrap();
                    let busy_barrier = Arc::clone(&busy_barrier);
                    handles.push(scope.spawn(move || {
                        let mut out = Vec::with_capacity(MIXED_ROUNDS as usize);
                        if rank < 2 {
                            for r in 0..MIXED_ROUNDS {
                                busy_barrier.wait();
                                let step = make_step(200 + r, rank as u8);
                                out.push(
                                    member.enter((rank as u32) + 2, 1, false, 1, &step).unwrap(),
                                );
                            }
                        } else {
                            for r in 0..MIXED_ROUNDS {
                                let join = rx.recv().unwrap();
                                assert_eq!(join.id, BatchId(r));
                                out.push(
                                    member
                                        .join(&join)
                                        .unwrap()
                                        .expect("idle peer must join each round"),
                                );
                            }
                            assert!(
                                rx.try_recv().is_err(),
                                "idle peer {rank} must receive zero duplicate joins"
                            );
                        }
                        out
                    }));
                }
                handles.into_iter().map(|h| h.join().unwrap()).collect()
            });
            for agreed in &mixed {
                assert_eq!(agreed, &mixed[0]);
            }
            assert_eq!(
                per_peer_sent[2].load(Ordering::Relaxed),
                MIXED_ROUNDS as usize
            );
            assert_eq!(
                per_peer_sent[3].load(Ordering::Relaxed),
                MIXED_ROUNDS as usize
            );
        }

        /// Verifies that `Member::agree_barrier` drains an arbitrary asymmetric prefix of active
        /// pre-barrier steps (`capacity > 0`, propagating `kernels`) before all members exit the
        /// barrier together (`Ok(None)`), ignores stale pre-barrier `ExpertJoin` batches, and keeps
        /// `self.round` and `HostGroup::peer_rounds` strictly aligned so the very next post-barrier
        /// solo step still wakes every idle peer via `ExpertJoin`.
        #[test]
        fn agree_barrier_drains_asymmetric_pre_barrier_rounds_and_preserves_post_barrier_peer_wakes()
         {
            use std::sync::atomic::{AtomicUsize, Ordering};

            let make_shape = |rank: u32, ranks: u32| TransportShape {
                ranks,
                rank,
                experts: 4,
                hidden: 16,
                max_tokens: 32,
                top: 2,
                dtype: tensor::DType::BF16,
                device: rank as i32,
                multiprocessors: 8,
                attention_ranks: 0,
            };
            let make_step = |batch_id: u64, group: u8, kernels: u64| ScheduleOutput {
                id: BatchId(batch_id),
                group: storage::runtime::GroupId(group),
                function: std::borrow::Cow::Borrowed("decode_greedy"),
                kernels,
                schedule: 1,
                revision: 1,
                copy_budget: 0,
                shape: BatchShape::step(
                    "decode_greedy",
                    crate::batch::StepMode::DECODE_GREEDY,
                    1,
                    1,
                ),
                requests: Vec::new(),
                columns: Columns::default(),
                media: Vec::new(),
                new_slots: Vec::new(),
            };

            let groups: Vec<Arc<HostGroup>> = HostGroup::local(4)
                .unwrap()
                .into_iter()
                .map(Arc::new)
                .collect();
            let channels: Vec<_> = (0..4)
                .map(|_| crossbeam_channel::unbounded::<ScheduleOutput>())
                .collect();
            let senders: Arc<Vec<_>> =
                Arc::new(channels.iter().map(|(tx, _)| tx.clone()).collect());
            let mut receivers: Vec<Option<_>> =
                channels.into_iter().map(|(_, rx)| Some(rx)).collect();
            let post_barrier_wakes: Arc<Vec<AtomicUsize>> =
                Arc::new((0..4).map(|_| AtomicUsize::new(0)).collect());

            // Pre-barrier real step counts per rank: `[2, 1, 1, 0]` (rank 3 enters the barrier
            // immediately while ranks 0..2 still have pre-barrier batches).
            let pre_batches: [Vec<u32>; 4] = [vec![12, 8], vec![15], vec![6], vec![]];
            let post_gate = Arc::new(std::sync::Barrier::new(4));

            let (drained_by_rank, post_agreed): (Vec<Vec<Agreed>>, Vec<Agreed>) =
                std::thread::scope(|scope| {
                    let mut handles = Vec::with_capacity(4);
                    for (rank, group) in groups.into_iter().enumerate() {
                        let hook_group = Arc::clone(&group);
                        let senders = Arc::clone(&senders);
                        let post_wakes = Arc::clone(&post_barrier_wakes);
                        let hook: JoinHook = Arc::new(move |batch| {
                            let round = batch.id.0;
                            for peer in 0..4 {
                                if peer == rank || !hook_group.claim_peer_join(peer, round) {
                                    continue;
                                }
                                if round >= 3 {
                                    post_wakes[peer].fetch_add(1, Ordering::AcqRel);
                                }
                                senders[peer]
                                    .send(batch.clone())
                                    .map_err(|_| Error::State("join channel closed"))?;
                            }
                            Ok(())
                        });
                        let mut member =
                            Member::new(group, make_shape(rank as u32, 4), hook, 2).unwrap();
                        let rx = receivers[rank].take().unwrap();
                        let batches = pre_batches[rank].clone();
                        let post_gate = Arc::clone(&post_gate);
                        handles.push(scope.spawn(move || {
                            for (i, tokens) in batches.into_iter().enumerate() {
                                let step = make_step(100 + i as u64, rank as u8, 7);
                                let agreed = member.enter(tokens, 1, false, 1, &step).unwrap();
                                assert_eq!(agreed.kernels, 7);
                            }

                            // Drain remaining pre-barrier rounds via `agree_barrier`.
                            let mut drained = Vec::new();
                            while let Some(agreed) = member.agree_barrier().unwrap() {
                                drained.push(agreed);
                            }

                            // Drain any stale pre-barrier `ExpertJoin` messages that arrived while
                            // this member was inside `agree_barrier`; every one must be a no-op.
                            while let Ok(stale) = rx.try_recv() {
                                assert!(
                                    member.join(&stale).unwrap().is_none(),
                                    "stale pre-barrier join {stale:?} must be ignored"
                                );
                            }

                            post_gate.wait();

                            // Post-barrier solo step: ONLY rank 0 has a batch, ranks 1..3 are idle.
                            // `peer_rounds` must still wake ranks 1..3 for round 3!
                            let post = if rank == 0 {
                                let step = make_step(500, 0, 9);
                                member.enter(11, 1, false, 1, &step).unwrap()
                            } else {
                                loop {
                                    let msg = rx.recv().expect("post-barrier expert_join wakeup");
                                    if let Some(agreed) = member.join(&msg).unwrap() {
                                        break agreed;
                                    }
                                }
                            };
                            (drained, post)
                        }));
                    }
                    let mut drained = Vec::with_capacity(4);
                    let mut post = Vec::with_capacity(4);
                    for handle in handles {
                        let (d, p) = handle.join().unwrap();
                        drained.push(d);
                        post.push(p);
                    }
                    (drained, post)
                });

            // Rank 0 ran both rounds itself (0 barrier joins); ranks 1 & 2 drained round 1;
            // rank 3 drained both round 0 (capacity=15, kernels=7) and round 1 (capacity=8, kernels=7).
            assert!(drained_by_rank[0].is_empty());
            assert_eq!(
                drained_by_rank[1],
                vec![Agreed {
                    round: 1,
                    capacity: 8,
                    parts: 1,
                    kernels: 7,
                    eager: false,
                    deferred: false,
                }]
            );
            assert_eq!(drained_by_rank[2], drained_by_rank[1]);
            assert_eq!(
                drained_by_rank[3],
                vec![
                    Agreed {
                        round: 0,
                        capacity: 15,
                        parts: 1,
                        kernels: 7,
                        eager: false,
                        deferred: false,
                    },
                    Agreed {
                        round: 1,
                        capacity: 8,
                        parts: 1,
                        kernels: 7,
                        eager: false,
                        deferred: false,
                    },
                ]
            );

            // Round 2 was the zero-capacity quiesce barrier, so the post-barrier step agrees at
            // round 3 with capacity 11 and kernels 9 across all 4 ranks, waking idle ranks 1..3.
            let expected_post = Agreed {
                round: 3,
                capacity: 11,
                parts: 1,
                kernels: 9,
                eager: false,
                deferred: false,
            };
            for agreed in &post_agreed {
                assert_eq!(*agreed, expected_post);
            }
            for peer in 1..4 {
                assert_eq!(
                    post_barrier_wakes[peer].load(Ordering::Acquire),
                    1,
                    "idle peer {peer} must receive post-barrier expert_join for round 3"
                );
            }
        }

        /// Compatible phases (`"prefill"` + `"verify"`) with the same exchange signature agree in
        /// the same round and propagate `eager`, while heterogeneous exchange signatures
        /// deterministically elect the minimum signature and defer the non-winner without faulting.
        #[test]
        fn union_agreement_allows_compatible_phases_and_defers_mismatched_signatures() {
            let groups: Vec<Arc<HostGroup>> = HostGroup::local(2)
                .unwrap()
                .into_iter()
                .map(Arc::new)
                .collect();
            let hook: JoinHook = Arc::new(|_| Ok(()));
            let shape_of = |rank: u32| TransportShape {
                ranks: 2,
                rank,
                attention_ranks: 0,
                device: 0,
                max_tokens: 64,
                hidden: 128,
                dtype: tensor::DType::BF16,
                top: 2,
                experts: 4,
                multiprocessors: 1,
            };
            let make_step = |function: &'static str| ScheduleOutput {
                id: BatchId(0),
                group: storage::runtime::GroupId(0),
                function: std::borrow::Cow::Borrowed(function),
                kernels: 3,
                schedule: 1,
                revision: 1,
                copy_budget: 0,
                shape: BatchShape::step(function, crate::batch::StepMode::DECODE_GREEDY, 1, 1),
                requests: Vec::new(),
                columns: Columns::default(),
                media: Vec::new(),
                new_slots: Vec::new(),
            };

            const SIG_SHARED_MOE: u64 = (80 << 1) | 1;
            const SIG_OTHER_BLOCK: u64 = (120 << 1) | 1;

            std::thread::scope(|scope| {
                let mut m0 =
                    Member::new(Arc::clone(&groups[0]), shape_of(0), Arc::clone(&hook), 16)
                        .unwrap();
                let mut m1 = Member::new(Arc::clone(&groups[1]), shape_of(1), hook, 16).unwrap();

                let h0 = scope.spawn(move || {
                    // Round 0: `"prefill"` (eager=true) + `"verify"` (eager=false) with the same
                    // exchange signature proceed together with eager propagated to both ranks.
                    let prefill = make_step("prefill");
                    let a0 = m0.enter(8, 1, true, SIG_SHARED_MOE, &prefill).unwrap();
                    assert!(!a0.deferred);
                    assert!(a0.eager);
                    assert_eq!(a0.capacity, 12);

                    // Round 1: heterogeneous exchange signatures: smaller signature wins round 1,
                    // larger signature is deferred cleanly without faulting.
                    let win = m0.enter(6, 1, false, SIG_SHARED_MOE, &prefill).unwrap();
                    assert!(!win.deferred);
                    assert_eq!(win.round, 1);
                    assert_eq!(win.capacity, 6);

                    // Round 2: rank 0 joins rank 1's re-entered deferred batch.
                    let join = ScheduleOutput {
                        id: BatchId(2),
                        shape: BatchShape::expert_join_as("block_b"),
                        ..make_step("block_b")
                    };
                    let joined = m0.join(&join).unwrap().expect("round 2 join");
                    assert!(!joined.deferred);
                    assert_eq!(joined.round, 2);
                    assert_eq!(joined.capacity, 10);
                });
                let h1 = scope.spawn(move || {
                    let verify = make_step("verify");
                    let a1 = m1.enter(12, 1, false, SIG_SHARED_MOE, &verify).unwrap();
                    assert!(!a1.deferred);
                    assert!(a1.eager);
                    assert_eq!(a1.capacity, 12);

                    let block_b = make_step("block_b");
                    let deferred = m1.enter(10, 1, false, SIG_OTHER_BLOCK, &block_b).unwrap();
                    assert!(deferred.deferred);
                    assert_eq!(deferred.round, 1);
                    assert_eq!(deferred.capacity, 6);

                    // Re-enter immediately on round 2 and win without livelock.
                    let resumed = m1.enter(10, 1, false, SIG_OTHER_BLOCK, &block_b).unwrap();
                    assert!(!resumed.deferred);
                    assert_eq!(resumed.round, 2);
                    assert_eq!(resumed.capacity, 10);
                });
                h0.join().unwrap();
                h1.join().unwrap();
            });
        }

        /// When a model's profile runs never loaded an `expert_exchange` module (e.g. symmetric
        /// NVSHMEM/NVSwitch collectives only), `Member` marks its transport `Unused` cleanly
        /// without failing, preserves `transport() == None` and `regions().exchange(capacity)`,
        /// refuses a duplicate initialization, and releases cleanly.
        #[test]
        fn member_skips_unloaded_expert_exchange_module_cleanly() {
            let group = Arc::new(HostGroup::local(1).unwrap().pop().unwrap());
            let hook: JoinHook = Arc::new(|_| Ok(()));
            let shape = TransportShape {
                ranks: 1,
                rank: 0,
                attention_ranks: 0,
                device: 0,
                max_tokens: 64,
                hidden: 128,
                dtype: tensor::DType::BF16,
                top: 2,
                experts: 4,
                multiprocessors: 1,
            };
            let sources = ops::compute::Sources::of([
                ("custom-exchange", "exchange/alltoall/build.py", "pass"),
                ("custom-exchange", "exchange/alltoall/exchange.cu", ""),
            ]);
            let kernels = Generation::new(1)
                .with_sources(Arc::new(sources))
                .with_build(Arc::new(builder::Build::new(
                    "test",
                    "sm_100a",
                    "NVIDIA GB200",
                )));

            let mut member = Member::new(group, shape, hook, 16).unwrap();
            assert!(member.transport().is_none());
            assert!(
                member
                    .resolve_transport_module(&kernels)
                    .expect("unloaded expert_exchange module must resolve to Ok(None)")
                    .is_none()
            );
            assert!(matches!(member.transport, MemberTransport::Unused));
            assert!(member.transport().is_none());
            assert!(
                matches!(
                    member.resolve_transport_module(&kernels),
                    Err(Error::State(_))
                ),
                "re-initializing an already-resolved Member must fail with Error::State"
            );
            let exchange = member.regions().exchange(32).unwrap();
            assert_eq!(exchange.step_rows, 32);
            platform::background::run(platform::Admission::Immediate, move |background| {
                member.release(background).unwrap();
            });
        }
    }
}

pub(crate) mod parts {
    //! A step cut into microbatches: the model's step computed once a part of the bucket's rows, the
    //! parts interleaved so that one part's collectives run while another part computes.
    //!
    //! A bucket states how many parts its steps are cut into (`Bucket::microbatches`, the runner's
    //! answer). Only a bucket whose rows lie at one stride is cut: a progress bucket's, whose row `r`
    //! holds tokens `r · span .. (r + 1) · span` (`ops::ForwardBatch::span`). Its rows are
    //! cut into consecutive runs ([`split`]), each part's batch is a view of the step's
    //! (`ops::ForwardBatch::part`, `Sampling::part`, each appended context's table rows and slots), and the
    //! parts' outputs are joined back in row order, so the forward around the model's step (the
    //! inputs `prepare_inputs` computes before it, the commit after it) reads and writes the step's
    //! whole rows as an uncut step does. `ops::microbatch::interleave` orders the parts' device work.
    //!
    //! A join, the forward of one row that holds no token, is computed once a part: its exchanges
    //! meet those of every part the other members of the union cut their step into.

    use std::ops::Range;

    use ops::{ExpertExchange, ForwardBatch};
    use tensor::Tensor;

    use super::super::ModelRunner;
    use crate::error::{Error, Result};
    use crate::package::{Proposed, StepOutput};
    use crate::runner::model::Sampling;
    use crate::storage::pool::{Blocks, View};

    /// The rows of each of `parts` parts of a step of `rows` rows: consecutive runs in row order, each
    /// row in exactly one, the first `rows % parts` of them one row longer than the others.
    ///
    /// # Errors
    ///
    /// [`Error::Invalid`] for no part, or more parts than rows.
    pub(crate) fn split(rows: u32, parts: u32) -> Result<Vec<Range<u32>>> {
        if parts == 0 || parts > rows {
            return Err(Error::Invalid(format!(
                "a step of {rows} rows cut into {parts} parts of at least one row each"
            )));
        }

        let (base, longer) = (rows / parts, rows % parts);
        let mut start = 0;
        Ok((0..parts)
            .map(|part| {
                let length = base + u32::from(part < longer);
                let range = start..start + length;
                start += length;
                range
            })
            .collect())
    }

    /// What one step of the model computes over: its batch, the tensors its call is lent (the input
    /// ids, the logits rows and the sampling parameters), its appended contexts, its overwritten
    /// state, its exchange and its sampling record.
    pub(crate) struct Step<'a> {
        pub(in crate::runner::step) function: &'a str,
        pub(in crate::runner::step) batch: &'a ForwardBatch,
        pub(in crate::runner::step) inputs: (&'a Tensor, &'a Tensor, &'a Tensor),
        pub(in crate::runner::step) pages: &'a [Blocks],
        /// The arena's view the overwritten contexts' page columns address.
        pub(in crate::runner::step) state: Option<&'a View>,
        pub(in crate::runner::step) exchange: Option<&'a ExpertExchange>,
        pub(in crate::runner::step) record: &'a Sampling,
    }

    impl ModelRunner {
        /// Computes the model's step of `step` in `parts` parts (module documentation), or whole for
        /// one; `joins` states a join's forward, which every part computes whole.
        ///
        /// # Errors
        ///
        /// [`Error::Invalid`] for a batch that is not laid out at one stride or has fewer rows than
        /// parts; what the model, a part's views or the parts' order refuse.
        pub(in crate::runner::step) fn step_model(
            &self,
            step: &Step<'_>,
            parts: u32,
            joins: bool,
        ) -> Result<StepOutput> {
            if parts <= 1 {
                return self.step_part(step);
            }

            // A join holds no token: each part is the whole forward, whose exchanges send nothing of
            // this member's and serve the rows the others route to it.
            if joins {
                let mut outputs =
                    ops::microbatch::interleave(parts as usize, |_| self.step_part(step))?;
                return outputs
                    .pop()
                    .ok_or_else(|| Error::Invariant("a join of no parts".into()));
            }

            let batch = step.batch;
            let span = batch.span();
            if span == 0 {
                return Err(Error::Invalid(format!(
                    "a step of `{}` whose rows lie at no one stride, cut into {parts} parts",
                    step.function
                )));
            }
            let rows = split(batch.rows() as u32, parts)?;

            // A strided step samples each token of its rows, a step of stride one each row.
            let (ids, logits_rows, sampling) = step.inputs;
            let per_token = logits_rows.elem_count() == batch.tokens();

            let outputs = ops::microbatch::interleave(rows.len(), |index| {
                let rows = rows[index].start as usize..rows[index].end as usize;
                let tokens = rows.start * span..rows.end * span;
                let sampled = match per_token {
                    true => tokens.clone(),
                    false => rows.clone(),
                };

                let part = batch.part(rows.clone())?;
                let ids = ids.narrow(0, tokens.start, tokens.len())?;
                let sampling = sampling.narrow(0, sampled.start, sampled.len())?;
                let record = step.record.part(sampled)?;
                let pages = step
                    .pages
                    .iter()
                    .map(|group| -> Result<Blocks> {
                        Ok(group.part(rows.clone(), tokens.clone())?)
                    })
                    .collect::<Result<Vec<_>>>()?;

                self.step_part(&Step {
                    function: step.function,
                    batch: &part,
                    inputs: (&ids, &part.logits_rows, &sampling),
                    pages: &pages,
                    state: step.state,
                    exchange: step.exchange,
                    record: &record,
                })
            })?;
            joined(outputs)
        }

        /// The model's step of `step`, whole.
        fn step_part(&self, step: &Step<'_>) -> Result<StepOutput> {
            Ok(self.active.model.step(
                step.function,
                step.batch,
                step.inputs,
                (step.pages, step.state, step.exchange),
                Some(step.record),
            )?)
        }
    }

    /// The parts' outputs joined in row order: what the uncut step returns. An output the parts do
    /// not all return (a strided step's commit flags, a proposal) is returned when every part
    /// returns it.
    fn joined(parts: Vec<StepOutput>) -> Result<StepOutput> {
        let tokens = cat(parts.iter().map(|part| Some(&part.tokens)))?;
        let hidden = cat(parts.iter().map(|part| Some(&part.hidden)))?;
        let commit = cat(parts.iter().map(|part| part.commit.as_ref()))?;
        let proposed = cat(parts
            .iter()
            .map(|part| part.propose.as_ref().map(|proposed| &proposed.tokens)))?;
        let parents = cat(parts
            .iter()
            .map(|part| part.propose.as_ref().map(|proposed| &proposed.parents)))?;
        let distributions = cat(parts.iter().map(|part| {
            part.propose
                .as_ref()
                .and_then(|proposed| proposed.distributions.as_ref())
        }))?;

        Ok(StepOutput {
            tokens: tokens.ok_or_else(|| Error::Invariant("a step of no parts".into()))?,
            commit,
            propose: proposed.zip(parents).map(|(tokens, parents)| Proposed {
                tokens,
                parents,
                distributions,
            }),
            hidden: hidden.ok_or_else(|| Error::Invariant("a step of no parts".into()))?,
        })
    }

    /// The parts' tensors joined along their rows, or `None` when a part has none.
    fn cat<'a>(parts: impl Iterator<Item = Option<&'a Tensor>>) -> Result<Option<Tensor>> {
        let Some(tensors) = parts.collect::<Option<Vec<&Tensor>>>() else {
            return Ok(None);
        };
        if tensors.is_empty() {
            return Ok(None);
        }

        Ok(Some(Tensor::cat(&tensors, 0)?))
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        /// Every row in exactly one part, the parts in row order, each of at least one row.
        fn assert_covers(rows: u32, parts: &[Range<u32>]) {
            let mut next = 0;
            for part in parts {
                assert_eq!(part.start, next, "{parts:?} of {rows} rows");
                assert!(!part.is_empty(), "{parts:?} of {rows} rows");
                next = part.end;
            }
            assert_eq!(next, rows, "{parts:?} of {rows} rows");
        }

        #[test]
        fn a_step_is_cut_into_consecutive_parts_that_hold_each_row_once() {
            for rows in 1..=130 {
                for parts in 1..=rows.min(5) {
                    let cut = split(rows, parts).unwrap();

                    assert_eq!(cut.len(), parts as usize);
                    assert_covers(rows, &cut);
                    // The parts differ by one row at most, the longer ones first.
                    let lengths: Vec<u32> = cut.iter().map(|part| part.len() as u32).collect();
                    assert!(
                        lengths.windows(2).all(|pair| pair[0] >= pair[1]),
                        "{lengths:?}"
                    );
                    assert!(lengths[0] - lengths[lengths.len() - 1] <= 1, "{lengths:?}");
                }
            }
        }

        #[test]
        fn a_decode_of_even_rows_is_cut_in_halves() {
            assert_eq!(split(64, 2).unwrap(), vec![0..32, 32..64]);
            assert_eq!(split(33, 2).unwrap(), vec![0..17, 17..33]);
        }

        #[test]
        fn a_step_is_not_cut_into_more_parts_than_rows_or_none() {
            assert!(split(1, 2).is_err());
            assert!(split(8, 0).is_err());
        }
    }
}

pub(crate) mod wiring {
    //! A causal runner over the rank's arena: the pages of every context a request keeps.
    //!
    //! The arena belongs to the rank ([`KvStorage`]). This module is the one place its tensors
    //! and its per-batch work are joined to a runner, so an engine states neither the tensors a
    //! forward is lent nor the order of a batch's page work:
    //!
    //! - [`ModelRunner::over`] builds a runner from the arena: each appended context's page tables,
    //!   per-page state and workspace, and what a model that keeps a recurrent state is lent
    //!   ([`State`]);
    //! - [`page_work`] builds the hook that issues a batch's page work on the runner's stream, in
    //!   the order the arena module documents.
    //!
    //! Both work over an arena that holds no device (`KvStorage::meta`): the runner then
    //! computes over meta tensors, and the hook keeps the arena's host tables and issues nothing.

    use std::sync::{Arc, Mutex};

    use platform::Stream;
    use platform::private::PrivateReservation;
    use storage::runtime::Page;
    use tensor::{DType, Tensor};

    use super::super::{ModelRunner, PageWork, PageWorkHook, State, StepConfig};
    use crate::batch::ScheduleOutput;
    use crate::error::{Error, Result};
    use crate::runner::graphs::Graphs;
    use crate::storage::allocation::Storage;
    use crate::storage::pool::PageTable;
    use crate::storage::pool::{KvStorage, ShapePages};
    use service::lock;

    /// The I64 constants a captured forward reads at fixed addresses, each `(values, shape)`, laid
    /// one after another in one storage on the device of `device`'s stream, which the returned
    /// storage holds and the stream has written when this returns: background work, which stages
    /// the copy through page-locked memory it may allocate (`device`'s capability). Meta tensors
    /// of their shapes for a runner that holds no device (`device` is `None`). The runner is built with no execution context installed, so the storage is
    /// the runner's own rather than the context's.
    ///
    /// # Errors
    ///
    /// The device's refusal of the storage or of the copy.
    fn constants(
        device: Option<(&platform::Background, &Stream)>,
        values: &[(&[i64], &[usize])],
    ) -> Result<(Vec<Tensor>, Option<Arc<Storage>>)> {
        let Some((background, stream)) = device else {
            let tensors = values
                .iter()
                .map(|(_, shape)| ops::meta_tensor(shape.to_vec(), DType::I64))
                .collect::<ops::Result<_>>()?;
            return Ok((tensors, None));
        };

        let all: Vec<i64> = values
            .iter()
            .flat_map(|(values, _)| values.iter().copied())
            .collect();
        let storage = Storage::linear(background, stream.device(), (all.len() * 8).max(8))?;
        let bytes: &[u8] = bytemuck::cast_slice(&all);
        let to = storage.lease().slice(0, bytes.len() as u64)?;
        platform::copy_from_host(background, &to, bytes, stream)?.wait()?;

        let mut offset = 0;
        let mut tensors = Vec::with_capacity(values.len());
        for (values, shape) in values {
            // SAFETY: the range lies in the storage, which the runner's state keeps.
            tensors.push(unsafe { storage.external(offset, shape.to_vec(), DType::I64) }?);
            offset += values.len() * 8;
        }
        Ok((tensors, Some(storage)))
    }

    impl ModelRunner {
        /// A runner of `model` under `config` over the rank's `cache`: background work of the
        /// rank's load (`background`), which writes the runner's constants to the device.
        ///
        /// The runner is lent every appended context of the arena in class order, with its page
        /// tables, and for a model that keeps a recurrent state the arena's view, the state table and
        /// the spare pages of the request slots' state rings; `graphs` and `stream` are as
        /// [`ModelRunner::new`] takes them.
        ///
        /// The owners outlive the runner, and their memory is written only on `stream`.
        ///
        /// # Errors
        ///
        /// As [`ModelRunner::new`]: an arena of other request slots or pages than the config's, or
        /// of fewer step pages than the config's buckets need.
        pub(crate) fn over(
            background: &platform::Background,
            model: Arc<crate::package::PackageModel>,
            config: StepConfig,
            graphs: Graphs,
            stream: Option<Stream>,
            cache: &KvStorage,
        ) -> Result<Self> {
            if cache.slots() != config.slots {
                return Err(Error::Invalid(format!(
                    "a runner of {} request slots over an arena of {}",
                    config.slots,
                    cache.slots()
                )));
            }

            let layout = Arc::clone(cache.layout());
            let mut contexts = Vec::new();
            for (class, _) in layout.appended() {
                contexts.push(cache.blocks(class)?);
            }
            let state = state(
                cache,
                &config,
                stream.as_ref().map(|stream| (background, stream)),
                None,
            )?;

            let runner = Self::new(
                background,
                model,
                config,
                graphs,
                stream,
                (contexts, state, cache.extent()),
            )?;
            Ok(runner)
        }

        /// A runner of `model` under `config` over the shared rank `cache`, wiring both the arena's
        /// lent views and its per-batch page-work hook on `stream`.
        pub(crate) fn over_cache(
            background: &platform::Background,
            model: Arc<crate::package::PackageModel>,
            config: StepConfig,
            graphs: Graphs,
            stream: Option<Stream>,
            cache: &Arc<Mutex<KvStorage>>,
        ) -> Result<Self> {
            let mut runner = {
                let cache = lock(cache);
                Self::over(background, model, config, graphs, stream.clone(), &cache)?
            };
            runner.page_work = Some(page_work(Arc::clone(cache), stream));
            runner.arena = Some(Arc::clone(cache));
            Ok(runner)
        }

        /// What a shape of the runner under `config` addresses a recurrent state through: the
        /// arena's step pages when they hold what its steps step through (`ModelRunner::step_counts`),
        /// or step pages of its own past them (`KvStorage::shape_pages`), mapped on the device
        /// when `device`, and laid out alone for a shape measured over meta tensors; background
        /// work (`background`), which takes the pages from the arena. `None` for a model that keeps
        /// no recurrent state.
        ///
        /// Step pages mapped on the device take `reserved`, the storage booked for them on the
        /// device before the runner's worker was held for the preparation
        /// ([`crate::runner::Measure::pages`] states its bytes): this call runs at a batch
        /// boundary, where a raise of the device's quota would wait for memory the held rank
        /// cannot give back. A shape that steps through the arena's pages gives `reserved` back.
        ///
        /// A runner built over an arena it does not share ([`ModelRunner::over`]) has no arena to take
        /// pages from: its shapes step through what it was lent.
        ///
        /// # Errors
        ///
        /// The arena's refusal of step pages past its own (no spare segment free, or pages mapped
        /// with no storage reserved for them), the device's refusal of the constants; for a runner
        /// over an arena it does not share, a shape that steps through more than it was lent.
        pub(in crate::runner::step) fn shape_state(
            &self,
            background: &platform::Background,
            config: &StepConfig,
            device: bool,
            reserved: Option<PrivateReservation>,
        ) -> Result<Option<State>> {
            let on_device = match device {
                true => self.stream.as_ref().map(|stream| (background, stream)),
                false => None,
            };
            let Some(arena) = &self.arena else {
                let needed = Self::step_counts(config, true);
                return match &self.active.state {
                    Some(state) if !state.holds(needed) => Err(Error::Unsupported(format!(
                        "a shape whose state rings take {} spare pages of a field, over a runner lent \
                         fewer step pages and no arena to take more from",
                        needed.pages
                    ))),
                    state => Ok(state.clone()),
                };
            };

            let cache = lock(arena);
            let needed = Self::step_counts(config, true);
            let laid = cache.step_counts();
            let pages = match cache.state_table()?.is_some() && needed.pages > laid.pages {
                true => Some(cache.shape_pages(background, needed, device, reserved)?),
                false => None,
            };
            state(&cache, config, on_device, pages)
        }
    }

    /// What `cache` lends a runner of `config` of a model that keeps a recurrent state ([`State`]),
    /// its constants written on `stream` ([`constants`]); `None` for a model of no overwritten
    /// context. The spare pages are `pages`, step pages a shape holds of its own past the arena's,
    /// which the state then holds and addresses through their view, or the arena's for `None`.
    ///
    /// # Errors
    ///
    /// Step pages of fewer spare pages than the request slots' state rings take.
    pub(in crate::runner::step) fn state(
        cache: &KvStorage,
        config: &StepConfig,
        device: Option<(&platform::Background, &Stream)>,
        pages: Option<ShapePages>,
    ) -> Result<Option<State>> {
        let Some((table, aligns)) = cache.state_table()? else {
            return Ok(None);
        };
        let layout = cache.layout();
        let fields = layout.fields.len();
        let counts = ModelRunner::step_counts(config, true);

        let bytes: Vec<i64> = layout.fields.iter().map(|page| page.bytes as i64).collect();
        let page = layout
            .fields
            .iter()
            .map(|page| page.bytes)
            .max()
            .unwrap_or(0);
        // The mapped step pages the spare pages lie in: the shape's spare segment's, or the arena's.
        let steps = match &pages {
            Some(pages) => pages.steps(),
            None => cache.steps(),
        };
        // Each request slot's spare pages, `[fields, slots, ring − 1]`: slot `s`'s spare `i` of field
        // `f` the field's page `s · (ring − 1) + i` of the step pages.
        let ring = ModelRunner::ring(config);
        let spares = match counts.pages {
            0 => None,
            count => {
                let held = match &pages {
                    Some(pages) => pages.spares(count),
                    None => cache.spares(count),
                };
                let held = held.ok_or_else(|| {
                    Error::Invalid(format!(
                        "the step pages keep fewer than the {count} spare pages of a field the \
                         request slots' state rings take"
                    ))
                })?;
                check_spares(&held, &bytes, steps)?;
                Some(held)
            }
        };

        // The constants in one storage: the page bytes, then the spare pages.
        let field_shape = [fields];
        let spare_shape = [fields, config.slots as usize, ring as usize - 1];
        let mut stated: Vec<(&[i64], &[usize])> = vec![(&bytes, &field_shape)];
        if let Some(spares) = &spares {
            stated.push((spares, &spare_shape));
        }
        let (mut tensors, storage) = constants(device, &stated)?;
        let mut tensors = tensors.drain(..);
        let mut next = || {
            tensors
                .next()
                .ok_or(Error::Invariant("a constant of the state".into()))
        };

        let bytes = next()?;
        let spares = spares.map(|_| next()).transpose()?;
        Ok(Some(State {
            arena: pages
                .as_ref()
                .map_or_else(|| cache.view(), ShapePages::view),
            table,
            aligns,
            bytes,
            page,
            spares,
            steps,
            constants: storage,
            pages,
        }))
    }

    /// Checks that every spare page of `pages`, `[fields, spares]` byte offsets, lies whole inside
    /// the mapped step pages `steps` (first byte, end), each field's page of `bytes[f]` bytes: the
    /// host never lends a spare page the device would refuse (`hlse::progress::PrepareArgs::
    /// spares`).
    ///
    /// # Errors
    ///
    /// [`Error::Invariant`] naming the first page outside them.
    fn check_spares(pages: &[i64], bytes: &[i64], (first, end): (u64, u64)) -> Result<()> {
        let spares = pages.len().checked_div(bytes.len()).unwrap_or(0);
        for (index, page) in pages.iter().enumerate() {
            let span = bytes[index / spares.max(1)];
            let inside = u64::try_from(*page).is_ok_and(|page| {
                page >= first
                    && page
                        .checked_add(span as u64)
                        .is_some_and(|last| last <= end)
            });
            if !inside {
                return Err(Error::Invariant(format!(
                    "spare page {index} at byte {page} of {span} bytes lies outside the mapped step \
                     pages [{first}, {end})"
                )));
            }
        }
        Ok(())
    }

    impl State {
        /// Whether the state's spare pages hold what steps of `counts` step through: the spares of
        /// every request slot's state ring.
        fn holds(&self, counts: crate::storage::pool::StepCounts) -> bool {
            // `[fields, slots, ring − 1]`: the pages of a field are the last two extents.
            let pages = self
                .spares
                .as_ref()
                .map_or(0, |spares| spares.dims()[1..].iter().product::<usize>());
            counts.pages as usize <= pages
        }

        /// The device bytes the state holds beside the arena's: its constants, and the step pages it
        /// holds of its own.
        pub(in crate::runner::step) fn bytes(&self) -> u64 {
            let constants: usize = [Some(&self.bytes), self.spares.as_ref()]
                .into_iter()
                .flatten()
                .map(|tensor| tensor.dims().iter().product::<usize>() * 8)
                .sum();
            constants as u64 + self.pages()
        }

        /// The bytes of storage the step pages the state holds of its own take
        /// (`ShapePages::bytes`); zero for a state that steps through the arena's.
        pub(in crate::runner::step) fn pages(&self) -> u64 {
            self.pages.as_ref().map_or(0, ShapePages::bytes)
        }
    }

    /// The hook that issues a batch's page work for a runner over `cache`
    /// ([`PageWorkHook`]), on `stream`, the runner's; `None` for an arena that holds
    /// no device, whose work is checked, kept in the arena's host tables and not issued.
    ///
    /// - [`PageWork::Tables`]: the arena applies the tables' changes: the per-page state of the pages
    ///   placed since is reset and the table rows that changed are written.
    /// - [`PageWork::Moves`]: the arena copies each moved page to its new place, and the wait on the
    ///   event behind the copies is handed back: the moves' completion, which the worker's end of
    ///   the carrying batch waits for.
    /// - [`PageWork::Copies`]: the arena issues the copies of the pages the batch takes, and their
    ///   pending work (leases and the points behind them) is joined into the batch's.
    /// - [`PageWork::BeforeReplay`]: the batch's state restores are resolved through the tables
    ///   ([`state_copies`]), each a checkpoint's pages and the live pages of the request that
    ///   continues from it, and issued, ahead of the forward that reads the live pages.
    /// - [`PageWork::Holds`]: the flag is set when the region is the arena's
    ///   (`KvStorage::holds`).
    pub(crate) fn page_work(
        cache_arc: Arc<Mutex<KvStorage>>,
        stream: Option<Stream>,
    ) -> PageWorkHook {
        Box::new(move |work: PageWork<'_>| {
            match work {
                PageWork::Copies(copies, copied, deferred) => {
                    return KvStorage::plan_block_copies(
                        &cache_arc,
                        copies,
                        stream.as_ref(),
                        copied,
                        deferred,
                    );
                }
                PageWork::Tables(tables) => {
                    return KvStorage::sync_tables_locked(&cache_arc, tables, stream.as_ref());
                }
                work => {
                    let mut cache = lock(&cache_arc);

                    match work {
                        PageWork::Tables(_) | PageWork::Copies(..) => {
                            unreachable!("handled above without holding cache lock across CUDA ops")
                        }
                        PageWork::Moves(moves, completion) => {
                            *completion = cache.move_pages(moves, stream.as_ref())?;
                        }
                        PageWork::BeforeReplay(batch, tables) => {
                            let restores = state_copies(&cache, batch, tables)?;
                            if !restores.is_empty() {
                                cache.copy_states(&restores, stream.as_ref())?;
                            }
                            cache.trace_forward_pages(batch, tables, stream.as_ref())?;
                        }
                        PageWork::Holds(region, held) => held.set(cache.holds(region)),
                        PageWork::AliasMove(from, to, out) => {
                            let alias = cache.is_alias_move(&from, &to);
                            let zero_copy = alias && cache.is_zero_copy_alias_move(&from, &to);
                            out.set((alias, zero_copy));
                        }
                        PageWork::DiagnoseNumericalFault(background, tables, ctx) => {
                            cache.diagnose_numerical_fault(
                                background,
                                tables,
                                ctx,
                                stream.as_ref(),
                            );
                        }
                    }
                }
            }
            Ok(())
        })
    }

    /// The state restores of `batch` resolved through `tables`: each the pages of the checkpoint at
    /// the table position its copy names in the request slot's table of each overwritten class, and
    /// the pages of the slot's live block, at position 0, which the restore writes before the forward
    /// reads it.
    ///
    /// # Errors
    ///
    /// [`Error::Invalid`] for a batch that restores state over an arena of no overwritten class, a
    /// checkpoint whose position holds no entry, or live pages that are missing or that a batch may
    /// not write: the batch is refused before anything of it is launched.
    pub(crate) fn state_copies(
        cache: &KvStorage,
        batch: &ScheduleOutput,
        tables: &PageTable,
    ) -> Result<Vec<(Vec<Page>, Vec<Page>)>> {
        let copies = &batch.columns.state_copies;
        if copies.is_empty() {
            return Ok(Vec::new());
        }

        let layout = cache.layout();
        let classes: Vec<u8> = layout.overwritten().map(|(class, _)| class).collect();
        if classes.is_empty() {
            return Err(Error::Invalid(format!(
                "batch {} restores recurrent state, and the arena keeps no overwritten context",
                batch.id.0
            )));
        }

        let mut resolved = Vec::with_capacity(copies.len() * classes.len());
        for copy in copies {
            for &class in &classes {
                let from = tables.own(copy.slot, class, copy.position).ok_or_else(|| {
                    Error::Invalid(format!(
                        "batch {} restores the state of slot {} from position {} of class {class}, \
                         which holds no entry",
                        batch.id.0, copy.slot, copy.position
                    ))
                })?;
                let live = tables
                    .own(copy.slot, class, 0)
                    .filter(|_| tables.writable(copy.slot, class, 0));
                let Some(to) = live else {
                    return Err(Error::Invalid(format!(
                        "batch {} restores the state of slot {}, which holds no writable live page of \
                         class {class}",
                        batch.id.0, copy.slot
                    )));
                };
                resolved.push((from.to_vec(), to.to_vec()));
            }
        }
        Ok(resolved)
    }

    #[cfg(test)]
    mod tests {
        use super::check_spares;

        /// A spare page is lent only whole inside the mapped step pages: one that starts before
        /// them, ends past them, or lies in a spare segment past them is refused.
        #[test]
        fn a_spare_page_outside_the_mapped_step_pages_is_refused() {
            // Two fields of 512 and 1024 bytes, two spares each, step pages at [8192, 12288).
            let bytes = [512, 1024];
            let steps = (8192, 12288);
            assert!(check_spares(&[8192, 8704, 10240, 11264], &bytes, steps).is_ok());

            for pages in [
                [8192, 8704, 10240, 11265],
                [7680, 8704, 10240, 11264],
                [8192, 8704, 10240, 12288 + (150 << 30)],
                [8192, -1, 10240, 11264],
            ] {
                assert!(check_spares(&pages, &bytes, steps).is_err(), "{pages:?}");
            }
        }
    }
}

pub(crate) use experts::{
    Agreed, JoinHook, Member, Regions, asked_parts, explicit_union_buckets, union_buckets,
};
pub(crate) use parts::Step;
#[cfg(test)]
pub(crate) use wiring::page_work;
