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
//! transport laid out as the tensors of an `nn::ExpertExchange`, which the forward's dispatches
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

use crate::batch::{Batch, BatchId, Columns, Shape as BatchShape};
use nn::ExpertExchange;
use ops::Generation;
use ops::moe::ExchangeTransport;
use ops::moe::exchange::{Transport, TransportShape};
use platform::Stream;
use tensor::Tensor;

use crate::error::{Error, Result};
use crate::parallel::HostGroup;
use crate::runner::buckets::{Bucket, Buckets};

/// What submits a join batch to the worker of every other member of the union.
pub(crate) type JoinHook = Arc<dyn Fn(Batch) -> Result<()> + Send + Sync>;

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
}

impl Regions {
    /// The exchange of a forward shaped for `step_rows` rows a member.
    ///
    /// # Errors
    ///
    /// What `nn::ExpertExchange::check` refuses: a step of no row, or of more than the
    /// transport holds.
    pub(crate) fn exchange(&self, step_rows: u32) -> Result<ExpertExchange> {
        let [states, ids, weights, combined, live] = self.regions.clone();
        let exchange = ExpertExchange {
            ranks: self.shape.ranks,
            attention: self.shape.attention_ranks,
            rank_rows: self.shape.max_tokens,
            step_rows,
            multiprocessors: self.shape.multiprocessors,
            experts: self.shape.experts,
            states,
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
    /// The rows per rank of the union's middle capture class (`moe_config.beside_rows`,
    /// [`classes`]).
    beside: u32,
    /// The transport, once the members created it.
    transport: Option<Transport>,
    /// What the package reaches the host group through: `link.handle` is the address of
    /// `group`'s value, which the member keeps, and the transport holds `link`'s address, so
    /// the box lives as long as the member.
    link: Box<ops::moe::exchange::HostGroup>,
}

// SAFETY: a member moves once, with its runner, to its device's worker thread and is used
// there alone; the raw addresses it holds are its own boxes and the package's transport.
unsafe impl Send for Member {}

impl Member {
    /// The member of `shape.rank` in the union whose members meet over `group`, before its
    /// transport exists.
    ///
    /// `join` submits a
    /// join batch to the worker of every other member; the batch states the phase the
    /// asking member serves and its group is the hook's to address. `beside` is the rows per
    /// rank of the union's middle capture class ([`classes`]).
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

        // A profile run computes over regions of the transport's extents and no memory.
        let mut regions = Vec::with_capacity(5);
        for (dtype, extents) in shape.regions() {
            let dims: Vec<usize> = extents.iter().map(|&extent| extent as usize).collect();
            regions.push(ops::meta_at(0, dims, dtype)?);
        }

        let link = Box::new(ops::moe::exchange::HostGroup {
            handle: Arc::as_ptr(&group).cast_mut().cast(),
            communicator: std::ptr::null_mut(),
            ranks: i64::from(shape.ranks),
            rank: i64::from(shape.rank),
            device: i64::from(shape.device),
            all_gather,
            barrier,
            error: [0; 512],
        });

        Ok(Self {
            records: vec![0; RECORD * group.size()],
            group,
            shape,
            join,
            round: 0,
            regions: regions.try_into().map_err(|_| {
                Error::Invariant("a transport lays out another number of regions".into())
            })?,
            beside,
            transport: None,
            link,
        })
    }

    /// Creates the transport with the transport module `kernels` loaded, collectively: every member
    /// of the union calls this at the same point of its startup, each on its worker thread,
    /// and the call returns once the members have met. The regions the member lends are the
    /// transport's from then on.
    ///
    /// # Errors
    ///
    /// [`Error::Invalid`] when `kernels` holds no exchange module for the member's shape or
    /// the module refuses; [`Error::State`] for a member that holds a transport.
    pub(crate) fn create_transport(&mut self, kernels: &Generation, stream: &Stream) -> Result<()> {
        if self.transport.is_some() {
            return Err(Error::State("the member holds its transport"));
        }

        let module = Transport::module(kernels, &self.shape)
            .map_err(|error| Error::Invalid(format!("the expert exchange's module: {error}")))?;
        let transport = Transport::create(
            module,
            std::ptr::from_ref(self.link.as_ref()),
            self.shape,
            stream,
        )
        .map_err(|error| Error::Invalid(format!("creating the expert transport: {error}")))?;

        let views = transport
            .views()
            .map_err(|error| Error::Invalid(format!("reading the expert transport: {error}")))?;
        let device = ops::cuda(self.shape.device as usize);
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
            *region = unsafe { ops::external(lease, view.shape().clone(), view.dtype, &device) }?;
        }

        self.transport = Some(transport);
        Ok(())
    }

    /// The most rows one member sends in a step: the capacity of the largest class.
    pub(crate) const fn capacity(&self) -> u32 {
        self.shape.max_tokens
    }

    /// The rows per rank of the union's middle capture class ([`classes`]).
    pub(crate) const fn beside(&self) -> u32 {
        self.beside
    }

    /// Whether the member holds experts alone: every forward of its buckets is the join.
    pub(crate) const fn experts_only(&self) -> bool {
        self.shape.attention_ranks > 0 && self.shape.rank >= self.shape.attention_ranks
    }

    /// Releases the member's transport, collectively: every member of the union calls this at
    /// the same point of its worker's retirement, each on its worker thread, once its runner,
    /// the runner's capture instances and every graph they captured are gone, and the call
    /// returns once the members have met (`Transport::release`). The member's host group and
    /// the package's link to it stay alive until the release returns; a member without a
    /// transport releases nothing.
    ///
    /// # Errors
    ///
    /// [`Error::Invalid`] with the package's refusal; the transport's memory is then left to
    /// the process's exit. A release refused because a lease of the transport's memory is still
    /// held (a graph over its views was not dropped) leaves the member's host group and link to
    /// the process's exit too, since the transport still reaches them; the other members, which
    /// release in the same collective call, then wait for this one.
    pub(crate) fn release(mut self) -> Result<()> {
        // The member's own tensors over the transport's memory hold its leases: they go first,
        // so the transport's release finds none but those of graphs still to be returned.
        for region in &mut self.regions {
            *region = ops::meta_at(0, region.dims().to_vec(), region.dtype())?;
        }
        let Some(transport) = self.transport.take() else {
            return Ok(());
        };
        match transport.release() {
            Ok(()) => Ok(()),
            Err(error @ ops::Error::Platform(platform::Error::Leased { .. })) => {
                // The module still holds the transport, which reaches the member's host group and
                // the package's link to it: they stay with the transport's memory, until the
                // process exits.
                let _kept = std::mem::ManuallyDrop::new(self);
                Err(Error::Invalid(format!(
                    "releasing the expert transport: {error}"
                )))
            }
            Err(error) => Err(Error::Invalid(format!(
                "releasing the expert transport: {error}"
            ))),
        }
    }

    /// The transport's handle, for the context of the member's forwards; `None` before the
    /// transport exists.
    pub(crate) fn transport(&self) -> Option<ExchangeTransport> {
        self.transport.as_ref().map(Transport::handle)
    }

    /// What the member lends its runner's forwards: the transport's regions and the shape of an
    /// exchange over them, as they stand once the transport exists.
    pub(crate) fn regions(&self) -> Regions {
        Regions {
            shape: self.shape,
            regions: self.regions.clone(),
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
    pub(crate) fn enter(&mut self, tokens: u32, parts: u32, step: &Batch) -> Result<Agreed> {
        if tokens == 0 || tokens > self.shape.max_tokens || parts == 0 {
            return Err(Error::Invalid(format!(
                "a step of {tokens} tokens in {parts} parts in a union whose members send at \
                 most {}",
                self.shape.max_tokens
            )));
        }

        (self.join)(Batch {
            id: BatchId(self.round),
            group: step.group,
            function: step.function.clone(),
            kernels: step.kernels,
            schedule: step.schedule,
            revision: step.revision,
            copy_budget: proto::config::DEFAULT_COPY_BUDGET,
            shape: BatchShape::expert_join_as(step.function.clone()),
            requests: Vec::new(),
            columns: Columns::default(),
            media: Vec::new(),
            new_slots: Vec::new(),
        })?;
        self.agree(tokens, parts)
    }

    /// Takes part in the step the join batch `batch` asks for, with no token of this member's
    /// own: the step's capacity and parts, or `None` for a step the member already took part in.
    ///
    /// # Errors
    ///
    /// [`Error::Invariant`] for a step past the union's next one; what the host group fails
    /// with.
    pub(crate) fn join(&mut self, batch: &Batch) -> Result<Option<Agreed>> {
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
        self.agree(0, 0).map(Some)
    }

    /// Writes `capacity`, the agreed rows a member of the step, on `stream`, ahead of the
    /// step's first launch.
    ///
    /// # Errors
    ///
    /// [`Error::State`] before the transport exists; the package's refusal.
    pub(crate) fn write(&mut self, capacity: u32, stream: &Stream) -> Result<()> {
        self.transport
            .as_mut()
            .ok_or(Error::State("an expert step before the transport exists"))?
            .step(capacity, stream)
            .map_err(|error| Error::Invalid(format!("writing the step's capacity: {error}")))
    }

    /// Gathers the members' token counts and asked parts of the next step, and closes it.
    fn agree(&mut self, tokens: u32, parts: u32) -> Result<Agreed> {
        let mut record = [0; RECORD];
        record[..4].copy_from_slice(&tokens.to_le_bytes());
        record[4..].copy_from_slice(&parts.to_le_bytes());
        self.group.all_gather_fixed(&record, &mut self.records)?;

        let entered: Vec<(u32, u32)> = self
            .records
            .as_chunks::<RECORD>()
            .0
            .iter()
            .map(|record| {
                let [t0, t1, t2, t3, p0, p1, p2, p3] = *record;
                (
                    u32::from_le_bytes([t0, t1, t2, t3]),
                    u32::from_le_bytes([p0, p1, p2, p3]),
                )
            })
            .collect();
        let capacity = entered.iter().map(|(tokens, _)| *tokens).max().unwrap_or(0);
        if capacity == 0 || capacity > self.shape.max_tokens {
            return Err(Error::Invariant(format!(
                "expert step {} was agreed at {capacity} rows a member, and a member sends \
                 between one and {}",
                self.round, self.shape.max_tokens
            )));
        }

        self.round += 1;
        Ok(Agreed {
            capacity,
            parts: step_parts(&entered),
        })
    }
}

/// The bytes one member states of a step it enters: its tokens and the parts its bucket asks
/// for, four bytes each.
const RECORD: usize = 8;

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
    /// The most rows any member sends: the capacity the step's class holds.
    pub(crate) capacity: u32,
    /// The parts every member cuts the step into.
    pub(crate) parts: u32,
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
/// (`EvoserveGroup::all_gather`).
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
    let Ok(gathered) = group.all_gather_bytes(value) else {
        return 1;
    };

    for (member, value) in gathered.iter().enumerate() {
        if value.len() != bytes {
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

/// Returns once every member has called it (`EvoserveGroup::barrier`).
unsafe extern "C" fn barrier(handle: *mut c_void) -> i32 {
    // SAFETY: `handle` is the host group the member holds for the transport's life.
    let group = unsafe { &*handle.cast::<HostGroup>() };

    i32::from(group.all_gather_fixed(&[], &mut []).is_err())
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
    fn a_shape_cut_otherwise_at_another_capacity_class_is_refused() {
        let planned = Buckets::new([
            Bucket::decode(64, true).at_capacity(1024).in_parts(2),
            Bucket::decode(64, true).at_capacity(128),
        ]);

        assert!(union_buckets(&planned).is_err());
    }
}
