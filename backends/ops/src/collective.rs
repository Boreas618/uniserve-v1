//! Collectives over the context's group.
//!
//! A partitioned forward computes one rank's share and meets the other ranks through
//! collectives: a sum over every rank's buffer, a gather of every rank's buffer in rank order,
//! an exchange of equal blocks between every pair of ranks, and one rank's buffer copied to
//! every rank ([`broadcast`]), as a pipeline stage hands its rows to the stages after it. A
//! module reads its place in the group with [`split`] and calls the collective on its tensors;
//! which communicator and stream carry it is the context's.
//!
//! A collective launch holds its device until every member of the group reached it. The members
//! of a host are threads of one process, and a member's thread can need its process while a
//! peer's device waits in such a launch: the first use of a kernel takes a lock of the whole
//! process, and the driver does not finish loading a kernel while a launch waits on a device of
//! the process. The thread that holds that lock need not be a member's: another generation of
//! the deployment that plans its kernels in the same process holds it as well. A member's thread
//! then queues on the lock in front of its own launch while a peer's device waits in that
//! launch, and neither ends. The ranks of a group in one process therefore meet on the host
//! ([`Meeting`], [`Group::with_meet`]) before each such launch issued outside a capture, so no
//! member's device waits on a member whose thread has not reached the launch. A captured launch
//! holds no device, a replay runs no host work between its launches, and a planning walk issues
//! nothing, so none of them meets.
//!
//! Under a context that launches, a collective is issued through the context's [`Group`] on the
//! context's stream, and while that stream is being captured it becomes nodes of the graph.
//! Under a meta context it checks its buffers against the split and issues nothing, so a profile
//! run and a `prepare_inputs` forward follow the same shapes with no communicator. A planning
//! walk ([`Context::planning`]) is a meta forward: its collectives issue nothing either, and a
//! kernel issued as one ([`issue`]) is handed to its module's plan entry, which runs nothing.
//!
//! A collective may also be **started** beside the stream and **finished** later
//! ([`start_all_to_all`], [`start_gather_rows`], [`finish`]): it runs on the group's side stream
//! while the forward's stream goes on computing, and what it received is readable once the
//! forward's stream finished it.
//!
//! A kernel that meets the other ranks through memory rather than through NCCL (a Lamport
//! all-reduce, a `multimem` reduction) reserves the **symmetric buffers** it meets them in by
//! name ([`symmetric`]): the axis's communicator makes each once, for every rank, and keeps it
//! for its life. Such a kernel is issued as the axis's collectives are ([`issue`]).
//!
//! The ranks of an expert group meet through the **expert exchange** ([`expert_exchange`]): the
//! group's transport moves each route to the rank that holds its expert (the expert axis's
//! dispatch) and each token's sums back (its combine). The transport is the context's, beside the group
//! ([`Context::set_exchange`]), so a module states the exchange's tensors and never the handle.

use std::collections::BTreeMap;
use std::sync::Arc;

use platform::nccl::{
    DataType, ReduceOp, Reservation, SymmetricHeap, SymmetricWindow, group as nccl_group,
};
use platform::{CaptureStatus, Lease, Stream};
use tensor::{DType, Tensor};

use crate::Operand;
use crate::backend as storage;
use crate::context::{self, Context};
use crate::microbatch::{self, Collective};
use crate::moe::ExchangeArgs;
use crate::moe::exchange::Mode;
use crate::{Error, Result};

pub use crate::base::Meeting;
pub use crate::context::{Group, Member};

impl Group {
    /// Issues the exchange of `block` elements with every rank on `stream`; `send` and `recv`
    /// hold `bytes` bytes each.
    fn all_to_all(
        &self,
        send: &Operand,
        recv: &Operand,
        (block, bytes, dtype): (usize, usize, DataType),
        stream: &Stream,
    ) -> Result<()> {
        self.communicator().all_to_all(
            stream,
            &leased(send, bytes, "all_to_all")?,
            &leased(recv, bytes, "all_to_all")?,
            block,
            dtype,
        )?;
        wait_unless_captured(stream)
    }

    /// Issues, on `stream`, the send of this rank's `elements` elements at `block(rank)` to every
    /// other rank and the receive of theirs at `block(peer)`, as one NCCL group.
    fn exchange_rows(
        &self,
        block: impl Fn(u64) -> Result<Lease>,
        (elements, dtype): (usize, DataType),
        ranks: u64,
        stream: &Stream,
    ) -> Result<()> {
        {
            let communicator = self.communicator();
            let rank = communicator.rank();

            // Every block's lease is taken before the group opens, so a refused lease leaves no
            // NCCL group half issued.
            let own = block(rank as u64)?;
            let blocks = (0..ranks).map(&block).collect::<Result<Vec<_>>>()?;
            nccl_group(|| {
                for (peer, theirs) in blocks.iter().enumerate() {
                    let peer = peer as i32;
                    if peer != rank {
                        communicator.send(stream, &own, elements, dtype, peer)?;
                        communicator.recv(stream, theirs, elements, dtype, peer)?;
                    }
                }
                Ok(())
            })?;
        }
        wait_unless_captured(stream)
    }
}

/// This rank's index in the group and the group's member count, or `None` when the forward is
/// not partitioned or no context is installed.
///
/// A module's shape arithmetic over a partition (a vocabulary shard, a gather buffer, a rank's
/// share of tiles) reads this, so a meta forward follows the shapes the launching forward of
/// that rank does. A group of one member is a split: its collectives are issued as for any
/// group.
pub fn split() -> Option<(u64, u64)> {
    context::installed()?.state().split
}

/// Runs `operation` with the forward's collectives and [`split`] along axis `axis` of the
/// context ([`Context::set_axes`]), and the axis addressed before it again once `operation`
/// returns, whatever it returns.
///
/// A forward partitioned along several axes (a sequence split inside a tensor split) addresses
/// each collective's axis this way; outside any, its collectives go along the first. A
/// collective started along an axis is finished along it.
///
/// # Errors
///
/// [`Error::NoContext`], or [`Error::Collective`] when the context states no axis `axis`.
pub fn along<T>(axis: usize, operation: impl FnOnce() -> T) -> Result<T> {
    let context = context::current("a collective")?;
    let previous = {
        let mut state = context.state();
        let (group, split, symmetric) = state.axes.get(axis).cloned().ok_or_else(|| {
            misuse(
                "along",
                format!(
                    "axis {axis} of a forward partitioned along {} axes",
                    state.axes.len()
                ),
            )
        })?;
        (
            std::mem::replace(&mut state.group, group),
            std::mem::replace(&mut state.split, split),
            std::mem::replace(&mut state.symmetric, symmetric),
        )
    };

    struct Restore<'a> {
        context: &'a Context,
        previous: Option<context::Axis>,
    }
    impl Drop for Restore<'_> {
        fn drop(&mut self) {
            if let Some(previous) = self.previous.take() {
                let mut state = self.context.state();
                (state.group, state.split, state.symmetric) = previous;
            }
        }
    }

    let _restore = Restore {
        context: &context,
        previous: Some(previous),
    };
    Ok(operation())
}

/// A symmetric buffer reservation deferred during parallel meta profiling until all threads join
/// and commit every buffer in canonical `(name, reservation)` order via [`commit_symmetric`].
#[derive(Clone, Debug)]
pub struct DeferredSymmetric {
    heap: SymmetricHeap,
    name: String,
    reservation: Reservation,
}

impl DeferredSymmetric {
    pub(crate) fn new(heap: SymmetricHeap, name: String, reservation: Reservation) -> Self {
        Self {
            heap,
            name,
            reservation,
        }
    }
}

/// Computes the exact deduplicated granularity-aligned symmetric buffer demand in bytes per
/// communicator team (`team_id -> bytes`) from `deferred` reservations collected during profiling.
pub fn symmetric_demand_bytes(deferred: &[DeferredSymmetric]) -> Result<BTreeMap<usize, usize>> {
    let mut seen: BTreeMap<usize, std::collections::BTreeSet<(&str, Reservation)>> =
        BTreeMap::new();
    let mut heaps: BTreeMap<usize, &SymmetricHeap> = BTreeMap::new();
    for entry in deferred {
        let team_id = entry.heap.team_id();
        heaps.entry(team_id).or_insert(&entry.heap);
        seen.entry(team_id)
            .or_default()
            .insert((entry.name.as_str(), entry.reservation));
    }
    let mut totals = BTreeMap::new();
    for (team_id, entries) in seen {
        let Some(heap) = heaps.get(&team_id) else {
            continue;
        };
        let mut sum = 0_usize;
        for (_, reservation) in entries {
            sum = sum.saturating_add(heap.extent(reservation.bytes)?);
        }
        totals.insert(team_id, sum);
    }
    Ok(totals)
}

/// Deduplicates `deferred` reservations and commits every buffer onto its communicator's
/// [`SymmetricHeap`] in strict canonical `(name, reservation)` lexicographical order.
///
/// Groups reservations per communicator team and commits each team through
/// [`SymmetricHeap::reserve_batch`], so single-process local NVSwitch heaps pack all buffers of
/// one profile pass into a single `cuMulticastCreate` object while multi-host MNNVL fabric arenas
/// carve granules sequentially in the exact same canonical order across hosts.
///
/// # Errors
///
/// [`Error::Platform`] when any reservation cannot be made or exceeds the fabric arena.
pub fn commit_symmetric(deferred: impl IntoIterator<Item = DeferredSymmetric>) -> Result<()> {
    struct TeamBatch {
        heap: SymmetricHeap,
        entries: std::collections::BTreeSet<(String, Reservation)>,
    }
    let mut by_team: BTreeMap<usize, TeamBatch> = BTreeMap::new();
    for entry in deferred {
        let team_id = entry.heap.team_id();
        let batch = by_team.entry(team_id).or_insert_with(|| TeamBatch {
            heap: entry.heap,
            entries: std::collections::BTreeSet::new(),
        });
        batch.entries.insert((entry.name, entry.reservation));
    }
    for batch in by_team.into_values() {
        let specs: Vec<(String, Reservation)> = batch.entries.into_iter().collect();
        let requests: Vec<(&str, Reservation)> = specs
            .iter()
            .map(|(name, reservation)| (name.as_str(), *reservation))
            .collect();
        let windows = batch.heap.reserve_batch(&requests)?;
        for ((name, reservation), window) in specs.iter().zip(windows) {
            tracing::info!(
                name = %name,
                rank = window.rank,
                ranks = window.ranks,
                bytes = window.bytes,
                local_bytes = window.local_bytes,
                fill = %reservation.fill,
                "committed symmetric buffer in canonical order"
            );
        }
    }
    Ok(())
}

/// The symmetric buffer `name` of the current axis's communicator as this rank reaches it
/// ([`platform::SymmetricHeap::reserve`]): `None` when the communicator has no heap of symmetric
/// buffers ([`crate::context::Member::symmetric`]), the same answer under every context of a
/// forward, or outside any context.
///
/// A buffer is its name and its reservation. The first reservation of the two, under any context
/// but one whose stream is being captured, makes the buffer for every rank of the axis, filled as
/// `reservation` states; every later reservation of both returns the same buffer, and one of the
/// name that states another reservation (a generation whose kernel resized its buffer) is another
/// buffer, beside the one the serving generation keeps. A meta context reserves as a launching one
/// does unless deferred profiling is active ([`Context::set_defer_symmetric`]), in which case it
/// records the reservation and returns a placeholder window so parallel profiling threads commit
/// every buffer in canonical order once joined ([`commit_symmetric`]). A forward being captured
/// only finds its buffers: making one allocates and fills memory of every rank and waits for it,
/// host work a graph cannot record.
///
/// # Errors
///
/// [`Error::Collective`] for a reservation under a capture that finds no buffer of its name and
/// reservation; [`Error::Platform`] for a buffer the driver cannot make.
pub fn symmetric(name: &str, reservation: Reservation) -> Result<Option<SymmetricWindow>> {
    let Some(context) = context::installed() else {
        return Ok(None);
    };
    let (heap, defer) = {
        let state = context.state();
        (state.symmetric.clone(), state.defer_symmetric)
    };
    let Some(heap) = heap else {
        return Ok(None);
    };

    let capturing = match context.stream() {
        Some(stream) => stream.capture_status()? != CaptureStatus::None,
        None => false,
    };
    if !capturing {
        if context.stream().is_none() && defer {
            let window = heap.meta_window(reservation)?;
            let mut state = context.state();
            state
                .deferred_symmetric
                .entry((name.to_owned(), reservation, heap.team_id()))
                .or_insert(heap);
            return Ok(Some(window));
        }
        return Ok(Some(heap.reserve(name, reservation)?));
    }
    match heap.reserved(name, reservation) {
        Some(window) => Ok(Some(window)),
        None => Err(misuse(
            "symmetric",
            format!(
                "symmetric buffer `{name}` ({reservation}) is reserved first under a capture, \
                 which cannot make it; a forward reserves its buffers before it is captured"
            ),
        )),
    }
}

/// The ranks of the current axis's heap of symmetric buffers, without reserving any: `None` where
/// no context is installed or its communicator has no heap, as [`symmetric`] answers.
pub fn symmetric_ranks() -> Option<u64> {
    let context = context::installed()?;
    let heap = context.state().symmetric.clone()?;
    Some(heap.ranks() as u64)
}

/// Issues `launch`, a kernel that meets the other ranks of the current axis on the device, as
/// the axis's collectives are issued: under a launching context after the group's members on
/// the host meet (outside a capture), the stream then waited for unless it is being captured,
/// so no device waits on a peer whose thread has not reached the launch; under a meta context
/// `launch` records the call and issues nothing, and under a planning one it plans the call.
///
/// # Errors
///
/// [`Error::NoContext`], [`Error::Collective`] for a launching context with no group, and what
/// `launch` returns.
pub fn issue(launch: impl FnOnce() -> Result<()>) -> Result<()> {
    let context = context::current("a collective kernel")?;
    let Some(stream) = context.stream() else {
        return launch();
    };
    let group = group(&context, "a collective kernel")?;
    meet(&group, stream)?;
    microbatch::ordered(Collective::Single, launch)?;
    wait_unless_captured(stream)
}

/// Sums every rank's `x` into every rank's `x`, in place.
///
/// `x` has the same shape and element type on every rank. Like every buffer of a collective it
/// is a contiguous tensor of this backend, meta under a meta context.
///
/// # Errors
///
/// [`Error::NoContext`]; [`Error::Collective`] when the context carries no group, `x` is not
/// contiguous or NCCL has no element type for it; [`Error::ForeignTensor`] for a CPU tensor;
/// [`Error::Platform`] when the collective cannot be issued.
pub fn all_reduce(x: &Tensor) -> Result<()> {
    let (context, _) = member("all_reduce")?;
    let x = buffer(x, "all_reduce")?;
    let (count, dtype) = elements(&x, &x, "all_reduce")?;

    let Some(stream) = context.stream() else {
        return Ok(());
    };
    let group = group(&context, "all_reduce")?;
    meet(&group, stream)?;
    let bytes = byte_count(&x, count, "all_reduce")?;

    microbatch::ordered(Collective::Single, || {
        let buffer = leased(&x, bytes, "all_reduce")?;
        Ok(group.communicator().all_reduce(
            stream,
            &buffer,
            &buffer,
            count,
            dtype,
            ReduceOp::Sum,
        )?)
    })?;
    wait_unless_captured(stream)
}

/// Gathers every rank's `send` into `recv`, in rank order.
///
/// # Errors
///
/// As [`all_reduce`], and [`Error::Collective`] when `recv` does not hold the group's member
/// count times `send`'s elements of the same element type.
pub fn all_gather(send: &Tensor, recv: &Tensor) -> Result<()> {
    let (context, ranks) = member("all_gather")?;
    let (send, recv) = (buffer(send, "all_gather")?, buffer(recv, "all_gather")?);
    let (count, gathered, dtype) = gather(&send, &recv, ranks)?;
    let (sent, received) = (
        byte_count(&send, count, "all_gather")?,
        byte_count(&recv, gathered, "all_gather")?,
    );

    let Some(stream) = context.stream() else {
        return Ok(());
    };
    let group = group(&context, "all_gather")?;
    meet(&group, stream)?;
    let (sent, received) = (
        leased(&send, sent, "all_gather")?,
        leased(&recv, received, "all_gather")?,
    );
    microbatch::ordered(Collective::Single, || {
        Ok(group
            .communicator()
            .all_gather(stream, &sent, &received, count, dtype)?)
    })?;
    wait_unless_captured(stream)
}

/// Exchanges equal blocks with every rank: block `j` of `send` goes to rank `j`, and block `j`
/// of `recv` is what rank `j` sent here.
///
/// # Errors
///
/// As [`all_reduce`], and [`Error::Collective`] when the buffers are not the group's member count
/// of equal blocks of one element type.
pub fn all_to_all(send: &Tensor, recv: &Tensor) -> Result<()> {
    let (context, ranks) = member("all_to_all")?;
    let (send, recv) = (buffer(send, "all_to_all")?, buffer(recv, "all_to_all")?);
    let exchange = exchange(&send, &recv, ranks)?;

    let Some(stream) = context.stream() else {
        return Ok(());
    };
    let group = group(&context, "all_to_all")?;
    meet(&group, stream)?;
    microbatch::ordered(Collective::Single, || {
        group.all_to_all(&send, &recv, exchange, stream)
    })
}

/// Starts [`all_to_all`] beside the context's stream, which goes on at once.
///
/// The buffers belong to the collective until [`finish`] is given the returned value: the
/// caller keeps both tensors until then, and what `recv` holds is readable on the context's
/// stream after that.
///
/// # Errors
///
/// As [`all_to_all`].
pub fn start_all_to_all(send: &Tensor, recv: &Tensor) -> Result<usize> {
    microbatch::refuse_started("all_to_all")?;
    let (context, ranks) = member("all_to_all")?;
    let (send, recv) = (buffer(send, "all_to_all")?, buffer(recv, "all_to_all")?);
    let exchange = exchange(&send, &recv, ranks)?;

    // A skipped start names no launch, which `finish` passes at once.
    let Some(stream) = context.stream() else {
        return Ok(0);
    };
    let group = group(&context, "all_to_all")?;
    meet(&group, stream)?;

    group.start(stream, |side| {
        group.all_to_all(&send, &recv, exchange, side)
    })
}

/// Starts delivering rows `first..first + count` of this rank's `owner_rows` rows to every rank,
/// and theirs here, in place in `gathered`.
///
/// `gathered` is the whole sequence `[ranks * owner_rows, width]`, rank by rank, and this rank's
/// rows of the interval are already in its own block. A row lands where the sequence holds it,
/// so the sequence is whole once the collective of each interval is finished ([`finish`]).
///
/// # Errors
///
/// As [`all_reduce`], and [`Error::Collective`] when `gathered` is not every rank's
/// `owner_rows` rows or the interval is not inside them.
pub fn start_gather_rows(
    gathered: &Tensor,
    owner_rows: u64,
    first: u64,
    count: u64,
) -> Result<usize> {
    microbatch::refuse_started("gather_rows")?;
    let (context, ranks) = member("gather_rows")?;
    let gathered = buffer(gathered, "gather_rows")?;
    let (_, dtype) = elements(&gathered, &gathered, "gather_rows")?;
    let width = gathered.last();

    let interval = first.checked_add(count).filter(|end| *end <= owner_rows);
    let whole = ranks
        .checked_mul(owner_rows)
        .and_then(|rows| rows.checked_mul(width));
    if interval.is_none() || whole != Some(gathered.numel()) {
        return Err(misuse(
            "gather_rows",
            format!(
                "rows {first}..+{count} of {owner_rows} per rank in a {:?} buffer of {ranks} ranks",
                gathered.dims()
            ),
        ));
    }

    // One rank's rows of the interval; every rank's lie at the same offset of its own block.
    let elements = usize::try_from(count * width)
        .map_err(|_| misuse("gather_rows", "an element count above usize::MAX"))?;
    let bytes = byte_count(&gathered, elements, "gather_rows")?;
    let at = |rank: u64| -> Result<u64> {
        let offset = rank
            .checked_mul(owner_rows)
            .and_then(|rows| rows.checked_add(first))
            .and_then(|rows| rows.checked_mul(width))
            .ok_or_else(|| misuse("gather_rows", "row offset overflows u64"))?;
        gathered.offset_elements(offset)
    };

    // A meta context's start names no launch, which `finish` passes at once.
    let Some(stream) = context.stream() else {
        return Ok(0);
    };
    let group = group(&context, "gather_rows")?;
    meet(&group, stream)?;
    let lease = gathered.lease().ok_or_else(|| unleased("gather_rows"))?;
    let block = |rank: u64| Ok(lease.narrow(at(rank)?, bytes as u64)?);

    group.start(stream, |side| {
        group.exchange_rows(block, (elements, dtype), ranks, side)
    })
}

/// Rank `root`'s `x` on every rank of the group: on `root`, `x` itself, which the collective
/// reads in place; on every other rank a new tensor of `x`'s shape and element type holding
/// `root`'s elements. Every rank passes a tensor of the same shape and element type, which
/// only `root` reads.
///
/// # Errors
///
/// As [`all_reduce`], and [`Error::Collective`] when `root` is no rank of the group.
pub fn broadcast(x: &Tensor, root: u64) -> Result<Tensor> {
    let (context, ranks) = member("broadcast")?;
    let rank = context.state().split.map_or(0, |(rank, _)| rank);
    if root >= ranks {
        return Err(misuse(
            "broadcast",
            format!("rank {root} of a group of {ranks}"),
        ));
    }

    // The root's tensor is the one every rank ends with, so it is the root's own output too.
    let result = if rank == root {
        x.clone()
    } else {
        crate::empty(x.shape(), x.dtype())?
    };
    let operand = buffer(&result, "broadcast")?;
    let (count, dtype) = elements(&operand, &operand, "broadcast")?;
    let bytes = byte_count(&operand, count, "broadcast")?;

    let Some(stream) = context.stream() else {
        return Ok(result);
    };
    let group = group(&context, "broadcast")?;
    meet(&group, stream)?;

    let root_rank = nccl_rank(root)?;
    microbatch::ordered(Collective::Single, || {
        let buffer = leased(&operand, bytes, "broadcast")?;
        Ok(group
            .communicator()
            .broadcast(stream, &buffer, &buffer, count, dtype, root_rank)?)
    })?;
    wait_unless_captured(stream)?;
    Ok(result)
}

/// Orders the context's stream after the started collective `started`: what it received is
/// readable from here on.
///
/// # Errors
///
/// [`Error::NoContext`]; [`Error::Collective`] when the context carries no group or `started`
/// is not a value a started collective returned; [`Error::Platform`] when the wait cannot be
/// issued.
pub fn finish(started: usize) -> Result<()> {
    let (context, _) = member("finish")?;

    let Some(stream) = context.stream() else {
        return Ok(());
    };
    let group = group(&context, "finish")?;
    group.wait_started(stream, started)
}

/// Waits for what the context's stream issued so far, when it is not being captured.
///
/// A module calls this after a launch that waits on its device for the other ranks of the
/// group. Such a launch holds its device until they arrive, and the first use of a kernel takes
/// a lock of the whole process and waits for its device to drain. The ranks of a host are
/// threads of one process, so a rank that went on past such a launch can hold that lock for a
/// kernel that needs its peers, while the peers queue on the lock in front of the same launch. A
/// captured forward runs no kernel and a replay finds every kernel ready, so only an eager
/// forward is held back; the collectives of this module wait in the same way themselves. Under
/// a meta context, and with no context installed, there is nothing to wait for.
///
/// # Errors
///
/// [`Error::Platform`] when the stream cannot be queried or waited for.
pub fn settle() -> Result<()> {
    match context::installed() {
        Some(context) => context.stream().map_or(Ok(()), wait_unless_captured),
        None => Ok(()),
    }
}

/// One launch of the expert exchange over the context's transport.
///
/// `args` states the launch's tensors and leaves its transport unset: the context's is used
/// ([`Context::set_exchange`]). The launch keys the group's transport module as every module is
/// keyed ([`crate::compute::module_message`]), so under a meta context it checks its tensors and records
/// its module with no transport set.
///
/// An exchange launch waits on its device for the same launch of every rank of the expert
/// group. Under a context that launches outside a capture, the group's ranks in this process
/// therefore meet first ([`Context::set_exchange`]), and the stream is waited for afterwards
/// ([`settle`]).
///
/// # Errors
///
/// [`Error::NoContext`]; [`Error::Collective`] when a context that launches holds no transport
/// or the meeting ended; the transport's refusal; [`Error::Platform`] when the stream cannot be
/// waited for.
pub fn expert_exchange(args: ExchangeArgs) -> Result<()> {
    let context = context::current("an expert exchange")?;

    let (transport, meeting) = {
        let state = context.state();
        (state.exchange, state.meet.clone())
    };

    if let Some(stream) = context.stream() {
        if transport.is_none() {
            return Err(misuse(
                "expert_exchange",
                "an exchange runs over the expert group's transport, and the context holds none",
            ));
        }
        // A captured launch holds no device, so a capturing rank meets no one, as a group's
        // collectives do not (`Group::meet_host`).
        if let Some(meeting) = meeting
            && stream.capture_status()? == CaptureStatus::None
        {
            meeting.meet()?;
        }
    }

    // A dispatch lends its part the transport's regions until its combine returns them.
    let collective = match args.mode {
        Mode::Dispatch => Collective::Dispatch,
        Mode::Combine => Collective::Combine,
    };
    microbatch::ordered(collective, || {
        crate::moe::exchange::launch(&ExchangeArgs { transport, ..args })
    })?;
    settle()
}

/// Meets the other members of `group` on the host before a collective launch on `stream`.
fn meet(group: &Group, stream: &Stream) -> Result<()> {
    group.meet_host(stream)
}

/// The thread's context and its group's member count, for the collective `name`.
fn member(name: &'static str) -> Result<(Arc<Context>, u64)> {
    let context = context::current("a collective")?;
    let split = context.state().split;

    match split {
        Some((_, ranks)) => Ok((context, ranks)),
        None => Err(misuse(
            name,
            "a collective runs over a group, and the context carries none",
        )),
    }
}

/// `rank`, a rank of a group whose member count NCCL reported as an `int`, as NCCL names it.
fn nccl_rank(rank: u64) -> Result<i32> {
    i32::try_from(rank).map_err(|_| misuse("broadcast", format!("rank {rank} overflows i32")))
}

/// The group a launching context issues the collective `name` through.
fn group(context: &Context, name: &'static str) -> Result<Arc<Group>> {
    let group = context.state().group.clone();

    group.ok_or_else(|| {
        misuse(
            name,
            "the context states a split and holds no communicator to issue through",
        )
    })
}

/// The buffer of the collective `name` that `tensor` is: its kernel argument, from whose
/// address the collective moves the tensor's elements.
///
/// A collective moves a run of bytes, so the tensor is contiguous; a view with a stride would
/// send the elements between its own.
fn buffer(tensor: &Tensor, name: &'static str) -> Result<Operand> {
    if !tensor.is_contiguous() {
        return Err(misuse(
            name,
            format!(
                "a collective moves a contiguous buffer, and a tensor of shape {:?} is a strided \
                 view",
                tensor.shape()
            ),
        ));
    }

    storage::operand(tensor)
}

/// A refused call of `collective`.
fn misuse(collective: &'static str, problem: impl Into<String>) -> Error {
    Error::Collective {
        collective,
        problem: problem.into(),
    }
}

/// The bytes `count` elements of `operand`'s element type occupy ([`DType::storage_bytes`]).
fn byte_count(operand: &Operand, count: usize, collective: &'static str) -> Result<usize> {
    operand
        .dtype
        .storage_bytes(count)
        .ok_or_else(|| misuse(collective, "a byte count above usize::MAX"))
}

/// The lease of the `bytes` bytes `operand` starts at, as the communicator of the collective
/// `name` takes a buffer: the collective reaches no memory its operand's lease does not lend.
fn leased(operand: &Operand, bytes: usize, name: &'static str) -> Result<Lease> {
    let lease = operand.lease().ok_or_else(|| unleased(name))?;
    Ok(lease.narrow(operand.address(), bytes as u64)?)
}

/// The refusal of the collective `name` over a buffer of no lease, which backs no memory.
fn unleased(name: &'static str) -> Error {
    misuse(
        name,
        "a collective moves memory a lease lends, and the buffer holds none",
    )
}

/// The element type NCCL moves `dtype` as, when NCCL has one: the one conversion of an element
/// type into the communicator's.
///
/// A sub-byte type has no collective counterpart: it travels inside a program's own encoded
/// layout, never as a buffer a collective reads.
fn nccl_type(dtype: DType) -> Option<DataType> {
    Some(match dtype {
        DType::U8 => DataType::Uint8,
        DType::I8 => DataType::Int8,
        DType::I32 => DataType::Int32,
        DType::U32 => DataType::Uint32,
        DType::I64 => DataType::Int64,
        DType::F16 => DataType::Float16,
        DType::F32 => DataType::Float32,
        DType::F64 => DataType::Float64,
        DType::BF16 => DataType::Bfloat16,
        DType::F8E4M3 => DataType::Float8e4m3,
        // NCCL has no 16-bit integer reduction: a silent fallback would be a wrong result, so a
        // PCM sample travels as bytes and never as a collective's element.
        DType::I16 => return None,
        // Neither a packed element nor one the tensor library adds is a collective's element.
        _ => return None,
    })
}

/// The element count of `send` and the element type NCCL moves it as, refusing buffers of two
/// element types and element types NCCL does not have.
fn elements(send: &Operand, recv: &Operand, collective: &'static str) -> Result<(usize, DataType)> {
    if send.dtype != recv.dtype {
        return Err(misuse(
            collective,
            format!(
                "sends {} and receives {}",
                crate::abi::name(send.dtype),
                crate::abi::name(recv.dtype)
            ),
        ));
    }

    let count = usize::try_from(send.numel())
        .map_err(|_| misuse(collective, "an element count above usize::MAX"))?;
    let dtype = nccl_type(send.dtype).ok_or_else(|| {
        misuse(
            collective,
            format!("{} has no NCCL element type", crate::abi::name(send.dtype)),
        )
    })?;

    Ok((count, dtype))
}

/// The element counts of an all-gather over `ranks` members, `send`'s and the `ranks` times as
/// many `recv` must hold, and its element type.
fn gather(send: &Operand, recv: &Operand, ranks: u64) -> Result<(usize, usize, DataType)> {
    let (count, dtype) = elements(send, recv, "all_gather")?;
    let gathered = usize::try_from(ranks)
        .ok()
        .and_then(|ranks| count.checked_mul(ranks));

    match gathered {
        Some(gathered) if recv.numel() == gathered as u64 => Ok((count, gathered, dtype)),
        _ => Err(misuse(
            "all_gather",
            format!(
                "receives {} elements for {ranks} ranks of {count}",
                recv.numel()
            ),
        )),
    }
}

/// One block's element count, the bytes of each whole buffer and the element type of an
/// all-to-all over `ranks` members, whose buffers both hold `ranks` equal blocks.
fn exchange(send: &Operand, recv: &Operand, ranks: u64) -> Result<(usize, usize, DataType)> {
    let (count, dtype) = elements(send, recv, "all_to_all")?;
    let ranks = usize::try_from(ranks)
        .map_err(|_| misuse("all_to_all", format!("rank count {ranks} overflows usize")))?;
    if ranks == 0 {
        return Err(misuse("all_to_all", "a group of zero ranks"));
    }

    if recv.numel() != send.numel() || !count.is_multiple_of(ranks) {
        return Err(misuse(
            "all_to_all",
            format!(
                "sends {count} elements and receives {}, which are not {ranks} equal blocks",
                recv.numel()
            ),
        ));
    }

    Ok((count / ranks, byte_count(send, count, "all_to_all")?, dtype))
}

/// Waits for a collective issued outside a capture, so the forward goes on with none in flight.
///
/// NCCL's kernel spins on its device until every member reaches the collective. The first
/// `cuKernelSetAttribute` of a kernel, which cuBLASLt issues inside a first `cublasLtMatmul` and
/// a native launch inside `cudaFuncSetAttribute`, takes a lock of the whole process and then
/// waits for its device to drain. Every rank of a host is a thread of one process, so a rank
/// that went on past a collective and reached such a call holds that lock for a kernel that
/// needs its peers, while the peers queue on the lock in front of the same collective. The first
/// eager forward of a bucket is where those first calls happen, and the forwards of a group's
/// ranks are not in step, because a rank's rows of each modality are its own.
///
/// This wait keeps a rank from going on past a collective in flight. The group's meeting
/// ([`Meeting`]) keeps a rank from launching one before its peers in the process reached it.
///
/// A collective inside a capture runs in a replay, by which time every kernel is ready, so it is
/// not waited for.
fn wait_unless_captured(stream: &Stream) -> Result<()> {
    if stream.capture_status()? == CaptureStatus::None {
        stream.synchronize()?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use tensor::{DType, Device, Tensor};

    use std::sync::{Arc, mpsc};
    use std::thread;
    use std::time::Duration;

    use crate::moe::ExchangeArgs;
    use crate::moe::exchange::{Mode, TransportShape};

    use super::{
        Meeting, all_gather, all_reduce, all_to_all, broadcast, expert_exchange, finish, settle,
        split, start_all_to_all, start_gather_rows,
    };
    use crate::{Context, Error, meta_at, operand};

    /// A meta buffer of `elements` elements of `dtype`: no context reads its address.
    fn buffer(dtype: DType, elements: usize) -> Tensor {
        meta_at(0x4000, elements, dtype).unwrap()
    }

    /// Whether `result` is the refusal of a misused collective.
    fn misused<T>(result: crate::Result<T>) -> bool {
        matches!(result, Err(Error::Collective { .. }))
    }

    #[test]
    fn a_collective_with_no_context_installed_names_what_is_missing() {
        let refused = all_reduce(&buffer(DType::F32, 8)).unwrap_err();
        assert!(matches!(
            refused,
            Error::NoContext {
                operation: "a collective"
            }
        ));
        assert_eq!(split(), None);
        settle().unwrap();
    }

    #[test]
    fn a_collective_is_refused_when_the_context_carries_no_group() {
        let context = Context::meta(None);
        let _guard = context.enter();

        assert_eq!(split(), None);
        assert!(misused(all_reduce(&buffer(DType::F32, 8))));
        assert!(misused(finish(0)));
    }

    #[test]
    fn a_meta_context_accepts_the_buffers_its_split_allows_and_issues_nothing() {
        let context = Context::meta(None);
        context.set_group(None, 1, 4).unwrap();
        let _guard = context.enter();

        assert_eq!(split(), Some((1, 4)));
        all_reduce(&buffer(DType::BF16, 8)).unwrap();
        all_gather(&buffer(DType::F32, 8), &buffer(DType::F32, 32)).unwrap();
        all_to_all(&buffer(DType::F32, 8), &buffer(DType::F32, 8)).unwrap();

        let started = start_all_to_all(&buffer(DType::I32, 12), &buffer(DType::I32, 12)).unwrap();
        finish(started).unwrap();
        settle().unwrap();
    }

    #[test]
    fn a_meta_context_refuses_buffers_that_do_not_fit_its_split() {
        let context = Context::meta(None);
        context.set_group(None, 1, 4).unwrap();
        let _guard = context.enter();

        // Four ranks of eight elements are thirty-two, of the element type sent.
        assert!(misused(all_gather(
            &buffer(DType::F32, 8),
            &buffer(DType::F32, 16)
        )));
        assert!(misused(all_gather(
            &buffer(DType::F32, 8),
            &buffer(DType::BF16, 32)
        )));

        // Six elements are not four equal blocks, and both buffers hold every block.
        assert!(misused(all_to_all(
            &buffer(DType::F32, 6),
            &buffer(DType::F32, 6)
        )));
        assert!(misused(start_all_to_all(
            &buffer(DType::F32, 8),
            &buffer(DType::F32, 4)
        )));

        // NCCL has no 16-bit integer element.
        assert!(misused(all_reduce(&buffer(DType::I16, 8))));
    }

    #[test]
    fn a_meta_context_broadcasts_the_root_s_tensor_to_every_rank() {
        let context = Context::meta(None);
        context.set_group(None, 1, 3).unwrap();
        let _guard = context.enter();

        // The root ends with its own tensor, every other rank with one of the root's shape.
        let rows = buffer(DType::BF16, 12);
        assert_eq!(
            operand(&broadcast(&rows, 1).unwrap()).unwrap().address(),
            operand(&rows).unwrap().address()
        );
        let received = broadcast(&rows, 2).unwrap();
        assert_eq!(
            (received.dims(), received.dtype()),
            (rows.dims(), DType::BF16)
        );

        // A root is a rank of the group.
        assert!(misused(broadcast(&rows, 3)));
    }

    #[test]
    fn a_row_gather_takes_an_interval_of_one_rank_s_rows_of_the_whole_sequence() {
        let context = Context::meta(None);
        context.set_group(None, 0, 2).unwrap();
        let _guard = context.enter();

        // Two ranks of five rows, sixteen wide.
        let gathered = meta_at(0x4000, (10, 16), DType::BF16).unwrap();
        let started = start_gather_rows(&gathered, 5, 2, 3).unwrap();
        finish(started).unwrap();

        // Rows 3..7 leave a rank's five rows, and four rows per rank are not this sequence.
        assert!(misused(start_gather_rows(&gathered, 5, 3, 4)));
        assert!(misused(start_gather_rows(&gathered, 4, 0, 4)));
    }

    /// The dispatch of four rows of sixty-four elements routed to two experts each, by a rank of
    /// a two-rank expert group.
    fn dispatch() -> ExchangeArgs {
        let shape = TransportShape {
            ranks: 2,
            rank: 0,
            experts: 8,
            hidden: 64,
            max_tokens: 16,
            top: 2,
            dtype: DType::BF16,
            device: 0,
            multiprocessors: 148,
            attention_ranks: 0,
        };
        let tensor = |shape: (usize, usize), dtype| {
            operand(&meta_at(0x4000, shape, dtype).unwrap()).unwrap()
        };
        ExchangeArgs {
            tokens: 4,
            state: tensor((4, 64), DType::BF16),
            ids: tensor((4, 2), DType::U32),
            weights: tensor((4, 2), DType::F32),
            out: tensor((4, 64), DType::BF16),
            ..shape.args(Mode::Dispatch)
        }
    }

    #[test]
    fn an_expert_exchange_needs_a_context() {
        assert!(matches!(
            expert_exchange(dispatch()),
            Err(Error::NoContext {
                operation: "an expert exchange"
            })
        ));
    }

    /// Under a meta context the exchange meets no rank: the launch is keyed and issued nowhere.
    #[test]
    fn a_meta_context_meets_no_rank() {
        // A meeting that ended fails every rank that meets in it, so an exchange that met would
        // fail with the meeting's reason.
        let meeting = Meeting::new(2);
        meeting.end("no rank meets under a meta context");

        let context = Context::meta(None);
        context.set_exchange(None, Some(meeting));
        let _guard = context.enter();

        // A context whose generation states no build keys no module; it met no rank before.
        let refused = expert_exchange(dispatch()).unwrap_err();
        assert!(!matches!(
            refused,
            Error::Collective {
                collective: "meeting",
                ..
            }
        ));
    }

    /// The meeting of a group's ranks before each eager launch that waits on its device for the
    /// other ranks: a rank that reached the launch does not pass while another rank is still
    /// held on the host before it, in every round, and passes once that rank arrives.
    #[test]
    #[expect(
        clippy::disallowed_methods,
        reason = "the ranks of a meeting are threads, which the test starts"
    )]
    fn a_rank_does_not_launch_before_every_rank_of_the_meeting_reached_the_launch() {
        // Two rounds. The early rank reaches each launch at once and reports each launch it
        // issues; the late rank is this thread, held on the host before the launch.
        let meeting = Meeting::new(2);
        let (launched_tx, launched_rx) = mpsc::channel::<crate::Result<()>>();
        let early = {
            let meeting = Arc::clone(&meeting);
            thread::spawn(move || {
                for _ in 0..2 {
                    launched_tx.send(meeting.meet()).unwrap();
                }
            })
        };

        for round in 1..=2 {
            assert!(
                launched_rx
                    .recv_timeout(Duration::from_millis(100))
                    .is_err(),
                "a rank launched in round {round} while the other rank was held on the host"
            );
            meeting
                .meet()
                .expect("the last rank to arrive passes at once");
            launched_rx
                .recv_timeout(Duration::from_secs(20))
                .expect("the waiting rank passes once every rank arrived")
                .expect("a round every rank met in is no error");
        }
        early.join().unwrap();
    }

    /// A rank that waits in a meeting for a rank that does not come is released when the meeting
    /// ends, with the reason, and so is every rank that meets afterwards.
    #[test]
    #[expect(
        clippy::disallowed_methods,
        reason = "the ranks of a meeting are threads, which the test starts"
    )]
    fn an_ended_meeting_fails_the_rank_waiting_in_it_and_every_later_one() {
        let meeting = Meeting::new(2);
        let waiting = {
            let meeting = Arc::clone(&meeting);
            thread::spawn(move || meeting.meet())
        };

        // Whether the end finds the rank already waiting or not yet arrived, the rank fails.
        meeting.end("the epoch of the group's ranks was cancelled");
        let ended = waiting.join().unwrap().unwrap_err();
        assert!(
            matches!(
                &ended,
                Error::Collective { collective: "meeting", problem }
                    if problem.contains("the epoch of the group's ranks was cancelled")
            ),
            "{ended}"
        );

        // The first reason is the one every later rank is told.
        meeting.end("a later reason");
        let later = meeting.meet().unwrap_err();
        assert!(
            later
                .to_string()
                .contains("the epoch of the group's ranks was cancelled"),
            "{later}"
        );
    }

    /// A round that every rank met in releases every rank, also one that the meeting's end found
    /// still asleep: the other ranks of the round launch, so it must launch with them.
    #[test]
    #[expect(
        clippy::disallowed_methods,
        reason = "the ranks of a meeting are threads, which the test starts"
    )]
    fn a_round_every_rank_met_in_passes_though_the_meeting_ends_right_after() {
        let meeting = Meeting::new(2);
        let (arrived_tx, arrived_rx) = mpsc::channel::<()>();
        let waiting = {
            let meeting = Arc::clone(&meeting);
            thread::spawn(move || {
                arrived_tx.send(()).unwrap();
                meeting.meet()
            })
        };
        arrived_rx.recv().unwrap();

        // Whichever of the two ranks arrives last completes the round; the end comes after it.
        meeting.meet().expect("the round completes with this rank");
        meeting.end("a rank stopped after the round");

        waiting
            .join()
            .unwrap()
            .expect("the round completed before the meeting ended");
        assert!(meeting.meet().is_err());
    }

    #[test]
    fn a_collective_moves_a_contiguous_tensor_of_this_backend() {
        let context = Context::meta(None);
        context.set_group(None, 0, 2).unwrap();
        let _guard = context.enter();

        // Every other column of a matrix is not a run of bytes.
        let columns = meta_at(0x4000, (4, 8), DType::F32).unwrap();
        let strided = columns.transpose(0, 1).unwrap();
        assert!(misused(all_reduce(&strided)));

        let host = Tensor::zeros(8, DType::F32, &Device::Cpu).unwrap();
        assert!(matches!(
            all_reduce(&host),
            Err(Error::ForeignTensor { .. })
        ));
    }
}
