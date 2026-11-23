//! The request slots' device state: what a step of a request reads on the device without a
//! host round trip, and what the commit that ends the step advances.
//!
//! One row per request slot of each table, in memory this module owns. Request slot `s`, as
//! the scheduler numbers it from one, owns row `s - 1` (`columns::slot_row`):
//!
//! | Table | Type and extent | Holds |
//! | --- | --- | --- |
//! | `counts` | I32 `[slots, vocabulary]` | how often the slot's request has seen each token |
//! | `bias` | F32 `[slots, vocabulary]` | the request's logit bias, `-inf` outside its allowed set |
//! | `future` | U32 `[slots + 1, width]` | the tokens the slot's next step holds: column 0 the token it continues from, the others the drafter's proposals after it |
//! | `parents` | I32 `[slots + 1, width]` | each future token's parent among the slot's future tokens, −1 for column 0 |
//! | `predicates` | U8 `[slots]` | whether the slot's request continues |
//! | `logical`, `sampling`, `verified` | I32 `[slots + 1]` | the slot's logical and sampling positions and its verified cache length |
//! | `bans` | U32 `[rows, ceil(vocabulary / 32)]` | the ban masks of the step being issued |
//! | `context` | U32 `[slots + 1, width]` | the `width` token ids before the slot's next row, the oldest first (`uniserve::base::token_history`) |
//!
//! The last is held only where a forward reads it: for a model whose layers read token ids
//! (`crate::runner::model::TextModel::token_history`).
//!
//! The tables a forward gathers by a row's slot hold one row more than the request slots: the
//! **padding row**, which a row without a slot gathers. It stays as the state starts it (zero),
//! because a commit is given the tables' request rows alone
//! ([`Slots::committed`]) and a forward's writes skip a row on no slot.
//!
//! ## Writes
//!
//! The forwards read the tables and the commit kernel advances them. The host writes them at
//! three moments, each as a copy on the runner's stream, ordered before the replay that reads
//! the row:
//!
//! - at construction every table is zeroed;
//! - a batch that starts a request on a slot ([`Slots::start`]) sets the slot's counts to the
//!   request's own history, its future row to no proposal and its parents to a chain, its bias row when the request states a bias or an allowed set,
//!   its context to the ids before the request's first token of the batch, the model's fill
//!   id standing for those before the request's first token, and, when the request's first step
//!   here is a decode, the state the engine that sampled its last token committed;
//! - a batch whose rows ban tokens copies its masks to the head of `bans`
//!   ([`Slots::ban`]).
//!
//! The copies read page-locked memory this module keeps until the stream has passed them: a
//! step's writes take a staging turn no copy in flight reads ([`Slots::begin`]). The forwards
//! advance `context` themselves, as the commit advances the other tables (`super` module
//! documentation, the forward).
//!
//! ## Without a device
//!
//! A runner over graphs that hold no device has no stream: the tables are meta tensors, a
//! shape and an element type with no memory, and every write validates its rows and copies
//! nothing.

use std::sync::Arc;

use nn::family::TokenHistory;

use crate::batch::{Columns, NewSlot};
use ops::allocator::ALIGNMENT;
use platform::{Event, EventFlags, PinnedBuffer, Stream};
use strum::{EnumCount, EnumIter, IntoEnumIterator as _};
use tensor::{DType, Shape, Tensor};
use uniserve::sampling::ban_words;

use super::columns::slot_row;
use crate::error::{Error, Result};
use crate::memory::allocation::Storage;

/// A future column that holds no proposal (`uniserve::progress`): no step verifies it, and
/// `prepare_inputs` embeds id 0 for it.
pub(crate) const NO_PROPOSAL: u32 = u32::MAX;

/// The least bytes of page-locked memory the write buffer grows by: a step's small writes
/// (slot starts, a few ban masks) fit one such block.
const WRITE_BLOCK: usize = 1 << 16;

/// One table of the slot memory, declared in the order the tables lie in it: [`Table::iter`]
/// traverses them in that order, and a table's discriminant is its place among them. Every runner
/// holds the tables up to the ban masks ([`Held`]); the context table is held where a forward
/// reads it (module documentation).
#[derive(Clone, Copy, PartialEq, Eq, Debug, EnumCount, EnumIter)]
enum Table {
    Counts,
    Bias,
    Future,
    Parents,
    Predicates,
    Logical,
    Sampling,
    Verified,
    Bans,
    Context,
}

impl Table {
    /// The shape and the element type of the table, for `slots` request slots over a
    /// `vocabulary`-wide logit row, buckets of at most `rows` rows and `width` next input tokens
    /// a slot. `context` states the token history of a model whose layers read token ids; a
    /// table the runner does not hold has no row.
    fn shape(
        self,
        (slots, vocabulary, rows, width): (usize, usize, usize, usize),
        context: Option<TokenHistory>,
    ) -> (Shape, DType) {
        let held = |held: bool| if held { slots + 1 } else { 0 };
        match self {
            Self::Counts => ((slots, vocabulary).into(), DType::I32),
            Self::Bias => ((slots, vocabulary).into(), DType::F32),
            Self::Future => ((slots + 1, width).into(), DType::U32),
            Self::Parents => ((slots + 1, width).into(), DType::I32),
            Self::Predicates => (slots.into(), DType::U8),
            Self::Logical | Self::Sampling | Self::Verified => ((slots + 1).into(), DType::I32),
            Self::Bans => {
                let words = ban_words(vocabulary as u32) as usize;
                ((rows, words).into(), DType::U32)
            }
            Self::Context => {
                let history = context.map_or(0, |history| history.width as usize);
                ((held(context.is_some()), history).into(), DType::U32)
            }
        }
    }
}

/// The tables every runner holds, each over its part of the slot memory.
#[derive(Clone)]
struct Held {
    counts: Tensor,
    bias: Tensor,
    future: Tensor,
    parents: Tensor,
    predicates: Tensor,
    logical: Tensor,
    sampling: Tensor,
    verified: Tensor,
    bans: Tensor,
}

/// The request slots' device state (module documentation).
pub(crate) struct Slots {
    /// Request slots.
    slots: u32,
    /// The width of a logit row.
    vocabulary: u32,
    /// The rows of the largest bucket: the masks `bans` holds.
    rows: u32,
    /// The next input tokens a slot holds: one, and one per draft of a runner that speculates.
    width: u32,
    /// Each table every runner holds.
    tables: Held,
    /// The context table, for a model whose layers read token ids, with the history the model
    /// reads.
    context: Option<(Tensor, TokenHistory)>,
    /// The device side; `None` for a runner whose graphs hold no device.
    device: Option<Device>,
}

/// The memory and the stream of slot state on a GPU.
struct Device {
    /// The stream the runner's graphs replay on: every write is ordered on it.
    stream: Stream,
    /// The tables' memory.
    storage: Arc<Storage>,
    /// The ban masks' memory, when they lie apart from the other tables: those of a shape of the
    /// runner whose buckets hold other rows than the tables were made for ([`Slots::with_rows`]).
    bans: Option<Arc<Storage>>,
    /// Each table's offset in `storage`, by the table's discriminant.
    offsets: [u64; Table::COUNT],
    /// The page-locked staging turns the steps' copies read, as `Readback` keeps its turns: a
    /// step writes into one turn, and a turn is written again only once the event recorded
    /// behind the copies that read it completed. A step never waits for an earlier step's
    /// replay: a step that finds every turn still read takes a new one.
    turns: Vec<Turn>,
    /// The turn the step in progress writes into, from [`Slots::begin`] on.
    current: Option<usize>,
    /// Folded page-locked blocks retained until the next quiescent generation boundary
    /// ([`Slots::drain_retired`] + `platform::reclaim::flush()`) or shutdown so serving never
    /// calls `cuMemFreeHost` on `cuda-reclaim` while TP ranks are in an NCCL collective.
    retired: Vec<PinnedBuffer>,
}

/// One staging turn: the page-locked blocks one step's copies read, and the event recorded on
/// the stream behind them.
struct Turn {
    /// The blocks the turn's step wrote. A step that needs more than the blocks hold adds one;
    /// the blocks are folded into one when a later step takes the turn.
    blocks: Vec<PinnedBuffer>,
    /// The bytes of the last block the turn's step has written.
    used: usize,
    /// Complete once the stream passed every copy that reads the turn; recorded when the next
    /// step begins, behind everything the turn's step enqueued.
    event: Event,
}

impl Turn {
    fn new() -> Self {
        Self {
            blocks: Vec::new(),
            used: 0,
            event: Event::new(EventFlags::default()),
        }
    }
}

impl Device {
    /// The device address of `table`'s first byte.
    fn address(&self, table: Table) -> u64 {
        match (&self.bans, table) {
            (Some(bans), Table::Bans) => bans.address(),
            _ => self.storage.address() + self.offsets[table as usize],
        }
    }
}

/// The shape and the element type of each table, by the table's discriminant (as
/// [`Table::shape`] states them).
fn shapes(
    slots: u32,
    vocabulary: u32,
    rows: u32,
    width: u32,
    context: Option<TokenHistory>,
) -> Vec<(Shape, DType)> {
    let extents = (
        slots as usize,
        vocabulary as usize,
        rows as usize,
        width as usize,
    );
    Table::iter()
        .map(|table| table.shape(extents, context))
        .collect()
}

/// Each table's offset in the slot memory, by the table's discriminant, and the memory's bytes.
fn offsets(shapes: &[(Shape, DType)]) -> ([u64; Table::COUNT], u64) {
    let mut offsets = [0; Table::COUNT];
    let mut bytes = 0_u64;

    for (offset, (shape, dtype)) in offsets.iter_mut().zip(shapes) {
        *offset = bytes;

        let element = if *dtype == DType::U8 { 1 } else { 4 };
        bytes += (shape.elem_count() as u64 * element).next_multiple_of(ALIGNMENT);
    }
    (offsets, bytes)
}

impl Slots {
    /// The same tables, for a forward instance of the runner (`Runner::capturer`): its forward
    /// reads and writes them on the device as the runner's does, and it writes nothing into them
    /// from the host, so it holds none of the means to.
    pub(crate) fn shared(&self) -> Self {
        Self {
            slots: self.slots,
            vocabulary: self.vocabulary,
            rows: self.rows,
            width: self.width,
            tables: self.tables.clone(),
            context: self.context.clone(),
            device: None,
        }
    }

    /// The same tables for a shape of the runner whose buckets hold at most `rows` rows
    /// (`Runner::reshape`): a request's state lies in these tables whatever shape serves it, so
    /// every table is shared but the ban masks, which every step writes before its replay and
    /// which a shape of other rows holds in memory of its own, on the same stream. The two
    /// values write on the stream in turn: the one that serves writes.
    ///
    /// # Errors
    ///
    /// [`Error::Invalid`] for no row; the driver's refusal of the masks' allocation.
    pub(crate) fn with_rows(&self, rows: u32) -> Result<Self> {
        if rows == 0 {
            return Err(Error::Invalid(
                "slot state for buckets of no row holds no ban mask".into(),
            ));
        }
        let words = ban_words(self.vocabulary) as usize;
        let shape: Shape = (rows as usize, words).into();
        let bytes = rows as usize * words * 4;

        let mut tables = self.tables.clone();
        let device = match &self.device {
            Some(device) => {
                let bans = if rows == self.rows {
                    device.bans.clone()
                } else {
                    let storage = Storage::linear(device.stream.device(), bytes)?;
                    // SAFETY: the tensor lies over the whole allocation, which the value keeps
                    // for as long as the graphs captured over the tensor exist.
                    tables.bans = unsafe { storage.external(0, shape, DType::U32) }?;
                    Some(storage)
                };
                Some(Device {
                    stream: device.stream.clone(),
                    storage: Arc::clone(&device.storage),
                    bans,
                    offsets: device.offsets,
                    turns: Vec::new(),
                    current: None,
                    retired: Vec::new(),
                })
            }
            None => {
                // SAFETY: a tensor over the meta device has no memory: its address is never
                // read or written.
                tables.bans = unsafe { ops::external(0, shape, DType::U32, &ops::meta()) }?;
                None
            }
        };

        Ok(Self {
            slots: self.slots,
            vocabulary: self.vocabulary,
            rows,
            width: self.width,
            tables,
            context: self.context.clone(),
            device,
        })
    }

    /// The bytes of device memory the ban masks of buckets of at most `rows` rows take, over a
    /// `vocabulary`-wide logit row: what a shape of other rows allocates ([`Slots::with_rows`]).
    pub(crate) fn ban_bytes(vocabulary: u32, rows: u32) -> u64 {
        u64::from(rows) * u64::from(ban_words(vocabulary)) * 4
    }

    /// The bytes of device memory the state of `slots` request slots takes, over a
    /// `vocabulary`-wide logit row, for buckets of at most `rows` rows and `width` next input
    /// tokens a slot, with the context table of a model that reads the token history
    /// `context`.
    pub(crate) fn bytes(
        slots: u32,
        vocabulary: u32,
        rows: u32,
        width: u32,
        context: Option<TokenHistory>,
    ) -> u64 {
        offsets(&shapes(slots, vocabulary, rows, width, context)).1
    }

    /// The state of `slots` request slots as a runner starts it: every table zeroed. The context
    /// table is held for a model whose layers read the token history `context`.
    ///
    /// `stream` is the stream the runner's graphs replay on, and `None` for graphs that hold
    /// no device: the tables are then meta tensors.
    ///
    /// # Errors
    ///
    /// [`Error::Invalid`] for no slot, an empty vocabulary or no next input token; the
    /// driver's refusal of the allocation or of the fill.
    pub(crate) fn new(
        stream: Option<Stream>,
        slots: u32,
        vocabulary: u32,
        rows: u32,
        width: u32,
        context: Option<TokenHistory>,
    ) -> Result<Self> {
        if slots == 0 || vocabulary == 0 || rows == 0 || width == 0 {
            return Err(Error::Invalid(format!(
                "slot state of {slots} slots over {vocabulary} tokens, for {rows} rows of \
                 {width} next input tokens, holds nothing"
            )));
        }

        let shapes = shapes(slots, vocabulary, rows, width, context);
        let (offsets, bytes) = offsets(&shapes);

        let device = match stream {
            Some(stream) => {
                let bytes = usize::try_from(bytes)
                    .map_err(|_| Error::Invalid("the slot state is larger than memory".into()))?;
                let storage = Storage::linear(stream.device(), bytes)?;

                // A slot has seen no token and holds no bias before its first request, and a
                // fresh allocation holds what its pages held last: the zeros are written on the
                // stream, ahead of the first forward that reads a table.
                //
                // SAFETY: the range is the whole allocation, which this value keeps for as long
                // as the tensors over it exist.
                unsafe { platform::memset_d8(storage.address(), 0, bytes, &stream) }?;

                Some(Device {
                    stream,
                    storage,
                    bans: None,
                    offsets,
                    turns: Vec::new(),
                    current: None,
                    retired: Vec::new(),
                })
            }
            None => None,
        };

        // Each table's tensor over the memory, or a meta tensor for graphs that hold no device.
        let table = |table: Table| -> Result<Tensor> {
            let index = table as usize;
            let (shape, dtype) = shapes[index].clone();
            match &device {
                // SAFETY: this value owns the storage and outlives the tensors' work: the
                // runner that holds it holds the graphs captured over them, and only the copies
                // issued here and the kernels of those graphs write the tables.
                Some(device) => unsafe {
                    device
                        .storage
                        .external(offsets[index] as usize, shape, dtype)
                },
                // SAFETY: a tensor over the meta device has no memory: its address is never
                // read or written.
                None => Ok(unsafe { ops::external(0, shape, dtype, &ops::meta()) }?),
            }
        };

        let held = Held {
            counts: table(Table::Counts)?,
            bias: table(Table::Bias)?,
            future: table(Table::Future)?,
            parents: table(Table::Parents)?,
            predicates: table(Table::Predicates)?,
            logical: table(Table::Logical)?,
            sampling: table(Table::Sampling)?,
            verified: table(Table::Verified)?,
            bans: table(Table::Bans)?,
        };
        let context = context
            .map(|history| Ok::<_, Error>((table(Table::Context)?, history)))
            .transpose()?;

        Ok(Self {
            slots,
            vocabulary,
            rows,
            width,
            tables: held,
            context,
            device,
        })
    }

    /// The count table, `[slots, vocabulary]` I32.
    pub(crate) const fn counts(&self) -> &Tensor {
        &self.tables.counts
    }

    /// The bias table, `[slots, vocabulary]` F32.
    pub(crate) const fn bias(&self) -> &Tensor {
        &self.tables.bias
    }

    /// The next input tokens, `[slots + 1, width]` U32, the padding row included: what a
    /// decode row gathers its input token from.
    pub(crate) const fn future(&self) -> &Tensor {
        &self.tables.future
    }

    /// The future tokens' parents, `[slots + 1, width]` I32, the padding row included: what
    /// `prepare_inputs` walks for each future token's depth.
    pub(crate) const fn parents(&self) -> &Tensor {
        &self.tables.parents
    }

    /// The continuation predicates, `[slots]` U8.
    pub(crate) const fn predicates(&self) -> &Tensor {
        &self.tables.predicates
    }

    /// The logical positions, `[slots + 1]` I32, the padding row included.
    pub(crate) const fn logical(&self) -> &Tensor {
        &self.tables.logical
    }

    /// The sampling positions, `[slots + 1]` I32, the padding row included.
    pub(crate) const fn sampling(&self) -> &Tensor {
        &self.tables.sampling
    }

    /// The verified lengths, `[slots + 1]` I32, the padding row included: the cache position
    /// each slot's first future token takes.
    pub(crate) const fn verified(&self) -> &Tensor {
        &self.tables.verified
    }

    /// The ban masks, `[rows, ceil(vocabulary / 32)]` U32.
    pub(crate) const fn bans(&self) -> &Tensor {
        &self.tables.bans
    }

    /// The context table, `[slots + 1, width]` U32, the padding row included: row `s - 1`
    /// holds the `width` token ids before the next row of request slot `s`, the oldest first.
    /// `None` for a runner whose model reads no token ids.
    pub(crate) fn context(&self) -> Option<&Tensor> {
        self.context.as_ref().map(|(table, _)| table)
    }

    /// The state a commit advances, as `Sampler::commit_` takes it: `[future, predicates,
    /// logical, sampling, verified]` over the request slots alone, so no commit writes the
    /// padding row.
    ///
    /// # Errors
    ///
    /// What the tensor library refuses of a view.
    pub(crate) fn committed(&self) -> Result<[Tensor; 5]> {
        let slots = self.slots as usize;
        let requests = |table: &Tensor| table.narrow(0, 0, slots);

        Ok([
            requests(&self.tables.future)?,
            self.tables.predicates.clone(),
            requests(&self.tables.logical)?,
            requests(&self.tables.sampling)?,
            requests(&self.tables.verified)?,
        ])
    }

    /// The bucket row capacity this slot state's ban masks hold.
    pub(crate) fn rows(&self) -> u32 {
        self.rows
    }

    /// Resets every slot table on the device to zero on the slot state's stream, matching a fresh
    /// [`Slots::new`] allocation.
    ///
    /// # Errors
    ///
    /// [`Error::Invariant`] if called on a read-only [`Slots::shared`] view that owns no device
    /// write path, or the driver's refusal of `memset_d8`.
    pub(crate) fn reset(&mut self) -> Result<()> {
        let Some(device) = &self.device else {
            return Err(Error::Invariant(
                "cannot reset slot state on a shared read-only Slots view without a device stream"
                    .into(),
            ));
        };
        // SAFETY: the range is the whole allocation owned by `device.storage`, ordered on
        // `device.stream` ahead of any subsequent `start` writes or forward kernels.
        unsafe {
            platform::memset_d8(
                device.storage.address(),
                0,
                device.storage.bytes(),
                &device.stream,
            )
        }?;
        Ok(())
    }

    /// Begins a step's writes into a staging turn no copy in flight reads.
    ///
    /// The previous step's turn gets its event, recorded behind everything that step enqueued
    /// on the stream, so it is free again once the stream passed it. The step takes the first
    /// turn whose event completed (a turn never recorded is free), or a new turn: it never
    /// waits for the stream, so a step launched while earlier ones replay is not serialized
    /// behind them.
    ///
    /// # Errors
    ///
    /// When an event cannot be recorded or queried, or the write buffer cannot be allocated.
    pub(crate) fn begin(&mut self) -> Result<()> {
        let Some(device) = &mut self.device else {
            return Ok(());
        };

        if let Some(previous) = device.current.take() {
            device.turns[previous].event.record(&device.stream)?;
        }
        let mut free = None;
        for (index, turn) in device.turns.iter().enumerate() {
            if turn.event.query()? {
                free = Some(index);
                break;
            }
        }
        let index = match free {
            Some(index) => index,
            None => {
                device.turns.push(Turn::new());
                device.turns.len() - 1
            }
        };

        let turn = &mut device.turns[index];
        if turn.blocks.len() > 1 {
            let bytes: usize = turn.blocks.iter().map(PinnedBuffer::len).sum();
            // Grow geometrically and retain old blocks until the next quiescent generation
            // boundary (`drain_retired` + `platform::reclaim::flush()`) so `cuMemFreeHost` never
            // runs on `cuda-reclaim` concurrently with TP NCCL collectives and `cuMemHostAlloc`.
            let grown = PinnedBuffer::new(device.stream.device(), bytes.next_power_of_two())?;
            let old = std::mem::replace(&mut turn.blocks, vec![grown]);
            device.retired.extend(old);
        }
        turn.used = 0;
        device.current = Some(index);
        Ok(())
    }

    /// Whether any folded page-locked staging blocks are retained awaiting quiescent boundary
    /// reclamation.
    pub(crate) fn has_retired(&self) -> bool {
        self.device
            .as_ref()
            .is_some_and(|device| !device.retired.is_empty())
    }

    /// Drops folded page-locked staging blocks retained from earlier growths, returning the number
    /// of buffers released.
    ///
    /// Call only inside a quiescent batch boundary (zero NCCL collectives in flight), followed by
    /// `platform::reclaim::flush()`.
    pub(crate) fn drain_retired(&mut self) -> usize {
        let Some(device) = self.device.as_mut() else {
            return 0;
        };
        let count = device.retired.len();
        device.retired.clear();
        count
    }

    /// Starts the sampling state of the requests a batch starts on their slots, `new_slots`
    /// (`crate::batch::Batch::new_slots`), ahead of the step that reads it; `columns` are the
    /// batch's.
    ///
    /// - Each new slot's counts become its request's own history (`Sampler::count_row`): the
    ///   slot's previous request counted its tokens there, and the request may have generated
    ///   tokens before it reached this runner.
    /// - A request that states a bias or an allowed set has its bias row written
    ///   (`Sampler::bias_row`). A request that states neither leaves the row as it is: none of
    ///   its rows is flagged to read it (`Columns::biased`).
    /// - Where the runner holds them, the slot's context becomes the ids before the request's
    ///   first token of the batch (`NewSlot::context`), led by the model's fill id
    ///   (`nn::family::TokenHistory::fill`) for each position before the request's first
    ///   token.
    /// - In a decode batch (`decode`), a new slot's request continues from a token another
    ///   engine sampled, so the slot's commit state starts as that engine's commit left it:
    ///   the row's input token as the next input token, the token's position as the logical
    ///   position, the row's draw position as the sampling position, the keys before the token
    ///   as the verified length, and the predicate set. A prefill's commit states the slot's
    ///   state itself.
    ///
    /// # Errors
    ///
    /// [`Error::Invalid`] for a slot the runner holds no state for, a new slot of a decode
    /// batch that no row of the batch runs on, a context longer than the model's history, or a
    /// row whose values no slot state holds; the driver's refusal of a copy.
    pub(crate) fn start(
        &mut self,
        columns: &Columns,
        new_slots: &[NewSlot],
        decode: bool,
    ) -> Result<()> {
        let row_bytes = u64::from(self.vocabulary) * 4;

        for new in new_slots {
            let own = slot_row(new.slot, self.slots)?;

            // An empty history is a zeroed row, which the device fills without a copy.
            if new.history.is_empty() {
                self.zero(Table::Counts, u64::from(own) * row_bytes, self.vocabulary)?;
            } else {
                let row = crate::batch::columns::count_row(
                    self.slots,
                    self.vocabulary,
                    own,
                    &new.history,
                )?;
                self.write(Table::Counts, u64::from(own) * row_bytes, &row)?;
            }

            if !new.bias.is_empty() || new.allowed.is_some() {
                let row = crate::batch::columns::bias_row(
                    self.slots,
                    self.vocabulary,
                    own,
                    &new.bias,
                    new.allowed.as_deref(),
                )?;
                self.write(Table::Bias, u64::from(own) * row_bytes, &row)?;
            }

            if let Some((_, history)) = self.context {
                let width = history.width as usize;
                let Some(fill) = width.checked_sub(new.context.len()) else {
                    return Err(Error::Invalid(format!(
                        "a context of {} ids for a model that reads {width} before a token",
                        new.context.len()
                    )));
                };

                let mut row = vec![history.fill; fill];
                row.extend_from_slice(&new.context);
                self.write(
                    Table::Context,
                    u64::from(own) * 4 * u64::from(history.width),
                    &row,
                )?;
            }
            // The slot's request has proposed nothing yet: its future row holds the token it
            // continues from (the commit or the decode start below installs it) and no
            // proposal, so no step verifies the drafts of the slot's earlier request. The
            // drafter proposes a chain: each future token follows the one before it.
            let row = u64::from(own) * 4 * u64::from(self.width);
            let empty = vec![NO_PROPOSAL; self.width as usize - 1];
            self.write(Table::Future, row + 4, &empty)?;

            let chain: Vec<i32> = (-1..self.width as i32 - 1).collect();
            self.write(Table::Parents, row, &chain)?;

            if decode {
                self.start_decode(new.slot, columns)?;
            }
        }
        Ok(())
    }

    /// Copies `masks`, the ban masks of the step being issued in row order
    /// (`sampler::adjustments`), to the head of the mask table. A step that bans nothing
    /// copies nothing: no row then names a mask.
    ///
    /// # Errors
    ///
    /// [`Error::Invalid`] for more masks than the table holds; the driver's refusal.
    pub(crate) fn ban(&mut self, masks: &[u32]) -> Result<()> {
        let words = ban_words(self.vocabulary) as usize;
        if masks.len() > self.rows as usize * words {
            return Err(Error::Invalid(format!(
                "{} ban masks for a runner of {} rows",
                masks.len() / words,
                self.rows
            )));
        }

        self.write(Table::Bans, 0, masks)
    }

    /// Starts request slot `slot`'s commit state from its row of the decode batch `columns`.
    fn start_decode(&mut self, slot: u32, columns: &Columns) -> Result<()> {
        let own = u64::from(slot_row(slot, self.slots)?);
        let rows = &columns.rows;
        let row = columns
            .slots
            .iter()
            .position(|held| u32::try_from(*held).ok() == Some(slot))
            .ok_or_else(|| {
                Error::Invalid(format!("new slot {slot} has no row in its decode batch"))
            })?;

        // A decode row is one token: its query offset is the token's index.
        let stated = || -> Option<(u32, i32, i32, i32)> {
            let token = usize::try_from(*rows.query_offsets.get(row)?).ok()?;
            let id = u32::try_from(*columns.input_ids.get(token)?).ok()?;
            let sampling = i32::try_from(columns.draws.get(row)?.position).ok()?;

            Some((
                id,
                *rows.positions.get(token)?,
                sampling,
                rows.seq_lens.get(row)?.checked_sub(1)?,
            ))
        };
        let (id, logical, sampling, verified) = stated().ok_or_else(|| {
            Error::Invalid(format!(
                "row {row} of the decode batch states no input token, position, draw or length \
                 that slot {slot} can start from"
            ))
        })?;

        self.write(Table::Future, own * u64::from(self.width) * 4, &[id])?;
        self.write(Table::Logical, own * 4, &[logical])?;
        self.write(Table::Sampling, own * 4, &[sampling])?;
        self.write(Table::Verified, own * 4, &[verified])?;
        self.write(Table::Predicates, own, &[1_u8])
    }

    /// Copies `values` to byte `offset` of `table`, on the stream, from the step's staging turn.
    fn write<T: bytemuck::Pod>(&mut self, table: Table, offset: u64, values: &[T]) -> Result<()> {
        let Some(device) = &mut self.device else {
            return Ok(());
        };
        let source: &[u8] = bytemuck::cast_slice(values);
        if source.is_empty() {
            return Ok(());
        }
        let index = device
            .current
            .ok_or(Error::State("slot state was written before its step began"))?;
        let destination = device.address(table) + offset;
        let stream_device = device.stream.device();
        let turn = &mut device.turns[index];

        // The bytes take the next free bytes of the turn's last block, or a block of their own.
        let free = turn
            .blocks
            .last()
            .map_or(0, |block| block.len() - turn.used);
        if source.len() > free {
            let bytes = source.len().max(WRITE_BLOCK);
            turn.blocks.push(PinnedBuffer::new(stream_device, bytes)?);
            turn.used = 0;
        }
        let Some(block) = turn.blocks.last() else {
            return Err(Error::State("the slot state holds no write buffer"));
        };
        let at = turn.used;
        turn.used += source.len();

        // SAFETY: `at + source.len()` bytes lie inside the block, as reserved above, and no
        // copy in flight reads them: the bytes written since `begin` are disjoint, and the turn
        // was taken only once the event behind every earlier copy that read it completed.
        unsafe {
            std::ptr::copy_nonoverlapping(source.as_ptr(), block.as_ptr().add(at), source.len());
        }

        // SAFETY: the destination is `source.len()` bytes of a table of this value's storage,
        // which the callers address by a slot or a row the table holds; the source stays as
        // written until the turn's event, recorded behind the copy, completed (`begin`).
        unsafe {
            platform::memcpy_async(
                destination,
                block.address() + at as u64,
                source.len(),
                &device.stream,
            )
        }?;
        Ok(())
    }

    /// Zeroes `words` 32-bit words at byte `offset` of `table`, on the stream.
    fn zero(&mut self, table: Table, offset: u64, words: u32) -> Result<()> {
        let Some(device) = &mut self.device else {
            return Ok(());
        };
        let destination = device.address(table) + offset;

        // SAFETY: the destination is a row of a table of this value's storage, which the
        // caller addresses by a slot the table holds.
        unsafe { platform::memset_d32(destination, 0, words as usize, &device.stream) }?;
        Ok(())
    }
}
