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
//! | `future` | U32 `[slots + 1, width]` | the tokens the slot's next step holds: column 0 the token it continues from, the others the tokens a function proposed after it |
//! | `parents` | I32 `[slots + 1, width]` | each future token's parent among the slot's future tokens, −1 for column 0 |
//! | `logical`, `sampling`, `lengths` | I32 `[slots + 1]` | the rotary and draw positions of the slot's first future token, and the slot's length: the cache positions it committed |
//! | `bans` | U32 `[rows, ceil(vocabulary / 32)]` | the ban masks of the step being issued |
//! | `context` | U32 `[slots + 1, width]` | the `width` token ids before the slot's next row, the oldest first (`evoserve::base::token_history`) |
//!
//! The last is held only where a forward reads it: for a model whose layers read token ids
//! (`crate::runner::model::TextModel::token_history`).
//!
//! The tables a forward gathers by a row's slot hold one row more than the request slots: the
//! **padding row**, which a row without a slot gathers. It stays as the state starts it (zero),
//! because the commit (`evoserve::progress::Commit`) and a forward's writes skip a row on no
//! slot.
//!
//! ## Writes
//!
//! The forwards read the tables and the commit kernel advances them. The host writes them at
//! four moments, each as a copy on the runner's stream, ordered before the replay that reads
//! the row:
//!
//! - at construction every table is zeroed;
//! - a batch that starts a request on a slot ([`Slots::start`]) sets the slot's counts to the
//!   request's own history, its future row to no proposal and its parents to a chain, its bias row when the request states a bias or an allowed set,
//!   its context to the ids before the request's first token of the batch, the model's fill
//!   id standing for those before the request's first token, and, when the request's first step
//!   here is a decode, the state the engine that sampled its last token committed;
//! - a batch whose rows ban tokens copies its masks to the head of `bans`
//!   ([`Slots::ban`]);
//! - a shape of the runner whose rows continue from more next input tokens than `future`
//!   holds keeps `future` and `parents` of its own width ([`Slots::with_width`]): they start
//!   with every slot holding no proposal and a chain of parents, and the switch to that shape,
//!   or a rollback from it, hands each slot's next token (column 0) from one future to the other
//!   on the device ([`Slots::carry`]).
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
use evoserve::sampling::ban_words;
use ops::allocator::ALIGNMENT;
use platform::{Event, EventFlags, PinnedBuffer, Stream};
use strum::{EnumCount, EnumIter, IntoEnumIterator as _};
use tensor::{DType, Shape, Tensor};

use super::columns::slot_row;
use crate::error::{Error, Result};
use crate::memory::allocation::Storage;

/// A future column that holds no proposal (`evoserve::progress`): no step computes it, and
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
    Logical,
    Sampling,
    Lengths,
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
            Self::Logical | Self::Sampling | Self::Lengths => ((slots + 1).into(), DType::I32),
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
    logical: Tensor,
    sampling: Tensor,
    lengths: Tensor,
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
    /// The tokens a slot's next step holds: its next token, and the tokens a function may
    /// propose after it.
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
    /// The future tokens' and their parents' memory, when they lie apart from the other tables:
    /// those of a shape of the runner whose rows continue from more next input tokens than the
    /// tables were made for ([`Slots::with_width`]), with the parents' offset in it.
    future: Option<(Arc<Storage>, u64)>,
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
        match (&self.bans, &self.future, table) {
            (Some(bans), _, Table::Bans) => bans.address(),
            (_, Some((future, _)), Table::Future) => future.address(),
            (_, Some((future, parents)), Table::Parents) => future.address() + parents,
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
                    future: device.future.clone(),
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

    /// The bytes one of the future and parents tables of `slots` request slots takes at
    /// `width` next input tokens a slot, its padding row included, aligned as the slot memory's
    /// tables are.
    fn future_table_bytes(slots: u32, width: u32) -> u64 {
        ((u64::from(slots) + 1) * u64::from(width) * 4).next_multiple_of(ALIGNMENT)
    }

    /// The bytes of device memory the future and parents tables of `width` next input tokens a
    /// slot take: what a shape of a wider stride allocates ([`Slots::with_width`]).
    pub(crate) fn future_bytes(&self, width: u32) -> u64 {
        2 * Self::future_table_bytes(self.slots, width)
    }

    /// The tables for a shape of the runner whose rows continue from `width` next input tokens,
    /// more than these tables hold (`Runner::reshape` of a generation that starts speculating,
    /// or speculates over more drafts): every table is shared but the future tokens and their
    /// parents, which the wider shape holds in memory of its own, on the same stream, made
    /// beside the serving tables while those serve. The new tables start as the state starts
    /// (zero) with every slot's row holding no proposal and a chain of parents; a slot's next
    /// token reaches them at the switch ([`Slots::carry`]).
    ///
    /// # Errors
    ///
    /// [`Error::Invalid`] for a width no wider than these tables'; the driver's refusal of the
    /// allocation or of the fills.
    pub(crate) fn with_width(&self, width: u32) -> Result<Self> {
        if width <= self.width {
            return Err(Error::Invalid(format!(
                "slot state of {} next input tokens a slot widened to {width}",
                self.width
            )));
        }
        let shape: Shape = (self.slots as usize + 1, width as usize).into();
        let table_bytes = Self::future_table_bytes(self.slots, width);

        let mut tables = self.tables.clone();
        let device = match &self.device {
            Some(device) => {
                let bytes = usize::try_from(2 * table_bytes)
                    .map_err(|_| Error::Invalid("the slot state is larger than memory".into()))?;
                let storage = Storage::linear(device.stream.device(), bytes)?;
                // SAFETY: the range is the whole allocation, which the value keeps for as long
                // as the tensors over it exist.
                unsafe { platform::memset_d8(storage.address(), 0, bytes, &device.stream) }?;
                // SAFETY: both tensors lie inside the allocation, which the value keeps for as
                // long as the graphs captured over them exist.
                tables.future = unsafe { storage.external(0, shape.clone(), DType::U32) }?;
                // SAFETY: as above, past the future table.
                tables.parents =
                    unsafe { storage.external(table_bytes as usize, shape, DType::I32) }?;
                Some(Device {
                    stream: device.stream.clone(),
                    storage: Arc::clone(&device.storage),
                    bans: device.bans.clone(),
                    future: Some((storage, table_bytes)),
                    offsets: device.offsets,
                    turns: Vec::new(),
                    current: None,
                    retired: Vec::new(),
                })
            }
            None => {
                // SAFETY: a tensor over the meta device has no memory: its address is never
                // read or written.
                tables.future =
                    unsafe { ops::external(0, shape.clone(), DType::U32, &ops::meta()) }?;
                // SAFETY: as above.
                tables.parents = unsafe { ops::external(0, shape, DType::I32, &ops::meta()) }?;
                None
            }
        };

        let widened = Self {
            slots: self.slots,
            vocabulary: self.vocabulary,
            rows: self.rows,
            width,
            tables,
            context: self.context.clone(),
            device,
        };
        widened.unproposed()?;
        Ok(widened)
    }

    /// Hands the slots' next tokens from these tables to `into`, the tables of the shape that
    /// serves from the next step on (`Runner::switch_shape`, `Runner::rollback_shape`), when
    /// the two hold their future tokens apart ([`Slots::with_width`]): each slot's row of
    /// `into` then holds the token its slot continues from, as these tables hold it once the
    /// stream passed every step launched before, and no proposal, its parents a chain. A
    /// proposal these tables hold is dropped, so the slot's next step verifies no drafts. Two
    /// values over the same future tokens hand nothing over. The copies are ordered on the
    /// stream behind the steps launched before and ahead of the next.
    ///
    /// # Errors
    ///
    /// [`Error::Invalid`] for tables of other slots; the driver's refusal of the copies.
    pub(crate) fn carry(&self, into: &Self) -> Result<()> {
        let (Some(device), Some(target)) = (&self.device, &into.device) else {
            return Ok(());
        };
        let (from, to) = (device.address(Table::Future), target.address(Table::Future));
        if from == to {
            return Ok(());
        }
        if self.slots != into.slots {
            return Err(Error::Invalid(format!(
                "slot state of {} slots handed to tables of {}",
                self.slots, into.slots
            )));
        }

        // Column 0 of every row, the padding row's zero included.
        let mut batch = platform::PitchedBatch::new(platform::SourceOrder::Stream);
        batch.push(platform::Pitched {
            destination: to,
            destination_pitch: into.width as usize * 4,
            destination_layer: 0,
            source: from,
            source_pitch: self.width as usize * 4,
            source_layer: 0,
            width: 4,
            height: self.slots as usize + 1,
            depth: 1,
        })?;
        // SAFETY: both ranges are column 0 of every row of a future table these values keep;
        // the source is read in stream order.
        unsafe { batch.submit(&target.stream) }?;
        into.unproposed()
    }

    /// Writes, on the stream, every slot's row of the future tokens past column 0 to no
    /// proposal and of their parents to a chain, as a request's start does ([`Slots::start`]);
    /// the padding row stays as it is.
    fn unproposed(&self) -> Result<()> {
        let Some(device) = &self.device else {
            return Ok(());
        };
        let (rows, pitch) = (self.slots as usize, self.width as usize * 4);
        let (future, parents) = (
            device.address(Table::Future),
            device.address(Table::Parents),
        );

        // SAFETY: every fill is `rows` rows of a table of `slots + 1` rows of `width` words,
        // which this value keeps; column 0 and the padding row are not written.
        unsafe {
            if self.width > 1 {
                platform::memset_2d_d32(
                    future + 4,
                    pitch,
                    NO_PROPOSAL,
                    self.width as usize - 1,
                    rows,
                    &device.stream,
                )?;
            }
            for column in 0..self.width {
                let parent = (column as i32 - 1) as u32;
                platform::memset_2d_d32(
                    parents + u64::from(column) * 4,
                    pitch,
                    parent,
                    1,
                    rows,
                    &device.stream,
                )?;
            }
        }
        Ok(())
    }

    /// The next input tokens a slot's row holds: the widest stride a shape over these tables
    /// continues from.
    pub(crate) const fn width(&self) -> u32 {
        self.width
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
                    future: None,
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
            logical: table(Table::Logical)?,
            sampling: table(Table::Sampling)?,
            lengths: table(Table::Lengths)?,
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

    /// The bytes of device memory the tables take; zero for tables that hold no device.
    pub(crate) fn bytes_held(&self) -> usize {
        self.device
            .as_ref()
            .map_or(0, |device| device.storage.bytes())
    }

    /// The request slots the tables hold a row of: a snapshot's rows ([`Slots::snapshot`]).
    pub(crate) const fn count(&self) -> u32 {
        self.slots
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

    /// The logical positions, `[slots + 1]` I32, the padding row included.
    pub(crate) const fn logical(&self) -> &Tensor {
        &self.tables.logical
    }

    /// The sampling positions, `[slots + 1]` I32, the padding row included.
    pub(crate) const fn sampling(&self) -> &Tensor {
        &self.tables.sampling
    }

    /// The lengths, `[slots + 1]` I32, the padding row included: the cache position
    /// each slot's first future token takes.
    pub(crate) const fn lengths(&self) -> &Tensor {
        &self.tables.lengths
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

    /// The slot state a detached paired forward reads in place of these tables: tables of one
    /// slot per row of the runner's largest bucket (`rows`), each with its padding row, over
    /// device memory of their own on the same stream, zeroed. A paired forward of a batch reads
    /// its rows' slots at rows `0, 1, …` of the snapshot, in the batch's row order, which
    /// [`Slots::copy_rows`] fills from these tables before the forward is handed off.
    ///
    /// The snapshot is part of the rank's standing update room: it is made when the worker
    /// starts and held for as long as the runner (`docs/configuration.md`, `kv_cache_config`).
    ///
    /// # Errors
    ///
    /// The driver's refusal of the allocation or of the fill.
    pub(crate) fn snapshot(&self) -> Result<Self> {
        let stream = self.device.as_ref().map(|device| device.stream.clone());
        let history = self.context.as_ref().map(|(_, history)| *history);

        Self::new(
            stream,
            self.rows,
            self.vocabulary,
            self.rows,
            self.width,
            history,
        )
    }

    /// Copies, on the runner's stream, the slot state a paired forward reads into `snapshot`
    /// ([`Slots::snapshot`]): for each `(slot_row, row)` of `rows`, every table's row `slot_row`
    /// into the snapshot's row `row`, and the head `bans` rows of the ban masks as they stand.
    /// The copies follow what the stream was given before them and precede what it is given
    /// after, so the snapshot holds the state the next step on the stream finds, whatever that
    /// step writes.
    ///
    /// # Errors
    ///
    /// [`Error::Invalid`] for a row past either value's tables or more ban rows than the
    /// snapshot holds; the driver's refusal of the copies.
    pub(crate) fn copy_rows(
        &self,
        snapshot: &Self,
        rows: &[(u32, u32)],
        bans: usize,
    ) -> Result<()> {
        let (Some(device), Some(into)) = (&self.device, &snapshot.device) else {
            return Ok(());
        };
        if bans > snapshot.rows as usize
            || rows
                .iter()
                .any(|&(slot, row)| slot >= self.slots || row >= snapshot.slots)
        {
            return Err(Error::Invalid(format!(
                "a snapshot of {} rows and {bans} ban rows of slot state, for a snapshot of {} \
                 slots",
                rows.len(),
                snapshot.slots
            )));
        }

        let history = self.context.as_ref().map(|(_, history)| *history);
        let extents = (
            self.slots as usize,
            self.vocabulary as usize,
            self.rows as usize,
            self.width as usize,
        );
        let mut batch = platform::CopyBatch::new(platform::SourceOrder::Stream);
        for table in Table::iter() {
            let (shape, dtype) = table.shape(extents, history);
            let Some(&held) = shape.dims().first() else {
                continue;
            };
            if held == 0 {
                continue;
            }
            let element = if dtype == DType::U8 { 1 } else { 4 };
            let row_bytes = shape.elem_count() / held * element;
            let (from, to) = (device.address(table), into.address(table));

            match table {
                // The ban masks are the step's, by logits row: the head rows as they stand.
                Table::Bans if bans > 0 => batch.push(to, from, bans * row_bytes),
                Table::Bans => {}
                _ => {
                    for &(slot, row) in rows {
                        batch.push(
                            to + u64::from(row) * row_bytes as u64,
                            from + u64::from(slot) * row_bytes as u64,
                            row_bytes,
                        );
                    }
                }
            }
        }

        // SAFETY: every source is a row of this value's tables and every destination a row of
        // the snapshot's, both bounded above; the sources are read in stream order.
        unsafe { batch.submit(&device.stream) }?;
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
    ///   position, the row's draw position as the sampling position, and the token's cache
    ///   position as the slot's length. A prefill's commit states the slot's state itself.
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
            // proposal, so no step computes the proposals of the slot's earlier request. Its
            // future tokens start as a chain: each follows the one before it.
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

    /// Starts request slot `slot`'s progress from its row of the progress batch `columns`: the
    /// row's first token, the token another engine committed, as its next token, at that
    /// token's rotary, draw and cache positions. The row's other tokens are the device's.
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

        // The row's draw address names its last token's choice, `count − 1` past its first's.
        let stated = || -> Option<(u32, i32, i32, i32)> {
            let token = usize::try_from(*rows.query_offsets.get(row)?).ok()?;
            let end = usize::try_from(*rows.query_offsets.get(row + 1)?).ok()?;
            let id = u32::try_from(*columns.input_ids.get(token)?).ok()?;
            let last = u64::try_from(end.checked_sub(token)?.checked_sub(1)?).ok()?;
            let sampling = columns.draws.get(row)?.position.checked_sub(last)?;

            Some((
                id,
                *rows.positions.get(token)?,
                i32::try_from(sampling).ok()?,
                *rows.cache_positions.get(token)?,
            ))
        };
        let (id, logical, sampling, length) = stated().ok_or_else(|| {
            Error::Invalid(format!(
                "row {row} of the decode batch states no input token, position, draw or length \
                 that slot {slot} can start from"
            ))
        })?;

        self.write(Table::Future, own * u64::from(self.width) * 4, &[id])?;
        self.write(Table::Logical, own * 4, &[logical])?;
        self.write(Table::Sampling, own * 4, &[sampling])?;
        self.write(Table::Lengths, own * 4, &[length])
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

#[cfg(test)]
mod tests {
    use super::*;
    use platform::DeviceId;

    /// `bytes` bytes at `address` of the stream's device, once the stream passed what it was
    /// given before.
    fn read(stream: &Stream, address: u64, bytes: usize) -> Vec<u8> {
        let host = PinnedBuffer::new(stream.device(), bytes).unwrap();
        // SAFETY: the host buffer holds `bytes`, and the stream is waited for before it is read.
        unsafe { platform::memcpy_async(host.address(), address, bytes, stream) }.unwrap();
        stream.synchronize().unwrap();
        // SAFETY: the copy into the buffer completed.
        let held = unsafe { host.as_slice() };
        held[..bytes].to_vec()
    }

    /// The future tokens and their parents of `slots`, `(future, parents)` row by row, as the
    /// stream left them.
    fn futures(slots: &Slots) -> (Vec<Vec<u32>>, Vec<Vec<i32>>) {
        let device = slots.device.as_ref().unwrap();
        let width = slots.width as usize;
        let bytes = (slots.slots as usize + 1) * width * 4;
        let rows = |table: Table| -> Vec<Vec<u32>> {
            let held = read(&device.stream, device.address(table), bytes);
            let words: &[u32] = bytemuck::cast_slice(&held);
            words.chunks(width).map(<[u32]>::to_vec).collect()
        };
        let parents = rows(Table::Parents)
            .into_iter()
            .map(|row| row.into_iter().map(|word| word as i32).collect())
            .collect();
        (rows(Table::Future), parents)
    }

    /// A shape of a wider stride holds a future of its own, which starts as a request's start
    /// leaves a slot (no proposal, a chain of parents) and leaves the serving tables as they
    /// were; the switch hands it each slot's next token, as the steps launched before left it,
    /// and a rollback hands the token back, dropping the wider future's proposals. Every other
    /// table stays the one both shapes read, and each padding row stays zero.
    #[test]
    #[ignore = "requires a CUDA device"]
    fn a_wider_shape_takes_the_slots_next_tokens_at_the_switch_and_hands_them_back() {
        let stream = Stream::new(DeviceId(0)).unwrap();
        let (slots, vocabulary, rows) = (3, 40, 4);
        let mut serving =
            Slots::new(Some(stream.clone()), slots, vocabulary, rows, 1, None).unwrap();

        // Each slot's next token, as a step's commit leaves it.
        serving.begin().unwrap();
        serving.write(Table::Future, 0, &[11_u32, 12, 13]).unwrap();
        let wider = serving.with_width(4).unwrap();
        assert_eq!(wider.width(), 4);
        let address = |slots: &Slots, table: Table| slots.device.as_ref().unwrap().address(table);
        assert_eq!(
            address(&serving, Table::Counts),
            address(&wider, Table::Counts)
        );
        assert_ne!(
            address(&serving, Table::Future),
            address(&wider, Table::Future)
        );
        assert_eq!(
            futures(&wider),
            (
                vec![vec![0, NO_PROPOSAL, NO_PROPOSAL, NO_PROPOSAL]; 3]
                    .into_iter()
                    .chain([vec![0; 4]])
                    .collect(),
                vec![vec![-1, 0, 1, 2]; 3]
                    .into_iter()
                    .chain([vec![0; 4]])
                    .collect(),
            )
        );

        serving.carry(&wider).unwrap();
        let (future, parents) = futures(&wider);
        assert_eq!(
            future,
            [
                vec![11, NO_PROPOSAL, NO_PROPOSAL, NO_PROPOSAL],
                vec![12, NO_PROPOSAL, NO_PROPOSAL, NO_PROPOSAL],
                vec![13, NO_PROPOSAL, NO_PROPOSAL, NO_PROPOSAL],
                vec![0; 4],
            ]
        );
        assert_eq!(parents[0], [-1, 0, 1, 2]);
        assert_eq!(futures(&serving).0, [vec![11], vec![12], vec![13], vec![0]]);

        // The wider shape serves: its steps advance the slots and propose drafts; a rollback
        // hands the next tokens back alone.
        let device = wider.device.as_ref().unwrap();
        let advanced: [u32; 8] = [21, 5, 22, 6, 23, 7, 0, 0];
        let staged = PinnedBuffer::new(stream.device(), 32).unwrap();
        // SAFETY: the staging holds the 32 bytes copied, and outlives the stream's wait below.
        unsafe {
            std::ptr::copy_nonoverlapping(advanced.as_ptr().cast::<u8>(), staged.as_ptr(), 32);
            // Rows 0 and 1 hold a next token and one draft each in their first two columns.
            for row in 0..2_u64 {
                platform::memcpy_async(
                    device.address(Table::Future) + row * 16,
                    staged.address() + row * 8,
                    8,
                    &stream,
                )
                .unwrap();
            }
        }
        wider.carry(&serving).unwrap();
        stream.synchronize().unwrap();
        assert_eq!(futures(&serving).0, [vec![21], vec![22], vec![13], vec![0]]);
        assert_eq!(futures(&serving).1, [vec![-1], vec![-1], vec![-1], vec![0]]);

        // Two values over one future hand nothing over, and a width no wider is refused.
        serving.carry(&serving.with_rows(2).unwrap()).unwrap();
        assert!(wider.with_width(4).is_err());
    }

    /// A snapshot holds, in the batch's row order, every table's rows the copies name as the
    /// stream found them when the copies ran, the head ban rows as they stood, and a clear
    /// padding row; nothing the stream writes into the runner's tables after the copies reaches
    /// it. That is what a detached paired forward reads while the serving steps advance the
    /// tables.
    #[test]
    #[ignore = "requires a CUDA device"]
    fn a_snapshot_holds_the_rows_the_step_found_and_none_of_the_later_writes() {
        let stream = Stream::new(DeviceId(0)).unwrap();
        let history = TokenHistory { width: 3, fill: 0 };
        let (slots, vocabulary, rows, width) = (6, 40, 4, 2);
        let live = Slots::new(
            Some(stream.clone()),
            slots,
            vocabulary,
            rows,
            width,
            Some(history),
        )
        .unwrap();
        let device = live.device.as_ref().unwrap();
        let (_, bytes) = offsets(&shapes(slots, vocabulary, rows, width, Some(history)));
        let bytes = bytes as usize;

        // Every byte of the runner's tables holds its own pattern before the copies, ...
        let pattern: Vec<u8> = (0..bytes).map(|byte| (byte % 251) as u8 + 1).collect();
        let staged = PinnedBuffer::new(stream.device(), bytes).unwrap();
        // SAFETY: the staging holds `bytes`, copied before the stream reads it, and outlives the
        // test's waits.
        unsafe {
            std::ptr::copy_nonoverlapping(pattern.as_ptr(), staged.as_ptr(), bytes);
            platform::memcpy_async(device.storage.address(), staged.address(), bytes, &stream)
                .unwrap();
        }
        let snapshot = live.snapshot().unwrap();
        live.copy_rows(&snapshot, &[(4, 0), (1, 1), (5, 2)], 3)
            .unwrap();
        // ... and is overwritten right after them.
        // SAFETY: the range is the tables' memory, which the value keeps.
        unsafe { platform::memset_d8(device.storage.address(), 0, bytes, &stream) }.unwrap();
        stream.synchronize().unwrap();

        let into = snapshot.device.as_ref().unwrap();
        let extents = |held: u32| {
            (
                held as usize,
                vocabulary as usize,
                rows as usize,
                width as usize,
            )
        };
        for table in Table::iter() {
            let (shape, dtype) = table.shape(extents(slots), Some(history));
            let (copied, _) = table.shape(extents(snapshot.count()), Some(history));
            let element = if dtype == DType::U8 { 1 } else { 4 };
            let row = shape.elem_count() / shape.dims()[0] * element;
            let held = read(&stream, into.address(table), copied.elem_count() * element);
            let source = |slot: usize| {
                let start = device.offsets[table as usize] as usize + slot * row;
                &pattern[start..start + row]
            };

            match table {
                Table::Bans => assert_eq!(
                    held[..3 * row],
                    pattern[device.offsets[table as usize] as usize..][..3 * row]
                ),
                _ => {
                    for (slot, at) in [(4, 0), (1, 1), (5, 2)] {
                        assert_eq!(&held[at * row..(at + 1) * row], source(slot), "{table:?}");
                    }
                    // A table with a padding row holds it clear.
                    if copied.dims()[0] > snapshot.count() as usize {
                        let padding = snapshot.count() as usize * row;
                        assert!(held[padding..padding + row].iter().all(|byte| *byte == 0));
                    }
                }
            }
        }
    }
}
