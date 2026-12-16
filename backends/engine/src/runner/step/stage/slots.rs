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
//! | `distributions` | F32 `[slots + 1, width − 1, vocabulary]` | the distribution each proposed future token (columns `1..`) was drawn from |
//! | `logical`, `sampling`, `lengths` | I32 `[slots + 1]` | the rotary and draw positions of the slot's first future token, and the slot's length: the cache positions it committed |
//! | `bans` | U32 `[rows, ceil(vocabulary / 32)]` | the ban masks of the step being issued |
//! | `context` | U32 `[slots + 1, width]` | the `width` token ids before the slot's next row, the oldest first (`hlse::base::token_history`) |
//! | `rotation` | U32 `[slots + 1]` | the page of the slot's recurrent-state ring that holds its state, 0 its live block (`hlse::progress`) |
//!
//! The context table is held only where a forward reads it: for a model whose layers read token
//! ids (`crate::package::PackageModel::token_history`). The distributions table is held only
//! where a verification reads it, for a deployment whose drafter draws its drafts under a rule that
//! judges them by their distributions (`hlse::progress::Acceptance::keeps_distributions`), and
//! a step of more than one next input token a slot. It belongs to the proposals beside it: the
//! commit installs a row's distributions wherever it installs the row's proposal, and a
//! verification reads them in place by the rows `prepare_inputs` names
//! (`hlse::progress::PrepareArgs::draft_rows`). A slot's distributions are read only for the
//! proposed tokens its future holds, so a request's start, which drops its slot's proposal, leaves
//! them as they are.
//!
//! The tables a forward gathers by a row's slot hold one row more than the request slots: the
//! **padding row**, which a row without a slot gathers. It stays as the state starts it (zero),
//! because the commit (`hlse::progress::Commit`) and a forward's writes skip a row on no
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
//!   id standing for those before the request's first token, its state ring's rotation to its
//!   live block, where a restored checkpoint or an imported state is written, and, when the
//!   request's first step here is a decode, the state the engine that sampled its last token
//!   committed;
//! - a batch whose rows ban tokens copies its masks to the head of `bans`
//!   ([`Slots::ban`]);
//! - a shape of the runner whose rows continue from more next input tokens than `future`
//!   holds, or whose verifications read distributions these tables keep none of, keeps
//!   `future`, `parents` and, where it reads them, `distributions` of its own
//!   ([`Slots::with_future`]): they start with every slot holding no proposal and a chain of
//!   parents, and the switch to that shape, or a rollback from it, hands each slot's next token
//!   (column 0) from one future to the other on the device ([`Slots::carry`]), dropping the
//!   proposals with their distributions.
//!
//! The copies read page-locked memory this module keeps until the stream has passed them: a
//! step's writes take a staging turn no copy in flight reads ([`Slots::begin`]). The commit
//! advances `context` with the other tables, by the ids of the positions each row commits
//! (`super` module documentation, the forward).
//!
//! ## Without a device
//!
//! A runner over graphs that hold no device has no stream: the tables are meta tensors, a
//! shape and an element type with no memory, and every write validates its rows and copies
//! nothing.

use std::sync::Arc;

use ops::family::TokenHistory;

use crate::batch::{Columns, NewSlot};
use hlse::sampling::ban_words;
use ops::allocator::ALIGNMENT;
use platform::{Event, Lease, Pending, PinnedBuffer, Recording, Stream};
use strum::{EnumCount, EnumIter, IntoEnumIterator as _};
use tensor::{DType, Shape, Tensor};

use super::columns::slot_row;
use crate::error::{Error, Result};
use crate::storage::allocation::Storage;

/// A future column that holds no proposal (`hlse::progress`): no step computes it, and
/// `prepare_inputs` embeds id 0 for it.
pub(crate) const NO_PROPOSAL: u32 = u32::MAX;

/// One table of the slot memory, declared in the order the tables lie in it: [`Table::iter`]
/// traverses them in that order, and a table's discriminant is its place among them. Every runner
/// holds the tables up to the ban masks ([`Held`]) but the distributions, which are held where a
/// verification reads them; the context table is held where a forward reads it (module
/// documentation).
#[derive(Clone, Copy, PartialEq, Eq, Debug, EnumCount, EnumIter)]
enum Table {
    Counts,
    Bias,
    Future,
    Parents,
    Distributions,
    Logical,
    Sampling,
    Lengths,
    Bans,
    Context,
    Rotation,
}

impl Table {
    /// The shape and the element type of the table, for `slots` request slots over a
    /// `vocabulary`-wide logit row, buckets of at most `rows` rows and `width` next input tokens
    /// a slot. `context` states the token history of a model whose layers read token ids, and
    /// `distributions` whether the slots keep their proposals' distributions; a table the runner
    /// does not hold has no row.
    fn shape(
        self,
        (slots, vocabulary, rows, width): (usize, usize, usize, usize),
        (context, distributions): (Option<TokenHistory>, bool),
    ) -> (Shape, DType) {
        let held = |held: bool| if held { slots + 1 } else { 0 };
        match self {
            Self::Counts => ((slots, vocabulary).into(), DType::I32),
            Self::Bias => ((slots, vocabulary).into(), DType::F32),
            Self::Future => ((slots + 1, width).into(), DType::U32),
            Self::Parents => ((slots + 1, width).into(), DType::I32),
            Self::Distributions => {
                let proposed = width.saturating_sub(1);
                let rows = held(distributions && proposed > 0);
                ((rows, proposed, vocabulary).into(), DType::F32)
            }
            Self::Logical | Self::Sampling | Self::Lengths => ((slots + 1).into(), DType::I32),
            Self::Bans => {
                let words = ban_words(vocabulary as u32) as usize;
                ((rows, words).into(), DType::U32)
            }
            Self::Context => {
                let history = context.map_or(0, |history| history.width as usize);
                ((held(context.is_some()), history).into(), DType::U32)
            }
            Self::Rotation => ((slots + 1).into(), DType::U32),
        }
    }
}

/// The tables every runner holds, each over its part of the slot memory, and the distributions
/// where its verifications read them.
#[derive(Clone)]
struct Held {
    counts: Tensor,
    bias: Tensor,
    future: Tensor,
    parents: Tensor,
    distributions: Option<Tensor>,
    logical: Tensor,
    sampling: Tensor,
    lengths: Tensor,
    bans: Tensor,
    rotation: Tensor,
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
    /// The future tokens', their parents' and their distributions' memory, when they lie apart
    /// from the other tables: those of a shape of the runner whose future holds more than the
    /// tables were made for ([`Slots::with_future`]).
    future: Option<Future>,
    /// Each table's offset in `storage`, by the table's discriminant.
    offsets: [u64; Table::COUNT],
    /// The page-locked staging turns the steps' copies read, as `Readback` keeps its turns: a
    /// step writes into one turn, and a turn is written again only once the point recorded
    /// behind the copies that read it was passed. A step never waits for an earlier step's
    /// replay: a step that finds every turn still read takes a new one, whose one block of the
    /// most a step writes ([`Slots::staging_bytes`]) it carves from the page-locked memory the
    /// rank reserved for its steps, which calls no driver.
    turns: Vec<Turn>,
    /// The turn the step in progress writes into, from [`Slots::begin`] on.
    current: Option<usize>,
}

/// One staging turn: the page-locked block one step's copies read, and those copies.
struct Turn {
    /// The block the turn's steps write, of the most a step writes ([`Slots::staging_bytes`]).
    block: Arc<PinnedBuffer>,
    /// The bytes of the block the turn's step has written.
    used: usize,
    /// The copies and fills the turn's step issued so far, holding their leases.
    copies: Option<Event<Recording>>,
    /// Those copies behind the point recorded when the next step began, behind everything the
    /// turn's step enqueued: the turn is free once it was passed. `None` for a turn never used.
    passed: Option<Event<Pending>>,
}

impl Turn {
    /// A turn over `block`.
    fn new(block: PinnedBuffer) -> Self {
        Self {
            block: Arc::new(block),
            used: 0,
            copies: None,
            passed: None,
        }
    }

    /// Adds `issued` to the turn's step's copies.
    fn hold(&mut self, issued: Event<Recording>) -> Result<()> {
        match &mut self.copies {
            Some(copies) => copies.join(issued)?,
            None => self.copies = Some(issued),
        }
        Ok(())
    }
}

/// The memory of a future that lies apart from the other tables ([`Slots::with_future`]): the
/// future tokens at its start, then their parents and their distributions at these offsets.
#[derive(Clone)]
struct Future {
    storage: Arc<Storage>,
    parents: u64,
    distributions: u64,
}

impl Device {
    /// A lease of the `bytes` from byte `offset` of `table`.
    ///
    /// # Errors
    ///
    /// Bytes past the table's storage.
    fn table(&self, table: Table, offset: u64, bytes: u64) -> Result<Lease> {
        let (storage, start) = match (&self.bans, &self.future, table) {
            (Some(bans), _, Table::Bans) => (bans, 0),
            (_, Some(future), Table::Future) => (&future.storage, 0),
            (_, Some(future), Table::Parents) => (&future.storage, future.parents),
            (_, Some(future), Table::Distributions) => (&future.storage, future.distributions),
            _ => (&self.storage, self.offsets[table as usize]),
        };
        Ok(storage.lease().slice(start + offset, bytes)?)
    }
}

/// The shape and the element type of each table, by the table's discriminant (as
/// [`Table::shape`] states them).
fn shapes(
    slots: u32,
    vocabulary: u32,
    rows: u32,
    width: u32,
    held: (Option<TokenHistory>, bool),
) -> Vec<(Shape, DType)> {
    let extents = (
        slots as usize,
        vocabulary as usize,
        rows as usize,
        width as usize,
    );
    Table::iter()
        .map(|table| table.shape(extents, held))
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
    pub(crate) fn with_rows(&self, background: &platform::Background, rows: u32) -> Result<Self> {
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
                    let storage = Storage::linear(background, device.stream.device(), bytes)?;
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
                })
            }
            None => {
                // SAFETY: a tensor over the meta device has no memory: its address is never
                // read or written; one alignment unit keeps it non-null for planning walks.
                tables.bans = ops::meta_at(ALIGNMENT, shape, DType::U32)?;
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

    /// The bytes the distributions table of `slots` request slots takes at `width` next input
    /// tokens a slot over a `vocabulary`-wide distribution, its padding row included, aligned as
    /// the slot memory's tables are; none where `distributions` states that it is not held.
    fn distribution_bytes(slots: u32, vocabulary: u32, width: u32, distributions: bool) -> u64 {
        let proposed = u64::from(width.saturating_sub(1));
        match distributions {
            true => ((u64::from(slots) + 1) * proposed * u64::from(vocabulary) * 4)
                .next_multiple_of(ALIGNMENT),
            false => 0,
        }
    }

    /// Whether a shape whose rows continue from `width` next input tokens, whose verifications
    /// read draft distributions where `distributions` states it, needs a future of its own
    /// ([`Slots::with_future`]): it is wider than these tables, or it reads distributions of
    /// proposals these tables keep none of.
    pub(crate) fn holds_less(&self, width: u32, distributions: bool) -> bool {
        let reads = distributions && width.max(self.width) > 1;
        width > self.width || (reads && self.tables.distributions.is_none())
    }

    /// The bytes of device memory the future of a shape of `width` next input tokens takes, its
    /// distributions held where `distributions` states it: what a shape that holds more than
    /// these tables allocates ([`Slots::with_future`]).
    pub(crate) fn future_bytes(&self, width: u32, distributions: bool) -> u64 {
        let width = width.max(self.width);
        2 * Self::future_table_bytes(self.slots, width)
            + Self::distribution_bytes(self.slots, self.vocabulary, width, distributions)
    }

    /// The same tables, for a shape over them whose verifications read no draft distribution
    /// where `distributions` states it: it neither reads nor installs the distributions these
    /// tables keep. A shape that reads them reads them as these tables hold them.
    pub(crate) fn keeping(mut self, distributions: bool) -> Self {
        if !distributions {
            self.tables.distributions = None;
        }
        self
    }

    /// The tables for a shape of the runner whose future holds more than these tables'
    /// ([`Slots::holds_less`]): its rows continue from `width` next input tokens, more than these
    /// tables hold (`Runner::reshape` of a generation that starts speculating, or speculates
    /// over more drafts), or its verifications read the distributions of the drafts, which these
    /// tables keep none of (`distributions`). Every table is shared but the future tokens, their
    /// parents and their distributions, which the shape holds in memory of its own at the wider
    /// of the two widths, on the same stream, made beside the serving tables while those serve.
    /// The new tables start as the state starts (zero) with every slot's row holding no proposal
    /// and a chain of parents; a slot's next token reaches them at the switch ([`Slots::carry`]).
    ///
    /// # Errors
    ///
    /// [`Error::Invalid`] for a shape that holds nothing more than these tables; the driver's
    /// refusal of the allocation or of the fills.
    pub(crate) fn with_future(
        &self,
        background: &platform::Background,
        width: u32,
        distributions: bool,
    ) -> Result<Self> {
        if !self.holds_less(width, distributions) {
            return Err(Error::Invalid(format!(
                "slot state of {} next input tokens a slot, {} distributions, holds what a \
                 shape of {width} needs",
                self.width,
                match self.tables.distributions.is_some() {
                    true => "with",
                    false => "without",
                }
            )));
        }
        let width = width.max(self.width);
        let shape: Shape = (self.slots as usize + 1, width as usize).into();
        let table_bytes = Self::future_table_bytes(self.slots, width);
        let distributions = distributions && width > 1;
        let distributed: Shape = (
            self.slots as usize + 1,
            width as usize - 1,
            self.vocabulary as usize,
        )
            .into();
        let bytes = self.future_bytes(width, distributions);

        let mut tables = self.tables.clone();
        let device = match &self.device {
            Some(device) => {
                let bytes = usize::try_from(bytes)
                    .map_err(|_| Error::Invalid("the slot state is larger than memory".into()))?;
                let storage = Storage::linear(background, device.stream.device(), bytes)?;
                drop(platform::fill_u8(
                    &storage.lease().slice(0, bytes as u64)?,
                    0,
                    &device.stream,
                )?);
                // SAFETY: every tensor lies inside the allocation, which the value keeps for as
                // long as the graphs captured over them exist: the future tokens, then their
                // parents, then their distributions.
                tables.future = unsafe { storage.external(0, shape.clone(), DType::U32) }?;
                // SAFETY: as above, past the future table.
                tables.parents =
                    unsafe { storage.external(table_bytes as usize, shape, DType::I32) }?;
                tables.distributions = match distributions {
                    // SAFETY: as above, past the parents table.
                    true => Some(unsafe {
                        storage.external(2 * table_bytes as usize, distributed, DType::F32)
                    }?),
                    false => None,
                };
                Some(Device {
                    stream: device.stream.clone(),
                    storage: Arc::clone(&device.storage),
                    bans: device.bans.clone(),
                    future: Some(Future {
                        storage,
                        parents: table_bytes,
                        distributions: 2 * table_bytes,
                    }),
                    offsets: device.offsets,
                    turns: Vec::new(),
                    current: None,
                })
            }
            None => {
                // SAFETY: a tensor over the meta device has no memory: its address is never
                // read or written; one alignment unit keeps it non-null for planning walks.
                tables.future = ops::meta_at(ALIGNMENT, shape.clone(), DType::U32)?;
                // SAFETY: as above.
                tables.parents = ops::meta_at(ALIGNMENT, shape, DType::I32)?;
                tables.distributions = if distributions {
                    Some(ops::meta_at(ALIGNMENT, distributed, DType::F32)?)
                } else {
                    None
                };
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
    /// the two hold their future tokens apart ([`Slots::with_future`]): each slot's row of
    /// `into` then holds the token its slot continues from, as these tables hold it once the
    /// stream passed every step launched before, and no proposal, its parents a chain. A
    /// proposal these tables hold is dropped with its distributions, so the slot's next step
    /// verifies no drafts. Two values over the same future tokens hand nothing over and keep
    /// the proposals, but where `into` reads distributions these tables did not install
    /// ([`Slots::keeping`]): those proposals are dropped. The copies and fills are ordered on
    /// the stream behind the steps launched before and ahead of the next.
    ///
    /// # Errors
    ///
    /// [`Error::Invalid`] for tables of other slots; the driver's refusal of the copies.
    pub(crate) fn carry(&self, into: &Self) -> Result<()> {
        let (Some(device), Some(target)) = (&self.device, &into.device) else {
            return Ok(());
        };
        let rows = self.slots as usize + 1;
        // Column 0 of every row, the padding row's zero included: rows `width` words apart.
        let span = |width: u32| ((rows - 1) * width as usize * 4 + 4) as u64;
        let from = device.table(Table::Future, 0, span(self.width))?;
        let to = target.table(Table::Future, 0, span(into.width))?;
        if from.address() == to.address() {
            let installed = self.tables.distributions.is_some();
            return match into.tables.distributions.is_some() && !installed {
                true => into.unproposed(),
                false => Ok(()),
            };
        }
        if self.slots != into.slots {
            return Err(Error::Invalid(format!(
                "slot state of {} slots handed to tables of {}",
                self.slots, into.slots
            )));
        }

        let mut batch = platform::PitchedBatch::new();
        batch.push(platform::Pitched {
            destination: to,
            destination_pitch: into.width as usize * 4,
            destination_layer: 0,
            source: from,
            source_pitch: self.width as usize * 4,
            source_layer: 0,
            width: 4,
            height: rows,
            depth: 1,
        })?;
        // The source is read in stream order; the copy holds both tables until the device
        // passed it.
        drop(batch.submit(&target.stream)?);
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
        // `rows` rows of `words` words from byte `column * 4` of a row span this many bytes.
        let span = |words: usize| ((rows - 1) * pitch + words * 4) as u64;

        // Every fill is `rows` rows of a table of `slots + 1` rows of `width` words; column 0
        // and the padding row are not written.
        let mut filled = Event::recording(&device.stream);
        if self.width > 1 {
            let words = self.width as usize - 1;
            let future = device.table(Table::Future, 4, span(words))?;
            filled.join(platform::fill_rows_u32(
                &future,
                pitch,
                words,
                rows,
                NO_PROPOSAL,
                &device.stream,
            )?)?;
        }
        for column in 0..self.width {
            let parent = (column as i32 - 1) as u32;
            let parents = device.table(Table::Parents, u64::from(column) * 4, span(1))?;
            filled.join(platform::fill_rows_u32(
                &parents,
                pitch,
                1,
                rows,
                parent,
                &device.stream,
            )?)?;
        }
        drop(filled);
        Ok(())
    }

    /// The bytes of device memory the state of `slots` request slots takes, over a
    /// `vocabulary`-wide logit row, for buckets of at most `rows` rows and `width` next input
    /// tokens a slot, with the context table of a model that reads the token history `context`
    /// and the distributions table where `distributions` states that the slots keep it.
    pub(crate) fn bytes(
        slots: u32,
        vocabulary: u32,
        rows: u32,
        width: u32,
        held: (Option<TokenHistory>, bool),
    ) -> u64 {
        offsets(&shapes(slots, vocabulary, rows, width, held)).1
    }

    /// The state of `slots` request slots as a runner starts it: every table zeroed. The context
    /// table is held for a model whose layers read the token history `context`, and the
    /// distributions table where `distributions` states that the slots keep it.
    ///
    /// `device` is the capability of the background work that builds the runner, which allocates
    /// the tables, and the stream the runner's graphs replay on; `None` for graphs that hold no
    /// device: the tables are then meta tensors.
    ///
    /// # Errors
    ///
    /// [`Error::Invalid`] for no slot, an empty vocabulary or no next input token; the
    /// driver's refusal of the allocation or of the fill.
    pub(crate) fn new(
        device: Option<(&platform::Background, Stream)>,
        slots: u32,
        vocabulary: u32,
        rows: u32,
        width: u32,
        (context, distributions): (Option<TokenHistory>, bool),
    ) -> Result<Self> {
        if slots == 0 || vocabulary == 0 || rows == 0 || width == 0 {
            return Err(Error::Invalid(format!(
                "slot state of {slots} slots over {vocabulary} tokens, for {rows} rows of \
                 {width} next input tokens, holds nothing"
            )));
        }

        let distributions = distributions && width > 1;
        let shapes = shapes(slots, vocabulary, rows, width, (context, distributions));
        let (offsets, bytes) = offsets(&shapes);

        let device = match device {
            Some((background, stream)) => {
                let bytes = usize::try_from(bytes)
                    .map_err(|_| Error::Invalid("the slot state is larger than memory".into()))?;
                let storage = Storage::linear(background, stream.device(), bytes)?;

                // A slot has seen no token and holds no bias before its first request, and a
                // fresh allocation holds what its pages held last: the zeros are written on the
                // stream, ahead of the first forward that reads a table.
                let mut filled =
                    platform::fill_u8(&storage.lease().slice(0, bytes as u64)?, 0, &stream)?;
                if platform::trace::wants("issue") {
                    let future_len = (shapes[Table::Future as usize].0.elem_count() as u64) * 4;
                    let lengths_len = (shapes[Table::Lengths as usize].0.elem_count() as u64) * 4;
                    let future_slice = storage
                        .lease()
                        .slice(offsets[Table::Future as usize], future_len)?;
                    let lengths_slice = storage
                        .lease()
                        .slice(offsets[Table::Lengths as usize], lengths_len)?;
                    platform::trace::try_step_outputs(&stream, &[&future_slice, &lengths_slice])?;
                    filled.hold(future_slice);
                    filled.hold(lengths_slice);
                }
                drop(filled);

                Some(Device {
                    stream,
                    storage,
                    bans: None,
                    future: None,
                    offsets,
                    turns: Vec::new(),
                    current: None,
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
                // read or written; offsetting from one alignment unit keeps every table non-null
                // and aligned for planning walks.
                None => Ok(ops::meta_at(ALIGNMENT + offsets[index], shape, dtype)?),
            }
        };

        let held = Held {
            counts: table(Table::Counts)?,
            bias: table(Table::Bias)?,
            future: table(Table::Future)?,
            parents: table(Table::Parents)?,
            distributions: distributions
                .then(|| table(Table::Distributions))
                .transpose()?,
            logical: table(Table::Logical)?,
            sampling: table(Table::Sampling)?,
            lengths: table(Table::Lengths)?,
            bans: table(Table::Bans)?,
            rotation: table(Table::Rotation)?,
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

    /// The rows of the buckets this slot state's ban masks hold.
    pub(crate) const fn rows(&self) -> u32 {
        self.rows
    }

    /// Zeroes every table of the slot state on its stream, as a fresh slot state's are: what a
    /// probe suite of the resident shadow sandbox starts from (`ModelRunner::start_probe_slots`).
    ///
    /// # Errors
    ///
    /// [`Error::Invariant`] for a shared view, which writes nothing from the host; the driver's
    /// refusal of the fill.
    pub(crate) fn reset(&mut self) -> Result<()> {
        let Some(device) = &self.device else {
            return Err(Error::Invariant(
                "a shared view of slot state writes nothing from the host".into(),
            ));
        };
        // The whole allocation, ordered on its stream ahead of every later write and forward
        // that reads it — including any separately allocated ban-mask or future-token tables.
        drop(platform::fill_u8(
            &device.storage.lease(),
            0,
            &device.stream,
        )?);
        if let Some(bans) = &device.bans {
            drop(platform::fill_u8(&bans.lease(), 0, &device.stream)?);
        }
        if let Some(future) = &device.future {
            drop(platform::fill_u8(
                &future.storage.lease(),
                0,
                &device.stream,
            )?);
        }
        self.unproposed()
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

    /// The distributions the slots' proposed future tokens were drawn from, `[slots + 1, width −
    /// 1, vocabulary]` F32, the padding row included: what a verification reads its drafts'
    /// distributions from and the commit installs a proposal's into. `None` for slots that keep
    /// none.
    pub(crate) fn distributions(&self) -> Option<&Tensor> {
        self.tables.distributions.as_ref()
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

    /// The rotations of the slots' recurrent-state rings, `[slots + 1]` U32, the padding row
    /// included: the ring page that holds each slot's state, 0 its live block. Every shape of the
    /// runner shares it.
    pub(crate) const fn rotation(&self) -> &Tensor {
        &self.tables.rotation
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

    /// The most bytes one step writes through its staging turn, from the shape of the slot
    /// state alone: every row of the step starts a request on a slot of its own (at most
    /// `min(rows, slots)` new slots), each new slot writing its count and bias rows, its context
    /// row, its future and parent rows and, in a decode batch, its four progress words
    /// ([`Slots::start`]); and the step bans tokens of every row ([`Slots::ban`]). It is the size
    /// of each turn's block, which the rank reserves page-locked memory for, once for each step
    /// its worker keeps in flight.
    pub(crate) fn staging_bytes(&self) -> usize {
        let word = std::mem::size_of::<u32>();
        let vocabulary = self.vocabulary as usize;
        let width = self.width as usize;
        let context = self
            .context
            .as_ref()
            .map_or(0, |(_, history)| history.width as usize);

        // Count row and bias row, context row, the future past its first token, the parents,
        // and the decode start's token, position, draw and length.
        let per_slot = (2 * vocabulary + context + (width - 1) + width + 4) * word;
        let new_slots = self.rows.min(self.slots) as usize;
        let bans = self.rows as usize * ban_words(self.vocabulary) as usize * word;
        (new_slots * per_slot + bans)
            .max(ALIGNMENT as usize)
            .next_multiple_of(ALIGNMENT as usize)
    }

    /// Begins a step's writes into a staging turn no copy in flight reads.
    ///
    /// The previous step's turn gets its event, recorded behind everything that step enqueued
    /// on the stream, so it is free again once the stream passed it. The step takes the first
    /// turn whose event completed (a turn never recorded is free), or a new turn carved from the
    /// rank's page-locked reservation: it never waits for the stream, so a step launched while
    /// earlier ones replay is not serialized behind them, and it calls no driver.
    ///
    /// # Errors
    ///
    /// When an event cannot be recorded or queried, or the reservation holds no room for a new
    /// turn ([`platform::Error::PinnedReserve`]).
    pub(crate) fn begin(&mut self) -> Result<()> {
        let bytes = self.staging_bytes();
        let Some(device) = &mut self.device else {
            return Ok(());
        };

        if let Some(previous) = device.current.take() {
            let turn = &mut device.turns[previous];
            turn.passed = match turn.copies.take() {
                Some(copies) => Some(copies.record()?),
                None => None,
            };
        }
        let mut free = None;
        for (index, turn) in device.turns.iter_mut().enumerate() {
            let passed = match &mut turn.passed {
                Some(passed) => passed.is_complete()?,
                None => true,
            };
            if passed {
                turn.passed = None;
                free = Some(index);
                break;
            }
        }
        let index = match free {
            Some(index) => index,
            None => {
                let block = PinnedBuffer::carve_read_only(device.stream.device(), bytes)?;
                device.turns.push(Turn::new(block));
                device.turns.len() - 1
            }
        };

        device.turns[index].used = 0;
        device.current = Some(index);
        Ok(())
    }

    /// Ends the current step's writes into its staging turn, recording an event behind any
    /// host-to-device copies enqueued from that turn's block so the turn becomes reusable as soon
    /// as the stream passes those copies (before the step's forward even completes). When the step
    /// wrote no host bytes into the turn, the turn is returned immediately with no CUDA event.
    ///
    /// # Errors
    ///
    /// When the driver refuses to record the completion event.
    pub(crate) fn finish(&mut self) -> Result<()> {
        let Some(device) = &mut self.device else {
            return Ok(());
        };
        let Some(current) = device.current.take() else {
            return Ok(());
        };
        let turn = &mut device.turns[current];
        turn.passed = match turn.copies.take() {
            Some(copies) => Some(copies.record()?),
            None => None,
        };
        Ok(())
    }

    /// Starts the sampling state of the requests a batch starts on their slots, `new_slots`
    /// (`crate::batch::ScheduleOutput::new_slots`), ahead of the step that reads it; `columns` are the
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
    ///   (`ops::family::TokenHistory::fill`) for each position before the request's first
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

            // The request's state starts in its live block, where a restored checkpoint or an
            // imported state is written before its first row: the ring the slot's previous
            // request left rotated names a spare page that is not the request's.
            self.zero(Table::Rotation, u64::from(own) * 4, 1)?;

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
        let destination = device.table(table, offset, source.len() as u64)?;
        let stream = device.stream.clone();
        let turn = &mut device.turns[index];

        // The bytes take the next free bytes of the turn's block, which holds the most a step
        // writes ([`Slots::staging_bytes`]).
        let block = Arc::clone(&turn.block);
        if source.len() > block.len() - turn.used {
            return Err(Error::Invariant(format!(
                "a step writes more than the {} bytes of slot state a step writes at most",
                block.len()
            )));
        }
        let at = turn.used;
        turn.used += source.len();

        // SAFETY: `at + source.len()` bytes lie inside the block, as checked above, and no
        // copy in flight reads them: the bytes written since `begin` are disjoint, and the turn
        // was taken only once the event behind every earlier copy that read it completed.
        unsafe {
            std::ptr::copy_nonoverlapping(source.as_ptr(), block.as_ptr().add(at), source.len());
        }

        // The destination is `source.len()` bytes of a table, which the callers address by a slot
        // or a row the table holds; the source stays as written until the point recorded behind
        // the turn's copies was passed (`begin`).
        let staged = block.lease().slice(at as u64, source.len() as u64)?;
        let copied = platform::copy(&destination, &staged, &stream)?;
        turn.hold(copied)
    }

    /// Zeroes `words` 32-bit words at byte `offset` of `table`, on the stream.
    fn zero(&mut self, table: Table, offset: u64, words: u32) -> Result<()> {
        let Some(device) = &mut self.device else {
            return Ok(());
        };
        // The destination is a row of a table, which the caller addresses by a slot the table
        // holds. Device fills read no bytes from the host staging turn's block.
        let destination = device.table(table, offset, u64::from(words) * 4)?;
        drop(platform::fill_u32(&destination, 0, &device.stream)?);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use platform::DeviceId;

    /// `bytes` bytes at `address` of the stream's device, once the stream passed what it was
    /// given before.
    fn read(background: &platform::Background, stream: &Stream, from: &Lease) -> Vec<u8> {
        let mut host = vec![0_u8; from.bytes() as usize];
        platform::copy_to_host(background, &mut host, from, stream).unwrap();
        host
    }

    /// The future tokens and their parents of `slots`, `(future, parents)` row by row, as the
    /// stream left them.
    fn futures(background: &platform::Background, slots: &Slots) -> (Vec<Vec<u32>>, Vec<Vec<i32>>) {
        let device = slots.device.as_ref().unwrap();
        let width = slots.width as usize;
        let bytes = (slots.slots as usize + 1) * width * 4;
        let rows = |table: Table| -> Vec<Vec<u32>> {
            let held = read(
                background,
                &device.stream,
                &device.table(table, 0, bytes as u64).unwrap(),
            );
            let words: &[u32] = bytemuck::cast_slice(&held);
            words.chunks(width).map(<[u32]>::to_vec).collect()
        };
        let parents = rows(Table::Parents)
            .into_iter()
            .map(|row| row.into_iter().map(|word| word as i32).collect())
            .collect();
        (rows(Table::Future), parents)
    }

    /// The slot memory counts the draft distributions, `[slots + 1, width − 1, vocabulary]` F32,
    /// exactly where the slots keep them and a slot's next step holds proposed tokens, so they
    /// come out of what the cache is given.
    #[test]
    fn the_slot_memory_holds_draft_distributions_only_where_verifications_read_them() {
        let (slots, vocabulary, rows) = (3, 40, 4);
        let bytes = |width, distributions| {
            Slots::bytes(slots, vocabulary, rows, width, (None, distributions))
        };

        let table = (4 * 3 * 40 * 4_u64).next_multiple_of(ALIGNMENT);
        assert_eq!(bytes(4, true) - bytes(4, false), table);
        assert_eq!(bytes(1, true), bytes(1, false));
    }

    /// A shape whose verifications read draft distributions the serving slots keep none of holds
    /// a future of its own at the serving width, its distributions with it; a shape over slots
    /// that keep them reads them in place, and one that reads none leaves them alone.
    #[test]
    fn a_shape_that_reads_draft_distributions_holds_a_future_that_keeps_them() {
        platform::background::run(platform::Admission::Immediate, |background| {
            let serving = Slots::new(None, 3, 40, 4, 4, (None, false)).unwrap();
            assert!(serving.distributions().is_none());
            assert!(!serving.holds_less(4, false));
            assert!(serving.holds_less(2, true));

            let reading = serving.with_future(background, 2, true).unwrap();
            assert_eq!(reading.future().dims()[1], 4);
            assert_eq!(reading.distributions().unwrap().dims(), [4, 3, 40]);
            assert_eq!(
                serving.future_bytes(2, true) - serving.future_bytes(2, false),
                (4 * 3 * 40 * 4_u64).next_multiple_of(ALIGNMENT)
            );

            assert!(!reading.holds_less(4, true));
            assert!(reading.with_future(background, 4, true).is_err());
            assert!(reading.shared().keeping(false).distributions().is_none());
            assert!(reading.shared().keeping(true).distributions().is_some());
        });
    }

    /// A shape of a wider stride holds a future of its own, which starts as a request's start
    /// leaves a slot (no proposal, a chain of parents) and leaves the serving tables as they
    /// were; the switch hands it each slot's next token, as the steps launched before left it,
    /// and a rollback hands the token back, dropping the wider future's proposals. Every other
    /// table stays the one both shapes read, and each padding row stays zero.
    #[test]
    #[ignore = "[hw:gpu1] requires a CUDA device"]
    fn a_wider_shape_takes_the_slots_next_tokens_at_the_switch_and_hands_them_back() {
        platform::background::run(platform::Admission::Immediate, |background| {
            let stream = Stream::with_least_priority(DeviceId(0)).unwrap();
            let (slots, vocabulary, rows) = (3, 40, 4);
            let mut serving = Slots::new(
                Some((background, stream.clone())),
                slots,
                vocabulary,
                rows,
                1,
                (None, false),
            )
            .unwrap();
            // A step's staging turn is carved from the page-locked memory reserved for the steps.
            let reserved =
                platform::reserve_pinned(background, DeviceId(0), serving.staging_bytes()).unwrap();
            let _staging = reserved.enter();

            // Each slot's next token, as a step's commit leaves it.
            serving.begin().unwrap();
            serving.write(Table::Future, 0, &[11_u32, 12, 13]).unwrap();
            serving.finish().unwrap();
            let wider = serving.with_future(background, 4, false).unwrap();
            assert_eq!(wider.future().dims()[1], 4);
            let address = |slots: &Slots, table: Table| {
                let device = slots.device.as_ref().unwrap();
                device.table(table, 0, 4).unwrap().address()
            };
            assert_eq!(
                address(&serving, Table::Counts),
                address(&wider, Table::Counts)
            );
            assert_ne!(
                address(&serving, Table::Future),
                address(&wider, Table::Future)
            );
            assert_eq!(
                futures(background, &wider),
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
            let (future, parents) = futures(background, &wider);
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
            assert_eq!(
                futures(background, &serving).0,
                [vec![11], vec![12], vec![13], vec![0]]
            );

            // The wider shape serves: its steps advance the slots and propose drafts; a rollback
            // hands the next tokens back alone.
            let device = wider.device.as_ref().unwrap();
            let advanced: [u32; 8] = [21, 5, 22, 6, 23, 7, 0, 0];
            let staged: &[u8] = bytemuck::cast_slice(&advanced);
            // Rows 0 and 1 hold a next token and one draft each in their first two columns.
            for row in 0..2_u64 {
                let to = device.table(Table::Future, row * 16, 8).unwrap();
                let from = &staged[row as usize * 8..][..8];
                drop(platform::copy_from_host(background, &to, from, &stream).unwrap());
            }
            wider.carry(&serving).unwrap();
            stream.synchronize().unwrap();
            assert_eq!(
                futures(background, &serving).0,
                [vec![21], vec![22], vec![13], vec![0]]
            );
            assert_eq!(
                futures(background, &serving).1,
                [vec![-1], vec![-1], vec![-1], vec![0]]
            );

            // Two values over one future hand nothing over, and a width no wider is refused.
            serving
                .carry(&serving.with_rows(background, 2).unwrap())
                .unwrap();
            assert!(wider.with_future(background, 4, false).is_err());
        });
    }
}
