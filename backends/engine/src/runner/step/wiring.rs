//! A causal runner over the rank's arena: the pages of every context a request keeps.
//!
//! The arena belongs to the rank ([`KvCacheMemory`]). This module is the one place its tensors
//! and its per-batch work are joined to a runner, so an engine states neither the tensors a
//! forward is lent nor the order of a batch's page work:
//!
//! - [`StepRunner::over`] builds a runner from the arena: each appended context's page tables,
//!   per-page state and workspace, what a model that keeps a recurrent state is lent ([`State`]),
//!   and the scratch pages when the arena keeps them;
//! - [`page_work`] builds the hook that issues a batch's page work on the runner's stream, in
//!   the order the arena module documents.
//!
//! Both work over an arena that holds no device (`KvCacheMemory::meta`): the runner then
//! computes over meta tensors, and the hook keeps the arena's host tables and issues nothing.

use std::sync::{Arc, Mutex};

use platform::{CopyBatch, SourceOrder, Stream};
use storage::runtime::Page;
use tensor::{DType, Tensor};

use super::{PageWork, PageWorkHook, State, StepConfig, StepRunner};
use crate::batch::Batch;
use crate::error::{Error, Result};
use crate::memory::allocation::Storage;
use crate::memory::pool::{KvCacheMemory, ShapePages};
use crate::memory::tables::BlockTables;
use crate::runner::CopyWait;
use crate::runner::graphs::Graphs;
use service::lock;

/// The I64 constants a captured forward reads at fixed addresses, each `(values, shape)`, laid
/// one after another in one storage on `stream`'s device, which the returned storage holds and
/// the stream has written when this returns; meta tensors of their shapes for a runner that
/// holds no device. The runner is built with no execution context installed, so the storage is
/// the runner's own rather than the context's.
///
/// # Errors
///
/// The device's refusal of the storage or of the copy.
fn constants(
    values: &[(&[i64], &[usize])],
    stream: Option<&Stream>,
) -> Result<(Vec<Tensor>, Option<Arc<Storage>>)> {
    let Some(stream) = stream else {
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
    let storage = Storage::linear(stream.device(), (all.len() * 8).max(8))?;
    let mut batch = CopyBatch::new(SourceOrder::DuringCall);
    batch.push(storage.address(), all.as_ptr() as u64, all.len() * 8);
    // SAFETY: the destination is the storage just allocated, and `all` is read during the call.
    unsafe { batch.submit(stream) }?;
    stream.synchronize()?;

    let mut offset = 0;
    let mut tensors = Vec::with_capacity(values.len());
    for (values, shape) in values {
        // SAFETY: the range lies in the storage, which the runner's state keeps.
        tensors.push(unsafe { storage.external(offset, shape.to_vec(), DType::I64) }?);
        offset += values.len() * 8;
    }
    Ok((tensors, Some(storage)))
}

impl StepRunner {
    /// A runner of `model` under `config` over the rank's `cache`.
    ///
    /// The runner is lent every appended context of the arena in class order, with its page
    /// tables, and for a model that keeps a recurrent state the arena's view, the state table,
    /// its token pages and, when the arena keeps scratch pages, its scratch state pages; `graphs`
    /// and `stream` are as [`StepRunner::new`] takes them. An arena that keeps scratch pages
    /// lends them for paired forwards when the config states scratch pages.
    ///
    /// The owners outlive the runner, and their memory is written only on `stream`.
    ///
    /// # Errors
    ///
    /// As [`StepRunner::new`]: an arena of other request slots or pages than the config's, or
    /// of fewer step pages than the config's buckets need.
    pub(crate) fn over(
        model: Arc<crate::package::PackageModel>,
        config: StepConfig,
        graphs: Graphs,
        stream: Option<Stream>,
        cache: &KvCacheMemory,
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
        let state = state(cache, &config, stream.as_ref(), None)?;

        let mut runner = Self::new(model, config, graphs, stream, contexts, state)?;
        if cache.scratch_capacity() > 0 && runner.config.scratch_pages > 0 {
            runner.lend_scratch(cache)?;
        }
        Ok(runner)
    }

    /// A runner of `model` under `config` over the shared rank `cache`, wiring both the arena's
    /// lent views and its per-batch page-work hook on `stream`.
    pub(crate) fn over_cache(
        model: Arc<crate::package::PackageModel>,
        config: StepConfig,
        graphs: Graphs,
        stream: Option<Stream>,
        cache: &Arc<Mutex<KvCacheMemory>>,
    ) -> Result<Self> {
        let mut runner = {
            let cache = lock(cache);
            Self::over(model, config, graphs, stream.clone(), &cache)?
        };
        runner.page_work = Some(page_work(Arc::clone(cache), stream));
        runner.arena = Some(Arc::clone(cache));
        Ok(runner)
    }

    /// What a shape of the runner under `config` addresses a recurrent state through: the
    /// arena's step pages when they hold what its steps step through (`StepRunner::step_counts`),
    /// or step pages of its own past them (`KvCacheMemory::shape_pages`), mapped on the device
    /// when `device` and laid out alone for a shape measured over meta tensors. `None` for a model
    /// that keeps no recurrent state.
    ///
    /// A runner built over an arena it does not share ([`StepRunner::over`]) has no arena to take
    /// pages from: its shapes step through what it was lent.
    ///
    /// # Errors
    ///
    /// The arena's refusal of step pages past its own (no spare segment free, or a device
    /// without the room), the device's refusal of the constants; for a runner over an arena it
    /// does not share, a shape that steps through more than it was lent.
    pub(super) fn shape_state(&self, config: &StepConfig, device: bool) -> Result<Option<State>> {
        let stream = if device { self.stream.as_ref() } else { None };
        let Some(arena) = &self.arena else {
            let needed = Self::step_counts(config, true);
            return match &self.state {
                Some(state) if !state.holds(needed) => Err(Error::Unsupported(format!(
                    "a shape whose steps keep the recurrent state after {} tokens and pair {} \
                     rows, over a runner lent fewer step pages and no arena to take more from",
                    needed.tokens, needed.rows
                ))),
                state => Ok(state.clone()),
            };
        };

        let cache = lock(arena);
        let needed = Self::step_counts(config, true);
        let laid = cache.step_counts();
        let pages = match cache.state_table()?.is_some()
            && (needed.tokens > laid.tokens || needed.rows > laid.rows)
        {
            true => Some(cache.shape_pages(needed, device)?),
            false => None,
        };
        state(&cache, config, stream, pages)
    }

    /// Lends the runner the scratch pages `cache` keeps, for its paired forwards: each appended
    /// context's views over its layers' scratch pages and their table.
    ///
    /// # Errors
    ///
    /// An arena that keeps no scratch pages, or what [`StepRunner::set_scratch`] refuses: pages
    /// of other counts than the config's.
    pub(crate) fn lend_scratch(&mut self, cache: &KvCacheMemory) -> Result<()> {
        let mut contexts = Vec::new();
        for (class, _) in cache.layout().appended() {
            let blocks = cache.scratch_blocks(class)?.ok_or(Error::State(
                "the arena keeps no scratch pages to lend a paired forward",
            ))?;
            contexts.push(blocks);
        }
        self.set_scratch(contexts)
    }
}

/// What `cache` lends a runner of `config` of a model that keeps a recurrent state ([`State`]),
/// its constants written on `stream` ([`constants`]); `None` for a model of no overwritten
/// context. The token pages and scratch state pages are `pages`, step pages a shape holds of its
/// own past the arena's, which the state then holds and addresses through their view, or the
/// arena's for `None`.
///
/// # Errors
///
/// Step pages of fewer token or scratch state pages than the config's buckets need.
fn state(
    cache: &KvCacheMemory,
    config: &StepConfig,
    stream: Option<&Stream>,
    pages: Option<ShapePages>,
) -> Result<Option<State>> {
    let Some((table, aligns)) = cache.state_table()? else {
        return Ok(None);
    };
    let layout = cache.layout();
    let fields = layout.fields.len();
    let counts = StepRunner::step_counts(config, true);

    let bytes: Vec<i64> = layout.fields.iter().map(|page| page.bytes as i64).collect();
    let tokens = match counts.tokens {
        0 => None,
        count => {
            let held = match &pages {
                Some(pages) => pages.token_pages(count),
                None => cache.token_pages(count),
            };
            Some(held.ok_or_else(|| {
                Error::Invalid(format!(
                    "the step pages keep fewer token pages than a strided step of {count} \
                     tokens takes"
                ))
            })?)
        }
    };
    let scratch = match counts.rows {
        0 => None,
        rows => {
            let held = match &pages {
                Some(pages) => pages.scratch_state(rows),
                None => cache.scratch_state(rows),
            };
            Some(held.ok_or_else(|| {
                Error::Invalid(format!(
                    "the step pages keep fewer scratch state pages than a paired forward of \
                     {rows} rows takes"
                ))
            })?)
        }
    };

    // The constants in one storage: the page bytes, then the token pages, then the scratch
    // state pages from the scratch view's first byte and from the arena's.
    let field_shape = [fields];
    let token_shape = [fields, counts.tokens as usize];
    let row_shape = [fields, counts.rows as usize];
    let mut stated: Vec<(&[i64], &[usize])> = vec![(&bytes, &field_shape)];
    if let Some(tokens) = &tokens {
        stated.push((tokens, &token_shape));
    }
    if let Some((_, relative, absolute)) = &scratch {
        stated.push((relative, &row_shape));
        stated.push((absolute, &row_shape));
    }
    let (mut tensors, storage) = constants(&stated, stream)?;
    let mut tensors = tensors.drain(..);
    let mut next = || {
        tensors
            .next()
            .ok_or(Error::Invariant("a constant of the state".into()))
    };

    let bytes = next()?;
    let tokens = tokens.map(|_| next()).transpose()?;
    let scratch = match scratch {
        Some((view, _, _)) => Some((view, next()?, next()?)),
        None => None,
    };
    Ok(Some(State {
        arena: pages
            .as_ref()
            .map_or_else(|| cache.view(), ShapePages::view),
        table,
        aligns,
        bytes,
        tokens,
        scratch,
        constants: storage,
        pages,
    }))
}

impl State {
    /// Whether the state's step pages hold what steps of `counts` step through: the token pages
    /// of its largest strided step and the scratch state pages of its largest paired forward.
    fn holds(&self, counts: crate::memory::pool::StepCounts) -> bool {
        // `[fields, tokens]` and `[fields, rows]`: the counts are the second extent.
        let tokens = self.tokens.as_ref().map_or(0, |tokens| tokens.dims()[1]);
        let rows = self
            .scratch
            .as_ref()
            .map_or(0, |(_, rows, _)| rows.dims()[1]);
        counts.tokens as usize <= tokens && counts.rows as usize <= rows
    }

    /// The device bytes the state holds beside the arena's: its constants, and the step pages it
    /// holds of its own.
    pub(super) fn bytes(&self) -> u64 {
        let constants: usize = [Some(&self.bytes), self.tokens.as_ref()]
            .into_iter()
            .flatten()
            .chain(
                self.scratch
                    .iter()
                    .flat_map(|(_, relative, absolute)| [relative, absolute]),
            )
            .map(|tensor| tensor.dims().iter().product::<usize>() * 8)
            .sum();
        let pages = self.pages.as_ref().map_or(0, ShapePages::bytes);
        constants as u64 + pages
    }
}

/// The hook that issues a batch's page work for a runner over `cache`
/// ([`StepRunner::set_page_work`]), on `stream`, the runner's; `None` for an arena that holds
/// no device, whose work is checked, kept in the arena's host tables and not issued.
///
/// - [`PageWork::Tables`]: the arena applies the tables' changes: the per-page state of the pages
///   placed since is reset and the table rows that changed are written.
/// - [`PageWork::Moves`]: the arena copies each moved page to its new place.
/// - [`PageWork::Copies`]: the arena issues the copies of the pages the batch takes; their
///   events are kept for [`PageWork::Ended`].
/// - [`PageWork::BeforeReplay`]: the batch's state restores are resolved through the tables
///   ([`state_copies`]), each a checkpoint's pages and the live pages of the request that
///   continues from it, and issued, ahead of the forward that reads the live pages.
/// - [`PageWork::Ended`]: the copies issued since the last end are waited for.
/// - [`PageWork::Holds`]: the flag is set when the region is the arena's
///   (`KvCacheMemory::holds`).
/// - [`PageWork::BeforeShadow`]: what the rows of a paired forward have cached is copied into
///   the scratch pages each row takes, from the first page the hook is given for it, for every
///   appended context.
pub(crate) fn page_work(cache: Arc<Mutex<KvCacheMemory>>, stream: Option<Stream>) -> PageWorkHook {
    // In-flight copy waits kept for `settle()` barriers; overlapping batches await their own
    // `CopyWait`s on the lander thread and completed entries are pruned on subsequent copy issues.
    let mut copied: Vec<Arc<CopyWait>> = Vec::new();

    Box::new(move |work: PageWork<'_>| {
        let mut cache = lock(&cache);

        match work {
            PageWork::Tables(changes) => cache.apply(changes, stream.as_ref())?,
            PageWork::Moves(moves) => cache.move_pages(moves, stream.as_ref())?,
            PageWork::Copies(copies, waits) => {
                // The arena copies a page's bytes as its own layout holds them: a copy of another
                // encoding is refused, and the worker reports it failed.
                if let Some(copy) = copies.iter().find(|copy| copy.encodings.is_some()) {
                    return Err(Error::Unsupported(format!(
                        "the copies of request {} read a block of another encoding, which the \
                         arena does not convert",
                        copy.request.0
                    )));
                }
                copied.retain(|wait| !wait.is_done());
                let pages: Vec<(Page, Page)> = copies
                    .iter()
                    .flat_map(|copy| copy.pages.iter().copied())
                    .collect();
                for event in cache.copy(&pages, stream.as_ref())? {
                    let wait = Arc::new(CopyWait::new(event));
                    copied.push(Arc::clone(&wait));
                    waits.push(wait);
                }
            }
            PageWork::BeforeReplay(batch, tables) => {
                let restores = state_copies(&cache, batch, tables)?;
                if !restores.is_empty() {
                    cache.copy_states(&restores, stream.as_ref())?;
                }
            }
            PageWork::Ended => {
                for wait in copied.drain(..) {
                    wait.wait()?;
                }
            }
            PageWork::Holds(region, held) => held.set(cache.holds(region)),
            PageWork::LivePages(rows, pages) => *pages = cache.live_pages(rows)?,
            PageWork::BeforeShadow(batch, first, tables) => {
                let Some(stream) = &stream else {
                    return Ok(());
                };
                let history = history(&cache, batch, first, tables)?;
                cache.copy_history(&history, stream)?;
            }
        }
        Ok(())
    })
}

/// What the rows of a paired forward of `batch` have cached, as [`KvCacheMemory::copy_history`]
/// copies it: per row, the first scratch page `first` hands it, and the pages of each appended
/// context its slot holds for the keys before its own tokens, layer by layer. A row on no slot,
/// or of no such key, copies nothing.
///
/// # Errors
///
/// A row whose slot holds no entry at a block its keys reach.
fn history(
    cache: &KvCacheMemory,
    batch: &Batch,
    first: &[u32],
    tables: &BlockTables,
) -> Result<Vec<crate::memory::pool::RowHistory>> {
    let rows = &batch.columns.rows;
    let positions = cache.layout().positions;
    let mut history = Vec::with_capacity(rows.rows());

    let spans = rows.query_offsets.windows(2);
    for (((keys, span), slot), first) in rows
        .seq_lens
        .iter()
        .zip(spans)
        .zip(&batch.columns.slots)
        .zip(first)
    {
        // A row's history is the keys before its own tokens, which the forward writes itself.
        let held = (keys - (span[1] - span[0])).max(0) as u32;
        let Ok(slot) = u32::try_from(*slot) else {
            continue;
        };
        if held == 0 {
            continue;
        }
        let blocks = held.div_ceil(positions);

        let mut classes = Vec::new();
        for (class, appended) in cache.layout().appended() {
            let mut layers = vec![Vec::with_capacity(blocks as usize); appended.layers as usize];
            for block in 0..blocks {
                let pages = tables.own(slot, class, block).ok_or_else(|| {
                    Error::Invalid(format!(
                        "request slot {slot} holds no entry at block {block} of class {class}, \
                         which a paired forward's history reads"
                    ))
                })?;
                for (layer, page) in layers.iter_mut().zip(pages) {
                    layer.push(page);
                }
            }
            classes.push((class, layers));
        }
        history.push((*first, classes));
    }
    Ok(history)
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
    cache: &KvCacheMemory,
    batch: &Batch,
    tables: &BlockTables,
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
            resolved.push((from, to));
        }
    }
    Ok(resolved)
}
