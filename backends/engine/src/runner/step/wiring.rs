//! A causal runner over the rank's owner: the KV cache, the recurrent state's blocks included.
//!
//! The cache belongs to the rank ([`KvCacheMemory`]). This module is the one place its tensors
//! and its per-batch work are joined to a runner, so an engine states neither the tensors a
//! forward is lent nor the order of a batch's page work:
//!
//! - [`StepRunner::over`] builds a runner from the cache: each attention group's planes,
//!   pooled page table and workspace, the views of the recurrent state's fields over the pool
//!   (`KvCacheMemory::state_views`), and the scratch page set when the cache opened one;
//! - [`page_work`] builds the hook that issues a batch's page work on the runner's stream, in
//!   the order the cache module documents.
//!
//! Both work over a cache that holds no device (`KvCacheMemory::meta`): the runner then computes
//! over meta tensors, and the hook keeps the cache's host copy of the pooled tables and issues
//! nothing.

use std::sync::{Arc, Mutex};

use crate::batch::Batch;
use crate::batch::cache::LIVE;
use crate::memory::context::state_layers;
use nn::NO_SLOT;
use platform::{Event, Stream};
use storage::runtime::Run;

use super::speculation::DraftPool;
use super::{PageWork, PageWorkHook, StepConfig, StepRunner};
use crate::error::{Error, Result};
use crate::memory::pool::KvCacheMemory;
use crate::memory::tables::BlockTables;
use crate::runner::graphs::Graphs;
use service::lock;

impl StepRunner {
    /// A runner of `model` under `config` over the rank's `cache`.
    ///
    /// The runner is lent every attention group of the cache in the cache's order, with the
    /// group's pooled page table, and the views of the model's state fields over the pool for a
    /// model that keeps a recurrent state; `graphs` and
    /// `stream` are as [`StepRunner::new`] takes them. A cache whose scratch pages are
    /// open lends them for paired forwards, when the config states scratch pages
    /// ([`StepRunner::lend_scratch`]).
    ///
    /// The owners outlive the runner, and their memory is written only on `stream`.
    ///
    /// # Errors
    ///
    /// As [`StepRunner::new`]: a cache of other request slots or pages than the config's,
    /// or one whose state cells are not the model's fields.
    pub(crate) fn over(
        model: Arc<crate::package::PackageModel>,
        config: StepConfig,
        graphs: Graphs,
        stream: Option<Stream>,
        cache: &KvCacheMemory,
    ) -> Result<Self> {
        if cache.slots() != config.slots {
            return Err(Error::Invalid(format!(
                "a runner of {} request slots over a cache of {}",
                config.slots,
                cache.slots()
            )));
        }

        let mut groups = Vec::new();
        for group in attention_groups(cache) {
            groups.push(cache.lend(group, cache.page_table(group)?)?);
        }
        let fields = state_layers(&model.contexts());
        let views = match fields.is_empty() {
            true => None,
            false => Some(cache.state_views(&fields)?),
        };

        let mut runner = Self::new(model, config, graphs, stream, groups, views)?;
        runner.state_table = cache.state_table()?;
        if cache.scratch_capacity() > 0 && runner.config.scratch_pages > 0 {
            runner.lend_scratch(cache)?;
        }
        // A runner over a cache that lays the draft cache out keeps it, whether or not it
        // speculates now: a kernel generation of other drafts verifies over it.
        if runner.config.drafts > 0 || cache.layout().draft_group().is_some() {
            runner.lend_draft(cache)?;
        }
        Ok(runner)
    }

    /// A runner of `model` under `config` over the shared rank `cache`, wiring both the cache's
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
        Ok(runner)
    }

    /// Lends the runner the draft cache of `cache` ([`StepRunner::set_draft_cache`]).
    ///
    /// # Errors
    ///
    /// A cache that keeps no draft group or lies otherwise in the unit pool than the runner's
    /// config states, or what [`StepRunner::set_draft_cache`] refuses.
    pub(crate) fn lend_draft(&mut self, cache: &KvCacheMemory) -> Result<()> {
        let pool = DraftPool::of(cache.layout(), cache.units())?;
        if self.config.draft_pool != Some(pool) {
            return Err(Error::Invalid(format!(
                "the runner's config states the draft pool {:?} and the cache lays it out as \
                 {pool:?}",
                self.config.draft_pool
            )));
        }

        // The drafter's forwards state their rows' pages themselves: the table lent here is
        // not read.
        let unread = attention_groups(cache)
            .next()
            .ok_or_else(|| Error::Invalid("a draft cache beside no attention group".into()))?;
        let draft = cache.lend_draft(cache.page_table(unread)?)?;
        self.set_draft_cache(draft)
    }

    /// Lends the runner the scratch page set `cache` opened, for its paired forwards: each
    /// attention group's planes over the scratch pages, the set's page table, whose row `i`
    /// names the set's pages from page `i` on, and for a model that keeps a recurrent state the
    /// views of its fields over the set.
    ///
    /// # Errors
    ///
    /// A cache whose scratch pages are not open, or what [`StepRunner::set_scratch`]
    /// refuses: a set of other pages than the config's.
    pub(crate) fn lend_scratch(&mut self, cache: &KvCacheMemory) -> Result<()> {
        let table = cache.scratch_table()?;

        let mut groups = Vec::new();
        for group in attention_groups(cache) {
            groups.push(cache.lend_scratch(group, table.clone())?);
        }
        let fields = state_layers(&self.model.contexts());
        let state = match fields.is_empty() {
            true => None,
            false => Some(cache.scratch_state_views(&fields)?),
        };
        self.set_scratch(groups, state)
    }
}

/// The indices of the attention groups of `cache`, in the order a model's layers index them.
fn attention_groups(cache: &KvCacheMemory) -> impl Iterator<Item = usize> + '_ {
    let layout = cache.layout();

    (0..layout.group_count()).filter(|&group| layout.group(group).is_some_and(|g| g.attention()))
}

/// The hook that issues a batch's page work for a runner over `cache`
/// ([`StepRunner::set_page_work`]), on `stream`, the runner's; `None` for a cache that holds
/// no device, whose work is checked, kept in the cache's host copy of the pooled tables and not
/// issued.
///
/// - [`PageWork::Tables`]: the cache applies the device block table's changes: the units the
///   buffer pool allocated are reset, and the pooled rows that changed are written.
/// - [`PageWork::Copies`]: the cache issues the copies of the blocks the batch takes; their
///   events are kept for [`PageWork::Ended`].
/// - [`PageWork::BeforeReplay`]: the batch's state copies are resolved through the tables
///   ([`state_copies`]), each a checkpoint's block and the live block of the request that
///   continues from it, and issued, ahead of the forward that reads the live blocks.
/// - [`PageWork::Ended`]: the copies issued since the last end are waited for.
/// - [`PageWork::Holds`]: the flag is set when the region is the cache's
///   (`KvCacheMemory::holds`).
/// - [`PageWork::BeforeShadow`]: what the rows of a paired forward have cached is copied into
///   the scratch pages each row takes, from the first page the hook is given for it, for every
///   attention group.
pub(crate) fn page_work(cache: Arc<Mutex<KvCacheMemory>>, stream: Option<Stream>) -> PageWorkHook {
    // The events behind the copies issued for the batch being served.
    let mut copied: Vec<Event> = Vec::new();

    Box::new(move |work: PageWork<'_>| {
        let mut cache = lock(&cache);

        match work {
            PageWork::Tables(changes) => cache.apply(changes, stream.as_ref())?,
            PageWork::WillChangeProtection(transitions, changes) => {
                changes.set(cache.will_change_protections(transitions));
            }
            PageWork::Protect(transitions) => cache.apply_protections(transitions)?,
            PageWork::Copies(copies) => {
                // The cache copies a unit's bytes as its own layout holds them: a copy of another
                // encoding is refused, and the worker reports it failed.
                if let Some(copy) = copies.iter().find(|copy| copy.encodings.is_some()) {
                    return Err(Error::Unsupported(format!(
                        "the copies of request {} read a block of another encoding, which the \
                         cache does not convert",
                        copy.request.0
                    )));
                }
                let runs: Vec<(Run, Run)> = copies
                    .iter()
                    .flat_map(|copy| copy.runs.iter().copied())
                    .collect();
                copied.extend(cache.copy(&runs, stream.as_ref())?);
            }
            PageWork::BeforeReplay(batch, tables) => {
                let copies = state_copies(&cache, batch, tables)?;
                if !copies.is_empty() {
                    cache.copy_states(&copies, stream.as_ref())?;
                }
            }
            PageWork::Ended => {
                for event in copied.drain(..) {
                    event.synchronize()?;
                }
            }
            PageWork::Holds(region, held) => held.set(cache.holds(region)),
            PageWork::BeforeShadow(batch, first) => {
                let Some(stream) = &stream else {
                    return Ok(());
                };

                // A row's history is the keys before its own tokens, which the forward writes
                // itself; a row on no slot copies nothing.
                let rows = &batch.columns.rows;
                let slots: Vec<u32> = batch
                    .columns
                    .slots
                    .iter()
                    .map(|slot| u32::try_from(*slot).unwrap_or(NO_SLOT))
                    .collect();
                let lengths: Vec<u32> = rows
                    .seq_lens
                    .iter()
                    .zip(rows.query_offsets.windows(2))
                    .map(|(keys, span)| (keys - (span[1] - span[0])).max(0) as u32)
                    .collect();

                for group in attention_groups(&cache) {
                    cache.copy_history(group, &slots, &lengths, first, stream)?;
                }
            }
        }
        Ok(())
    })
}

/// The state copies of `batch` resolved through `tables`: each the first unit of the checkpoint
/// block its position names in the request slot's table of the state group's class, and the
/// first unit of the slot's live block, at [`LIVE`], which the copy writes before the forward
/// reads it.
///
/// # Errors
///
/// [`Error::Invalid`] for a batch that copies state over a cache without a state group, a
/// checkpoint whose position holds no entry, or a live block that is missing or that a batch may
/// not write: the batch is refused before anything of it is launched.
pub(crate) fn state_copies(
    cache: &KvCacheMemory,
    batch: &Batch,
    tables: &BlockTables,
) -> Result<Vec<(u32, u32)>> {
    let copies = &batch.columns.state_copies;
    if copies.is_empty() {
        return Ok(Vec::new());
    }

    let class = cache
        .layout()
        .state_group()
        .and_then(|group| u8::try_from(group).ok())
        .ok_or_else(|| {
            Error::Invalid(format!(
                "batch {} copies recurrent state, and the cache keeps no state group",
                batch.id.0
            ))
        })?;

    let mut resolved = Vec::with_capacity(copies.len());
    for copy in copies {
        let (_, from, _) = tables.run(copy.slot, class, copy.position).ok_or_else(|| {
            Error::Invalid(format!(
                "batch {} copies the state of slot {} at position {} of class {class}, which \
                 holds no entry",
                batch.id.0, copy.slot, copy.position
            ))
        })?;
        let live = tables
            .run(copy.slot, class, LIVE)
            .filter(|_| tables.writable(copy.slot, class, LIVE));
        let Some((_, to, _)) = live else {
            return Err(Error::Invalid(format!(
                "batch {} restores the state of slot {}, which holds no writable live block",
                batch.id.0, copy.slot
            )));
        };
        resolved.push((from, to));
    }
    Ok(resolved)
}
