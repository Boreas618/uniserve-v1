//! A causal runner over the rank's arena: the pages of every context a request keeps.
//!
//! The arena belongs to the rank ([`KvCacheMemory`]). This module is the one place its tensors
//! and its per-batch work are joined to a runner, so an engine states neither the tensors a
//! forward is lent nor the order of a batch's page work:
//!
//! - [`StepRunner::over`] builds a runner from the arena: each appended context's page tables,
//!   per-page state and workspace, and what a model that keeps a recurrent state is lent
//!   ([`State`]);
//! - [`page_work`] builds the hook that issues a batch's page work on the runner's stream, in
//!   the order the arena module documents.
//!
//! Both work over an arena that holds no device (`KvCacheMemory::meta`): the runner then
//! computes over meta tensors, and the hook keeps the arena's host tables and issues nothing.

use std::sync::{Arc, Mutex};

use platform::Stream;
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
    let bytes: &[u8] = bytemuck::cast_slice(&all);
    let to = storage.lease().slice(0, bytes.len() as u64)?;
    platform::copy_from_host(&to, bytes, stream)?.wait()?;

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
    /// tables, and for a model that keeps a recurrent state the arena's view, the state table and
    /// the spare pages of the request slots' state rings; `graphs` and `stream` are as
    /// [`StepRunner::new`] takes them.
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

        let runner = Self::new(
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
            true => Some(cache.shape_pages(needed, device)?),
            false => None,
        };
        state(&cache, config, stream, pages)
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
    let ring = StepRunner::ring(config);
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
    let (mut tensors, storage) = constants(&stated, stream)?;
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
    fn holds(&self, counts: crate::memory::pool::StepCounts) -> bool {
        // `[fields, slots, ring − 1]`: the pages of a field are the last two extents.
        let pages = self
            .spares
            .as_ref()
            .map_or(0, |spares| spares.dims()[1..].iter().product::<usize>());
        counts.pages as usize <= pages
    }

    /// The device bytes the state holds beside the arena's: its constants, and the step pages it
    /// holds of its own.
    pub(super) fn bytes(&self) -> u64 {
        let constants: usize = [Some(&self.bytes), self.spares.as_ref()]
            .into_iter()
            .flatten()
            .map(|tensor| tensor.dims().iter().product::<usize>() * 8)
            .sum();
        let pages = self.pages.as_ref().map_or(0, ShapePages::bytes);
        constants as u64 + pages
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
/// - [`PageWork::Copies`]: the arena issues the copies of the pages the batch takes; their
///   events are kept for [`PageWork::Ended`].
/// - [`PageWork::BeforeReplay`]: the batch's state restores are resolved through the tables
///   ([`state_copies`]), each a checkpoint's pages and the live pages of the request that
///   continues from it, and issued, ahead of the forward that reads the live pages.
/// - [`PageWork::Ended`]: the copies issued since the last end are waited for.
/// - [`PageWork::Holds`]: the flag is set when the region is the arena's
///   (`KvCacheMemory::holds`).
pub(crate) fn page_work(cache: Arc<Mutex<KvCacheMemory>>, stream: Option<Stream>) -> PageWorkHook {
    // In-flight copy waits kept for `settle()` barriers; overlapping batches await their own
    // `CopyWait`s on the lander thread and completed entries are pruned on subsequent copy issues.
    let mut copied: Vec<Arc<CopyWait>> = Vec::new();

    Box::new(move |work: PageWork<'_>| {
        let mut cache = lock(&cache);

        match work {
            PageWork::Tables(changes) => cache.apply(changes, stream.as_ref())?,
            PageWork::Moves(moves, completion) => {
                *completion = cache.move_pages(moves, stream.as_ref())?;
            }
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
                cache.trace_forward_pages(batch, tables, stream.as_ref())?;
            }
            PageWork::Ended => {
                for wait in copied.drain(..) {
                    wait.wait()?;
                }
            }
            PageWork::Holds(region, held) => held.set(cache.holds(region)),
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
