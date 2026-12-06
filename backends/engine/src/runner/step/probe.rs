//! What the resident shadow sandbox runs of a step runner (`process::shadow`): deterministic probe
//! steps over request slots of its own, each issued eagerly, whose chosen tokens and logits the
//! sandbox compares between the serving generation and a candidate.
//!
//! A probe suite is a sequence of steps over the runner's request slots: the sandbox starts the
//! slots once ([`StepRunner::start_probe_slots`]), and each step's columns are laid out in the
//! runner's input block ([`StepRunner::probe_inputs`]) and computed by one eager forward that
//! also projects the logits of every logits row ([`StepRunner::shadow_forward`]). A step commits
//! as a served step does, so a decode continues from the slots' progress on the device the steps
//! before it left. When the candidate's next inputs of a slot differ from the serving
//! generation's (another token chosen at a near tie, or other drafts proposed), the sandbox
//! writes the serving generation's next inputs into the slot ([`StepRunner::set_probe_futures`]),
//! so the following steps of both sides read the same tokens.
//!
//! A generation of another model is profiled and opened over the same slot state, cache and
//! communicators ([`StepRunner::profile_shadow_model`], [`StepRunner::remodel_shadow`]).

use std::collections::BTreeSet;
use std::sync::Arc;

use tensor::Tensor;

use super::StepRunner;
use super::columns::{self, Column};
use crate::batch::{Columns, NewSlot};
use crate::error::{Error, Result};
use crate::memory::tables::BlockTables;
use crate::runner::Forward;
use crate::runner::buckets::Bucket;
use crate::runner::graphs::Profiles;

/// What profiling a candidate model's probe steps found ([`StepRunner::profile_shadow_model`]).
#[derive(Clone)]
pub(crate) struct ShadowProfile {
    /// Each probe bucket's launch table, which the candidate's graphs adopt.
    pub(crate) profiles: Profiles,
    /// Every kernel the probe steps launch, as `(operator, entry)`: the modules the candidate
    /// generation compiles and loads.
    pub(crate) keys: BTreeSet<(std::borrow::Cow<'static, str>, String)>,
    /// The bytes of the region the steps' forwards allocate in (`Graphs::peak`).
    pub(crate) peak: u64,
    /// The bytes of host values one step copies (`Graphs::input_peak`).
    pub(crate) inputs: u64,
}

impl StepRunner {
    /// Starts request slots `slots` for a probe suite whose first step is `columns`: every slot
    /// table is zeroed on the runner's stream, as a fresh runner's are, and each slot starts with
    /// no history, bias or context.
    ///
    /// # Errors
    ///
    /// A runner of no device stream, or what [`super::slots::Slots::start`] refuses.
    pub(crate) fn start_probe_slots(&mut self, columns: &Columns, slots: &[u32]) -> Result<()> {
        self.slots.reset()?;
        self.slots.begin()?;
        let new: Vec<NewSlot> = slots
            .iter()
            .map(|&slot| NewSlot {
                slot,
                history: Vec::new(),
                bias: Vec::new(),
                allowed: None,
                context: Vec::new(),
            })
            .collect();
        self.slots.start(columns, &new, false)
    }

    /// Writes multiple `(slot, futures)` updates asynchronously on the runner's stream and waits
    /// once at the end, avoiding one `cuEventSynchronize` round-trip per forced slot.
    ///
    /// # Errors
    ///
    /// A slot the runner holds no state for, more tokens than the row holds, or the driver's
    /// refusal of any copy.
    pub(crate) fn set_probe_futures_batch(&self, updates: &[(u32, &[u32])]) -> Result<()> {
        if updates.is_empty() {
            return Ok(());
        }
        let Some(stream) = self.stream.as_ref() else {
            return Ok(());
        };
        let future = self.slots.future();
        let width = future.dims().get(1).copied().unwrap_or(1);
        let mut last = None;
        for &(slot, futures) in updates {
            let row = columns::slot_row(slot, self.config.slots)?;
            if futures.len() > width {
                return Err(Error::Invalid(format!(
                    "{} next inputs for a slot whose future row holds {width}",
                    futures.len()
                )));
            }
            let to =
                future_row(future, row, width)?.slice(0, std::mem::size_of_val(futures) as u64)?;
            let bytes: &[u8] = bytemuck::cast_slice(futures);
            last = Some(platform::copy_from_host(&to, bytes, stream)?);
        }
        if let Some(issued) = last {
            issued.wait()?;
        }
        Ok(())
    }

    /// Leases covering the runner's whole `future` (`[slots + 1, width]` U32, with row stride in
    /// elements) and `lengths` (`[slots + 1]` I32) tables so a probe step can enqueue one async
    /// DtoH copy per table behind the forward instead of one synchronous copy per slot.
    ///
    /// # Errors
    ///
    /// A table whose device span cannot be leased.
    pub(crate) fn probe_state_leases(
        &self,
    ) -> Result<(platform::Lease, usize, usize, platform::Lease)> {
        let rows = (self.config.slots as usize) + 1;
        let future = self.slots.future();
        let width = future.dims().get(1).copied().unwrap_or(1);
        let stride = future.stride().first().copied().unwrap_or(width);
        let future_bytes = (rows * stride * std::mem::size_of::<u32>()) as u64;
        let future_lease = crate::runner::span(future, future_bytes)?;
        let lengths_bytes = (rows * std::mem::size_of::<i32>()) as u64;
        let lengths_lease = crate::runner::span(self.slots.lengths(), lengths_bytes)?;
        Ok((future_lease, stride, width, lengths_lease))
    }

    /// Maps a 1-based probe slot id to its row index in `future` / `lengths`.
    pub(crate) fn probe_slot_row(&self, slot: u32) -> Result<usize> {
        Ok(columns::slot_row(slot, self.config.slots)? as usize)
    }

    /// Writes `futures` as the first next inputs of request slot `slot` (the head of the slot's
    /// row of the future table, `Slots::future`: the token a decode of the slot reads next, then
    /// the drafts a verification of it reads after that token), on the runner's stream, and
    /// waits for the write. The columns past `futures` keep what they hold.
    ///
    /// # Errors
    ///
    /// A slot the runner holds no state for, more tokens than the row holds, or the driver's
    /// refusal of the copy.
    pub(crate) fn set_probe_futures(&self, slot: u32, futures: &[u32]) -> Result<()> {
        self.set_probe_futures_batch(&[(slot, futures)])
    }

    /// Lays out the probe step `columns` of `bucket` in `block`, the runner's input block, after
    /// checking every token against `tables`, the sandbox's block tables: a step's token whose
    /// block the slot does not hold writable is refused, as a served batch's is. The cache slot of
    /// every token and each row's state pages are stated on the device from the device tables
    /// the sandbox wrote (`StepRunner::prepare`), as for a served step.
    ///
    /// # Errors
    ///
    /// A token the tables refuse, or what the columns' layout refuses.
    pub(crate) fn probe_inputs(
        &self,
        bucket: &Bucket,
        columns: &Columns,
        tables: &BlockTables,
        block: &mut [u8],
    ) -> Result<()> {
        let refused = columns::refusals(
            &columns.rows,
            tables,
            self.config.page_size,
            self.cache.len() as u32,
        )?;
        if let Some(first) = refused.first() {
            return Err(Error::Invariant(format!(
                "a probe step's token was refused its block: {first:?}"
            )));
        }
        columns::fill(
            (
                &self.layout,
                self.config.slots,
                self.model.vocabulary(),
                self.bounds(),
            ),
            columns,
            bucket,
            block,
        )?;
        Ok(())
    }

    /// The step of `bucket` (`Forward::forward`), with the logits of its logits rows, `[logits,
    /// vocabulary]`, projected from the step's hidden states: `(chosen, logits)`. `None` for a
    /// rank whose step computes no row of its own (a dedicated expert rank's join), which takes
    /// part in the step's collectives alone. It runs through graphs that entered the model's
    /// packages ([`Forward::packages`]): `Graphs::run_shadow_eager` or `Graphs::profile_with`.
    ///
    /// # Errors
    ///
    /// What the forward or the projection fails with.
    pub(crate) fn shadow_forward(&self, bucket: &Bucket) -> Result<Option<(Tensor, Tensor)>> {
        let (outputs, hidden) = self.forward_step(bucket)?;
        let (Some(chosen), Some(hidden)) = (outputs.into_iter().next(), hidden) else {
            return Ok(None);
        };

        let logits_rows = self.column(Column::LogitsRows, bucket.logits() as usize)?;
        let selected = hidden.index_select(&logits_rows, 0)?;
        let logits = self.model.compute_logits(&selected)?;
        Ok(Some((chosen, logits)))
    }

    /// Profiles `model`, a candidate generation's, over this runner's slot state, cache,
    /// communicators and expert union, under `kernels`: every bucket of `buckets` as a probe step
    /// computes it ([`StepRunner::shadow_forward`]), over graphs that hold no device.
    ///
    /// # Errors
    ///
    /// What the candidate's runner policy or a forward refuses.
    pub(crate) fn profile_shadow_model(
        &self,
        model: &Arc<crate::package::PackageModel>,
        kernels: &Arc<ops::Generation>,
        buckets: &[Bucket],
        width: u32,
    ) -> Result<ShadowProfile> {
        let graphs = self
            .graphs
            .measuring(Arc::clone(kernels), self.graphs.inputs_bytes())?;
        let mut profiled = self.remodeled(model, graphs)?;
        let distributed = model.keeps_distributions();
        profiled.slots = match profiled.slots.holds_less(width, distributed) {
            true => profiled.slots.with_future(width, distributed)?,
            false => profiled.slots.keeping(distributed),
        };
        let graphs = Forward::graphs(profiled.as_ref());
        for bucket in buckets {
            graphs.profile_with(bucket, Forward::packages(profiled.as_ref()), || {
                profiled.shadow_forward(bucket).map(drop)
            })?;
        }
        Ok(ShadowProfile {
            profiles: graphs.profiles(),
            keys: graphs.keys(),
            peak: graphs.peak(),
            inputs: graphs.input_peak(),
        })
    }

    /// The runner of `model`, a candidate generation's, over this runner's stream, slot state,
    /// cache, communicators and expert union, computing under `kernels` in `region` (this
    /// runner's region for `None`) with input slots of `values` bytes, its graphs adopting
    /// `profiles` ([`StepRunner::profile_shadow_model`]); its probe steps run eagerly, so its
    /// graphs plan nothing and take no planning region. It owns the slot state's device writes,
    /// as this runner does, so it starts its own probe slots and may replace this runner once
    /// the candidate commits.
    ///
    /// # Errors
    ///
    /// What making the graphs, the runner policy or the ban masks fails with.
    pub(crate) fn remodel_shadow(
        &self,
        model: &Arc<crate::package::PackageModel>,
        kernels: Arc<ops::Generation>,
        (region, values): (Option<platform::Lease>, u64),
        profiles: &Profiles,
        width: u32,
    ) -> Result<Box<Self>> {
        let graphs = self
            .graphs
            .over(kernels, region, self.graphs.inputs_bytes(), (values, 0))?;
        graphs.adopt_profiles(profiles);
        let mut runner = self.remodeled(model, graphs)?;
        // A remodeled instance reads the slot state and writes none of it from the host; the
        // candidate starts its own probe slots, so it holds the means to. When the candidate
        // speculates over more drafts than the serving slots hold, widen its future/parents tables.
        let slots = self.slots.with_rows(self.slots.rows())?;
        let distributed = model.keeps_distributions();
        runner.slots = match slots.holds_less(width, distributed) {
            true => slots.with_future(width, distributed)?,
            false => slots.keeping(distributed),
        };
        runner.stream = self.stream.clone();
        Ok(runner)
    }
}

/// The lease of row `row` of `future`, the future table `[slots + 1, width]` U32: its `width`
/// elements.
///
/// # Errors
///
/// A table over memory no owner lent, or a row past it.
fn future_row(future: &Tensor, row: u32, width: usize) -> Result<platform::Lease> {
    let stride = future.stride().first().copied().unwrap_or(width) as u64;
    let start = u64::from(row) * stride * 4;
    let table = crate::runner::span(future, start + width as u64 * 4)?;
    Ok(table.slice(start, width as u64 * 4)?)
}
