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

impl ShadowProfile {
    /// This profile with `other`, the profile of other probe buckets of the same candidate on a
    /// rank of the same launches: every bucket's launch table and every kernel of either, and
    /// the furthest bytes either reached.
    pub(crate) fn join(self, other: ShadowProfile) -> ShadowProfile {
        let mut keys = self.keys;
        keys.extend(other.keys);
        ShadowProfile {
            profiles: self.profiles.join(other.profiles),
            keys,
            peak: self.peak.max(other.peak),
            inputs: self.inputs.max(other.inputs),
        }
    }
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
        let row = columns::slot_row(slot, self.config.slots)?;
        let Some(stream) = self.stream.as_ref() else {
            return Ok(());
        };
        let future = self.slots.future();
        let width = future.dims().get(1).copied().unwrap_or(1);
        if futures.len() > width {
            return Err(Error::Invalid(format!(
                "{} next inputs for a slot whose future row holds {width}",
                futures.len()
            )));
        }
        // The copy writes the first `futures.len() <= width` elements of the slot's row of the
        // future table, `[slots + 1, width]` U32.
        let to = future_row(future, row, width)?.slice(0, std::mem::size_of_val(futures) as u64)?;
        let bytes: &[u8] = bytemuck::cast_slice(futures);
        platform::copy_from_host(&to, bytes, stream)?.wait()?;
        Ok(())
    }

    /// The next inputs of request slot `slot` as the device holds them, after the steps the
    /// runner's stream ran: the slot's row of the future table, the token a decode reads next
    /// and the drafts a proposer wrote after it. Empty for a runner of no device stream.
    ///
    /// # Errors
    ///
    /// A slot the runner holds no state for, or the driver's refusal of the copy.
    pub(crate) fn probe_futures(&self, slot: u32) -> Result<Vec<u32>> {
        let row = columns::slot_row(slot, self.config.slots)?;
        let Some(stream) = self.stream.as_ref() else {
            return Ok(Vec::new());
        };
        let future = self.slots.future();
        let width = future.dims().get(1).copied().unwrap_or(1);
        let mut words = vec![0_u32; width];
        let from = future_row(future, row, width)?;
        platform::copy_to_host(bytemuck::cast_slice_mut(&mut words), &from, stream)?;
        Ok(words)
    }

    /// The length of request slot `slot` as the device holds it, after the steps the runner's
    /// stream ran: the cache positions the slot committed (`Slots::lengths`), which a
    /// verification advances by the drafts its model agreed with and the token after them. Zero
    /// for a runner of no device stream.
    ///
    /// # Errors
    ///
    /// A slot the runner holds no state for, or the driver's refusal of the copy.
    pub(crate) fn probe_length(&self, slot: u32) -> Result<u32> {
        let row = columns::slot_row(slot, self.config.slots)?;
        let Some(stream) = self.stream.as_ref() else {
            return Ok(0);
        };
        // The lengths table is `[slots + 1]` I32; the slot's entry is element `row`.
        let start = u64::from(row) * 4;
        let from = crate::runner::span(self.slots.lengths(), start + 4)?.slice(start, 4)?;
        let mut length = [0_i32; 1];
        platform::copy_to_host(bytemuck::cast_slice_mut(&mut length), &from, stream)?;
        u32::try_from(length[0])
            .map_err(|_| Error::Invariant(format!("slot {slot} holds a length of {}", length[0])))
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
    /// part in the step's collectives alone.
    ///
    /// # Errors
    ///
    /// What the forward or the projection fails with.
    pub(crate) fn shadow_forward(&self, bucket: &Bucket) -> Result<Option<(Tensor, Tensor)>> {
        let (outputs, hidden) = self.forward_step(bucket)?;
        let (Some(chosen), Some(hidden)) = (outputs.into_iter().next(), hidden) else {
            return Ok(None);
        };

        // The projection resolves its calls in the model's modules, as the step's do.
        let _packages = ops::packages::enter(self.model.packages());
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
            graphs.profile_with(bucket, || profiled.shadow_forward(bucket).map(drop))?;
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
    /// `profiles` ([`StepRunner::profile_shadow_model`]). It owns the slot state's device writes,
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
            .over(kernels, region, self.graphs.inputs_bytes(), values)?;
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
