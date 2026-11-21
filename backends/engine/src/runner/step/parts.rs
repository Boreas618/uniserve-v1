//! A step cut into microbatches: the model's step computed once a part of the bucket's rows, the
//! parts interleaved so that one part's collectives run while another part computes.
//!
//! A bucket states how many parts its steps are cut into (`Bucket::microbatches`, the runner's
//! answer). Only a bucket whose rows lie at one stride is cut: a decode's or a verification's,
//! whose row `r` holds tokens `r · span .. (r + 1) · span` (`nn::TokenBatch::span`). Its rows are
//! cut into consecutive runs ([`split`]), each part's batch is a view of the step's
//! (`nn::TokenBatch::part`, `Sampling::part`, each attention group's page-table rows), and the
//! parts' outputs are joined back in row order, so the forward around the model's step (the
//! inputs `prepare_inputs` computes before it, the commit after it) reads and writes the step's
//! whole rows as an uncut step does. `ops::microbatch::interleave` orders the parts' device work.
//!
//! A join, the forward of one row that holds no token, is computed once a part: its exchanges
//! meet those of every part the other members of the union cut their step into.

use std::ops::Range;

use nn::{ExpertExchange, TokenBatch};
use tensor::Tensor;

use super::StepRunner;
use crate::error::{Error, Result};
use crate::memory::pool::Blocks;
use crate::package::StepOutput;
use crate::runner::model::{Sampling, StateViews};

/// The rows of each of `parts` parts of a step of `rows` rows: consecutive runs in row order, each
/// row in exactly one, the first `rows % parts` of them one row longer than the others.
///
/// # Errors
///
/// [`Error::Invalid`] for no part, or more parts than rows.
pub(crate) fn split(rows: u32, parts: u32) -> Result<Vec<Range<u32>>> {
    if parts == 0 || parts > rows {
        return Err(Error::Invalid(format!(
            "a step of {rows} rows cut into {parts} parts of at least one row each"
        )));
    }

    let (base, longer) = (rows / parts, rows % parts);
    let mut start = 0;
    Ok((0..parts)
        .map(|part| {
            let length = base + u32::from(part < longer);
            let range = start..start + length;
            start += length;
            range
        })
        .collect())
}

/// What one step of the model computes over: its batch, the tensors its call is lent (the input
/// ids, the logits rows and the sampling parameters), its appended contexts, its overwritten
/// state, its exchange and its sampling record.
pub(super) struct Step<'a> {
    pub(super) function: &'a str,
    pub(super) batch: &'a TokenBatch,
    pub(super) inputs: (&'a Tensor, &'a Tensor, &'a Tensor),
    pub(super) pages: &'a [Blocks],
    pub(super) state: Option<&'a StateViews>,
    pub(super) exchange: Option<&'a ExpertExchange>,
    pub(super) record: &'a Sampling,
}

impl StepRunner {
    /// Computes the model's step of `step` in `parts` parts (module documentation), or whole for
    /// one; `joins` states a join's forward, which every part computes whole.
    ///
    /// # Errors
    ///
    /// [`Error::Invalid`] for a batch that is not laid out at one stride or has fewer rows than
    /// parts; what the model, a part's views or the parts' order refuse.
    pub(super) fn step_model(
        &self,
        step: &Step<'_>,
        parts: u32,
        joins: bool,
    ) -> Result<StepOutput> {
        if parts <= 1 {
            return self.step_part(step);
        }

        // A join holds no token: each part is the whole forward, whose exchanges send nothing of
        // this member's and serve the rows the others route to it.
        if joins {
            let mut outputs =
                ops::microbatch::interleave(parts as usize, |_| self.step_part(step))?;
            return outputs
                .pop()
                .ok_or_else(|| Error::Invariant("a join of no parts".into()));
        }

        let batch = step.batch;
        let span = batch.span();
        if span == 0 {
            return Err(Error::Invalid(format!(
                "a step of `{}` whose rows lie at no one stride, cut into {parts} parts",
                step.function
            )));
        }
        let rows = split(batch.rows() as u32, parts)?;

        // A verification samples each token of its rows, a decode each row.
        let (ids, logits_rows, sampling) = step.inputs;
        let per_token = logits_rows.elem_count() == batch.tokens();

        let outputs = ops::microbatch::interleave(rows.len(), |index| {
            let rows = rows[index].start as usize..rows[index].end as usize;
            let tokens = rows.start * span..rows.end * span;
            let sampled = match per_token {
                true => tokens.clone(),
                false => rows.clone(),
            };

            let part = batch.part(rows.clone())?;
            let ids = ids.narrow(0, tokens.start, tokens.len())?;
            let sampling = sampling.narrow(0, sampled.start, sampled.len())?;
            let record = step.record.part(sampled)?;
            let pages = step
                .pages
                .iter()
                .map(|group| -> Result<Blocks> {
                    Ok(Blocks {
                        tables: group.tables.narrow(0, rows.start, rows.len())?,
                        ..group.clone()
                    })
                })
                .collect::<Result<Vec<_>>>()?;

            self.step_part(&Step {
                function: step.function,
                batch: &part,
                inputs: (&ids, &part.logits_rows, &sampling),
                pages: &pages,
                state: step.state,
                exchange: step.exchange,
                record: &record,
            })
        })?;
        joined(outputs)
    }

    /// The model's step of `step`, whole.
    fn step_part(&self, step: &Step<'_>) -> Result<StepOutput> {
        Ok(self.model.step(
            step.function,
            step.batch,
            step.inputs,
            (step.pages, step.state, step.exchange),
            Some(step.record),
        )?)
    }
}

/// The parts' outputs joined in row order: what the uncut step returns. An output the parts do
/// not all return (a verification's commit, a proposal) is returned when every part returns it.
fn joined(parts: Vec<StepOutput>) -> Result<StepOutput> {
    let tokens = cat(parts.iter().map(|part| Some(&part.tokens)))?;
    let hidden = cat(parts.iter().map(|part| Some(&part.hidden)))?;
    let commit = cat(parts.iter().map(|part| part.commit.as_ref()))?;
    let proposed = cat(parts
        .iter()
        .map(|part| part.propose.as_ref().map(|(ids, _)| ids)))?;
    let parents = cat(parts
        .iter()
        .map(|part| part.propose.as_ref().map(|(_, up)| up)))?;

    Ok(StepOutput {
        tokens: tokens.ok_or_else(|| Error::Invariant("a step of no parts".into()))?,
        commit,
        propose: proposed.zip(parents),
        hidden: hidden.ok_or_else(|| Error::Invariant("a step of no parts".into()))?,
    })
}

/// The parts' tensors joined along their rows, or `None` when a part has none.
fn cat<'a>(parts: impl Iterator<Item = Option<&'a Tensor>>) -> Result<Option<Tensor>> {
    let Some(tensors) = parts.collect::<Option<Vec<&Tensor>>>() else {
        return Ok(None);
    };
    if tensors.is_empty() {
        return Ok(None);
    }

    Ok(Some(Tensor::cat(&tensors, 0)?))
}
