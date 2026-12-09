//! Single-step borrowed context (`StepBorrow` + `StepScope`) for [`super::TensorHost`].
//!
//! Concentrates all step-scoped borrowed pointers (`ForwardBatch`, `Blocks`, `ExpertExchange`,
//! `View`, `Sampling`) into one type so ending a step or reference comparison drops
//! `Option<StepBorrow>` atomically, making it structurally impossible to leave a dangling
//! pointer behind on any field.

use std::collections::HashMap;

use hlse::mesh::DeviceMesh;
use ops::{ExpertExchange, ForwardBatch};
use registry::{Access, Handles, Koid, ObjectEntry, koid};
use tensor::{DType, Tensor};

use crate::runner::model::Sampling;
use crate::storage::pool::{Blocks, View};

use super::{Slot, lend_slot};

/// A content-keyed context's lent fields: each `(field_name, tensor, access)` entry
/// `Tensor::context_content` returns.
pub(super) type ContentFields = Vec<(String, Tensor, Access)>;

/// An appended context lent to a step: the identity of its present half, its cache blocks and
/// the field names the model declared, in declaration order.
pub(crate) type LentPages<'a> = (Koid, &'a Blocks, Vec<String>);

/// Where one overwritten context lies in the page columns lent to a forward
/// (`ops::ForwardBatch::state_pages`).
#[derive(Clone, Debug)]
pub(crate) struct Overwritten {
    /// The identity of the context's present half, which every instance's handle of it shares.
    pub(crate) present: Koid,
    /// The page row of its first layer's first field: layer `l`'s field `f` is row
    /// `row + l · fields + f`.
    pub(crate) row: usize,
    /// Each layer's fields' names, elements of one state and element types, in order.
    pub(crate) fields: Vec<String>,
    pub(crate) elements: Vec<usize>,
    pub(crate) dtypes: Vec<DType>,
}

/// Borrowed step buffers valid strictly for one synchronous forward or reference comparison call.
///
/// Replaces both the flat borrowed pointers on [`super::TensorHost`] and the former duplicate
/// `LentStep` carrier. Every pointer stays valid for the enclosing [`super::TensorHost::with_step`]
/// frame, inside which every reference comparison call also runs.
#[derive(Clone, Default)]
pub(crate) struct StepBorrow {
    batch: Option<*const ForwardBatch>,
    pages: Vec<(Koid, *const Blocks, Vec<String>)>,
    exchange: Option<*const ExpertExchange>,
    state: Option<*const View>,
    overwritten: Vec<Overwritten>,
    sampling: Option<*const Sampling>,
}

// SAFETY: `StepBorrow` is installed only for the duration of one synchronous call on the owning
// thread (`with_step` / `with_reference`) and dropped before that call returns or unwinds.
unsafe impl Send for StepBorrow {}

impl StepBorrow {
    /// Captures step runtime references for one `Model::forward` call.
    ///
    /// # Safety
    ///
    /// Every borrowed reference must outlive this [`StepBorrow`] and any clone passed to a
    /// nested reference comparison call.
    pub(super) unsafe fn new(
        batch: &ForwardBatch,
        (pages, exchange): (Vec<LentPages<'_>>, Option<&ExpertExchange>),
        (state, overwritten): (Option<&View>, Vec<Overwritten>),
        sampling: Option<&Sampling>,
    ) -> Self {
        Self {
            batch: Some(std::ptr::from_ref(batch)),
            pages: pages
                .into_iter()
                .map(|(present, blocks, fields)| (present, std::ptr::from_ref(blocks), fields))
                .collect(),
            exchange: exchange.map(std::ptr::from_ref),
            state: state.map(std::ptr::from_ref),
            overwritten,
            sampling: sampling.map(std::ptr::from_ref),
        }
    }

    /// Constructs a dangling-pointer [`StepBorrow`] solely to verify RAII teardown without
    /// dereferencing any pointer.
    #[cfg(test)]
    pub(super) fn dangling_for_test() -> Self {
        Self {
            batch: Some(std::ptr::dangling()),
            pages: Vec::new(),
            exchange: Some(std::ptr::dangling()),
            state: Some(std::ptr::dangling()),
            overwritten: Vec::new(),
            sampling: Some(std::ptr::dangling()),
        }
    }

    /// Clones this borrow for a reference comparison call, renaming each present-half identity
    /// from the caller's object table to the callee's bridged object table.
    pub(super) fn renamed(&self, renamed: &[(Koid, Koid)]) -> Self {
        let rename = |present: Koid| {
            renamed
                .iter()
                .find(|(caller, _)| *caller == present)
                .map_or(present, |(_, callee)| *callee)
        };
        Self {
            batch: self.batch,
            pages: self
                .pages
                .iter()
                .map(|(present, pages, fields)| (rename(*present), *pages, fields.clone()))
                .collect(),
            exchange: self.exchange,
            state: self.state,
            overwritten: self
                .overwritten
                .iter()
                .cloned()
                .map(|mut context| {
                    context.present = rename(context.present);
                    context
                })
                .collect(),
            sampling: self.sampling,
        }
    }

    pub(super) fn batch(&self) -> Result<&ForwardBatch, String> {
        match self.batch {
            // SAFETY: guaranteed valid for the enclosing `with_step` / `with_reference` scope.
            Some(batch) => Ok(unsafe { &*batch }),
            None => Err("no batch is lent outside a forward".to_owned()),
        }
    }

    pub(super) fn live_tokens(&self, mesh: &DeviceMesh) -> Option<Tensor> {
        // SAFETY: guaranteed valid for the enclosing `with_step` / `with_reference` scope.
        let batch = self.batch.map(|batch| unsafe { &*batch })?;
        match mesh.sequence.parts {
            1 => batch.live_tokens.clone(),
            _ => None,
        }
    }

    pub(super) fn pages(
        &self,
        handles: &Handles<ObjectEntry>,
        present: u32,
    ) -> Result<(&ForwardBatch, &Blocks, &[String]), String> {
        let batch = self.batch()?;
        let identity = koid(handles, present);
        match self.pages.iter().find(|(lent, ..)| Some(*lent) == identity) {
            // SAFETY: guaranteed valid for the enclosing `with_step` / `with_reference` scope.
            Some((_, pages, fields)) => Ok((batch, unsafe { &**pages }, fields.as_slice())),
            None if self.pages.is_empty() => {
                Err("a forward lent no appended context of keys and values".to_owned())
            }
            None => Err(format!(
                "tensor {present} is the present half of no appended context the forward is lent"
            )),
        }
    }

    pub(super) fn exchange(&self) -> Result<&ExpertExchange, String> {
        // SAFETY: guaranteed valid for the enclosing `with_step` / `with_reference` scope.
        self.exchange
            .map(|exchange| unsafe { &*exchange })
            .ok_or_else(|| {
                "a forward that exchanges its routes is lent no expert exchange".to_owned()
            })
    }

    /// The step in progress, the row of its page columns (`ForwardBatch::state_pages`) that
    /// addresses field `field` of layer `layer` of the overwritten context whose present half is
    /// `present`, and the field's element type.
    pub(super) fn recurrent(
        &self,
        handles: &Handles<ObjectEntry>,
        present: u32,
        layer: u64,
        field: &str,
    ) -> Result<(&ForwardBatch, usize, DType), String> {
        let batch = self.batch()?;
        if self.state.is_none() {
            return Err("a forward lent no overwritten context".to_owned());
        }
        let identity = koid(handles, present);
        let context = self
            .overwritten
            .iter()
            .find(|context| Some(context.present) == identity)
            .ok_or_else(|| format!("tensor {present} is the half of no overwritten context"))?;
        let index = context
            .fields
            .iter()
            .position(|name| *name == field)
            .ok_or_else(|| format!("the overwritten context keeps no field `{field}`"))?;
        let row = context.row + layer as usize * context.fields.len() + index;
        Ok((batch, row, context.dtypes[index]))
    }

    /// The arena viewed as one axis of `dtype` elements, `[bytes / element_size]`: what a
    /// recurrent kernel addresses by the page columns' byte offsets
    /// (`hlse::context::Field::arena`), the view the forward in progress was lent.
    pub(super) fn arena(&self, dtype: DType) -> Result<Tensor, String> {
        // SAFETY: guaranteed valid for the enclosing `with_step` / `with_reference` scope.
        let view = self
            .state
            .map(|view| unsafe { &*view })
            .ok_or_else(|| "a forward lent no arena".to_owned())?;
        view.typed(dtype).map_err(|error| error.to_string())
    }

    /// Lends the step's sampling record (`hlse::sampling::Sampling`), each field read-only but
    /// the validity a sampled step writes, handle 0 for a field the step lends none of; `None`
    /// outside a step that lends one.
    pub(super) fn sampling(&self, handles: &mut Handles<ObjectEntry>) -> Option<Vec<u32>> {
        // SAFETY: guaranteed valid for the enclosing `with_step` / `with_reference` scope.
        let record = unsafe { &*self.sampling? };
        let mut lend = |tensor: Option<&Tensor>, access: Access| {
            tensor.map_or(0, |tensor| {
                lend_slot(handles, Slot::Bound(tensor.clone()), access)
            })
        };
        Some(vec![
            lend(Some(&record.parameters), Access::Read),
            lend(Some(&record.slots), Access::Read),
            lend(Some(&record.counts), Access::Read),
            lend(Some(&record.bias), Access::Read),
            lend(Some(&record.adjustments), Access::Read),
            lend(Some(&record.bans), Access::Read),
            lend(record.draws.as_ref(), Access::Read),
            lend(record.extras.as_ref(), Access::Read),
            lend(record.valid.as_ref(), Access::Write),
            lend(
                record.scores.as_ref().map(|scores| &scores.logprobs),
                Access::Write,
            ),
            lend(
                record.scores.as_ref().map(|scores| &scores.ranks),
                Access::Write,
            ),
            lend(
                record
                    .scores
                    .as_ref()
                    .and_then(|scores| scores.candidates.as_ref().map(|c| &c.0)),
                Access::Write,
            ),
            lend(
                record
                    .scores
                    .as_ref()
                    .and_then(|scores| scores.candidates.as_ref().map(|c| &c.1)),
                Access::Write,
            ),
            lend(
                record.successors.as_ref().map(|successors| &successors[0]),
                Access::Read,
            ),
            lend(
                record.successors.as_ref().map(|successors| &successors[1]),
                Access::Write,
            ),
            lend(
                record.successors.as_ref().map(|successors| &successors[2]),
                Access::Write,
            ),
            lend(record.inputs.as_ref(), Access::Read),
            lend(record.parents.as_ref(), Access::Read),
        ])
    }

    pub(super) fn overwritten(&self) -> &[Overwritten] {
        &self.overwritten
    }

    pub(super) fn is_context_present(&self, identity: Option<Koid>) -> bool {
        let overwritten = self
            .overwritten
            .iter()
            .any(|context| Some(context.present) == identity);
        let appended = self
            .pages
            .iter()
            .any(|(present, ..)| Some(*present) == identity);
        overwritten || appended
    }
}

/// Per-call runtime state owned by [`super::TensorHost`] for the active forward, encode, media,
/// or reference comparison invocation.
#[derive(Default)]
pub(super) struct StepScope {
    borrow: Option<StepBorrow>,
    content: Vec<(Koid, ContentFields)>,
    /// The slots of each index-key field lent to the step in progress, by the field's identity.
    index_planes: HashMap<Koid, (Tensor, usize)>,
    /// The identity of the present half of the context whose rows the step keeps, and the
    /// handle of the tensor the model copied into it.
    rows: Option<(Koid, Option<u32>)>,
    /// Number of device launches issued during the current or most recently completed call,
    /// preserved across [`Self::clear`] so trap recovery knows whether the GPU stream was touched.
    launched: u64,
}

impl StepScope {
    pub(super) fn reset_launched(&mut self) {
        self.launched = 0;
    }

    pub(super) fn record_launch(&mut self) {
        self.launched += 1;
    }

    pub(super) fn launched_count(&self) -> u64 {
        self.launched
    }

    pub(super) fn begin_step(&mut self, borrow: StepBorrow) {
        self.launched = 0;
        self.borrow = Some(borrow);
    }

    pub(super) fn begin_reference(&mut self, step: &StepBorrow, renamed: &[(Koid, Koid)]) {
        self.borrow = Some(step.renamed(renamed));
    }

    pub(super) fn end_reference(&mut self) {
        self.borrow = None;
        self.content.clear();
    }

    pub(super) fn clear(&mut self) {
        self.borrow = None;
        self.content.clear();
        self.index_planes.clear();
        self.rows = None;
    }

    #[cfg(test)]
    pub(super) fn borrow(&self) -> Option<&StepBorrow> {
        self.borrow.as_ref()
    }

    pub(super) fn clone_borrow(&self) -> StepBorrow {
        self.borrow.clone().unwrap_or_default()
    }

    pub(super) fn batch(&self) -> Result<&ForwardBatch, String> {
        match &self.borrow {
            Some(borrow) => borrow.batch(),
            None => Err("no batch is lent outside a forward".to_owned()),
        }
    }

    pub(super) fn live_tokens(&self, mesh: &DeviceMesh) -> Option<Tensor> {
        self.borrow.as_ref()?.live_tokens(mesh)
    }

    pub(super) fn pages(
        &self,
        handles: &Handles<ObjectEntry>,
        present: u32,
    ) -> Result<(&ForwardBatch, &Blocks, &[String]), String> {
        match &self.borrow {
            Some(borrow) => borrow.pages(handles, present),
            None => Err("no batch is lent outside a forward".to_owned()),
        }
    }

    pub(super) fn exchange(&self) -> Result<&ExpertExchange, String> {
        match &self.borrow {
            Some(borrow) => borrow.exchange(),
            None => {
                Err("a forward that exchanges its routes is lent no expert exchange".to_owned())
            }
        }
    }

    pub(super) fn recurrent(
        &self,
        handles: &Handles<ObjectEntry>,
        present: u32,
        layer: u64,
        field: &str,
    ) -> Result<(&ForwardBatch, usize, DType), String> {
        match &self.borrow {
            Some(borrow) => borrow.recurrent(handles, present, layer, field),
            None => Err("no batch is lent outside a forward".to_owned()),
        }
    }

    pub(super) fn arena(&self, dtype: DType) -> Result<Tensor, String> {
        match &self.borrow {
            Some(borrow) => borrow.arena(dtype),
            None => Err("a forward lent no arena".to_owned()),
        }
    }

    pub(super) fn sampling(&self, handles: &mut Handles<ObjectEntry>) -> Option<Vec<u32>> {
        self.borrow.as_ref()?.sampling(handles)
    }

    pub(super) fn overwritten(&self) -> &[Overwritten] {
        self.borrow.as_ref().map_or(&[], StepBorrow::overwritten)
    }

    /// The tensors among `written` a compared call writes as outputs: every one but the
    /// present halves of the step's contexts, which hold no bytes and name the fields the
    /// call's kernels write in place.
    pub(super) fn outputs(&self, handles: &Handles<ObjectEntry>, written: &[u32]) -> Vec<u32> {
        let Some(borrow) = &self.borrow else {
            return written.to_vec();
        };
        written
            .iter()
            .copied()
            .filter(|handle| !borrow.is_context_present(koid(handles, *handle)))
            .collect()
    }

    pub(super) fn lend_content(&mut self, present: Koid, fields: ContentFields) {
        self.content.push((present, fields));
    }

    pub(super) fn content_fields(
        &self,
        handles: &mut Handles<ObjectEntry>,
        present: u32,
    ) -> Result<Vec<(String, u32)>, String> {
        let identity = koid(handles, present);
        let Some((_, fields)) = self
            .content
            .iter()
            .find(|(lent, _)| Some(*lent) == identity)
        else {
            return Ok(Vec::new());
        };
        let fields = fields.clone();
        Ok(fields
            .into_iter()
            .map(|(name, tensor, access)| (name, lend_slot(handles, Slot::Bound(tensor), access)))
            .collect())
    }

    pub(super) fn lend_rows(&mut self, present: Option<Koid>) {
        self.rows = present.map(|present| (present, None));
    }

    pub(super) fn kept_rows(&self) -> Option<u32> {
        self.rows.and_then(|(_, kept)| kept)
    }

    pub(super) fn matches_kept_rows(&self, handles: &Handles<ObjectEntry>, to: u32) -> bool {
        matches!(self.rows, Some((present, _)) if Some(present) == koid(handles, to))
    }

    pub(super) fn record_kept_rows(&mut self, from: u32) {
        if let Some((_, kept)) = &mut self.rows {
            *kept = Some(from);
        }
    }

    pub(super) fn record_index_plane(&mut self, key: Koid, slots: Tensor, ratio: usize) {
        self.index_planes.insert(key, (slots, ratio));
    }

    pub(super) fn propagate_index_plane(
        &mut self,
        handles: &Handles<ObjectEntry>,
        source: u32,
        view: u32,
    ) {
        if let Some(plane) =
            koid(handles, source).and_then(|of| self.index_planes.get(&of).cloned())
            && let Some(view_id) = koid(handles, view)
        {
            self.index_planes.insert(view_id, plane);
        }
    }

    pub(super) fn index_plane(
        &self,
        handles: &Handles<ObjectEntry>,
        handle: u32,
    ) -> Option<&(Tensor, usize)> {
        koid(handles, handle).and_then(|of| self.index_planes.get(&of))
    }
}
