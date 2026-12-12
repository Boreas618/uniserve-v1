//! Per-slot media request memory, condition containers, and buffer-flow progress.

use std::collections::{BTreeSet, HashMap, HashSet};
use std::sync::Arc;

use hlse::model::Decoding;
use hlse::request::Media;
use ops::allocator::ALIGNMENT;
use platform::Stream;
use proto::MappedMedia;
use proto::media::ArtifactMedia;
use proto::request::RequestId;
use tensor::Tensor;

use super::captures::{bytes, upload};
use crate::batch::MediaRow;
use crate::error::{Error, Result};
use crate::package::{MediaCall, PackageModel};
use crate::storage::context::ContextLayout;

/// What the rank holds of a request it computes calls of: its buffers, and its prompt's ids.
pub(super) struct Held {
    pub(super) request: RequestId,
    /// The request's buffers by name, as the model's workspace states them.
    pub(super) workspace: Vec<(String, Tensor)>,
    /// The buffers that hold a decoded condition, by their index in `workspace`, and what each
    /// holds.
    pub(super) decodings: Vec<(usize, Decoding)>,
    /// The prompt's ids, `[tokens]` U32, and `[0, tokens]` U32.
    pub(super) ids: Tensor,
    pub(super) offsets: Tensor,
}

impl Held {
    /// Looks up a named workspace buffer held for this request.
    pub(super) fn buffer(&self, name: &str) -> Option<&Tensor> {
        self.workspace
            .iter()
            .find(|(held, _)| held == name)
            .map(|(_, tensor)| tensor)
    }

    /// The bytes the request's buffers and prompt take of the region they are allocated in:
    /// each tensor in whole allocator blocks.
    pub(super) fn bytes(&self) -> u64 {
        self.workspace
            .iter()
            .map(|(_, tensor)| tensor)
            .chain([&self.ids, &self.offsets])
            .map(|tensor| bytes(tensor).max(1).next_multiple_of(ALIGNMENT))
            .sum()
    }
}

/// What a rank tracks of the request a slot serves: its plan's units, its buffers' flows
/// between ranks (`hlse::model::Workspace::writers`) and the calls of its units the rank
/// computed ahead of their turn (module documentation, "Dealt units").
pub(super) struct Progress {
    pub(super) request: RequestId,
    /// The unit each call of the request's plan states, by call index; empty on a rank whose
    /// group deals no units over several ranks, where every call is computed in its turn.
    pub(super) units: Vec<Option<u32>>,
    /// The functions of the request's plan, by call index, alongside `units`.
    pub(super) functions: Vec<String>,
    /// The rank's buffers of the request as its model states them, by name.
    pub(super) buffers: Vec<hlse::model::Workspace>,
    /// The ranks that computed the call that last wrote each buffer, by buffer.
    pub(super) written: HashMap<String, Vec<usize>>,
    /// The buffers sent to the ranks that read them since their last write.
    pub(super) delivered: HashSet<String>,
    /// The calls the rank computed ahead of their turn, which it passes when they come.
    pub(super) ahead: BTreeSet<u32>,
}

/// Per-slot device workspace allocations, condition containers, and inter-rank buffer-flow state
/// owned by a [`super::MediaRunner`].
pub(super) struct RequestSlots {
    /// The context the requests' buffers are allocated in: a launching context over the start
    /// of the rank's media region, every slot's buffers (`None` for a runner that holds no
    /// device). The calls compute in the region after it, through `graphs`, whose allocator
    /// each call starts empty.
    buffers: Option<ops::Context>,
    contexts: Vec<ContextLayout>,
    /// The request each slot holds buffers of, by slot.
    held: HashMap<u32, Held>,
    /// The containers of the conditions of the request each slot serves, by slot: what its
    /// first call's row carried, which the rank decodes into the request's buffers when it
    /// allocates them, whichever call of the request it computes first.
    conditions: HashMap<u32, (RequestId, Vec<Arc<MappedMedia>>)>,
    /// The progress of the request each slot serves, by slot.
    progress: HashMap<u32, Progress>,
}

impl RequestSlots {
    pub(super) fn new(buffers: Option<ops::Context>, contexts: Vec<ContextLayout>) -> Self {
        Self {
            buffers,
            contexts,
            held: HashMap::new(),
            conditions: HashMap::new(),
            progress: HashMap::new(),
        }
    }

    pub(super) fn contexts(&self) -> &[ContextLayout] {
        &self.contexts
    }

    pub(super) fn held(&self, slot: u32) -> Option<&Held> {
        self.held.get(&slot)
    }

    pub(super) fn progress(&self, slot: u32) -> Option<&Progress> {
        self.progress.get(&slot)
    }

    pub(super) fn progress_mut(&mut self, slot: u32) -> Option<&mut Progress> {
        self.progress.get_mut(&slot)
    }

    /// Retains the condition media containers carried on a request's first call.
    pub(super) fn keep_conditions(&mut self, row: &MediaRow) {
        if !row.media.is_empty() {
            self.conditions
                .insert(row.slot, (row.request, row.media.clone()));
        }
    }

    /// Evicts all state held for `slot` once the arena reclaims its live pages.
    pub(super) fn evict(&mut self, slot: u32) {
        self.held.remove(&slot);
        self.conditions.remove(&slot);
        self.progress.remove(&slot);
    }

    /// The buffers of `row`'s request on its slot: those it holds, or for a request the slot
    /// does not hold yet, the model's workspace for its record allocated zeroed and each
    /// buffer of a condition's decoding holding it decoded, the slot's previous request's
    /// released.
    pub(super) fn ensure_held(
        &mut self,
        model: &PackageModel,
        row: &MediaRow,
        media: &Arc<Media>,
        stream: Option<&Stream>,
    ) -> Result<&Held> {
        if self
            .held
            .get(&row.slot)
            .is_none_or(|held| held.request != row.request)
        {
            self.held.remove(&row.slot);
            let held = match &self.buffers {
                Some(buffers) => {
                    let _guard = buffers.enter();
                    allocate(model, media, stream)?
                }
                None => {
                    let meta = ops::Context::meta(None);
                    let _guard = meta.enter();
                    allocate(model, media, None)?
                }
            };
            let held = Held {
                request: row.request,
                ..held
            };
            self.decode_conditions(row, media, &held, stream)?;
            self.held.insert(row.slot, held);
        }
        self.held.get(&row.slot).ok_or(Error::Invariant(
            "the slot's buffers were just allocated".into(),
        ))
    }

    /// Looks up the retained condition media containers for `row`'s request on `row.slot`.
    fn condition_containers(&self, row: &MediaRow) -> Result<&[Arc<MappedMedia>]> {
        match self.conditions.get(&row.slot) {
            Some((request, containers)) if *request == row.request => Ok(containers.as_slice()),
            _ => Err(Error::Invariant(format!(
                "request {} reached its call on the rank without its conditions' containers",
                row.request.0
            ))),
        }
    }

    /// Writes into each of `held`'s buffers of a condition's decoding the condition decoded from
    /// its container by the base's media decoders (`crate::package::media::condition_decoding`),
    /// copied to the device, for `row`'s request of record `media`; nothing on a runner that
    /// holds no device.
    fn decode_conditions(
        &self,
        row: &MediaRow,
        media: &Media,
        held: &Held,
        stream: Option<&Stream>,
    ) -> Result<()> {
        let Some(stream) = stream else {
            return Ok(());
        };
        if held.decodings.is_empty() {
            return Ok(());
        }
        let containers = self.condition_containers(row)?;

        for &(position, decoding) in &held.decodings {
            let (name, buffer) = &held.workspace[position];
            let (Decoding::Pixels(index) | Decoding::Samples(index)) = decoding;
            let container = containers.get(index as usize).ok_or_else(|| {
                Error::Invalid(format!(
                    "buffer `{name}` reads condition {index} of a request of {} containers",
                    containers.len()
                ))
            })?;
            let file = container
                .descriptor()
                .ok_or(Error::State("a condition's container holds no descriptor"))?
                .try_clone_to_owned()
                .map(std::fs::File::from)
                .map_err(|error| {
                    Error::Invalid(format!("condition {index}'s container: {error}"))
                })?;
            let (bytes, dtype, extents) = crate::package::media::condition_decoding(
                &media.conditions,
                decoding,
                &file,
                container.bytes(),
            )
            .map_err(|error| Error::Invalid(error.to_string()))?;
            if crate::package::element(dtype) != buffer.dtype() || extents != buffer.dims() {
                return Err(Error::Invalid(format!(
                    "buffer `{name}` is {:?} {:?}, and condition {index} decodes to {extents:?} \
                     {dtype:?}",
                    buffer.dims(),
                    buffer.dtype()
                )));
            }

            // The destination is the request's buffer just allocated, which no call reads yet. A
            // step writes it, so the copy stages through the page-locked memory the rank reserved
            // for the runner's steps (`MediaRunner::host_staging`) and allocates none.
            let to = super::super::span(buffer, bytes.len() as u64)?;
            platform::copy_from_host_reserved(&to, &bytes, stream)?.wait()?;
        }
        Ok(())
    }

    /// The progress of `row`'s request on its slot, begun afresh when the slot held another
    /// request or the request computes its calls again from its first (after a preemption):
    /// the rank's buffers of the request as the model states them for `media`, and the units of
    /// its plan when a block deals units over several ranks.
    pub(super) fn ensure_progress(
        &mut self,
        model: &PackageModel,
        deals: bool,
        row: &MediaRow,
        media: &Arc<Media>,
    ) -> Result<&mut Progress> {
        let stale = self
            .progress
            .get(&row.slot)
            .is_none_or(|progress| progress.request != row.request || row.call == 0);
        if stale {
            let mut buffers = model.workspace(media)?;
            // Every rank moves a request's buffers in one order: by name.
            buffers.sort_by(|left, right| left.name.cmp(&right.name));
            let plan = match deals {
                true => model.plan(media).map_err(Error::from)?,
                false => Vec::new(),
            };
            self.progress.insert(
                row.slot,
                Progress {
                    request: row.request,
                    units: plan.iter().map(hlse::model::Forward::unit).collect(),
                    functions: plan.iter().map(|call| call.function().to_owned()).collect(),
                    buffers,
                    written: HashMap::new(),
                    delivered: HashSet::new(),
                    ahead: BTreeSet::new(),
                },
            );
        }
        self.progress.get_mut(&row.slot).ok_or(Error::Invariant(
            "the slot's progress was just begun".into(),
        ))
    }

    /// Notes the buffers of `row`'s request the call of `function`, computed by the ranks
    /// `computing`, writes: the next call that reads them moves them to its ranks.
    pub(super) fn note_writes(&mut self, function: &str, row: &MediaRow, computing: &[usize]) {
        let Some(progress) = self
            .progress
            .get_mut(&row.slot)
            .filter(|progress| progress.request == row.request)
        else {
            return;
        };
        for buffer in &progress.buffers {
            if buffer.writers.iter().any(|writer| writer == function) {
                progress
                    .written
                    .insert(buffer.name.clone(), computing.to_vec());
                progress.delivered.remove(&buffer.name);
            }
        }
    }

    /// Consumes a precomputed ahead-of-turn marker for `(slot, call)`.
    pub(super) fn take_ahead(&mut self, slot: u32, call: u32) -> bool {
        self.progress
            .get_mut(&slot)
            .is_some_and(|progress| progress.ahead.remove(&call))
    }

    /// Marks `call` on `slot` as computed ahead of its turn.
    pub(super) fn mark_ahead(&mut self, slot: u32, call: u32) {
        if let Some(progress) = self.progress.get_mut(&slot) {
            progress.ahead.insert(call);
        }
    }
}

/// The buffers of `media`'s calls, as `model`'s workspace states them, allocated in the context
/// installed on the thread, and its prompt's ids: zeroed on `stream`, and on a meta context
/// left as they are.
pub(super) fn allocate(
    model: &PackageModel,
    media: &Arc<Media>,
    stream: Option<&Stream>,
) -> Result<Held> {
    let mut workspace = Vec::new();
    let mut decodings = Vec::new();
    for buffer in model.workspace(media)? {
        if let Some(decoding) = buffer.decoding {
            decodings.push((workspace.len(), decoding));
        }
        let dtype = crate::package::element(buffer.dtype);
        let tensor = ops::empty(buffer.extents.clone(), dtype)?;
        if let Some(stream) = stream {
            // The tensor was just allocated; nothing else addresses it yet.
            drop(platform::fill_u8(
                &super::super::span(&tensor, bytes(&tensor))?,
                0,
                stream,
            )?);
        }
        workspace.push((buffer.name, tensor));
    }

    let tokens = media.prompt.len();
    let ids = upload(&media.prompt, stream)?;
    let offsets = upload(&[0, u32::try_from(tokens).unwrap_or(u32::MAX)], stream)?;
    Ok(Held {
        request: RequestId(0),
        workspace,
        decodings,
        ids,
        offsets,
    })
}

/// What a call of `function` at `index` of `media` is lent: each overwritten context's page of
/// `pages`, each context keyed by content its rows among `held`'s buffers, and `held`'s buffers
/// and prompt.
pub(super) fn lent(
    contexts: &[ContextLayout],
    pages: &[Option<Tensor>],
    held: &Held,
    media: &Arc<Media>,
    (function, index): (&str, u32),
) -> MediaCall {
    let contexts = contexts
        .iter()
        .zip(pages)
        .map(|(context, page)| {
            let halves = match (context.is_overwrite(), context.is_content()) {
                (true, _) => (None, page.clone()),
                (false, true) => {
                    let rows = held.buffer(&context.name).cloned();
                    (rows.clone(), rows)
                }
                (false, false) => (None, None),
            };
            (context.name.clone(), halves.0, halves.1)
        })
        .collect();
    MediaCall {
        function: function.to_owned(),
        media: Some(Arc::clone(media)),
        index,
        ids: Some(held.ids.clone()),
        offsets: Some(held.offsets.clone()),
        contexts,
        workspace: held.workspace.clone(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn media_row(slot: u32, request: u64, call: u32, media: Vec<Arc<MappedMedia>>) -> MediaRow {
        MediaRow {
            request: RequestId(request),
            slot,
            conditioning: Vec::new(),
            media,
            step: 0,
            steps: 1,
            seed: 0,
            width: 0,
            height: 0,
            frames: 0,
            rounds: 0,
            unit: 0,
            rank: None,
            results: Vec::new(),
            reads: 0,
            record: None,
            call,
            calls: 2,
        }
    }

    #[test]
    fn keep_conditions_retains_first_call_containers_for_prepare_and_subsequent_calls() {
        let mut slots = RequestSlots::new(None, Vec::new());
        let container = Arc::new(MappedMedia::copy(b"cond-image-bytes").expect("mapped media"));
        let first_call = media_row(3, 99, 0, vec![Arc::clone(&container)]);
        let second_call = media_row(3, 99, 1, Vec::new());

        // Before `keep_conditions`, decoding conditions fails with the exact missing-containers
        // invariant error.
        let missing = slots
            .condition_containers(&first_call)
            .expect_err("missing retained conditions must fail");
        assert!(matches!(missing, Error::Invariant(_)), "{missing}");

        // Retaining conditions in `prepare_batch` makes containers immediately available on call 0
        // and preserves them across subsequent calls whose rows carry no containers.
        slots.keep_conditions(&first_call);
        let retained_first = slots
            .condition_containers(&first_call)
            .expect("call 0 finds retained conditions");
        assert_eq!(retained_first.len(), 1);
        assert_eq!(retained_first[0].bytes(), b"cond-image-bytes");

        slots.keep_conditions(&second_call);
        let retained_second = slots
            .condition_containers(&second_call)
            .expect("call 1 preserves call 0 conditions");
        assert_eq!(retained_second.len(), 1);
        assert_eq!(retained_second[0].bytes(), b"cond-image-bytes");
    }
}
