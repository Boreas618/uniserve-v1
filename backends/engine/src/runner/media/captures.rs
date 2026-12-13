//! Media call capture planning, fixed captured-state sizing, and context-page helpers.

use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::Arc;

use hlse::request::Media;
use ops::allocator::ALIGNMENT;
use platform::Stream;
use tensor::{DType, Tensor};

use super::super::buckets::Bucket;
use super::super::graphs::{FirstUses, Graphs, LaunchBarrier};
use super::slots::Held;
use crate::batch::{BatchExtent, StepMode};
use crate::error::{Error, Result};
use crate::package::{MediaCall, PackageModel};
use crate::storage::context::ContextLayout;
use crate::storage::pool::KvStorage;

/// What a rank's profile run measured of its media calls ([`super::MediaRunner::profile`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Measured {
    /// The furthest byte one call's activations reached, from an empty region: a request's
    /// buffers lie beside them, at the region's start.
    pub(crate) peak: u64,
    /// The most bytes one request's buffers and prompt take, in whole allocation blocks.
    pub(crate) buffers: u64,
    /// The most bytes of host values one call copies to the device.
    pub(crate) inputs: u64,
    /// The bytes of the captured state ([`Captures::bytes`]), which lies before every slot's
    /// buffers.
    pub(crate) state: u64,
}

/// What a rank captures of the calls it computes (module documentation, "Captured calls"): its
/// buckets, each with the record its graph is captured over, and the bytes of the fixed tensor
/// each context of a captured call is lent in.
#[derive(Clone, Debug, Default)]
pub(crate) struct Captures {
    /// Each bucket, the record of the request shape it serves and the index of its function's
    /// first call in that record's plan, in the order every rank of a group captures them.
    buckets: Vec<(Bucket, Arc<Media>, u32)>,
    /// Per context of the model, in declaration order: the element type and the extents of its
    /// fixed tensor, or `None` for a context no captured call is lent: an overwritten context's
    /// page in its field's extents, and a content context's rows flat, the most any bucket lends.
    state: Vec<Option<(DType, Vec<usize>)>>,
}

impl Captures {
    /// What a rank computing the calls of `computes` captures, over `records`, the deployment's
    /// requests of every shape it admits: every function of `computes` two of whose calls follow
    /// each other in a record's plan, one bucket for each distinct shape of record
    /// ([`media_bucket`]).
    ///
    /// # Errors
    ///
    /// The model's refusal of a record's plan or workspace, or an overwritten context of more
    /// than one field.
    pub(crate) fn of(
        model: &PackageModel,
        computes: &[String],
        records: &[Arc<Media>],
    ) -> Result<Self> {
        let contexts = model.contexts();
        let mut buckets: Vec<(Bucket, Arc<Media>, u32)> = Vec::new();
        let mut state: Vec<Option<(DType, Vec<usize>)>> = vec![None; contexts.len()];

        for media in records {
            let plan = model_plan(model, media)?;
            let repeated: BTreeSet<&String> = plan
                .windows(2)
                .filter(|pair| pair[0] == pair[1] && computes.contains(&pair[0]))
                .map(|pair| &pair[0])
                .collect();
            if repeated.is_empty() {
                continue;
            }
            let workspace = model.workspace(media)?;

            for function in repeated {
                let bucket = media_bucket(function, media);
                if buckets.iter().any(|(held, _, _)| *held == bucket) {
                    continue;
                }
                let first = plan
                    .iter()
                    .position(|named| named == function)
                    .and_then(|index| u32::try_from(index).ok())
                    .ok_or(Error::Invariant(
                        "a repeated function is in its plan".into(),
                    ))?;
                buckets.push((bucket, Arc::clone(media), first));
            }

            // A captured call is lent each overwritten context's page and each content
            // context's rows of the request: their fixed tensors hold the largest any shape lends.
            for (index, context) in contexts.iter().enumerate() {
                match (context.is_overwrite(), context.is_content()) {
                    (true, _) => {
                        let field = one_field(context)?;
                        state[index] = Some((field.dtype, field.dims.clone()));
                    }
                    (false, true) => {
                        let Some(buffer) =
                            workspace.iter().find(|buffer| buffer.name == context.name)
                        else {
                            continue;
                        };
                        let elements = buffer.extents.iter().product::<usize>();
                        let most = match &state[index] {
                            Some((_, held)) => held.iter().product::<usize>().max(elements),
                            None => elements,
                        };
                        state[index] = Some((crate::package::element(buffer.dtype), vec![most]));
                    }
                    (false, false) => {}
                }
            }
        }
        Ok(Self { buckets, state })
    }

    /// Whether calls of `function` are captured.
    pub(super) fn captures(&self, function: &str) -> bool {
        self.buckets
            .iter()
            .any(|(bucket, _, _)| bucket.function == function)
    }

    /// Distinct captured function names in deterministic capture order.
    pub(super) fn captured_functions(&self) -> Vec<String> {
        let mut names = Vec::new();
        for (bucket, _, _) in &self.buckets {
            let name = bucket.function.as_ref();
            if !names.iter().any(|existing: &String| existing == name) {
                names.push(name.to_owned());
            }
        }
        names
    }

    /// The planned buckets with each bucket's record and first call index, in capture order.
    pub(super) fn planned(&self) -> Vec<(Bucket, Arc<Media>, u32)> {
        self.buckets.clone()
    }

    /// The record and first call index planned for `bucket`.
    pub(super) fn record_of(&self, bucket: &Bucket) -> Result<(Arc<Media>, u32)> {
        self.buckets
            .iter()
            .find(|(held, _, _)| held == bucket)
            .map(|(_, media, index)| (Arc::clone(media), *index))
            .ok_or_else(|| {
                Error::Invalid(format!(
                    "bucket {bucket} is no media call's this runner captures"
                ))
            })
    }

    /// The bytes of the captured state: every fixed tensor in whole allocator blocks.
    pub(crate) fn bytes(&self) -> u64 {
        self.state
            .iter()
            .flatten()
            .map(|(dtype, extents)| {
                (dtype.storage_bytes(extents.iter().product()).unwrap_or(0) as u64)
                    .max(1)
                    .next_multiple_of(ALIGNMENT)
            })
            .sum()
    }

    /// The captured state allocated in the context installed on the thread: per context, an
    /// overwritten context's page in its field's extents and a content context's rows flat, the
    /// largest any bucket lends, zeroed on `stream`; on a meta context left as they are.
    pub(super) fn allocate_state(&self, stream: Option<&Stream>) -> Result<Vec<Option<Tensor>>> {
        self.state
            .iter()
            .map(|lent| {
                let Some((dtype, extents)) = lent else {
                    return Ok(None);
                };
                let tensor = ops::empty(extents.clone(), *dtype)?;
                if let Some(stream) = stream {
                    // The tensor was just allocated; nothing else addresses it yet.
                    drop(platform::fill_u8(
                        &super::super::span(&tensor, bytes(&tensor))?,
                        0,
                        stream,
                    )?);
                }
                Ok(Some(tensor))
            })
            .collect()
    }
}

/// The bucket a call of `function` of `media` is captured and replayed in: one per request shape
/// the call's launches follow from ([`BatchExtent::Media`]), its generated video's frames and
/// resolution, its prompt capacity's rows and its condition rung's. A call whose launches are not
/// its bucket's graph's nonetheless is told apart before its replay
/// (`Graphs::prepare_matching`) and runs eagerly.
pub(crate) fn media_bucket(function: &str, media: &Media) -> Bucket {
    Bucket {
        extent: BatchExtent::Media {
            frames: media.frames,
            width: media.width,
            height: media.height,
            text_rows: media.capacity.text_rows,
            condition_rows: media.capacity.condition_rows,
        },
        ..Bucket::step(function.to_owned(), StepMode::HOST, 1, 0)
    }
}

/// The calls of `media` the model plans, by function, in order: what the model's `next` names
/// at each issued count.
pub(super) fn model_plan(model: &PackageModel, media: &Arc<Media>) -> Result<Vec<String>> {
    let plan = model.plan(media).map_err(Error::from)?;
    Ok(plan
        .into_iter()
        .map(|call| call.function().to_owned())
        .collect())
}

/// The bytes `tensor`'s elements take.
pub(super) fn bytes(tensor: &Tensor) -> u64 {
    tensor
        .dtype()
        .storage_bytes(tensor.elem_count())
        .map_or(0, |bytes| bytes as u64)
}

/// `values` as a `[values]` U32 tensor of the context installed on the thread, copied on
/// `stream`; on a meta context, a meta tensor of their extents. A step uploads them (a request's
/// prompt as its slot takes it), so the copy stages through the page-locked memory the rank
/// reserved for the runner's steps (`MediaRunner::host_staging`) and allocates none.
pub(super) fn upload(values: &[u32], stream: Option<&Stream>) -> Result<Tensor> {
    let tensor = ops::empty(vec![values.len()], DType::U32)?;
    if let Some(stream) = stream {
        let bytes: &[u8] = bytemuck::cast_slice(values);
        let to = super::super::span(&tensor, bytes.len() as u64)?;
        platform::copy_from_host_reserved(&to, bytes, stream)?.wait()?;
    }
    Ok(tensor)
}

/// Each overwritten context's present page of slot `slot` in `cache`, by context index.
pub(super) fn live_pages(
    cache: &KvStorage,
    contexts: &[ContextLayout],
    slot: u32,
) -> Result<Vec<Option<Tensor>>> {
    contexts
        .iter()
        .enumerate()
        .map(|(index, context)| match context.is_overwrite() {
            true => cache.live_page(slot, index).map(Some),
            false => Ok(None),
        })
        .collect()
}

/// Each overwritten context's page as a meta tensor of its one field: what a profile run lends.
pub(super) fn meta_pages(contexts: &[ContextLayout]) -> Result<Vec<Option<Tensor>>> {
    contexts
        .iter()
        .map(|context| match context.is_overwrite() {
            true => {
                let field = one_field(context)?;
                Ok(Some(ops::meta_tensor(field.dims.clone(), field.dtype)?))
            }
            false => Ok(None),
        })
        .collect()
}

/// The one field of the one layer of `context`, an overwritten context a media call is lent.
fn one_field(context: &ContextLayout) -> Result<&crate::storage::context::StateField> {
    match context.fields.as_slice() {
        [layer] => match layer.as_slice() {
            [field] => Ok(field),
            _ => Err(Error::Unsupported(format!(
                "a media call is lent an overwritten context of one field, and `{}` keeps {}",
                context.name,
                layer.len()
            ))),
        },
        layers => Err(Error::Unsupported(format!(
            "a media call is lent an overwritten context of one layer, and `{}` keeps {}",
            context.name,
            layers.len()
        ))),
    }
}

/// Live graph-capture state, fixed captured-state tensors, and per-function collective barriers
/// owned by a [`super::MediaRunner`].
pub(super) struct MediaCaptures {
    spec: Captures,
    /// Distinct captured function names cached from `spec` for O(1) iteration on every call.
    captured_functions: Vec<String>,
    /// Fixed per-context tensors lent to captured calls at the start of the media region.
    state: Vec<Option<Tensor>>,
    /// The generation of kernels each bucket's graph was captured under.
    captured: HashMap<Bucket, u64>,
    /// The buckets whose capture failed, whose calls run eagerly.
    refused: BTreeSet<Bucket>,
    /// Buckets a step computed eagerly because their graph was captured for an earlier
    /// generation: the background captures each again ([`MediaCaptures::stale_wanted`]), since a
    /// capture is background work and a step makes none.
    wanted: RefCell<BTreeSet<Bucket>>,
    /// The call a captured bucket's forward computes (`Forward::forward`): record and call index.
    current: RefCell<Option<(Arc<Media>, u32)>>,
    /// The native kernels whose first use ran on the device, recorded across captures.
    used: FirstUses,
    /// The rows of the request's buffers finished by the last captured call's meta forward.
    finishing: RefCell<Vec<(String, u32, u32)>>,
    /// Per-function local collective launch barriers aligning multi-rank captured replays.
    launch_barriers: BTreeMap<String, Arc<LaunchBarrier>>,
}

impl MediaCaptures {
    pub(super) fn new(
        spec: Captures,
        buffers: Option<&ops::Context>,
        stream: Option<&Stream>,
    ) -> Result<Self> {
        let state = match buffers {
            Some(buffers) => {
                let _guard = buffers.enter();
                spec.allocate_state(stream)?
            }
            None => {
                let meta = ops::Context::meta(None);
                let _guard = meta.enter();
                spec.allocate_state(None)?
            }
        };
        let captured_functions = spec.captured_functions();
        Ok(Self {
            spec,
            captured_functions,
            state,
            captured: HashMap::new(),
            refused: BTreeSet::new(),
            wanted: RefCell::new(BTreeSet::new()),
            current: RefCell::new(None),
            used: FirstUses::new(),
            finishing: RefCell::new(Vec::new()),
            launch_barriers: BTreeMap::new(),
        })
    }

    pub(super) fn captures(&self, function: &str) -> bool {
        self.spec.captures(function)
    }

    /// Distinct captured function names for this runner (e.g. `["denoise"]`).
    pub(super) fn captured_functions(&self) -> &[String] {
        &self.captured_functions
    }

    pub(super) fn planned(&self) -> Vec<(Bucket, Arc<Media>, u32)> {
        self.spec.planned()
    }

    pub(super) fn is_refused(&self, bucket: &Bucket) -> bool {
        self.refused.contains(bucket)
    }

    pub(super) fn mark_refused(&mut self, bucket: Bucket) {
        self.refused.insert(bucket);
    }

    pub(super) fn mark_captured(&mut self, bucket: Bucket, generation: u64) {
        self.captured.insert(bucket, generation);
    }

    /// Whether `bucket` was captured under some generation.
    pub(super) fn is_captured(&self, bucket: &Bucket) -> bool {
        self.captured.contains_key(bucket)
    }

    pub(super) fn is_ready(&self, bucket: &Bucket, serving: u64) -> bool {
        !self.refused.contains(bucket) && self.captured.get(bucket) == Some(&serving)
    }

    /// Marks `bucket`, which a step computed eagerly while its graph is stale, for the
    /// background to capture again.
    pub(super) fn want(&self, bucket: &Bucket) {
        self.wanted.borrow_mut().insert(bucket.clone());
    }

    /// The wanted buckets ([`MediaCaptures::want`]) whose graph is still stale under the serving
    /// generation `serving`, each with the record and call index its capture computes; the
    /// others are forgotten.
    pub(super) fn stale_wanted(&self, serving: u64) -> Vec<(Bucket, Arc<Media>, u32)> {
        let mut wanted = self.wanted.borrow_mut();
        wanted.retain(|bucket| self.is_stale(bucket, serving));
        wanted
            .iter()
            .filter_map(|bucket| {
                let (media, index) = self.spec.record_of(bucket).ok()?;
                Some((bucket.clone(), media, index))
            })
            .collect()
    }

    /// Whether a wanted bucket's graph is stale under the serving generation `serving`.
    pub(super) fn wants_capture(&self, serving: u64) -> bool {
        self.wanted
            .borrow()
            .iter()
            .any(|bucket| self.is_stale(bucket, serving))
    }

    pub(super) fn is_stale(&self, bucket: &Bucket, serving: u64) -> bool {
        !self.refused.contains(bucket)
            && self
                .captured
                .get(bucket)
                .is_some_and(|number| *number != serving)
    }

    pub(super) fn hold_planned(&mut self, used: FirstUses, refused: BTreeSet<Bucket>) {
        self.used.extend(used);
        self.refused.extend(refused);
    }

    pub(super) fn set_launch_barrier(&mut self, function: String, barrier: Arc<LaunchBarrier>) {
        self.launch_barriers.insert(function, barrier);
    }

    pub(super) fn launch_barrier(&self, function: &str) -> Option<Arc<LaunchBarrier>> {
        self.launch_barriers.get(function).cloned()
    }

    pub(super) fn set_current(&self, current: Option<(Arc<Media>, u32)>) {
        *self.current.borrow_mut() = current;
    }

    pub(super) fn set_finishing(&self, finishing: Vec<(String, u32, u32)>) {
        *self.finishing.borrow_mut() = finishing;
    }

    pub(super) fn take_finishing(&self) -> Vec<(String, u32, u32)> {
        self.finishing.take()
    }

    /// Verifies and records native first-uses for `bucket` before capturing it.
    pub(super) fn record_first_uses(
        &mut self,
        graphs: &Graphs,
        bucket: &Bucket,
        kernels: &Arc<ops::Generation>,
        warmed: bool,
    ) -> Result<()> {
        let first = graphs.first_uses(bucket, None, kernels, &self.used)?;
        if !first.is_empty() && !warmed {
            return Err(Error::Invariant(format!(
                "{} native kernels bucket {bucket} launches under generation {} were neither \
                 planned at the rank's load nor run by an eager call of it",
                first.len(),
                kernels.number()
            )));
        }
        for kernel in &first {
            self.used
                .insert(Arc::as_ptr(kernel) as usize, Arc::downgrade(kernel));
        }
        Ok(())
    }

    /// The call a captured bucket's forward computes: the active `current` call or the bucket's
    /// planned record at its first call index, lent the fixed captured state.
    pub(super) fn computed_call(
        &self,
        model: &PackageModel,
        contexts: &[ContextLayout],
        bucket: &Bucket,
    ) -> Result<MediaCall> {
        let (media, index) = match self.current.borrow().clone() {
            Some(current) => current,
            None => self.spec.record_of(bucket)?,
        };
        captured_call(
            model,
            (contexts, &self.state),
            &bucket.function,
            (media, index),
        )
    }

    /// Builds the `(slot_span, state_span)` device copy pairs bridging a slot's live contexts and
    /// the fixed captured state tensors.
    pub(super) fn state_copies(
        &self,
        contexts: &[ContextLayout],
        pages: &[Option<Tensor>],
        held: &Held,
        media: &Media,
        has_device: bool,
    ) -> Result<Vec<super::super::DeviceCopy>> {
        let mut copies = Vec::new();
        for ((context, page), state) in contexts.iter().zip(pages).zip(&self.state) {
            let Some(state) = state else { continue };
            let lent = match (context.is_overwrite(), context.is_content()) {
                (true, _) => page.as_ref(),
                (false, true) => held.buffer(&context.name),
                (false, false) => None,
            };
            let Some(lent) = lent else {
                return Err(Error::Invariant(format!(
                    "a captured call of request shape {}x{}x{} is lent no `{}`",
                    media.frames, media.width, media.height, context.name
                )));
            };
            if has_device {
                let length = bytes(lent);
                copies.push((
                    super::super::span(lent, length)?,
                    super::super::span(state, length)?,
                ));
            }
        }
        Ok(copies)
    }
}

/// The call of `function` at `index` of `media` as a captured bucket computes it: lent the fixed
/// captured state `state` of `contexts` in place of the request's contexts, and no other buffer
/// of the request's and no prompt ids.
pub(super) fn captured_call(
    model: &PackageModel,
    (contexts, state): (&[ContextLayout], &[Option<Tensor>]),
    function: &str,
    (media, index): (Arc<Media>, u32),
) -> Result<MediaCall> {
    let workspace = model.workspace(&media)?;

    let contexts = contexts
        .iter()
        .zip(state)
        .map(|(context, state)| {
            let halves = match (state, context.is_overwrite(), context.is_content()) {
                (Some(state), true, _) => (None, Some(state.clone())),
                (Some(state), false, true) => {
                    let buffer = workspace
                        .iter()
                        .find(|buffer| buffer.name == context.name)
                        .ok_or_else(|| {
                            Error::Invalid(format!(
                                "the model states no buffer of the context `{}` of a captured call",
                                context.name
                            ))
                        })?;
                    let elements = buffer.extents.iter().product::<usize>();
                    let rows = state
                        .narrow(0, 0, elements)
                        .and_then(|rows| rows.reshape(buffer.extents.clone()))
                        .map_err(|error| Error::Invalid(error.to_string()))?;
                    (Some(rows.clone()), Some(rows))
                }
                _ => (None, None),
            };
            Ok((context.name.clone(), halves.0, halves.1))
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(MediaCall {
        function: function.to_owned(),
        media: Some(media),
        index,
        ids: None,
        offsets: None,
        contexts,
        workspace: Vec::new(),
    })
}
