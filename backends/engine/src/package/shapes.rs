//! Model shape probing, shape caching across generations, and context-layout derivation.

use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, Condvar, Mutex, OnceLock, Weak};

use hlse::context::Context;
use hlse::mesh::DeviceMesh;
use hlse::model::{Outputs, methods as model_methods};
use hlse::objects::Checkpoint;
use hlse::request::Request;
use ops::family::{ExpertOrder, ExpertShape, TokenHistory};
use registry::{Access, Budget, Extent, Handle, Module, Objects, Registry, Term};
use service::lock;
use tensor::DType;

use super::Placement;
use super::host::{self, Meta, Paged};
use crate::storage::context::{self, ContextLayout, StateField};

/// The requests a causal step lends its model's forward: none, its rows being in its tensors.
pub(super) const NO_REQUESTS: &[Request] = &[];

/// The buffers a causal step lends its model's forward: none, being no media request's call.
pub(super) const NO_WORKSPACE: &[(String, u32)] = &[];

/// The error of a call into the module, as the model library states a refusal.
pub(super) fn refused(error: impl std::fmt::Display) -> weights::Error {
    weights::Error::Unsupported(format!("the deployment's model package: {error}"))
}

/// Lends the instance of the model registered for `architecture` the rank's checkpoint (the
/// store's `Checkpoint` object) for the call that opens the model, which lends it on to the
/// `load` kernels of the other module it calls; it ends with that call's lending
/// (`Handles::end_call`).
pub(super) fn lend_checkpoint(
    registry: &mut Registry,
    architecture: &str,
) -> weights::Result<Handle> {
    registry
        .objects_for(model_methods::NAME, architecture)
        .lend_payload(
            <dyn Checkpoint as hlse::interface::Interface>::NAME,
            (),
            Extent::whole(),
            Access::Read,
            Term::Call,
        )
        .map_err(refused)
}

/// Probes (or returns from the process-wide generation cache) the model's hidden width,
/// vocabulary, context layouts, token history, and routed-expert metadata.
pub(super) fn cached_probe(
    (builtins, module): (&Module, Option<&Module>),
    architecture: &str,
    (checkpoint, mesh, (blocks, unread), order): Placement<'_>,
    load_format: &str,
    (drafts, acceptance): (u32, &hlse::progress::Acceptance),
) -> weights::Result<ProbedShapes> {
    let placement = service::msgpack::encode(&(mesh, blocks))
        .map_err(|error| refused(format!("encoding placement key: {error}")))?;
    let shape_key = ShapeCacheKey {
        builtins: builtins.bytes_digest(),
        module: module.map(Module::bytes_digest),
        checkpoint: checkpoint.fingerprint()?,
        architecture: architecture.to_owned(),
        placement,
        unread: unread.to_vec(),
        order: order.clone(),
        load_format: load_format.to_owned(),
        drafts,
        acceptance_rule: acceptance.rule.code(),
        acceptance_drafting: match acceptance.drafting {
            hlse::progress::Drafting::Argmax => 0,
            hlse::progress::Drafting::Sampled => 1,
        },
        acceptance_bits: acceptance.rates.iter().copied().map(f32::to_bits).collect(),
    };
    let probed = shape_registry().resolve(shape_key, checkpoint, || {
        probe_shapes(
            (builtins, module),
            architecture,
            (checkpoint, mesh, (blocks, unread), order),
            load_format,
            (drafts, acceptance),
        )
    })?;
    Ok(probed.as_ref().clone())
}

#[derive(Clone, PartialEq, Eq, Hash)]
struct ShapeCacheKey {
    builtins: [u8; 32],
    module: Option<[u8; 32]>,
    checkpoint: [u8; 32],
    architecture: String,
    placement: Vec<u8>,
    unread: Vec<String>,
    order: ExpertOrder,
    load_format: String,
    drafts: u32,
    acceptance_rule: usize,
    acceptance_drafting: u8,
    acceptance_bits: Vec<u32>,
}

impl ShapeCacheKey {
    /// Whether `other` describes the same checkpoint, architecture, and placement under a
    /// different `(builtins, module)` generation so a newly probed generation supersedes it.
    fn same_deployment_slot(&self, other: &Self) -> bool {
        self.checkpoint == other.checkpoint
            && self.architecture == other.architecture
            && self.placement == other.placement
            && self.unread == other.unread
            && self.order == other.order
            && self.load_format == other.load_format
            && self.drafts == other.drafts
            && self.acceptance_rule == other.acceptance_rule
            && self.acceptance_drafting == other.acceptance_drafting
            && self.acceptance_bits == other.acceptance_bits
    }
}

#[derive(Clone)]
pub(super) struct ProbedShapes {
    pub(super) width: usize,
    pub(super) dtype: DType,
    pub(super) vocabulary: usize,
    pub(super) backings: Vec<ContextLayout>,
    pub(super) history: Option<TokenHistory>,
    pub(super) routed: Option<ExpertShape>,
    pub(super) routed_blocks: BTreeMap<String, u32>,
}

enum ShapeSlot {
    Loading,
    Ready {
        checkpoint: Weak<weights::Checkpoint>,
        shapes: Arc<ProbedShapes>,
    },
}

/// Ownership-driven single-flight table for probed model shapes.
///
/// Each cached entry carries a [`Weak`] handle to the [`weights::Checkpoint`] it was probed from
/// and is pruned automatically once all epochs using that checkpoint drop it; probing a new
/// `(builtins, module)` generation for the same deployment slot immediately supersedes older
/// generation entries for that slot.
struct ShapeRegistry {
    slots: Mutex<HashMap<ShapeCacheKey, ShapeSlot>>,
    ready: Condvar,
}

impl ShapeRegistry {
    fn new() -> Self {
        Self {
            slots: Mutex::new(HashMap::new()),
            ready: Condvar::new(),
        }
    }

    fn resolve(
        &self,
        key: ShapeCacheKey,
        checkpoint: &Arc<weights::Checkpoint>,
        probe: impl FnOnce() -> weights::Result<ProbedShapes>,
    ) -> weights::Result<Arc<ProbedShapes>> {
        let mut probe = Some(probe);
        loop {
            let mut slots = lock(&self.slots);
            slots.retain(|_, slot| match slot {
                ShapeSlot::Loading => true,
                ShapeSlot::Ready { checkpoint, .. } => checkpoint.strong_count() > 0,
            });
            match slots.get(&key) {
                Some(ShapeSlot::Ready { shapes, .. }) => return Ok(Arc::clone(shapes)),
                Some(ShapeSlot::Loading) => {
                    let _guard = self
                        .ready
                        .wait(slots)
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    continue;
                }
                None => {}
            }

            slots.insert(key.clone(), ShapeSlot::Loading);
            drop(slots);

            struct LoadingGuard<'a> {
                registry: &'a ShapeRegistry,
                key: Option<ShapeCacheKey>,
            }
            impl Drop for LoadingGuard<'_> {
                fn drop(&mut self) {
                    if let Some(key) = self.key.take() {
                        let mut slots = lock(&self.registry.slots);
                        if matches!(slots.get(&key), Some(ShapeSlot::Loading)) {
                            slots.remove(&key);
                        }
                        self.registry.ready.notify_all();
                    }
                }
            }

            let mut guard = LoadingGuard {
                registry: self,
                key: Some(key.clone()),
            };
            let run = probe
                .take()
                .ok_or_else(|| refused("shape probe closure already consumed"))?;
            let shapes = Arc::new(run()?);

            let mut slots = lock(&self.slots);
            // Evict superseded generation entries targeting the same deployment slot.
            slots.retain(|existing, slot| match slot {
                ShapeSlot::Loading => true,
                ShapeSlot::Ready {
                    checkpoint: owner, ..
                } => owner.strong_count() > 0 && !existing.same_deployment_slot(&key),
            });
            slots.insert(
                key,
                ShapeSlot::Ready {
                    checkpoint: Arc::downgrade(checkpoint),
                    shapes: Arc::clone(&shapes),
                },
            );
            guard.key = None;
            self.ready.notify_all();
            return Ok(shapes);
        }
    }

    #[cfg(test)]
    fn live_entries(&self) -> usize {
        let mut slots = lock(&self.slots);
        slots.retain(|_, slot| match slot {
            ShapeSlot::Loading => true,
            ShapeSlot::Ready { checkpoint, .. } => checkpoint.strong_count() > 0,
        });
        slots.len()
    }
}

fn shape_registry() -> &'static ShapeRegistry {
    static REGISTRY: OnceLock<ShapeRegistry> = OnceLock::new();
    REGISTRY.get_or_init(ShapeRegistry::new)
}

fn probe_shapes(
    (builtins, module): (&Module, Option<&Module>),
    architecture: &str,
    (checkpoint, mesh, (blocks, unread), order): Placement<'_>,
    load_format: &str,
    (drafts, acceptance): (u32, &hlse::progress::Acceptance),
) -> weights::Result<ProbedShapes> {
    // The shapes are read over the checkpoint the caller opened, composed with the base it
    // continues where it is an export of one.
    let opened = Arc::clone(checkpoint);
    let meta = Meta::new(Arc::clone(&opened))
        .with_format(load_format)
        .with_drafts(drafts)
        .with_acceptance(acceptance.clone())
        .ordered(order.clone());
    let meta = match blocks.is_empty() {
        true => meta,
        false => meta.placed_in(blocks.clone(), unread.to_vec()),
    };
    let store = Arc::new(crate::stats::Store::new());
    let (shape_objects, meta) = meta.into_objects(&store, Arc::new(registry::Unreachable));
    let mut shapes =
        Registry::with_builtins(builtins, module, shape_objects, Budget::MODEL).map_err(refused)?;
    if !shapes.resolves(model_methods::NAME, architecture) {
        return Err(refused(format!(
            "no model is registered for {architecture}"
        )));
    }
    let placed_in_blocks = !blocks.is_empty();
    let contexts = if placed_in_blocks {
        declared_contexts(&mut shapes, architecture, mesh)?
    } else {
        forward_one_token(&mut shapes, &meta, architecture, mesh)?
    };
    drop(shapes);
    let summary = lock(&meta).summary();
    drop(meta);

    // A model of blocks keeps no hidden rows and computes no logits: width and vocabulary 0.
    let (width, dtype) = match summary.hidden {
        Some(hidden) => hidden,
        None if placed_in_blocks => (0, DType::F32),
        None => return Err(refused("its forward outputs no hidden state")),
    };
    let vocabulary = match summary.vocabulary {
        Some(vocabulary) => vocabulary,
        None if placed_in_blocks => 0,
        None => {
            return Err(refused("its forward computes no logits over a vocabulary"));
        }
    };
    let backings = layout(&summary.paged, &summary.rows, &contexts)?;
    let history = summary.history.map(|(width, fill)| TokenHistory {
        width: width as u32,
        fill: fill as u32,
    });
    let routed = summary.routed;
    let routed_blocks = summary.routed_blocks;

    // An expert order names routed blocks of the model alone.
    if let Some(stray) = order
        .keys()
        .find(|block| !routed_blocks.contains_key(*block))
    {
        return Err(refused(format!(
            "{stray} is not a routed expert layer of {architecture}"
        )));
    }

    Ok(ProbedShapes {
        width,
        dtype,
        vocabulary,
        backings,
        history,
        routed,
        routed_blocks,
    })
}

/// Opens the model of blocks in `registry` at the rank's place `mesh` (whole: it reads its place
/// in each block from its checkpoint) over extents, and returns the contexts it declares.
fn declared_contexts(
    registry: &mut Registry,
    architecture: &str,
    mesh: DeviceMesh,
) -> weights::Result<Vec<(String, Context)>> {
    let checkpoint = lend_checkpoint(registry, architecture)?;
    let model: u64 = registry
        .call(
            model_methods::NAME,
            architecture,
            model_methods::OPEN,
            &(checkpoint, mesh),
        )
        .map_err(refused)?;
    registry.downgrade_owned(Objects::TENSOR_INTERFACE);
    registry
        .call(
            model_methods::NAME,
            architecture,
            model_methods::CONTEXTS,
            &model,
        )
        .map_err(refused)
}

/// Opens the model in `instance` at the rank `mesh` places, over extents, and runs its forward
/// of one token: the contexts it declares, as the rank holds them.
fn forward_one_token(
    registry: &mut Registry,
    host: &Arc<Mutex<Meta>>,
    architecture: &str,
    mesh: DeviceMesh,
) -> weights::Result<Vec<(String, Context)>> {
    let checkpoint = lend_checkpoint(registry, architecture)?;
    let model: u64 = registry
        .call(
            model_methods::NAME,
            architecture,
            model_methods::OPEN,
            &(checkpoint, mesh),
        )
        .map_err(refused)?;
    registry.downgrade_owned(Objects::TENSOR_INTERFACE);
    let contexts: Vec<(String, Context)> = registry
        .call(
            model_methods::NAME,
            architecture,
            model_methods::CONTEXTS,
            &model,
        )
        .map_err(refused)?;

    let (inputs, lent) = lock(host).prepare_pass(
        registry
            .objects_for(model_methods::NAME, architecture)
            .handles_mut(),
        &contexts,
    );
    let computed: Result<Outputs, _> = registry.call(
        model_methods::NAME,
        architecture,
        model_methods::FORWARD,
        &(
            model,
            "forward",
            0u32,
            inputs,
            lent,
            NO_REQUESTS,
            NO_WORKSPACE,
        ),
    );
    match computed {
        Ok(outputs) => {
            // The hidden state is read before `compute_logits` takes it: the model's call
            // releases the handle it is lent.
            let hidden = outputs.last_hidden().map(hlse::tensor::Tensor::handle);
            lock(host).record_outputs(registry.objects().handles(), hidden, None);
            let logits = hidden.and_then(|hidden_h| {
                registry
                    .call::<_, u32>(
                        model_methods::NAME,
                        architecture,
                        model_methods::COMPUTE_LOGITS,
                        &(model, hidden_h),
                    )
                    .ok()
            });
            lock(host).record_outputs(registry.objects().handles(), None, logits);
            lock(host).finish_pass(registry.objects_mut().handles_mut());
        }
        Err(error) => {
            lock(host).finish_pass(registry.objects_mut().handles_mut());
            return Err(refused(error));
        }
    }

    Ok(contexts)
}

/// What the base lays out for the contexts a model declares, in the order it declares them,
/// from each declaration and from which of the model's functions borrowed an appended context's
/// fields in a forward of one token and a draft of one token: `paged` names each appended
/// context a kernel borrowed fields of (`hlse::context::pages`) with the functions that did,
/// and `rows` the hidden rows the forward copied into a context, each by the context's name.
///
/// - An appended context whose fields the forward's kernels borrow is kept in the pool's pages,
///   laid out from the fields the model declared for each of its layers (`Context::append`). The
///   model's draft cache (`Context::draft`) is kept in pages whether or not the probe drafted:
///   only a forward that drafts writes it, and every count of drafts lays out one layout. A
///   context that holds the model's own encoding (`Context::encoded`) keeps its fields' declared
///   element types.
/// - An appended context the forward copies its hidden rows into is the rows the runner keeps
///   of a step, which the next draft reads: a position is one row of them.
/// - An overwritten context is a state a request keeps, written in place by every step, whose
///   snapshots the base keeps at block boundaries as checkpoints. Its layers and their fields (a
///   convolution's window, a delta rule's matrices) are the ones the model declared
///   (`Context::overwrite`).
/// - An appended context keyed by content is the encoder outputs of the request's images, one
///   row of the model's width, `row` bytes, a position; a model has at most one.
///
/// A declared appended context no function of the probe borrows or copies into (a secondary
/// modality's context in a multi-context model) is kept as step rows.
fn layout(
    paged: &Paged,
    rows: &BTreeMap<String, (Vec<usize>, DType)>,
    contexts: &[(String, Context)],
) -> weights::Result<Vec<ContextLayout>> {
    let mut layouts: Vec<ContextLayout> = Vec::with_capacity(contexts.len());
    for (name, context) in contexts {
        if layouts.iter().any(|other| other.name == *name) {
            return Err(refused(format!(
                "it declares two contexts named `{name}`: the base keeps a request's contexts \
                 by name"
            )));
        }
        // Only the keys a prefix chains name inputs after a position: an entry of any other
        // context that depends on the input after it would be published under a key that does
        // not cover it.
        let keyed_by_prefix = context.appends() && !context.keyed_by_content();
        if context.after_positions() > 0 && !keyed_by_prefix {
            return Err(refused(format!(
                "its context `{name}` depends on the input after its positions, which only an \
                 appended context of attention planes does"
            )));
        }
        // A draft cache is kept in pages whether or not the probe drafted: a model whose
        // checkpoint carries a drafter declares it whatever the drafts, so an epoch that does not
        // speculate lays it out for a kernel generation that starts to.
        let draft = context.is_draft();
        if draft && !keyed_by_prefix {
            return Err(refused(format!(
                "its context `{name}` is a draft cache, which only an appended context keyed by \
                 a request's prefix is"
            )));
        }
        let bytes = context.bytes();
        let window = context.kept().unwrap_or(0);
        let entry = if context.keyed_by_content() {
            if !context.appends() || bytes == 0 {
                return Err(refused(format!(
                    "its context `{name}` keyed by content must be an appended context with \
                     non-zero field bytes"
                )));
            }
            ContextLayout::content(name.clone(), bytes as u64, host::declared_fields(context))
        } else if !context.appends() {
            ContextLayout::overwritten(name.clone(), bytes as u64, overwritten(name, context)?)
                .shards(shards(context))
        } else if paged.contains(name) || draft {
            let positions = |count: usize| {
                u32::try_from(count).map_err(|_| {
                    refused(format!(
                        "its context `{name}` states more positions around a step than a u32 \
                         counts"
                    ))
                })
            };
            ContextLayout::appended_planes(
                name.clone(),
                (window, bytes as u64),
                pages(name, context)?,
                host::declared_fields(context),
            )
            .ahead(positions(context.ahead_positions())?)
            .after(positions(context.after_positions())?)
            .encoded(context.is_encoded())
            .draft(draft)
            .strides(
                context
                    .strides()
                    .iter()
                    .map(|&every| positions(every))
                    .collect::<weights::Result<_>>()?,
            )
            .shards(shards(context))
        } else if let Some((shape, dtype)) = rows.get(name) {
            let width = shape.last().copied().unwrap_or(0);
            let row = width * dtype.size_in_bytes().unwrap_or(0);
            if row != bytes {
                return Err(refused(format!(
                    "its appended context `{name}` holds {bytes} bytes a position and its \
                     forward keeps rows of {row} bytes in it"
                )));
            }
            ContextLayout::ephemeral_rows(name.clone(), bytes as u64)
        } else {
            ContextLayout::ephemeral_rows(name.clone(), bytes as u64)
        };
        layouts.push(entry);
    }

    Ok(layouts)
}

/// How each field of `context` is split over the tensor-parallel group, as the model declared it
/// (`Context::shard`), in the fields' order.
fn shards(context: &Context) -> Vec<Option<hlse::context::Shard>> {
    (0..context.fields().len())
        .map(|field| context.shard_of(field).cloned())
        .collect()
}

/// The layers of the appended context `name` the arena keeps in pages, as the model declared
/// them, each keeping the context's fields (`Context::append`). The arena lays every field out by
/// its declaration alone, whatever their number, shapes and element types
/// (`crate::storage::pool::layout`), and a kernel borrows each by its name
/// (`hlse::context::pages`), so the base reads no role into a field: an attention layer's
/// keys and values, an indexer's keys and a model's own encoded planes are all fields of a page.
/// What no page can keep is refused: a context of no layer or no field, or a field whose entry
/// holds no element.
fn pages(name: &str, context: &Context) -> weights::Result<u32> {
    let fields = context.fields();
    let refuse = |reason: String| {
        refused(format!(
            "its appended context `{name}` declares {} layers of {fields:?}: {reason}",
            context.layers()
        ))
    };
    if context.layers() == 0 || fields.is_empty() {
        return Err(refuse(
            "a context of pages keeps a layer of fields".to_owned(),
        ));
    }
    if let Some((field, ..)) = fields
        .iter()
        .find(|(_, _, dims)| dims.iter().product::<usize>() == 0)
    {
        return Err(refuse(format!(
            "its field `{field}` keeps no element at a position"
        )));
    }

    u32::try_from(context.layers())
        .map_err(|_| refuse("it states more layers than a u32 counts".to_owned()))
}

/// The layers an overwritten context `name` is laid out as: the fields the model declared for
/// each of its layers, in order.
fn overwritten(name: &str, context: &Context) -> weights::Result<Vec<Vec<StateField>>> {
    let bytes = context.bytes();
    let fields = host::declared_fields(context);
    let layer = context::layer_bytes(&fields).map_err(refused)? as usize;
    if layer == 0 || !bytes.is_multiple_of(layer) {
        return Err(refused(format!(
            "its context `{name}` declares {bytes} bytes, no whole number of layers of {layer}"
        )));
    }
    Ok(vec![fields; bytes / layer])
}

#[cfg(test)]
mod tests {
    use super::*;

    use hlse::tensor::DType as Element;

    /// The keys and values of `layers` attention layers of `kv_heads` heads of 128 BF16 elements,
    /// as a model declares their appended context.
    fn attention(layers: usize, kv_heads: usize) -> Context {
        let entry = [kv_heads, 128];
        Context::append(
            layers,
            &[
                ("key", Element::Bf16, &entry),
                ("value", Element::Bf16, &entry),
            ],
        )
    }

    /// One BF16 row of `width` a position, as a model declares a context of rows.
    fn rows_of(width: usize) -> Context {
        Context::append(1, &[("features", Element::Bf16, &[width])])
    }

    /// The contexts whose fields a probe's forward borrowed, by name.
    fn paged(lent: &[&str]) -> Paged {
        lent.iter().map(|&name| name.to_owned()).collect()
    }

    /// The width of a row of the model: 2048 BF16 elements.
    const WIDTH: usize = 2048;

    /// A gated delta network's state as a model declares it for `layers` layers: a window of three
    /// inputs of 64 BF16 channels, and four FP32 matrices of 16 × 16.
    fn gated_delta(layers: usize) -> Context {
        Context::overwrite(
            layers,
            &[
                ("conv", hlse::tensor::DType::Bf16, &[3, 64]),
                ("recurrent", hlse::tensor::DType::F32, &[4, 16, 16]),
            ],
        )
    }

    /// The declarations `contexts`, each by name.
    fn named(contexts: Vec<(&str, Context)>) -> Vec<(String, Context)> {
        contexts
            .into_iter()
            .map(|(name, context)| (name.to_owned(), context))
            .collect()
    }

    /// A hybrid model's declaration, the attention layers' keys and values appended and the
    /// gated delta layers' state overwritten, lays out the cache of the attention layers and a
    /// state of the declared layers, each with the fields the model declared, in order.
    #[test]
    fn an_overwritten_context_is_laid_out_as_its_declared_fields() {
        let contexts = named(vec![("kv", attention(4, 8)), ("gdn", gated_delta(3))]);
        let backings = layout(&paged(&["kv"]), &BTreeMap::new(), &contexts).unwrap();

        let [kv, gdn] = &backings[..] else {
            panic!("{backings:?}");
        };
        assert!(kv.is_paged());
        assert_eq!(kv.layers(), 4);
        assert!(gdn.is_overwrite());
        assert_eq!(gdn.fields.len(), 3);
        for fields in &gdn.fields {
            let laid: Vec<(&str, DType, &[usize])> = fields
                .iter()
                .map(|field| (field.name.as_str(), field.dtype, field.dims.as_slice()))
                .collect();
            assert_eq!(
                laid,
                [
                    ("conv", DType::BF16, &[3, 64][..]),
                    ("recurrent", DType::F32, &[4, 16, 16][..]),
                ]
            );
        }
    }

    /// An overwritten context that declares no field keeps no state the base can lay out, and
    /// refuses the model.
    #[test]
    fn an_overwritten_context_of_no_fields_refuses_the_model() {
        let contexts = named(vec![
            ("kv", attention(4, 8)),
            ("gdn", Context::overwrite(3, &[])),
        ]);
        let refusal = layout(&paged(&["kv"]), &BTreeMap::new(), &contexts)
            .err()
            .map(|error| error.to_string())
            .unwrap_or_default();
        assert!(refusal.contains("`gdn`"), "{refusal}");
    }

    /// A model with an embedded drafter declares a secondary appended KV context beside its main
    /// KV context and overwritten state; both appended contexts are laid out uniformly as paged
    /// planes.
    #[test]
    fn a_secondary_appended_context_is_laid_out_beside_the_main_cache() {
        let contexts = named(vec![
            ("kv", attention(4, 8)),
            ("gdn", gated_delta(3)),
            ("mtp", attention(1, 8)),
        ]);
        let lent = paged(&["kv", "mtp"]);
        let backings = layout(&lent, &BTreeMap::new(), &contexts).unwrap();

        assert!(backings[0].is_paged() && backings[2].is_paged());
        assert_eq!((backings[0].layers(), backings[2].layers()), (4, 1));
        assert!(backings[1].is_overwrite());
    }

    /// A draft cache is laid out in pages of its declared planes whether or not the probe
    /// drafted, as a model that carries a drafter declares it without speculating; the same
    /// layout as when the probe's draft borrowed it. So is one whose entries depend on no input
    /// after their positions (DeepSeek-V4.1's DSpark context) as well as one whose entries embed
    /// the next token (Qwen3.6's MTP layer).
    #[test]
    fn a_draft_cache_is_laid_out_in_pages_whether_or_not_the_probe_drafted() {
        for draft in [attention(1, 8).draft(), attention(1, 8).after(1).draft()] {
            let contexts = named(vec![
                ("kv", attention(4, 8)),
                ("gdn", gated_delta(3)),
                ("mtp", draft),
            ]);
            let undrafted = layout(&paged(&["kv"]), &BTreeMap::new(), &contexts).unwrap();
            let drafted = layout(&paged(&["kv", "mtp"]), &BTreeMap::new(), &contexts).unwrap();

            assert!(undrafted[2].is_paged());
            assert_eq!(undrafted[2].layers(), 1);
            assert_eq!(undrafted, drafted);
        }
    }

    /// A model that takes images declares its encoder's output, appended fields keyed
    /// by content, beside its cache: the base keeps it as the rank's encoder outputs, which a
    /// prefill computes into its content staging.
    #[test]
    fn a_context_keyed_by_content_is_the_encoder_outputs() {
        let contexts = named(vec![
            ("kv", attention(4, 8)),
            ("image", rows_of(WIDTH).content()),
        ]);
        let backings = layout(&paged(&["kv"]), &BTreeMap::new(), &contexts).unwrap();

        assert!(backings[0].is_paged());
        assert_eq!(backings[1].name, "image");
        assert!(backings[1].is_content());
    }

    /// Pages are laid out from the declared fields, whatever their number, shapes and types: an
    /// indexer's keys every `ratio` positions beside the keys and values, or one layer of a
    /// model's own encoded planes beside the marks of its positions. A context of no field or of
    /// an empty entry, and an empty content context, are refused; sliding windows and several
    /// appended and content contexts are laid out.
    #[test]
    fn pages_are_laid_out_from_the_declared_fields_and_refuse_what_the_pool_cannot_keep() {
        let refused = |contexts: Vec<(&str, Context)>| match layout(
            &paged(&["kv"]),
            &BTreeMap::new(),
            &named(contexts),
        ) {
            Ok(_) => panic!("the declaration was laid out"),
            Err(error) => error.to_string(),
        };
        let laid = |context: Context| {
            let mut backings = layout(
                &paged(&["kv"]),
                &BTreeMap::new(),
                &named(vec![("kv", context)]),
            )
            .unwrap();
            backings.remove(0)
        };
        let declared = |layout: &ContextLayout| -> Vec<Vec<(String, DType, Vec<usize>)>> {
            layout
                .fields
                .iter()
                .map(|fields| {
                    fields
                        .iter()
                        .map(|field| (field.name.clone(), field.dtype, field.dims.clone()))
                        .collect()
                })
                .collect()
        };

        // A layer of no field, and a field of no element, are no page of the pool.
        assert!(refused(vec![("kv", Context::append(2, &[]))]).contains("a layer of fields"));
        let empty = Context::append(
            2,
            &[
                ("key", Element::Bf16, &[8, 128]),
                ("value", Element::Bf16, &[8, 0]),
            ],
        );
        assert!(refused(vec![("kv", empty)]).contains("`value` keeps no element"));
        assert!(
            refused(vec![
                ("kv", attention(4, 8)),
                ("image", Context::append(1, &[]).content())
            ])
            .contains("keyed by content")
        );

        // An indexer's keys, one of 64 elements every four positions, beside the planes.
        let indexed = laid(
            Context::append(
                4,
                &[
                    ("key", Element::Bf16, &[8, 128]),
                    ("value", Element::Bf16, &[8, 128]),
                    ("index_keys", Element::Bf16, &[64]),
                ],
            )
            .every("index_keys", 4),
        );
        assert!(indexed.is_paged());
        assert_eq!(indexed.layers(), 4);
        assert_eq!(indexed.strides, [1, 1, 4]);
        assert_eq!(
            indexed.decl.bytes_per_position,
            4 * (2 * 8 * 128 * 2 + 64 * 2 / 4)
        );

        // One layer of a position's marks and sixteen encoded planes of 1216 elements, every
        // field of which a page of the layer keeps, in the declared order.
        let mut fields = vec![
            ("key".to_owned(), Element::Bf16, vec![1, 16]),
            ("value".to_owned(), Element::Bf16, vec![1, 16]),
        ];
        fields.extend((0..16).map(|plane| (format!("plane{plane}"), Element::Bf16, vec![1216])));
        let borrowed: Vec<(&str, Element, &[usize])> = fields
            .iter()
            .map(|(name, dtype, dims)| (name.as_str(), *dtype, dims.as_slice()))
            .collect();
        let planes = laid(Context::append(1, &borrowed));
        assert!(planes.is_paged());
        assert_eq!(planes.layers(), 1);
        assert_eq!(planes.strides, [1; 18]);
        assert_eq!(
            declared(&planes),
            [fields
                .iter()
                .map(|(name, _, dims)| (name.clone(), DType::BF16, dims.clone()))
                .collect::<Vec<_>>()]
        );
        assert_eq!(
            planes.decl.bytes_per_position,
            (2 * 16 + 16 * 1216) as u64 * 2
        );

        // Sliding window, several appended contexts and several content contexts.
        let multi = layout(
            &paged(&["a", "b"]),
            &BTreeMap::new(),
            &named(vec![
                ("a", attention(4, 8)),
                ("b", attention(4, 8).window(64)),
                ("image", rows_of(WIDTH).content()),
                ("audio", rows_of(WIDTH).content()),
            ]),
        )
        .unwrap();
        assert_eq!(multi.len(), 4);
        assert_eq!(multi[0].decl.window, 0);
        assert_eq!(multi[1].decl.window, 64);
        assert!(multi[2].is_content() && multi[3].is_content());
    }

    #[test]
    fn shape_registry_reclaims_on_checkpoint_drop_and_generation_supersession() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("config.json"), r#"{"architectures":["M"]}"#).unwrap();
        let checkpoint = Arc::new(weights::Checkpoint::config_only(dir.path()));

        let make_key = |builtins_tag: u8, rank: u8| ShapeCacheKey {
            builtins: [builtins_tag; 32],
            module: None,
            checkpoint: checkpoint.fingerprint().unwrap(),
            architecture: "M".to_owned(),
            placement: vec![rank],
            unread: Vec::new(),
            order: BTreeMap::new(),
            load_format: "auto".to_owned(),
            drafts: 0,
            acceptance_rule: 0,
            acceptance_drafting: 0,
            acceptance_bits: Vec::new(),
        };
        let sample_shapes = |width: usize| ProbedShapes {
            width,
            dtype: DType::BF16,
            vocabulary: 32_000,
            backings: Vec::new(),
            history: None,
            routed: None,
            routed_blocks: BTreeMap::new(),
        };

        let registry = ShapeRegistry::new();
        let mut probes = 0usize;

        // First probe reads checkpoint sidecars/files (as `probe_shapes` does via `ObjectWire`)
        // and populates the cache; a repeat lookup on the same handle must still hit because
        // `Checkpoint::fingerprint()` is invariant under read history.
        let r0_g1 = registry
            .resolve(make_key(1, 0), &checkpoint, || {
                probes += 1;
                let _ = checkpoint.sidecar("config.json")?;
                checkpoint.record_file_read(dir.path().join("config.json"));
                Ok(sample_shapes(1024))
            })
            .unwrap();
        let r0_g1_hit = registry
            .resolve(make_key(1, 0), &checkpoint, || {
                probes += 1;
                Ok(sample_shapes(9999))
            })
            .unwrap();
        assert_eq!(probes, 1);
        assert_eq!(r0_g1.width, 1024);
        assert_eq!(r0_g1_hit.width, 1024);

        // A freshly opened checkpoint handle over the same unchanged directory must match
        // `same_deployment_slot` so hot-update generation supersession evicts the prior entry.
        let reopened = Arc::new(weights::Checkpoint::config_only(dir.path()));
        assert_eq!(
            reopened.fingerprint().unwrap(),
            checkpoint.fingerprint().unwrap(),
            "probed and freshly opened checkpoint handles must share the same fingerprint"
        );

        // A second rank (different placement) coexists without evicting rank 0.
        let _r1_g1 = registry
            .resolve(make_key(1, 1), &checkpoint, || {
                probes += 1;
                Ok(sample_shapes(1024))
            })
            .unwrap();
        assert_eq!(registry.live_entries(), 2);

        // Probing a newer WASM generation for rank 0 immediately supersedes rank 0's old entry
        // while keeping rank 1 intact.
        let r0_g2 = registry
            .resolve(make_key(2, 0), &checkpoint, || {
                probes += 1;
                Ok(sample_shapes(2048))
            })
            .unwrap();
        assert_eq!(r0_g2.width, 2048);
        assert_eq!(registry.live_entries(), 2);

        // Dropping the owning `Arc<Checkpoint>` allows all shape entries bound to it to reclaim.
        drop(checkpoint);
        assert_eq!(registry.live_entries(), 0);
    }
}
