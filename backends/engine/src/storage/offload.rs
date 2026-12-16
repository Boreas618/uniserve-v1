//! A rank's offloaded layer stack: the weights a block placed with `weights = "host"` keeps in
//! host storage, and the device slots its layers stream through ([`ops::offload`]).
//!
//! ## The plan
//!
//! A rank whose blocks keep their weights in host storage decides, from the meta load of its
//! model (`MetaWeights`, which states every weight the load reads, in its order, before any byte
//! is read), which weights go there ([`Plan::of`]): the matrices of the repeated layer stack of
//! the tensors the blocks read. The stack is the checkpoint path whose numbered children (at least
//! two so streaming saves device memory) hold the most bytes of those matrices (`model.layers` of a
//! text model, `transformer.transformer_blocks` of a diffusion network), as the tree of a
//! checkpoint's names is the tree of its modules. Read-only layer weights of rank at least two
//! (2D projection matrices and 3D stacked MoE expert weights and block scales) stream through the
//! slots; 0D/1D tensors (norms, biases, scalar scales) and weights outside the stack stay in
//! device storage. Within each layer the offloaded weights
//! lie back to back in the load's order, 256-byte aligned as a device allocation is, and every
//! layer takes one range of the same extent: the largest layer's bytes, rounded up to the device's
//! allocation granularity, so layers of other shapes (a hybrid model's) stream alike.
//!
//! ## The storage
//!
//! The weights are host storage of the host's Storage Server, filed under each weight's key
//! before a GPU is named (`storage::key::weight`): one copy on the host, which every rank,
//! epoch, standby and relaunch of the host that loads the same weights maps read-only, admitted
//! under the host's storage rule (`storage_config.host_reserve_gib`). A rank that finds a weight
//! retained there reads no byte of it; it writes the others into host storage the server creates
//! for it and puts them when its load ends ([`HostLayers::finish`]), each at its offset. A rank
//! that loses the race to put a weight maps the one the server kept.
//!
//! ## The slots
//!
//! The rank reserves one device address range per layer, back to back, and maps the range of
//! layer `i` to slot `i mod plan.slots()`, a device allocation of the extent's bytes the rank
//! creates; the slots are the only device storage the stack takes. Each weight's tensor lies at
//! its offset in its layer's range, so the address a kernel reads names the layer it needs, and
//! the launches that read the stack copy each layer into its slot ahead of its use
//! ([`ops::offload`]).

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::sync::{Arc, Mutex};

use platform::{Background, DeviceId};
use storage::protocol::Sharing;
use storage::{Key, Location, Mode};
use weights::{Shape, Tensor, WeightKey};

use crate::error::{Error, Result};
use crate::storage::allocation::Storage;
use crate::storage::client::{StorageClient, byte_tensor};
use crate::storage::pool::host_pages::os_page_size;
use crate::storage::storage_key;
use service::lock;

/// The alignment of each weight in a layer's range: a device allocation's
/// ([`ops::allocator::ALIGNMENT`]), so a kernel reads an offloaded weight as any other.
const ALIGNMENT: u64 = ops::allocator::ALIGNMENT;

/// The alignment of each layer's bytes in host storage: at least one OS page (4 KiB on x86_64,
/// 64 KiB on ARM64 GB200) and at least [`ALIGNMENT`], so each layer starts on a page boundary.
fn host_page_alignment() -> u64 {
    os_page_size().max(ALIGNMENT)
}

/// Which checkpoint tensors the blocks a rank keeps in host storage read.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Scope {
    /// Every tensor: the block is the whole model, or reads a flat checkpoint's own shards.
    Whole,
    /// The tensors of these components, a pipeline's directories, which name a tensor's first
    /// path segment (`transformer.transformer_blocks.0.attn1.to_q.weight`).
    Components(BTreeSet<String>),
}

impl Scope {
    /// Whether the blocks read the checkpoint tensor `name`.
    fn holds(&self, name: &str) -> bool {
        match self {
            Self::Whole => true,
            Self::Components(components) => name
                .split('.')
                .next()
                .is_some_and(|first| components.contains(first)),
        }
    }
}

/// Where an offloaded weight lies: its layer, in the stack's order, and its bytes in the layer's
/// range.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Place {
    layer: usize,
    offset: u64,
    length: u64,
}

/// The offloaded stack of one rank's load: which weights it holds and where each lies.
#[derive(Clone, Debug)]
pub(crate) struct Plan {
    /// The checkpoint path whose numbered children are the layers (`model.layers`).
    stack: String,
    /// The layers' numbers in the checkpoint, in the stack's order.
    layers: Vec<usize>,
    /// Physical device slot count streamed through (`1 <= slots <= layers.len()`).
    slots: usize,
    /// The bytes of each layer's range and of each slot: a multiple of the allocation
    /// granularity.
    extent: u64,
    /// Each weight's place.
    places: HashMap<WeightKey, Place>,
    /// The weights in the load's order, each once.
    order: Vec<WeightKey>,
}

/// The stack path and layer number of the checkpoint tensor `name`: its path up to its first
/// numbered segment, and that number (`model.layers.3.mlp.up_proj.weight` is layer 3 of
/// `model.layers`). `None` for a name with no numbered segment.
fn layer_of(name: &str) -> Option<(String, usize)> {
    let segments: Vec<&str> = name.split('.').collect();
    let at = segments.iter().position(|segment| {
        !segment.is_empty() && segment.bytes().all(|byte| byte.is_ascii_digit())
    })?;
    if at == 0 {
        return None;
    }
    let number = segments[at].parse().ok()?;
    Some((segments[..at].join("."), number))
}

/// Whether `key` has matrix or higher rank (2D projections and 3D stacked MoE expert weights and
/// block scales) eligible for layer-wise host offloading, leaving 0D/1D norms, biases, and scalar
/// scales device-resident.
fn is_offloadable_rank(key: &WeightKey) -> bool {
    key.shape.dims().len() >= 2
}

impl Plan {
    /// The stack of the weights a load of `loads`, `(key, writable, length)` in its order as a
    /// meta load states them, reads within `scope`: the rank >= 2 read-only weights (2D matrices
    /// and 3D stacked expert weights) of the stack path that holds the most of their bytes among
    /// those with at least two numbered layers, each layer's packed back to back, and every
    /// layer's range `granularity`-aligned.
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] when no stack of at least two layers holds an offloadable weight of
    /// the scope.
    pub(crate) fn of(
        loads: &[(WeightKey, bool, u64)],
        scope: &Scope,
        granularity: u64,
    ) -> Result<Self> {
        let min_layers = 2;
        // Each candidate's stack and layer: a rank >= 2 weight the model only reads, every tensor
        // of which lies in the scope and in one layer of one stack.
        let mut candidates: Vec<(&WeightKey, String, usize, u64)> = Vec::new();
        let mut seen = HashSet::new();
        for (key, writable, length) in loads {
            if *writable
                || *length == 0
                || key.residency == weights::Residency::HostMapped
                || !is_offloadable_rank(key)
            {
                continue;
            }
            if !key.tensors.iter().all(|name| scope.holds(name)) {
                continue;
            }
            let mut layers = key.tensors.iter().map(|name| layer_of(name));
            let Some(Some(first)) = layers.next() else {
                continue;
            };
            if !layers.all(|layer| layer.as_ref() == Some(&first)) {
                continue;
            }
            if seen.insert(key) {
                candidates.push((key, first.0, first.1, *length));
            }
        }

        // The stack: the path of at least `min_layers` numbered layers whose matrices hold the most
        // bytes, the first such path by name on a tie.
        let mut stacks: BTreeMap<&str, (BTreeSet<usize>, u64)> = BTreeMap::new();
        for (_, stack, layer, length) in &candidates {
            let (layers, bytes) = stacks.entry(stack.as_str()).or_default();
            layers.insert(*layer);
            *bytes = bytes.saturating_add(*length);
        }
        let chosen = stacks
            .iter()
            .filter(|(_, (layers, _))| layers.len() >= min_layers)
            .max_by(|(left, (_, left_bytes)), (right, (_, right_bytes))| {
                left_bytes.cmp(right_bytes).then_with(|| right.cmp(left))
            })
            .map(|(stack, (layers, _))| ((*stack).to_owned(), layers.iter().copied().collect()));
        let Some((stack, layers)) = chosen else {
            return Err(Error::Unsupported(format!(
                "the block keeps its weights in host storage (`weights = \"host\"`), and no \
                 checkpoint path among the tensors it reads holds the matrices of at least \
                 {min_layers} numbered layers to stream"
            )));
        };
        let layers: Vec<usize> = layers;
        let slots = ops::offload::streaming_slots(layers.len());

        // Each layer's matrices back to back in the load's order.
        let position: HashMap<usize, usize> = layers
            .iter()
            .enumerate()
            .map(|(position, number)| (*number, position))
            .collect();
        let mut ends = vec![0_u64; layers.len()];
        let mut places = HashMap::new();
        let mut order = Vec::new();
        for (key, path, number, length) in candidates {
            if path != stack {
                continue;
            }
            let &layer = position.get(&number).ok_or_else(|| {
                Error::Invariant(format!(
                    "layer {number} of `{stack}` is missing from its layer index"
                ))
            })?;
            let offset = ends[layer].next_multiple_of(ALIGNMENT);
            ends[layer] = offset.checked_add(length).ok_or_else(|| {
                Error::Invalid(format!("layer {number} of `{stack}` overflows a length"))
            })?;
            places.insert(
                key.clone(),
                Place {
                    layer,
                    offset,
                    length,
                },
            );
            order.push(key.clone());
        }
        let largest = ends.iter().copied().max().unwrap_or(0);
        let extent = largest.div_ceil(granularity).saturating_mul(granularity);

        Ok(Self {
            stack,
            layers,
            slots,
            extent,
            places,
            order,
        })
    }

    /// Looks up `key`'s place in the plan without panicking.
    fn place(&self, key: &WeightKey) -> Result<Place> {
        self.places
            .get(key)
            .copied()
            .ok_or_else(|| Error::Invariant(format!("offloaded layer plan holds no weight {key}")))
    }

    /// Whether the stack holds `key`.
    pub(crate) fn holds(&self, key: &WeightKey) -> bool {
        self.places.contains_key(key)
    }

    /// Whether `key` is an offloadable (rank >= 2) weight of the stack's layers that the plan does
    /// not hold: a load that reads other weights of the stack than the one the plan was made from.
    fn strays(&self, key: &WeightKey) -> bool {
        !self.holds(key)
            && is_offloadable_rank(key)
            && key.tensors.iter().any(|name| {
                layer_of(name).is_some_and(|(stack, number)| {
                    stack == self.stack && self.layers.contains(&number)
                })
            })
    }

    /// The bytes of the stack's matrices.
    pub(crate) fn bytes(&self) -> u64 {
        self.places.values().map(|place| place.length).sum()
    }

    /// The bytes of the device slots the stack streams through.
    pub(crate) fn slot_bytes(&self) -> u64 {
        self.extent.saturating_mul(self.slots as u64)
    }

    /// Each layer's packed bytes, the end of its last weight.
    fn layer_bytes(&self) -> Vec<u64> {
        let mut ends = vec![0_u64; self.layers.len()];
        for place in self.places.values() {
            ends[place.layer] = ends[place.layer].max(place.offset + place.length);
        }
        ends
    }

    /// Where the weights of `keys` lie in host storage this rank writes them in: each layer's
    /// weights at their offsets in the layer's range, the layers back to back from OS page-aligned
    /// starts. Returns each weight's host offset and the storage's bytes.
    fn host_layout(&self, keys: &HashSet<&WeightKey>) -> Result<(HashMap<WeightKey, u64>, u64)> {
        self.host_layout_aligned(keys, host_page_alignment())
    }

    /// Computes host storage offsets for `keys` aligning each layer start to `alignment`.
    fn host_layout_aligned(
        &self,
        keys: &HashSet<&WeightKey>,
        alignment: u64,
    ) -> Result<(HashMap<WeightKey, u64>, u64)> {
        if alignment == 0 {
            return Err(Error::Invalid(
                "offload host alignment must be non-zero".into(),
            ));
        }
        let mut starts = vec![None; self.layers.len()];
        let ends = self.layer_bytes();
        let mut cursor = 0_u64;
        for key in &self.order {
            if !keys.contains(key) {
                continue;
            }
            let layer = self.place(key)?.layer;
            if starts[layer].is_none() {
                starts[layer] = Some(cursor);
                cursor = cursor
                    .checked_add(ends[layer])
                    .and_then(|end| end.checked_next_multiple_of(alignment))
                    .ok_or_else(|| {
                        Error::Invalid("offloaded host storage byte length overflows u64".into())
                    })?;
            }
        }
        let mut offsets = HashMap::with_capacity(keys.len());
        for &key in keys {
            let place = self.place(key)?;
            let start = starts[place.layer].ok_or_else(|| {
                Error::Invariant(format!(
                    "offloaded weight {key} belongs to layer {} with no assigned host start",
                    place.layer
                ))
            })?;
            let offset = start.checked_add(place.offset).ok_or_else(|| {
                Error::Invalid(format!("offloaded host offset for {key} overflows u64"))
            })?;
            offsets.insert(key.clone(), offset);
        }
        Ok((offsets, cursor))
    }
}

/// Mapped host storages and each retained weight's `(storage_index, byte_offset)`.
type RetainedHost = (Vec<Arc<Storage>>, HashMap<WeightKey, (usize, u64)>);

/// The host storage this rank writes the weights no host copy held into, until its load ends.
struct Region {
    /// The server's number of the storage, which the put names.
    storage: u64,
    /// The storage's writable mapping.
    mapping: Arc<Storage>,
    /// Each weight's offset in it.
    offsets: HashMap<WeightKey, u64>,
    /// The weights written so far.
    written: HashSet<WeightKey>,
}

/// What a [`HostLayers`] changes as its loads go.
struct State {
    /// The stack installed for the launches that read it, over the host copies of `held`.
    installed: Option<ops::offload::Installed>,
    /// Each weight's host bytes: the index of its storage in `storages` and its offset there.
    held: HashMap<WeightKey, (usize, u64)>,
    /// The host storages the weights lie in, mapped and registered for device copies.
    storages: Vec<Arc<Storage>>,
    /// The storage this rank writes, while its load runs.
    region: Option<Region>,
}

/// A rank's offloaded layer stack: its plan, its weights' host storage and its device slots.
pub struct HostLayers {
    plan: Plan,
    device: DeviceId,
    client: Arc<StorageClient>,
    state: Mutex<State>,
    /// The layers' address ranges, back to back, layer `i`'s mapping slot `i mod plan.slots`.
    /// Unmapped strictly after [`State::installed`] is uninstalled in [`Drop`].
    slots: Arc<Storage>,
}

impl Drop for HostLayers {
    fn drop(&mut self) {
        // Explicitly uninstall the stack from `ops::offload` before unmapping either the host
        // storages it copies from or the device slots it streams into, rather than relying on
        // implicit struct field drop order.
        let (installed, region, storages) = {
            let state = self
                .state
                .get_mut()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            (
                state.installed.take(),
                state.region.take(),
                std::mem::take(&mut state.storages),
            )
        };
        drop(installed);
        drop(region);
        drop(storages);
    }
}

impl HostLayers {
    /// The stack of `plan` on `device`: its slots created and zeroed, the host copies the server
    /// retains mapped, host storage created for the others, and the stack installed for the
    /// launches that read it.
    ///
    /// # Errors
    ///
    /// The device's refusal of the slots, the server's of a lookup or of the host storage (the
    /// host cannot hold it), or a retained copy of another length than the plan's.
    pub(crate) fn new(
        background: &Background,
        plan: Plan,
        client: Arc<StorageClient>,
        device: DeviceId,
    ) -> Result<Self> {
        let slots = Self::slots(background, &plan, device, &client)?;
        let keys: Vec<&WeightKey> = plan.order.iter().collect();
        let (mut storages, mut held) =
            Self::map_retained(background, &plan, &client, device, &keys)?;

        let missing: HashSet<&WeightKey> = plan
            .order
            .iter()
            .filter(|key| !held.contains_key(*key))
            .collect();
        let region = if !missing.is_empty() {
            let (offsets, bytes) = plan.host_layout(&missing)?;
            let (storage, record, descriptor) = client.allocate(
                "creating host storage of offloaded weights",
                Location::Host { numa_node: None },
                bytes,
                None,
            )?;
            let mapping =
                Storage::map_host(background, descriptor, record.bytes as usize, device, true)?;
            let index = storages.len();
            storages.push(Arc::clone(&mapping));
            for (key, offset) in &offsets {
                held.insert(key.clone(), (index, *offset));
            }
            Some(Region {
                storage,
                mapping,
                offsets,
                written: HashSet::new(),
            })
        } else {
            None
        };
        let stack = Self::build_stack(&plan, &slots, &storages, &held)?;
        let installed = Some(ops::offload::install(stack));
        tracing::info!(
            device = %device,
            stack = %plan.stack,
            layers = plan.layers.len(),
            weights = plan.order.len(),
            bytes = plan.bytes(),
            retained = plan.order.len() - missing.len(),
            slot_bytes = plan.slot_bytes(),
            "the rank keeps its layer stack's weights in host storage"
        );
        Ok(Self {
            plan,
            device,
            client,
            state: Mutex::new(State {
                installed,
                held,
                storages,
                region,
            }),
            slots,
        })
    }

    /// The layers' address ranges on `device`, each mapping its slot: the slots this process
    /// creates, zeroed: a plan entry's run reads a call's weights where they lie
    /// (`ops::plan`), which may be a slot no copy filled yet, and reads zeros there.
    fn slots(
        background: &Background,
        plan: &Plan,
        device: DeviceId,
        client: &StorageClient,
    ) -> Result<Arc<Storage>> {
        let extent = usize::try_from(plan.extent)
            .map_err(|_| Error::Invalid("a layer's range overflows an address".into()))?;
        let slots = Storage::segmented(
            background,
            device,
            &vec![(extent, platform::SegmentKind::ReadWrite); plan.layers.len()],
            &[],
            client.runtime().cloned(),
            client.cancel().cloned(),
        )?;

        let slot_count = plan.slots;
        let created = (0..slot_count)
            .map(|slot| slots.create_segment(background, slot))
            .collect::<Result<Vec<_>>>()?;
        let imports: Vec<(usize, &std::os::fd::OwnedFd)> = (slot_count..plan.layers.len())
            .map(|layer| (layer, &created[layer % slot_count]))
            .collect();
        slots.import_segments(background, &imports)?;

        let stream = platform::Stream::with_transfer_priority(device)?;
        // Each slot's range is mapped above and written by nothing else yet.
        let mut zeroed = platform::Event::recording(&stream);
        for slot in 0..slot_count {
            let range = slots.lease().slice((slot * extent) as u64, extent as u64)?;
            zeroed.join(platform::fill_u8(&range, 0, &stream)?)?;
        }
        zeroed.wait()?;
        Ok(slots)
    }

    /// Maps the host copies of `keys` the server retains, read-only, without holding any
    /// [`HostLayers`] lock; returns the mapped host storages and each retained weight's `(index,
    /// offset)`.
    fn map_retained(
        background: &Background,
        plan: &Plan,
        client: &StorageClient,
        device: DeviceId,
        keys: &[&WeightKey],
    ) -> Result<RetainedHost> {
        let stored: Vec<Key> = keys.iter().map(|key| storage_key(key)).collect();
        let by_key: HashMap<Key, &WeightKey> =
            stored.iter().copied().zip(keys.iter().copied()).collect();
        let (got, descriptors) = client.get(
            "taking offloaded weights",
            stored,
            Mode::Read,
            vec![Location::Host { numa_node: None }],
        )?;

        let mut storages: Vec<Arc<Storage>> = Vec::new();
        let mut held: HashMap<WeightKey, (usize, u64)> = HashMap::new();
        let mut mapped: HashMap<u32, usize> = HashMap::new();
        let mut descriptors: Vec<Option<std::os::fd::OwnedFd>> =
            descriptors.into_iter().map(Some).collect();
        let mut found = Vec::new();
        for tensor in &got.tensors {
            let Some(&key) = by_key.get(&tensor.key) else {
                continue;
            };
            let place = plan.place(key)?;
            if tensor.bytes != place.length {
                return Err(Error::Interface(format!(
                    "the host copy of {key} holds {} bytes, and the weight {}",
                    tensor.bytes, place.length
                )));
            }
            let index = match mapped.get(&tensor.storage) {
                Some(&index) => index,
                None => {
                    let record = got.storages.get(tensor.storage as usize).ok_or_else(|| {
                        Error::Interface("an offloaded weight names no storage".into())
                    })?;
                    let descriptor = descriptors
                        .get_mut(tensor.storage as usize)
                        .and_then(Option::take)
                        .ok_or_else(|| {
                            Error::Interface(
                                "an offloaded weight's storage has no descriptor".into(),
                            )
                        })?;
                    let storage = Storage::map_host(
                        background,
                        descriptor,
                        record.bytes as usize,
                        device,
                        false,
                    )?;
                    storages.push(storage);
                    let index = storages.len() - 1;
                    mapped.insert(tensor.storage, index);
                    index
                }
            };
            let inside = tensor
                .offset
                .checked_add(tensor.bytes)
                .is_some_and(|end| end <= storages[index].bytes() as u64);
            if !inside {
                return Err(Error::Interface(format!(
                    "the host copy of {key} lies outside its storage"
                )));
            }
            held.insert(key.clone(), (index, tensor.offset));
            found.push(tensor.key);
        }
        client.record_retained(found);
        Ok((storages, held))
    }

    /// Builds an [`ops::offload::OffloadedLayers`] over `(storages, held)` without touching any lock or
    /// global registry: per layer, one copy per contiguous run of weights in host storage.
    fn build_stack(
        plan: &Plan,
        slots: &Arc<Storage>,
        storages: &[Arc<Storage>],
        held: &HashMap<WeightKey, (usize, u64)>,
    ) -> Result<ops::offload::OffloadedLayers> {
        let mut layers: Vec<Vec<(u64, u64, u64)>> = vec![Vec::new(); plan.layers.len()];
        for key in &plan.order {
            let place = plan.place(key)?;
            let &(index, offset) = held.get(key).ok_or_else(|| {
                Error::Invariant(format!("offloaded weight {key} has no host backing"))
            })?;
            let storage = storages.get(index).ok_or_else(|| {
                Error::Invariant(format!(
                    "offloaded weight {key} references out-of-range host storage {index}"
                ))
            })?;
            let source = storage.address() + offset;
            layers[place.layer].push((place.offset, source, place.length));
        }

        let mut copies = Vec::with_capacity(layers.len());
        for mut weights in layers {
            weights.sort_unstable();
            let mut runs: Vec<ops::offload::Copy> = Vec::new();
            for (offset, source, length) in weights {
                // A weight that lies after the previous one in host storage as in the layer's
                // range extends its copy, the alignment's gap between them included.
                if let Some(run) = runs.last_mut()
                    && offset >= run.offset + run.bytes
                    && source.checked_sub(run.source) == Some(offset - run.offset)
                {
                    run.bytes = offset + length - run.offset;
                    continue;
                }
                runs.push(ops::offload::Copy {
                    source,
                    offset,
                    bytes: length,
                });
            }
            copies.push(runs);
        }

        // The stack holds the leases of its slots' range and of the host storage its copies read,
        // which a capture whose segments copy layers keeps for its graph.
        let held_leases = std::iter::once(slots.lease())
            .chain(storages.iter().map(Storage::lease))
            .collect();
        Ok(ops::offload::OffloadedLayers::new(
            slots.address(),
            plan.extent,
            plan.slots,
            copies,
            held_leases,
        )?)
    }

    /// Whether the stack holds `key`.
    pub(crate) fn holds(&self, key: &WeightKey) -> bool {
        self.plan.holds(key)
    }

    /// Whether `key` is a matrix of the stack's layers the plan does not hold.
    pub(crate) fn strays(&self, key: &WeightKey) -> bool {
        self.plan.strays(key)
    }

    /// The tensor of `shape` elements over `key`'s place in its layer's range.
    fn tensor(&self, key: &WeightKey, shape: &Shape) -> Result<Tensor> {
        let place = self.plan.place(key)?;
        let length = key
            .dtype
            .storage_bytes(shape.elem_count())
            .map_or(u64::MAX, |bytes| bytes as u64);
        if length != place.length {
            return Err(Error::Invalid(format!(
                "{:?} of {} is {length} bytes, and the offloaded weight {}",
                shape.dims(),
                ops::abi::name(key.dtype),
                place.length
            )));
        }

        let address = self.slots.address() + place.layer as u64 * self.plan.extent + place.offset;
        Ok(ops::retained(
            &self.slots.lease().narrow(address, length)?,
            shape.clone(),
            key.dtype,
            &ops::cuda(self.device.0 as usize),
        )?)
    }

    /// The tensor over `key` when its bytes lie in host storage already; `None` for a weight
    /// this rank writes ([`Self::publish`]).
    pub(crate) fn retained(&self, key: &WeightKey, shape: &Shape) -> Result<Option<Tensor>> {
        let state = lock(&self.state);
        let writes = state.region.as_ref().is_some_and(|region| {
            region.offsets.contains_key(key) && !region.written.contains(key)
        });
        drop(state);
        match writes {
            true => Ok(None),
            false => self.tensor(key, shape).map(Some),
        }
    }

    /// Writes `bytes`, the weight `key` of `shape` elements, into this rank's host storage and
    /// returns the tensor over its place.
    pub(crate) fn publish(&self, key: &WeightKey, shape: &Shape, bytes: &[u8]) -> Result<Tensor> {
        let tensor = self.tensor(key, shape)?;
        let place = self.plan.place(key)?;
        if bytes.len() as u64 != place.length {
            return Err(Error::Invalid(format!(
                "the offloaded weight {key} takes {} bytes, not {}",
                place.length,
                bytes.len()
            )));
        }

        // Snapshot the destination `(mapping, offset)` under the lock, perform the multi-megabyte
        // host memcpy outside the lock, then mark `key` written under a brief re-lock. `finish()`
        // refuses to publish until every key in `region.offsets` appears in `region.written`.
        let target = {
            let state = lock(&self.state);
            state.region.as_ref().and_then(|region| {
                region
                    .offsets
                    .get(key)
                    .copied()
                    .map(|offset| (Arc::clone(&region.mapping), offset))
            })
        };
        let Some((mapping, offset)) = target else {
            // The host copy the server retains holds the same bytes.
            return Ok(tensor);
        };
        let end = offset
            .checked_add(bytes.len() as u64)
            .ok_or_else(|| Error::Invalid(format!("offloaded write for {key} overflows u64")))?;
        if end > mapping.bytes() as u64 {
            return Err(Error::Invariant(format!(
                "offloaded write for {key} ({offset}..{end}) exceeds host storage ({} bytes)",
                mapping.bytes()
            )));
        }
        // SAFETY: `offset..end` lies strictly inside `mapping`'s writable host allocation (kept
        // alive by `mapping: Arc<Storage>`), disjoint from every other weight in `Plan::host_layout`,
        // and unread by any device copy until the stack streams this layer.
        unsafe {
            std::ptr::copy_nonoverlapping(
                bytes.as_ptr(),
                (mapping.address() + offset) as *mut u8,
                bytes.len(),
            );
        }
        let mut state = lock(&self.state);
        if let Some(region) = state.region.as_mut() {
            region.written.insert(key.clone());
        }
        Ok(tensor)
    }

    /// Ends a load: puts the weights this rank wrote, maps the host copies the server keeps of
    /// every weight read-only, and installs the stack over them. All Storage Server IPC, CUDA host
    /// registration, and global stack installation run outside `self.state`.
    ///
    /// # Errors
    ///
    /// A weight of the plan the load did not write, or the server's refusal of the put or the
    /// lookup.
    pub(crate) fn finish(&self, background: &Background) -> Result<()> {
        let region = {
            let mut state = lock(&self.state);
            let Some(region) = state.region.take() else {
                return Ok(());
            };
            if region.written.len() != region.offsets.len() {
                let err = Error::Invariant(format!(
                    "the load wrote {} of the {} offloaded weights its plan places in host storage",
                    region.written.len(),
                    region.offsets.len()
                ));
                state.region = Some(region);
                return Err(err);
            }
            region
        };

        let mut tensors = Vec::with_capacity(region.offsets.len());
        for (key, &offset) in &region.offsets {
            let stored = storage_key(key);
            let place = self.plan.place(key)?;
            tensors.push(byte_tensor(
                stored,
                format!("offloaded-weight-{}", stored.hex()),
                offset,
                place.length,
                Sharing::Shared,
            ));
        }
        if let Err(error) = self.client.put(
            "publishing offloaded weights",
            vec![region.storage],
            tensors,
        ) {
            // Restore the unpublished region if `put` failed before the server consumed it.
            let mut state = lock(&self.state);
            if state.region.is_none() {
                state.region = Some(region);
            }
            return Err(error);
        }

        // The server keeps one copy of each key on the host: this rank's, or one another rank
        // put first, which this rank's launches copy from from here on.
        let keys: Vec<&WeightKey> = self.plan.order.iter().collect();
        let (new_storages, new_held) =
            Self::map_retained(background, &self.plan, &self.client, self.device, &keys)?;
        if let Some(key) = self
            .plan
            .order
            .iter()
            .find(|key| !new_held.contains_key(*key))
        {
            return Err(Error::Interface(format!(
                "the server holds no host copy of the offloaded weight {key} once it was put"
            )));
        }
        let stack = Self::build_stack(&self.plan, &self.slots, &new_storages, &new_held)?;
        // Installing over the stack's base atomically replaces the prior registration in
        // `ops::offload`; the old host storages remain alive in `state.storages` until swapped out
        // and dropped below.
        let new_installed = ops::offload::install(stack);

        let (previous_installed, previous_storages) = {
            let mut state = lock(&self.state);
            let previous_installed = state.installed.replace(new_installed);
            let previous_storages = std::mem::replace(&mut state.storages, new_storages);
            state.held = new_held;
            (previous_installed, previous_storages)
        };
        drop(previous_installed);
        drop(previous_storages);
        drop(region);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use weights::DType;

    use super::*;
    use crate::storage::fixtures::identity;

    const MIB: u64 = 1 << 20;

    /// A weight of `tensor` of `dims` BF16 elements, read from one file.
    fn weight(tensor: &str, dims: &[usize]) -> (WeightKey, bool, u64) {
        let directory = std::env::temp_dir();
        let key = WeightKey {
            files: vec![identity(&directory, "model.safetensors")],
            dtype: DType::BF16,
            stored: DType::BF16,
            layout: weights::Layout::default(),
            tensors: vec![tensor.to_owned()],
            shape: Shape::from(dims.to_vec()),
            regions: vec![weights::Region::whole(
                tensor,
                &dims.iter().map(|extent| *extent as u64).collect::<Vec<_>>(),
            )],
            provenance: None,
            residency: weights::Residency::Device,
        };
        let length = 2 * dims.iter().product::<usize>() as u64;
        (key, false, length)
    }

    /// A text model's load: an embedding, `layers` layers of four projections and two norms,
    /// and a final norm.
    fn text(layers: usize) -> Vec<(WeightKey, bool, u64)> {
        let mut loads = vec![weight("model.embed_tokens.weight", &[1024, 256])];
        for layer in 0..layers {
            let at = |name: &str| format!("model.layers.{layer}.{name}");
            loads.push(weight(&at("input_layernorm.weight"), &[256]));
            loads.push(weight(&at("self_attn.qkv_proj.weight"), &[768, 256]));
            loads.push(weight(&at("self_attn.o_proj.weight"), &[256, 256]));
            loads.push(weight(&at("mlp.up_proj.weight"), &[1024, 256]));
            loads.push(weight(&at("mlp.down_proj.weight"), &[256, 1024]));
            loads.push(weight(&at("post_attention_layernorm.weight"), &[256]));
        }
        loads.push(weight("model.norm.weight", &[256]));
        loads
    }

    #[test]
    fn a_name_states_its_stack_and_layer() {
        assert_eq!(
            layer_of("model.layers.3.mlp.up_proj.weight"),
            Some(("model.layers".to_owned(), 3))
        );
        assert_eq!(
            layer_of("transformer.transformer_blocks.12.ff.net.0.proj.weight"),
            Some(("transformer.transformer_blocks".to_owned(), 12))
        );
        assert_eq!(layer_of("model.norm.weight"), None);
        assert_eq!(layer_of("0.weight"), None);
    }

    /// The stack holds every layer's matrices and nothing else: the embedding, the norms and the
    /// final norm stay on the device.
    #[test]
    fn the_stack_holds_the_matrices_of_the_numbered_layers() {
        let loads = text(8);
        let plan = Plan::of(&loads, &Scope::Whole, 2 * MIB).unwrap();

        assert_eq!(plan.stack, "model.layers");
        assert_eq!(plan.layers, (0..8).collect::<Vec<_>>());
        let held: Vec<&str> = loads
            .iter()
            .filter(|(key, _, _)| plan.holds(key))
            .map(|(key, _, _)| key.tensors[0].as_str())
            .collect();
        assert_eq!(held.len(), 8 * 4);
        assert!(
            held.iter()
                .all(|name| name.starts_with("model.layers.") && name.contains("proj"))
        );
        // A layer's four matrices take (768 + 256 + 1024 + 1024) * 256 * 2 bytes, rounded up to
        // the granularity.
        let layer = (768 + 256 + 1024 + 1024) * 256 * 2;
        assert_eq!(plan.bytes(), 8 * layer);
        assert_eq!(plan.extent, layer.next_multiple_of(2 * MIB));
        assert_eq!(
            plan.slot_bytes(),
            ops::offload::OVERLAP_SLOTS as u64 * plan.extent
        );
    }

    /// Each layer's matrices lie at 256-byte aligned offsets of its range, in the load's order,
    /// the same in every layer of one shape.
    #[test]
    fn a_layer_packs_its_matrices_in_the_load_order() {
        let loads = text(4);
        let plan = Plan::of(&loads, &Scope::Whole, 2 * MIB).unwrap();
        let place = |name: &str| {
            let (key, _, _) = loads
                .iter()
                .find(|(key, _, _)| key.tensors[0] == name)
                .unwrap();
            plan.places[key]
        };

        let qkv = place("model.layers.2.self_attn.qkv_proj.weight");
        let output = place("model.layers.2.self_attn.o_proj.weight");
        assert_eq!((qkv.layer, qkv.offset), (2, 0));
        assert_eq!(
            output.offset,
            (768 * 256 * 2_u64).next_multiple_of(ALIGNMENT)
        );
        assert_eq!(place("model.layers.0.mlp.down_proj.weight").offset, {
            place("model.layers.3.mlp.down_proj.weight").offset
        });
    }

    /// Layers of other shapes, as a hybrid model's, take ranges of the largest one's extent.
    #[test]
    fn layers_of_other_shapes_take_the_largest_extent() {
        let mut loads = text(4);
        loads.push(weight(
            "model.layers.3.linear_attn.in_proj.weight",
            &[4096, 1024],
        ));
        let plan = Plan::of(&loads, &Scope::Whole, 2 * MIB).unwrap();

        let ends = plan.layer_bytes();
        assert!(ends[3] > ends[0]);
        assert_eq!(plan.extent, ends[3].next_multiple_of(2 * MIB));
    }

    /// A pipeline's block reads its components alone: a network's stack is chosen among them, and
    /// another component's layers, even larger ones, are not.
    #[test]
    fn a_block_streams_the_stack_of_its_components() {
        let mut loads = Vec::new();
        for layer in 0..6 {
            loads.push(weight(
                &format!("text_encoder.model.layers.{layer}.mlp.up_proj.weight"),
                &[4096, 4096],
            ));
            loads.push(weight(
                &format!("transformer.transformer_blocks.{layer}.attn1.to_q.weight"),
                &[512, 512],
            ));
        }
        let scope = Scope::Components(["transformer".to_owned()].into());
        let plan = Plan::of(&loads, &scope, 2 * MIB).unwrap();

        assert_eq!(plan.stack, "transformer.transformer_blocks");
        assert_eq!(plan.order.len(), 6);
    }

    /// The stack is the path whose layers hold the most bytes: a vision tower of fewer bytes
    /// stays on the device beside the language model's layers.
    #[test]
    fn the_stack_of_the_most_bytes_is_streamed() {
        let mut loads = text(4);
        for layer in 0..8 {
            loads.push(weight(
                &format!("model.visual.blocks.{layer}.attn.qkv.weight"),
                &[96, 32],
            ));
        }
        let plan = Plan::of(&loads, &Scope::Whole, 2 * MIB).unwrap();
        assert_eq!(plan.stack, "model.layers");
    }

    /// Writable tables and single-layer checkpoints are not streamed, while small 2- and 3-layer
    /// stacks size their device slots dynamically below their layer count.
    #[test]
    fn a_block_without_a_stack_is_refused() {
        let mut loads = text(1);
        let (key, _, length) = weight("model.layers.0.mlp.experts.w13", &[8, 512, 256]);
        loads.push((key, false, length));
        assert!(Plan::of(&loads, &Scope::Whole, 2 * MIB).is_err());

        let two = Plan::of(&text(2), &Scope::Whole, 2 * MIB).unwrap();
        assert_eq!(two.slots, 1);
        let three = Plan::of(&text(3), &Scope::Whole, 2 * MIB).unwrap();
        assert_eq!(three.slots, ops::offload::OVERLAP_SLOTS);
        assert_eq!(
            three.slots.saturating_sub(ops::offload::RING_LIVE_SLOTS),
            1,
            "3-layer plan must leave 1 lookahead prefetch slot beyond Ring's live slots"
        );
        let six = Plan::of(&text(6), &Scope::Whole, 2 * MIB).unwrap();
        assert_eq!(six.slots, ops::offload::OVERLAP_SLOTS);
        assert_eq!(
            six.slots.saturating_sub(ops::offload::RING_LIVE_SLOTS),
            1,
            "6-layer plan must leave 1 lookahead prefetch slot beyond Ring's live slots"
        );

        let tables: Vec<_> = text(8)
            .into_iter()
            .map(|(key, _, length)| (key, true, length))
            .collect();
        assert!(Plan::of(&tables, &Scope::Whole, 2 * MIB).is_err());
    }

    /// 3D stacked MoE expert weights (both single-tensor stacks and per-expert concatenated stacks)
    /// belong to their layer's offloaded range alongside 2D projections, while 1D norms stay
    /// device-resident and unplanned 3D expert stacks in the same layer are caught by `strays`.
    #[test]
    fn stacked_3d_expert_weights_are_streamed_with_their_layers() {
        let directory = std::env::temp_dir();
        let mut loads = Vec::new();
        let mut expert_keys = Vec::new();
        let mut concat_keys = Vec::new();
        for layer in 0..4 {
            let at = |name: &str| format!("model.layers.{layer}.{name}");
            loads.push(weight(&at("input_layernorm.weight"), &[256]));
            loads.push(weight(&at("self_attn.qkv_proj.weight"), &[768, 256]));

            let stacked = weight(&at("mlp.experts.gate_up_proj"), &[8, 512, 256]);
            expert_keys.push(stacked.0.clone());
            loads.push(stacked);

            let t0 = at("mlp.experts.0.down_proj.weight");
            let t1 = at("mlp.experts.1.down_proj.weight");
            let concat_key = WeightKey {
                files: vec![identity(&directory, "model.safetensors")],
                dtype: DType::BF16,
                stored: DType::BF16,
                layout: weights::Layout::default(),
                tensors: vec![t0.clone(), t1.clone()],
                shape: Shape::from(vec![2, 256, 256]),
                regions: vec![
                    weights::Region::whole(&t0, &[256, 256]),
                    weights::Region::whole(&t1, &[256, 256]),
                ],
                provenance: None,
                residency: weights::Residency::Device,
            };
            let concat_len = 2 * 2 * 256 * 256_u64;
            concat_keys.push(concat_key.clone());
            loads.push((concat_key, false, concat_len));
        }

        let plan = Plan::of(&loads, &Scope::Whole, 2 * MIB).unwrap();
        assert_eq!(plan.stack, "model.layers");
        assert_eq!(plan.layers, vec![0, 1, 2, 3]);
        for key in expert_keys.iter().chain(&concat_keys) {
            assert!(plan.holds(key), "3D expert stack {key} must be offloaded");
            assert_eq!(plan.place(key).unwrap().offset % ALIGNMENT, 0);
        }
        let per_layer_bytes =
            (768 * 256 * 2_u64) + (8 * 512 * 256 * 2_u64) + (2 * 256 * 256 * 2_u64);
        assert_eq!(plan.bytes(), 4 * per_layer_bytes);

        let keys: HashSet<&WeightKey> = plan.order.iter().collect();
        let (offsets, total_host) = plan.host_layout(&keys).unwrap();
        assert!(total_host >= plan.bytes());
        for key in &expert_keys {
            assert!(offsets.contains_key(key));
        }

        let (unplanned_3d, _, _) = weight("model.layers.2.mlp.experts.down_proj", &[8, 256, 512]);
        assert!(plan.strays(&unplanned_3d));
    }

    /// A load that reads another matrix of the stack's layers than the plan's strays from it.
    #[test]
    fn a_matrix_of_the_stack_outside_the_plan_strays() {
        let plan = Plan::of(&text(4), &Scope::Whole, 2 * MIB).unwrap();
        let (other, _, _) = weight("model.layers.1.mlp.gate_proj.weight", &[1024, 256]);
        let (norm, _, _) = weight("model.layers.1.input_layernorm.weight", &[256]);
        let (embedding, _, _) = weight("model.embed_tokens.weight", &[1024, 256]);

        assert!(plan.strays(&other));
        assert!(!plan.strays(&norm));
        assert!(!plan.strays(&embedding));
    }

    /// The weights this rank writes lie in host storage layer after layer, each at its offset in
    /// its layer's range from an OS page-aligned start (both 4 KiB x86_64 and 64 KiB ARM64 pages).
    #[test]
    fn written_weights_lie_layer_after_layer_in_host_storage() {
        let loads = text(4);
        let plan = Plan::of(&loads, &Scope::Whole, 2 * MIB).unwrap();
        let keys: HashSet<&WeightKey> = plan.order.iter().collect();

        let page_align = host_page_alignment();
        assert!(page_align >= ALIGNMENT);
        let (offsets, bytes) = plan.host_layout(&keys).unwrap();
        let layer = plan.layer_bytes()[0].next_multiple_of(page_align);
        assert_eq!(bytes, 4 * layer);
        for key in &plan.order {
            let place = plan.place(key).unwrap();
            assert_eq!(offsets[key], place.layer as u64 * layer + place.offset);
        }

        // Verify explicit 64 KiB ARM64 OS page alignment with a layer size that is not a multiple
        // of 64 KiB.
        let mut odd_loads = Vec::new();
        for i in 0..4 {
            odd_loads.push(weight(&format!("model.layers.{i}.proj.weight"), &[128, 64]));
        }
        let odd_plan = Plan::of(&odd_loads, &Scope::Whole, 2 * MIB).unwrap();
        let odd_keys: HashSet<&WeightKey> = odd_plan.order.iter().collect();
        let (offsets_64k, bytes_64k) = odd_plan.host_layout_aligned(&odd_keys, 65_536).unwrap();
        assert_eq!(bytes_64k, 4 * 65_536);
        for key in &odd_plan.order {
            let place = odd_plan.place(key).unwrap();
            assert_eq!(offsets_64k[key], place.layer as u64 * 65_536 + place.offset);
            assert_eq!(offsets_64k[key] % 65_536, 0);
        }

        // Unknown keys return a typed error instead of panicking on unchecked map indexing.
        let (unknown, _, _) = weight("model.layers.99.proj.weight", &[128, 64]);
        assert!(plan.place(&unknown).is_err());
        let mut bad_keys = odd_keys;
        bad_keys.insert(&unknown);
        assert!(odd_plan.host_layout_aligned(&bad_keys, 65_536).is_err());
    }
}
