//! Offloaded layer stacks: the weights of a model's repeated layers kept in host memory and
//! copied into a few device slots ahead of each layer's use.
//!
//! This is parameter offload as ZeRO-Offload and vLLM's `cpu_offload_gb` keep a model's weights
//! in host memory, done one layer at a time with prefetch, as FSDP's forward prefetch overlaps
//! the gather of the next layer's parameters with the layer that computes.
//!
//! ## Addresses
//!
//! The owner of a stack (a rank of the engine) reserves one device address range per layer,
//! `extent` bytes each, back to back from `base`, and maps the range of layer `i` to the physical
//! slot `i mod slots`. A layer's weights are tensors at their offsets in the layer's own range, so
//! the address a kernel reads names the layer whose bytes it needs, whatever view of a weight the
//! kernel is given. The stack states where each layer's bytes lie in host memory ([`struct@Copy`]). The
//! owner keeps that host memory registered for device copies, and the address range mapped, for
//! as long as the stack is installed ([`install`]).
//!
//! ## Launches
//!
//! Before a launch reads an address of an installed stack, the context the launch runs under
//! makes the layer's slot hold the layer: it copies the layer into its slot when the slot holds
//! another, and copies the layers after it into their slots ahead (`Ring`), on a copy stream of
//! its own. Events order the copies against the computing stream: a copy waits for the reads of
//! its slot's previous layer, and the computing stream waits for the layer's copy before the
//! launch. After the launch the context records that the slot was read.
//!
//! ## Stretches
//!
//! What a context knows of the slots holds within one stretch of work on its stream: an eager
//! forward from its context's reset to the end of the context's installation, or one segment of a
//! capture between two graph breaks. At the end of a stretch the computing stream waits for every
//! copy the stretch issued, and the next stretch knows nothing of the slots: a captured segment
//! replays later, between other work that writes the slots, so it copies every layer it reads, and
//! a forward that runs eagerly after a replay trusts no slot it did not fill itself. Every copy is
//! part of the stretch that issued it, so a segment's capture holds the copies it waits for, and
//! its graph replays them in order.
//!
//! The forwards that read one stack are issued on one computing stream at a time: the slots are
//! the stack's, and two streams computing over them at once would overwrite each other's layers.
//! A stretch that copies on another stream than the one whose stretch is open is refused
//! (`claim`); a capture copies nothing until its graph replays on the stream that serves, in
//! turn with its other work, and claims nothing. A planning walk ([`crate::Context::planning`])
//! is a meta forward and copies nothing either.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, PoisonError, RwLock, Weak};

use platform::{CaptureStatus, CudaEvent, Event, EventFlags, Lease, Recording, Stream};

use crate::abi::Word;
use crate::base::{Captured, Error, Result, hold};
use crate::kernel::Arg;

/// One copy that fills part of a layer's slot: `bytes` from the registered host address `source`
/// to byte `offset` of the layer's address range. The source names a place in host memory the
/// stack's owner leases ([`OffloadedLayers::new`]), through whose lease the copy reads it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Copy {
    pub source: u64,
    pub offset: u64,
    pub bytes: u64,
}

/// One copy of a stack: the lease of exactly the host bytes it reads, and where in its layer's
/// address range it writes them.
#[derive(Debug)]
struct Part {
    source: Lease,
    offset: u64,
}

/// A layer stack whose weights lie in host memory and stream through device slots.
#[derive(Debug)]
pub struct OffloadedLayers {
    /// The first byte of layer 0's address range.
    base: u64,
    /// The bytes of each layer's address range, and of each slot.
    extent: u64,
    /// Number of physical device slots this stack streams through (`>= 1`, `<= layers.len()`).
    slots: usize,
    /// Per layer, in the stack's order, the copies that fill its slot.
    layers: Vec<Vec<Part>>,
    /// The lease of the stack's address range, which every copy's destination narrows.
    range: Lease,
    /// The leases of the stack's address range and of the host memory its copies read: a
    /// capture whose segments copy layers holds them ([`crate::context::hold`]).
    held: Vec<Lease>,
}

impl OffloadedLayers {
    /// The stack of `layers`, each the copies that fill its slot, whose address ranges lie
    /// `extent` bytes apart from `base` and map `slots` physical slots in turn. `held` are the
    /// leases of that address range and of the host memory the copies read.
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] when `slots == 0`, the stack holds fewer layers than `slots`, its
    /// ranges overflow the address space or lie outside every lease of `held`, or a copy lies
    /// outside its layer's range or reads host memory outside every lease of `held`.
    pub fn new(
        base: u64,
        extent: u64,
        slots: usize,
        layers: Vec<Vec<Copy>>,
        held: Vec<Lease>,
    ) -> Result<Self> {
        let refuse = |reason: String| Error::Unsupported {
            operation: "an offloaded layer stack",
            reason,
        };

        if slots == 0 {
            return Err(refuse(
                "an offloaded layer stack requires at least one physical slot".to_owned(),
            ));
        }
        if layers.len() < slots {
            return Err(refuse(format!(
                "{} layers stream through {slots} slots; a stack holds at least as many layers \
                 as slots",
                layers.len()
            )));
        }
        let end = (layers.len() as u64)
            .checked_mul(extent)
            .and_then(|bytes| base.checked_add(bytes));
        if extent == 0 || end.is_none() {
            return Err(refuse(format!(
                "{} layers of {extent} bytes from {base:#x} have no address range",
                layers.len()
            )));
        }
        for (layer, copies) in layers.iter().enumerate() {
            let outside = copies.iter().any(|copy| {
                copy.offset
                    .checked_add(copy.bytes)
                    .is_none_or(|end| end > extent)
            });
            if outside {
                return Err(refuse(format!(
                    "a copy of layer {layer} lies outside its {extent} bytes"
                )));
            }
        }

        let bytes = layers.len() as u64 * extent;
        let Some(range) = held.iter().find_map(|lease| lease.narrow(base, bytes).ok()) else {
            return Err(refuse(format!(
                "the {bytes} bytes of the stack's address range from {base:#x} lie in no lease \
                 its owner gave"
            )));
        };

        // Each copy reads its source through the lease of the host memory that holds it.
        let mut parts = Vec::with_capacity(layers.len());
        for copies in layers {
            let mut layer = Vec::with_capacity(copies.len());
            for copy in copies {
                let Some(source) = held
                    .iter()
                    .find_map(|lease| lease.narrow(copy.source, copy.bytes).ok())
                else {
                    return Err(refuse(format!(
                        "a copy reads {} bytes at {:#x}, in no lease its owner gave",
                        copy.bytes, copy.source
                    )));
                };
                layer.push(Part {
                    source,
                    offset: copy.offset,
                });
            }
            parts.push(layer);
        }

        Ok(Self {
            base,
            extent,
            slots,
            layers: parts,
            range,
            held,
        })
    }

    /// The first byte of layer 0's address range.
    pub fn base(&self) -> u64 {
        self.base
    }

    /// The number of physical device slots this stack streams through.
    pub fn slots(&self) -> usize {
        self.slots
    }

    /// The layer whose address range holds `address`, when one does.
    fn layer_of(&self, address: u64) -> Option<usize> {
        let offset = address.checked_sub(self.base)?;
        let layer = usize::try_from(offset / self.extent).ok()?;
        (layer < self.layers.len()).then_some(layer)
    }

    /// The first byte of `layer`'s address range.
    fn address(&self, layer: usize) -> u64 {
        self.base + layer as u64 * self.extent
    }

    /// The number of layers in this stack.
    fn layer_count(&self) -> usize {
        self.layers.len()
    }

    /// The `(destination, source)` copy pairs for every part of `layer`, mapping each part into
    /// the layer's address range inside `self.range`.
    fn layer_copies(&self, layer: usize) -> impl Iterator<Item = Result<(Lease, &Lease)>> {
        let target = self.address(layer) - self.base;
        self.layers[layer].iter().map(move |part| {
            let to = self
                .range
                .slice(target + part.offset, part.source.bytes())?;
            Ok((to, &part.source))
        })
    }
}

/// The stacks installed in this process, which every launching context consults.
static STACKS: RwLock<Vec<Arc<OffloadedLayers>>> = RwLock::new(Vec::new());

/// The number of stacks in [`STACKS`]: a launch with none installed reads no lock.
static INSTALLED: AtomicUsize = AtomicUsize::new(0);

/// A stack installed until this value drops: the launches of every launching context that read
/// its addresses stream its layers from then on.
#[must_use = "the stack is installed only until the value drops"]
pub struct Installed {
    stack: Arc<OffloadedLayers>,
}

impl std::fmt::Debug for Installed {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("Installed")
            .field("base", &self.stack.base)
            .field("layers", &self.stack.layer_count())
            .finish()
    }
}

/// Installs `stack`, replacing a stack installed at the same base: what a stack's owner does
/// when its layers' bytes move to other host memory, the addresses and slots staying.
///
/// The caller keeps the host memory of every copy registered, and the stack's address range
/// mapped, until the returned value drops and every launch that read the stack has completed.
pub fn install(stack: OffloadedLayers) -> Installed {
    let stack = Arc::new(stack);
    let mut stacks = STACKS.write().unwrap_or_else(PoisonError::into_inner);
    stacks.retain(|installed| installed.base != stack.base);
    stacks.push(Arc::clone(&stack));
    INSTALLED.store(stacks.len(), Ordering::Release);
    Installed { stack }
}

impl Drop for Installed {
    fn drop(&mut self) {
        let mut stacks = STACKS.write().unwrap_or_else(PoisonError::into_inner);
        stacks.retain(|installed| !Arc::ptr_eq(installed, &self.stack));
        INSTALLED.store(stacks.len(), Ordering::Release);
    }
}

/// The stream whose open stretch copies into each stack's slots, by the stack's base: the stream
/// of an eager forward between its first copy and its join.
static CLAIMS: Mutex<BTreeMap<u64, usize>> = Mutex::new(BTreeMap::new());

/// Claims the slots of the stack at `base` for the stretch `compute` opens: `false` for a capture,
/// whose copies run when its graph replays on the serving stream.
///
/// # Errors
///
/// [`Error::Unsupported`] while another stream's stretch holds the slots.
fn claim(base: u64, compute: &Stream) -> Result<bool> {
    if compute.capture_status()? != CaptureStatus::None {
        return Ok(false);
    }
    let mut claims = CLAIMS.lock().unwrap_or_else(PoisonError::into_inner);
    match claims.get(&base) {
        Some(stream) if *stream != compute.raw() => Err(Error::Unsupported {
            operation: "a read of an offloaded layer",
            reason: "the layer stack's slots are copied into by a forward on another stream; \
                     the forwards that read one stack run on one stream at a time"
                .to_owned(),
        }),
        _ => {
            claims.insert(base, compute.raw());
            Ok(true)
        }
    }
}

/// Ends `stream_raw`'s claim of the slots of the stack at `base`.
fn release_raw(base: u64, stream_raw: usize) {
    let mut claims = CLAIMS.lock().unwrap_or_else(PoisonError::into_inner);
    if claims.get(&base) == Some(&stream_raw) {
        claims.remove(&base);
    }
}

/// The layers of installed stacks a launch of `arguments` reads, each once, in the order its
/// arguments name them: the tensors it reads, the addresses it is lent and the addresses of a
/// native call's structure.
pub(crate) fn reads(arguments: &[Arg<'_>]) -> Vec<(Arc<OffloadedLayers>, usize)> {
    if INSTALLED.load(Ordering::Acquire) == 0 {
        return Vec::new();
    }
    let stacks = STACKS.read().unwrap_or_else(PoisonError::into_inner);

    let mut found: Vec<(Arc<OffloadedLayers>, usize)> = Vec::new();
    let mut note = |address: u64| {
        for stack in stacks.iter() {
            if let Some(layer) = stack.layer_of(address)
                && !found
                    .iter()
                    .any(|(held, read)| Arc::ptr_eq(held, stack) && *read == layer)
            {
                found.push((Arc::clone(stack), layer));
            }
        }
    };
    for argument in arguments {
        match argument {
            Arg::Read(operand) => note(operand.address()),
            Arg::Pointer(pointer) => note(pointer.address()),
            Arg::Native(call) => call.fold(&mut |word| {
                if let Word::Address(address) = word {
                    note(address);
                }
            }),
            _ => {}
        }
    }
    found
}

/// Number of adjacent layers [`Ring`] keeps concurrently live so a layer's first launch can queue
/// while the previous layer's trailing launches still read its slot.
pub const RING_LIVE_SLOTS: usize = 2;

/// Minimum physical device slots needed for [`Ring`] to overlap one layer of ahead-of-time H2D
/// prefetching beside [`RING_LIVE_SLOTS`] concurrently live layers (`2 live + 1 prefetch = 3`).
pub const OVERLAP_SLOTS: usize = RING_LIVE_SLOTS + 1;

/// Physical device slot count for streaming `layer_count` offloaded layers (`>= 2`): uses
/// [`OVERLAP_SLOTS`] (`3`: 2 live + 1 lookahead prefetch) whenever `layer_count >= OVERLAP_SLOTS`
/// so [`Ring::acquire`] overlaps H2D copies with compute, or `1` slot for a 2-layer stack so
/// device storage stays strictly smaller than keeping both layers resident.
pub const fn streaming_slots(layer_count: usize) -> usize {
    if layer_count >= OVERLAP_SLOTS {
        OVERLAP_SLOTS
    } else {
        1
    }
}

/// Which layer each slot of a stack holds, and which layers a launch may still read: what decides
/// the copies of one stretch.
///
/// Evaluation order makes [`RING_LIVE_SLOTS`] (`2`) layers live at once: a layer's first launch is
/// queued while the previous layer's last launches may still read its slot. With `slots` slots,
/// `slots.saturating_sub(RING_LIVE_SLOTS)` layers are therefore copied ahead. A copy never targets
/// a slot whose layer is live, and a layer whose copy was not issued ahead (the stretch's first,
/// or the first after a pass that stopped early) is copied when it is first read. A pass reads its
/// layers in order, so a first read that does not follow the newest live layer starts a new pass;
/// no copy runs past the last layer, since the stretch may end there.
#[derive(Debug)]
pub(crate) struct Ring {
    layers: usize,
    slots: usize,
    /// The layer whose copy each slot last received in this stretch.
    loaded: Vec<Option<usize>>,
    /// The layers whose launches may still read their slots, newest last.
    live: Vec<usize>,
}

impl Ring {
    pub(crate) fn new(layers: usize, slots: usize) -> Self {
        Self {
            layers,
            slots,
            loaded: vec![None; slots],
            live: Vec::new(),
        }
    }

    /// Forgets what the slots hold: the start of a stretch.
    pub(crate) fn forget(&mut self) {
        self.loaded.fill(None);
        self.live.clear();
    }

    fn occupied(&self, slot: usize) -> bool {
        self.live.iter().any(|layer| layer % self.slots == slot)
    }

    /// Begins `layer`'s reads and names the layers to copy, in order: `layer` itself first when
    /// its slot does not hold it, then the following layers whose slots no live layer reads.
    /// `None` when `layer` is live already: its slot was made readable at its first read.
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] for a layer outside the stack, or one whose slot a live layer
    /// holds (a pass that reads more than two layers at once).
    pub(crate) fn acquire(&mut self, layer: usize) -> Result<Option<Vec<usize>>> {
        let refuse = |reason: String| Error::Unsupported {
            operation: "a read of an offloaded layer",
            reason,
        };
        if layer >= self.layers {
            return Err(refuse(format!(
                "layer {layer} is outside the {} offloaded layers",
                self.layers
            )));
        }
        if self.live.contains(&layer) {
            return Ok(None);
        }
        if self.slots == 1 {
            // Single-slot streaming has no concurrent neighbor slot: each new layer waits on the
            // prior layer's read event on slot 0 before overwriting it.
            self.live.clear();
        } else if let Some(&newest) = self.live.last() {
            if layer != (newest + 1) % self.layers {
                // Another layer starts a new pass: every read of the previous one, complete or not,
                // is queued already, and each copy waits for the reads of the slot it fills.
                self.live.clear();
            } else {
                // Sequential advance from `newest` to `layer`: any earlier layer already had its
                // slot read event recorded before `newest` began; only `newest` stays concurrently
                // live with `layer`.
                self.live.retain(|&live_layer| live_layer == newest);
            }
        }
        let slot = layer % self.slots;
        if self.occupied(slot) {
            return Err(refuse(format!(
                "layer {layer} shares its slot with a layer a launch still reads"
            )));
        }

        let mut copies = Vec::new();
        if self.loaded[slot] != Some(layer) {
            self.loaded[slot] = Some(layer);
            copies.push(layer);
        }
        self.live = if self.slots == 1 {
            vec![layer]
        } else {
            match self.live.last() {
                Some(&newest) => vec![newest, layer],
                None => vec![layer],
            }
        };
        for following in (layer + 1..self.layers).take(self.slots.saturating_sub(RING_LIVE_SLOTS)) {
            let target = following % self.slots;
            if self.loaded[target] != Some(following) && !self.occupied(target) {
                self.loaded[target] = Some(following);
                copies.push(following);
            }
        }
        Ok(Some(copies))
    }
}

/// A context's streaming of one stack: its copy stream, the events that order the copies against
/// the computing stream, and what the slots hold in the current stretch.
pub(crate) struct Streaming {
    /// The stack this state streams, by its first address.
    base: u64,
    /// Number of physical device slots this stack streams through.
    slots: usize,
    /// Weak identity of the stack instance currently streamed so hot-replacing a stack at the
    /// same `base` resets the ring cleanly.
    stack: Weak<OffloadedLayers>,
    /// Whether `stack.held` leases have already been retained in the current capture stretch.
    held_captured: bool,
    /// The stream every copy of the context runs on.
    copy: Stream,
    ring: Ring,
    /// Per slot, recorded on the copy stream behind the copy of the layer the slot holds.
    ready: Vec<CudaEvent>,
    /// Per slot, recorded on the computing stream behind the stretch's last launch that read the
    /// slot, which a copy into the slot waits for; `reads[slot]` once one was recorded since the
    /// copy stream last followed the computing stream.
    read: Vec<CudaEvent>,
    reads: Vec<bool>,
    /// Recorded on the computing stream when the first copy after a join is issued: every copy
    /// follows the work queued before it.
    fork: CudaEvent,
    forked: bool,
    /// Raw stream handle holding the [`CLAIMS`] entry for this eager stretch, if claimed.
    claimed: Option<usize>,
    /// Recorded on the copy stream behind the last copy, which the computing stream waits for at
    /// a join; `pending` while a copy was issued since the last join.
    joined: CudaEvent,
    pending: bool,
    /// The leases of the eager copies issued since the last join, returned behind a point on the
    /// copy stream at the join.
    issued: Option<Event<Recording>>,
}

impl Drop for Streaming {
    fn drop(&mut self) {
        if let Some(stream_raw) = self.claimed.take() {
            release_raw(self.base, stream_raw);
        }
    }
}

impl Streaming {
    fn new(stack: &Arc<OffloadedLayers>, compute: &Stream) -> Result<Self> {
        let slots = stack.slots();
        let event = || CudaEvent::new(EventFlags::default());
        Ok(Self {
            base: stack.base,
            slots,
            stack: Arc::downgrade(stack),
            held_captured: false,
            copy: compute.fork()?,
            ring: Ring::new(stack.layer_count(), slots),
            ready: (0..slots).map(|_| event()).collect(),
            read: (0..slots).map(|_| event()).collect(),
            reads: vec![false; slots],
            fork: event(),
            forked: false,
            claimed: None,
            joined: event(),
            pending: false,
            issued: None,
        })
    }

    /// Whether this streaming state belongs to the exact same [`OffloadedLayers`] instance.
    fn matches(&self, stack: &Arc<OffloadedLayers>) -> bool {
        self.stack
            .upgrade()
            .is_some_and(|current| Arc::ptr_eq(&current, stack))
    }

    /// Releases any held claim and resets in-flight stretch state.
    fn clear_stretch(&mut self) {
        self.forked = false;
        self.pending = false;
        self.held_captured = false;
        drop(self.issued.take());
        if let Some(stream_raw) = self.claimed.take() {
            release_raw(self.base, stream_raw);
        }
    }

    /// Makes `layer`'s slot hold it before the next launch on `compute`, copying ahead.
    fn before(&mut self, stack: &OffloadedLayers, layer: usize, compute: &Stream) -> Result<()> {
        if !self.held_captured {
            for lease in &stack.held {
                hold(lease)?;
            }
            self.held_captured = true;
        }
        let Some(copies) = self.ring.acquire(layer)? else {
            return Ok(());
        };

        let result = (|| -> Result<()> {
            for copied in copies {
                let slot = copied % self.slots;
                if !self.forked {
                    let eager = claim(self.base, compute)?;
                    if eager {
                        self.claimed = Some(compute.raw());
                    }
                    self.fork.record(compute)?;
                    self.copy.wait_event(&self.fork)?;
                    self.forked = true;
                    self.reads.fill(false);
                }
                if self.reads[slot] {
                    self.copy.wait_event(&self.read[slot])?;
                }

                // The destination lies inside the layer's address range, which the stack's lease keeps
                // mapped, and no read of the slot is queued behind this copy's wait above; the source
                // is host memory its lease keeps registered.
                for pair in stack.layer_copies(copied) {
                    let (to, source) = pair?;
                    if self.claimed.is_some() {
                        let issued = platform::copy(&to, source, &self.copy)?;
                        match &mut self.issued {
                            Some(kept) => kept.join(issued)?,
                            None => self.issued = Some(issued),
                        }
                    } else {
                        // A capture: its graph copies at each replay, and keeps the leases.
                        let mut keeper = Captured::current()?;
                        platform::CopyRecorder::new(&self.copy, &mut keeper)?.copy(&to, source)?;
                    }
                }
                self.ready[slot].record(&self.copy)?;
                self.pending = true;
            }

            compute.wait_event(&self.ready[layer % self.slots])?;
            Ok(())
        })();

        if result.is_err() {
            // Release any claim acquired before the failure and forget the partially updated ring
            // so the next stretch never trusts an incomplete slot or deadlocks on a leaked claim.
            self.clear_stretch();
            self.ring.forget();
        }
        result
    }

    /// Records that the launch just queued on `compute` read `layer`'s slot.
    fn after(&mut self, layer: usize, compute: &Stream) -> Result<()> {
        let slot = layer % self.slots;
        self.read[slot].record(compute)?;
        self.reads[slot] = true;
        Ok(())
    }

    /// Has `compute` wait for every copy issued since the last join. Always releases `CLAIMS` and
    /// clears stretch flags even if event recording or waiting fails.
    fn join(&mut self, compute: &Stream) -> Result<()> {
        let waited = if self.pending {
            self.joined
                .record(&self.copy)
                .and_then(|()| compute.wait_event(&self.joined))
                .map_err(Error::from)
        } else {
            Ok(())
        };
        self.clear_stretch();
        waited
    }
}

/// The streaming of `stack` among a context's `states`, made on its first use or reset when a
/// hot-replaced stack takes the same base address.
fn state<'a>(
    states: &'a mut Vec<Streaming>,
    stack: &Arc<OffloadedLayers>,
    compute: &Stream,
) -> Result<&'a mut Streaming> {
    let index = match states.iter().position(|state| state.base == stack.base) {
        Some(index) => {
            if !states[index].matches(stack) {
                // The stack at this base was hot-replaced; join any prior copies and start a fresh
                // ring for the replacement stack's layer count, slot count, and host sources.
                states[index].join(compute)?;
                let slots = stack.slots();
                if states[index].slots != slots {
                    let event = || CudaEvent::new(EventFlags::default());
                    states[index].slots = slots;
                    states[index].ready = (0..slots).map(|_| event()).collect();
                    states[index].read = (0..slots).map(|_| event()).collect();
                    states[index].reads = vec![false; slots];
                }
                states[index].ring = Ring::new(stack.layer_count(), slots);
                states[index].stack = Arc::downgrade(stack);
                states[index].held_captured = false;
            }
            index
        }
        None => {
            states.push(Streaming::new(stack, compute)?);
            states.len() - 1
        }
    };
    Ok(&mut states[index])
}

/// Makes the slot of every layer of `reads` hold it before a launch on `compute`, the context's
/// stream, whose streaming of each stack is among `states`.
pub(crate) fn before(
    states: &mut Vec<Streaming>,
    reads: &[(Arc<OffloadedLayers>, usize)],
    compute: &Stream,
) -> Result<()> {
    for (stack, layer) in reads {
        state(states, stack, compute)?.before(stack, *layer, compute)?;
    }
    Ok(())
}

/// Records that the launch just queued on `compute` read every layer of `reads`.
pub(crate) fn after(
    states: &mut Vec<Streaming>,
    reads: &[(Arc<OffloadedLayers>, usize)],
    compute: &Stream,
) -> Result<()> {
    for (stack, layer) in reads {
        state(states, stack, compute)?.after(*layer, compute)?;
    }
    Ok(())
}

/// Has `compute` wait for every copy of `states` issued since their last join, keeping what the
/// slots hold: the end of a context's installation, which a nested one of the same context may
/// end inside a forward.
pub(crate) fn join(states: &mut [Streaming], compute: &Stream) -> Result<()> {
    states.iter_mut().try_for_each(|state| state.join(compute))
}

/// Ends the stretch of `states`: `compute` waits for every copy, and the next stretch knows
/// nothing of the slots.
pub(crate) fn end_stretch(states: &mut [Streaming], compute: &Stream) -> Result<()> {
    let mut first_error = Ok(());
    for state in states.iter_mut() {
        let joined = state.join(compute);
        state.ring.forget();
        if first_error.is_ok() && joined.is_err() {
            first_error = joined;
        }
    }
    first_error
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The layers each acquire of `order` copies, in a ring of `layers` layers and `slots` slots.
    fn copies(layers: usize, slots: usize, order: &[usize]) -> Vec<Option<Vec<usize>>> {
        let mut ring = Ring::new(layers, slots);
        order
            .iter()
            .map(|&layer| ring.acquire(layer).unwrap())
            .collect()
    }

    /// A pass copies each layer once: the first read copies its layer and the two after it, and
    /// each later read copies the layer two ahead, into the slot of the layer two behind.
    #[test]
    fn a_pass_copies_every_layer_once_two_layers_ahead() {
        let pass = copies(8, 4, &[0, 1, 2, 3, 4, 5, 6, 7]);
        assert_eq!(
            pass,
            vec![
                Some(vec![0, 1, 2]),
                Some(vec![3]),
                Some(vec![4]),
                Some(vec![5]),
                Some(vec![6]),
                Some(vec![7]),
                Some(vec![]),
                Some(vec![]),
            ]
        );
    }

    /// A launch that reads a live layer again copies nothing.
    #[test]
    fn a_live_layer_is_read_again_without_a_copy() {
        assert_eq!(
            copies(8, 4, &[0, 0, 1, 0]),
            vec![Some(vec![0, 1, 2]), None, Some(vec![3]), None,]
        );
    }

    /// No copy targets the slot of a live layer: with four slots, reading layer 1 after 0 copies
    /// layer 3 into slot 3, not layer 4 into slot 0, which layer 0's reads may still use.
    #[test]
    fn no_copy_overwrites_a_live_layer() {
        let mut ring = Ring::new(8, 4);
        ring.acquire(0).unwrap();
        let copied = ring.acquire(1).unwrap().unwrap();
        assert!(copied.iter().all(|layer| layer % 4 != 0), "{copied:?}");
    }

    /// A read that does not follow the newest live layer starts a new pass, which copies again
    /// what the slots no longer hold.
    #[test]
    fn an_out_of_order_read_starts_a_new_pass() {
        let mut ring = Ring::new(8, 4);
        for layer in 0..6 {
            ring.acquire(layer).unwrap();
        }
        // Slot 0 holds layer 4, so layer 0 is copied again with the layers after it.
        assert_eq!(ring.acquire(0).unwrap(), Some(vec![0, 1, 2]));
    }

    /// The stretch's end forgets the slots: the next stretch copies its first layer again.
    #[test]
    fn a_forgotten_ring_copies_again() {
        let mut ring = Ring::new(8, 4);
        ring.acquire(0).unwrap();
        ring.forget();
        assert_eq!(ring.acquire(0).unwrap(), Some(vec![0, 1, 2]));
    }

    #[test]
    fn a_layer_outside_the_stack_is_refused() {
        assert!(Ring::new(8, 4).acquire(8).is_err());
    }

    /// The lease of the address ranges of stacks of up to sixteen layers of 2 MiB from `1 << 40`,
    /// which nothing reads.
    fn held() -> Vec<Lease> {
        let lender = platform::Lender::new();
        let at = |address: u64| address as *mut std::ffi::c_void;
        // SAFETY: nothing reads the ranges: the tests check the stack's bookkeeping alone.
        unsafe {
            vec![
                lender.lease_foreign(at(1 << 40), 16 << 21),
                lender.lease_foreign(at(0x1000), 4 << 20),
            ]
        }
    }

    /// A copy whose host bytes lie in no lease of the stack is refused.
    #[test]
    fn a_copy_of_unleased_host_memory_is_refused() {
        let mut layers = vec![vec![]; 8];
        layers[1].push(Copy {
            source: 0x1000 + (4 << 20) - 16,
            offset: 0,
            bytes: 32,
        });
        assert!(OffloadedLayers::new(1 << 40, 1 << 21, 4, layers, held()).is_err());
    }

    /// A stack whose address range lies in no lease is refused.
    #[test]
    fn a_stack_outside_its_leases_is_refused() {
        assert!(OffloadedLayers::new(1 << 41, 1 << 21, 4, vec![vec![]; 8], held()).is_err());
        assert!(OffloadedLayers::new(1 << 40, 1 << 21, 4, vec![vec![]; 17], held()).is_err());
    }

    /// A launch's address names its layer by the layer's range; addresses outside every range
    /// name none.
    #[test]
    fn an_address_names_the_layer_whose_range_holds_it() {
        let layers = vec![vec![]; 8];
        let stack = OffloadedLayers::new(1 << 40, 1 << 21, 4, layers, held()).unwrap();
        assert_eq!(stack.layer_of(1 << 40), Some(0));
        assert_eq!(stack.layer_of((1 << 40) + 3 * (1 << 21) + 4096), Some(3));
        assert_eq!(stack.layer_of((1 << 40) + 8 * (1 << 21)), None);
        assert_eq!(stack.layer_of((1 << 40) - 1), None);
    }

    #[test]
    fn a_stack_of_fewer_layers_than_slots_or_zero_slots_is_refused() {
        assert!(OffloadedLayers::new(1 << 40, 1 << 21, 0, vec![vec![]; 4], held()).is_err());
        assert!(OffloadedLayers::new(1 << 40, 1 << 21, 4, vec![vec![]; 3], held()).is_err());
        // Small stacks stream cleanly with 1 or 2 slots.
        assert_eq!(
            OffloadedLayers::new(1 << 40, 1 << 21, 1, vec![vec![]; 2], held())
                .unwrap()
                .slots(),
            1
        );
        assert_eq!(
            copies(3, 1, &[0, 1, 2]),
            vec![Some(vec![0]), Some(vec![1]), Some(vec![2])]
        );
        assert_eq!(
            copies(4, 2, &[0, 1, 2, 3]),
            vec![Some(vec![0]), Some(vec![1]), Some(vec![2]), Some(vec![3])]
        );
    }

    #[test]
    fn streaming_slots_prefetches_one_layer_ahead_for_three_or_more_layers() {
        assert_eq!(streaming_slots(2), 1);
        assert_eq!(streaming_slots(3), OVERLAP_SLOTS);
        assert_eq!(streaming_slots(6), OVERLAP_SLOTS);

        // 3-layer stack with `streaming_slots(3) == 3`: acquiring layer 0 prefetches layer 1;
        // acquiring layer 1 finds it loaded and prefetches layer 2.
        assert_eq!(
            copies(3, streaming_slots(3), &[0, 1, 2]),
            vec![Some(vec![0, 1]), Some(vec![2]), Some(vec![])]
        );

        // 6-layer stack with `streaming_slots(6) == 3`: every layer past layer 0 is prefetched
        // into the third slot while the two adjacent layers remain concurrently live.
        assert_eq!(
            copies(6, streaming_slots(6), &[0, 1, 2, 3, 4, 5]),
            vec![
                Some(vec![0, 1]),
                Some(vec![2]),
                Some(vec![3]),
                Some(vec![4]),
                Some(vec![5]),
                Some(vec![]),
            ]
        );
    }

    #[test]
    fn a_copy_outside_its_layer_is_refused() {
        let copy = Copy {
            source: 0x1000,
            offset: 1 << 20,
            bytes: (1 << 20) + 1,
        };
        let mut layers = vec![vec![]; 8];
        layers[2].push(copy);
        assert!(OffloadedLayers::new(1 << 40, 1 << 21, 4, layers, held()).is_err());
    }
}
