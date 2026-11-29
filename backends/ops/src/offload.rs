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
//! kernel is given. The stack states where each layer's bytes lie in host memory ([`Copy`]). The
//! owner keeps that host memory registered for device copies, and the address range mapped, for
//! as long as the stack is installed ([`install`]).
//!
//! ## Launches
//!
//! Before a launch reads an address of an installed stack, the context the launch runs under
//! makes the layer's slot hold the layer: it copies the layer into its slot when the slot holds
//! another, and copies the layers after it into their slots ahead ([`Ring`]), on a copy stream of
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
//! ([`claim`]); a capture copies nothing until its graph replays on the stream that serves, in
//! turn with its other work, and claims nothing. A rehearsal ([`crate::Context::rehearsal`]), which runs on a stream of its own beside the
//! serving one, therefore copies nothing: its launches read what the slots hold, a layer's
//! weights or the zeros the owner fills them with, and its outputs are discarded.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, PoisonError, RwLock};

use platform::{CaptureStatus, Event, EventFlags, Issued, Lease, Stream};

use crate::abi::Word;
use crate::base::{Error, Result};
use crate::dispatch::Arg;

/// The slots a stack streams through: the layer a launch reads, the layer before it whose reads
/// may still be queued, and two layers copied ahead.
pub const SLOTS: usize = 4;

/// One copy that fills part of a layer's slot: `bytes` from the registered host address `source`
/// to byte `offset` of the layer's address range. The source names a place in host memory the
/// stack's owner leases ([`Stack::new`]), through whose lease the copy reads it.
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
pub struct Stack {
    /// The first byte of layer 0's address range.
    base: u64,
    /// The bytes of each layer's address range, and of each slot.
    extent: u64,
    /// Per layer, in the stack's order, the copies that fill its slot.
    layers: Vec<Vec<Part>>,
    /// The lease of the stack's address range, which every copy's destination narrows.
    range: Lease,
    /// The leases of the stack's address range and of the host memory its copies read: a
    /// capture whose segments copy layers holds them ([`crate::context::hold`]).
    held: Vec<Lease>,
}

impl Stack {
    /// The stack of `layers`, each the copies that fill its slot, whose address ranges lie
    /// `extent` bytes apart from `base` and map the [`SLOTS`] physical slots in turn. `held` are
    /// the leases of that address range and of the host memory the copies read.
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] when the stack holds fewer layers than slots, its ranges overflow
    /// the address space or lie outside every lease of `held`, or a copy lies outside its
    /// layer's range or reads host memory outside every lease of `held`.
    pub fn new(base: u64, extent: u64, layers: Vec<Vec<Copy>>, held: Vec<Lease>) -> Result<Self> {
        let refuse = |reason: String| Error::Unsupported {
            operation: "an offloaded layer stack",
            reason,
        };

        if layers.len() < SLOTS {
            return Err(refuse(format!(
                "{} layers stream through {SLOTS} slots; a stack holds at least as many layers \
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
            layers: parts,
            range,
            held,
        })
    }

    /// The first byte of layer 0's address range.
    pub fn base(&self) -> u64 {
        self.base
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
static STACKS: RwLock<Vec<Arc<Stack>>> = RwLock::new(Vec::new());

/// The number of stacks in [`STACKS`]: a launch with none installed reads no lock.
static INSTALLED: AtomicUsize = AtomicUsize::new(0);

/// A stack installed until this value drops: the launches of every launching context that read
/// its addresses stream its layers from then on.
#[must_use = "the stack is installed only until the value drops"]
pub struct Installed {
    stack: Arc<Stack>,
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
pub fn install(stack: Stack) -> Installed {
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

/// Ends `compute`'s claim of the slots of the stack at `base`.
fn release(base: u64, compute: &Stream) {
    let mut claims = CLAIMS.lock().unwrap_or_else(PoisonError::into_inner);
    if claims.get(&base) == Some(&compute.raw()) {
        claims.remove(&base);
    }
}

/// The layers of installed stacks a launch of `arguments` reads, each once, in the order its
/// arguments name them: the tensors it reads, the addresses it is lent and the addresses of a
/// native call's structure.
pub(crate) fn reads(arguments: &[Arg<'_>]) -> Vec<(Arc<Stack>, usize)> {
    if INSTALLED.load(Ordering::Acquire) == 0 {
        return Vec::new();
    }
    let stacks = STACKS.read().unwrap_or_else(PoisonError::into_inner);

    let mut found: Vec<(Arc<Stack>, usize)> = Vec::new();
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
            Arg::Read(operand) => note(operand.ptr().address()),
            Arg::Pointer(pointer) => note(pointer.ptr().address()),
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

/// Which layer each slot of a stack holds, and which layers a launch may still read: what decides
/// the copies of one stretch.
///
/// Evaluation order makes two layers live at once: a layer's first launch is queued while the
/// previous layer's last launches may still read its slot. With `slots` slots, `slots - 2` layers
/// are therefore copied ahead. A copy never targets a slot whose layer is live, and a layer whose
/// copy was not issued ahead (the stretch's first, or the first after a pass that stopped early)
/// is copied when it is first read. A pass reads its layers in order, so a first read that does
/// not follow the newest live layer starts a new pass; no copy runs past the last layer, since
/// the stretch may end there.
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
        if let Some(&newest) = self.live.last()
            && layer != (newest + 1) % self.layers
        {
            // Another layer starts a new pass: every read of the previous one, complete or not,
            // is queued already, and each copy waits for the reads of the slot it fills.
            self.live.clear();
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
        self.live = match self.live.last() {
            Some(&newest) => vec![newest, layer],
            None => vec![layer],
        };
        for following in (layer + 1..self.layers).take(self.slots - 2) {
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
    /// The stream every copy of the context runs on.
    copy: Stream,
    ring: Ring,
    /// Per slot, recorded on the copy stream behind the copy of the layer the slot holds.
    ready: Vec<Event>,
    /// Per slot, recorded on the computing stream behind the stretch's last launch that read the
    /// slot, which a copy into the slot waits for; `reads[slot]` once one was recorded since the
    /// copy stream last followed the computing stream.
    read: Vec<Event>,
    reads: Vec<bool>,
    /// Recorded on the computing stream when the first copy after a join is issued: every copy
    /// follows the work queued before it.
    fork: Event,
    forked: bool,
    /// Whether this state's eager stretch holds the stack's slots ([`claim`]).
    claimed: bool,
    /// Recorded on the copy stream behind the last copy, which the computing stream waits for at
    /// a join; `pending` while a copy was issued since the last join.
    joined: Event,
    pending: bool,
    /// The leases of the eager copies issued since the last join, returned behind a point on the
    /// copy stream at the join.
    issued: Option<Issued>,
}

impl Streaming {
    fn new(stack: &Stack, compute: &Stream) -> Result<Self> {
        let event = || Event::new(EventFlags::default());
        Ok(Self {
            base: stack.base,
            copy: Stream::new(compute.device())?,
            ring: Ring::new(stack.layer_count(), SLOTS),
            ready: (0..SLOTS).map(|_| event()).collect(),
            read: (0..SLOTS).map(|_| event()).collect(),
            reads: vec![false; SLOTS],
            fork: event(),
            forked: false,
            claimed: false,
            joined: event(),
            pending: false,
            issued: None,
        })
    }

    /// Makes `layer`'s slot hold it before the next launch on `compute`, copying ahead.
    fn before(&mut self, stack: &Stack, layer: usize, compute: &Stream) -> Result<()> {
        let Some(copies) = self.ring.acquire(layer)? else {
            return Ok(());
        };

        for copied in copies {
            let slot = copied % SLOTS;
            if !self.forked {
                self.claimed = claim(self.base, compute)?;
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
                if self.claimed {
                    let issued = platform::copy(&to, source, &self.copy)?;
                    match &mut self.issued {
                        Some(kept) => kept.join(issued)?,
                        None => self.issued = Some(issued),
                    }
                } else {
                    // A capture: its graph copies at each replay, and keeps the leases.
                    let mut keeper = crate::context::Captured::current()?;
                    platform::Recording::new(&self.copy, &mut keeper)?.copy(&to, source)?;
                }
            }
            self.ready[slot].record(&self.copy)?;
            self.pending = true;
        }

        compute.wait_event(&self.ready[layer % SLOTS])?;
        Ok(())
    }

    /// Records that the launch just queued on `compute` read `layer`'s slot.
    fn after(&mut self, layer: usize, compute: &Stream) -> Result<()> {
        let slot = layer % SLOTS;
        self.read[slot].record(compute)?;
        self.reads[slot] = true;
        Ok(())
    }

    /// Has `compute` wait for every copy issued since the last join.
    fn join(&mut self, compute: &Stream) -> Result<()> {
        if self.pending {
            self.joined.record(&self.copy)?;
            compute.wait_event(&self.joined)?;
            self.pending = false;
        }
        self.forked = false;
        drop(self.issued.take());
        if std::mem::take(&mut self.claimed) {
            release(self.base, compute);
        }
        Ok(())
    }
}

/// The streaming of `stack` among a context's `states`, made on its first use.
fn state<'a>(
    states: &'a mut Vec<Streaming>,
    stack: &Stack,
    compute: &Stream,
) -> Result<&'a mut Streaming> {
    let index = match states.iter().position(|state| state.base == stack.base) {
        Some(index) => index,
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
    reads: &[(Arc<Stack>, usize)],
    compute: &Stream,
) -> Result<()> {
    for (stack, layer) in reads {
        // A capture's segment replays the copies into the stack's slots from its host memory.
        for lease in &stack.held {
            crate::context::hold(lease);
        }
        state(states, stack, compute)?.before(stack, *layer, compute)?;
    }
    Ok(())
}

/// Records that the launch just queued on `compute` read every layer of `reads`.
pub(crate) fn after(
    states: &mut Vec<Streaming>,
    reads: &[(Arc<Stack>, usize)],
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
    for state in states.iter_mut() {
        state.join(compute)?;
        state.ring.forget();
    }
    Ok(())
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
        let range =
            platform::DeviceRange::new(platform::DevicePtr::from_address(1 << 40), 16 << 21);
        let host = platform::DeviceRange::new(platform::DevicePtr::from_address(0x1000), 4 << 20);
        // SAFETY: nothing reads the ranges: the tests check the stack's bookkeeping alone.
        unsafe {
            vec![
                Lease::new(Arc::new(()), range),
                Lease::page_locked(Arc::new(()), host),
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
        assert!(Stack::new(1 << 40, 1 << 21, layers, held()).is_err());
    }

    /// A stack whose address range lies in no lease is refused.
    #[test]
    fn a_stack_outside_its_leases_is_refused() {
        assert!(Stack::new(1 << 41, 1 << 21, vec![vec![]; 8], held()).is_err());
        assert!(Stack::new(1 << 40, 1 << 21, vec![vec![]; 17], held()).is_err());
    }

    /// A launch's address names its layer by the layer's range; addresses outside every range
    /// name none.
    #[test]
    fn an_address_names_the_layer_whose_range_holds_it() {
        let layers = vec![vec![]; 8];
        let stack = Stack::new(1 << 40, 1 << 21, layers, held()).unwrap();
        assert_eq!(stack.layer_of(1 << 40), Some(0));
        assert_eq!(stack.layer_of((1 << 40) + 3 * (1 << 21) + 4096), Some(3));
        assert_eq!(stack.layer_of((1 << 40) + 8 * (1 << 21)), None);
        assert_eq!(stack.layer_of((1 << 40) - 1), None);
    }

    #[test]
    fn a_stack_of_fewer_layers_than_slots_is_refused() {
        assert!(Stack::new(1 << 40, 1 << 21, vec![vec![]; SLOTS - 1], held()).is_err());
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
        assert!(Stack::new(1 << 40, 1 << 21, layers, held()).is_err());
    }
}
