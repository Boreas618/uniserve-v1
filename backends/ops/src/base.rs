//! Foundational types of `ops`: errors, tolerances, deterministic region allocator, and execution hooks.

use std::borrow::Cow;
use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};
use std::error::Error as StdError;
use std::ffi::c_void;
use std::fmt;
use std::ptr::NonNull;
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};

use platform::nccl::Communicator;
use platform::{
    Capture, CaptureNode, CaptureStatus, CudaEvent, EventFlags, Graph, Keeper, Lease, Stream,
};
use tensor::{DType, DeviceLocation, Tensor};

/// A failure of an operator, a launch, or a tensor operation on the device.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    /// A call into the CUDA boundary failed: a stream, an event, a library, the communicator.
    #[error("platform: {0}")]
    Platform(#[from] platform::Error),

    /// The generation holds no kernel for this launch: no registered kernel covers the operator,
    /// or a module the launch entry names is not loaded (`Generation::contains`).
    #[error("generation {generation} holds no kernel of `{operator}` for the launch `{key}`")]
    MissingKernel {
        operator: Cow<'static, str>,
        key: String,
        generation: u64,
    },

    /// A module's key cannot be computed: the context states no device to compile for, or the
    /// constants name one value twice.
    #[error("compile: {0}")]
    Compile(String),

    /// A launching context's generation did not load the module a kernel asks for: a module is
    /// compiled and loaded while the base prepares, and a miss while serving is an error.
    #[error("the generation loaded no module {key} of {name}")]
    MissingModule { name: String, key: String },

    /// The kernel is of the other form than the operator launches it as.
    #[error("operator `{operator}` launches `{kernel}` as a {expected}, but it is a {actual}")]
    KernelForm {
        operator: &'static str,
        kernel: String,
        expected: &'static str,
        actual: &'static str,
    },

    /// A native entry returned a nonzero status.
    #[error("native entry `{entry}` failed with status {status}{}", match message { Some(message) => format!(": {message}"), None => String::new() })]
    Native {
        entry: String,
        status: i32,
        message: Option<String>,
    },

    /// The module's metadata cannot be read, or lacks a field a launch needs.
    #[error("kernel metadata: {0}")]
    Metadata(String),

    /// An operator's launch words disagree with the kernel's own signature: their number, the
    /// parameter a word names at a position, a value its parameter's type does not hold, or the
    /// global scratch.
    #[error("operator `{operator}` launching `{kernel}`: {problem}")]
    Signature {
        /// The operator whose launch packed the words ([`crate::Op::NAME`]).
        operator: &'static str,
        /// The kernel's symbol, as its metadata names it.
        kernel: String,
        /// The disagreement, by position and by both names.
        problem: String,
    },

    /// A launch grid does not fit the driver's limits.
    #[error("grid: {0}")]
    Grid(String),

    /// An argument's shape, dtype, stride or rank does not match the operator.
    #[error("operator `{operator}`: {problem}")]
    Argument {
        operator: &'static str,
        problem: String,
    },

    /// A call no operator expresses: an operator's call it cannot compute (a collective with a
    /// non-uniform count), or a tensor operation this backend has no kernel for, or whose
    /// arguments no kernel it has covers.
    #[error("{operation} is unsupported: {reason}")]
    Unsupported {
        /// The operator's name or the tensor operation: `"topk_softmax"`, `"matmul"`.
        operation: &'static str,
        /// What the kernels lack for it.
        reason: String,
    },

    /// A shape has more axes than the ABI holds, or a dtype has no whole-byte size.
    #[error("shape: {0}")]
    Shape(String),

    /// A comparison's region cannot hold the shadow outputs of a compared call
    /// ([`crate::comparison`]).
    #[error("the shadow region has {available} bytes left, {needed} needed for a compared call")]
    Shadow { needed: u64, available: u64 },

    /// The context's region cannot hold an allocation.
    #[error(
        "an allocation of {needed} bytes does not fit the region: {used} of {capacity} bytes are in use"
    )]
    OutOfMemory {
        /// The rounded size asked for.
        needed: u64,
        /// The furthest byte in use when the allocation was refused.
        used: u64,
        /// The region's size.
        capacity: u64,
    },

    /// An operation on the device ran on a thread where execution installed no context.
    #[error("{operation} needs an execution context, and none is installed on this thread")]
    NoContext {
        /// What was asked for, as the sentence's subject: `"a launch"`, `"a collective"`.
        operation: &'static str,
    },

    /// A launch was refused: its arguments broke the operator's rules, the generation holds no
    /// kernel for its key, or the kernel could not be launched.
    #[error("operator `{operator}` with key `{key}`: {source}")]
    Launch {
        /// The operator's name ([`crate::Op::NAME`], or a package-defined operator name).
        operator: Cow<'static, str>,
        /// The call's key: the path its kernel is resolved at.
        key: String,
        /// Why the call was refused.
        source: Box<Error>,
    },

    /// A host-to-device copy does not fit what is left of the input buffer.
    #[error(
        "a host-to-device copy of {needed} bytes at offset {at} does not fit the input buffer of {capacity} bytes"
    )]
    InputBufferExhausted {
        /// The bytes the copy carries.
        needed: u64,
        /// The aligned offset the copy would start at.
        at: u64,
        /// The input buffer's size.
        capacity: u64,
    },

    /// A context that launches was asked for a host-to-device copy with no input buffer set: the
    /// copy reads page-locked memory, and there is none to read.
    #[error(
        "a host-to-device copy under a launching context needs an input buffer, and none is set"
    )]
    NoInputBuffer,

    /// A collective was called without a group, with operands the group cannot move, or with a
    /// place in the group that does not exist.
    #[error("{collective}: {problem}")]
    Collective {
        /// The collective's name: `"all_gather"`, `"set_group"`.
        collective: &'static str,
        /// What is wrong with the call.
        problem: String,
    },

    /// The profiler could not launch a range marker.
    #[error("profiler range `{path}` of `{class}`: {source}")]
    Range {
        /// The module class the range belongs to.
        class: String,
        /// The module instance's path in the model.
        path: String,
        /// The profiler's own failure.
        source: Box<dyn std::error::Error + Send + Sync>,
    },

    /// The profiler could not launch a kernel's probe ([`Profiler::launch`](crate::Profiler::launch)).
    #[error("probe point: {0}")]
    Probe(Box<dyn std::error::Error + Send + Sync>),

    /// A tensor or a device of another backend, or of the CPU, where one of this backend's is
    /// needed.
    #[error("{operation} needs a tensor of the CUDA backend, and was given one on {location:?}")]
    ForeignTensor {
        /// What was asked for, as the sentence's subject: `"a kernel operand"`.
        operation: &'static str,
        /// Where the tensor or the device is.
        location: DeviceLocation,
    },

    /// A tensor with more axes than a kernel argument carries.
    #[error("a tensor of {rank} axes is no kernel argument: an operand carries at most {limit}")]
    Rank {
        /// The tensor's number of axes.
        rank: usize,
        /// `tensor::nditer::MAX_DIMS`.
        limit: usize,
    },

    /// An element type whose elements this backend cannot place in memory: a packed element
    /// with no byte layout, or a view into a packed tensor that does not start at a whole byte.
    #[error("{operation} cannot address {dtype:?} elements: {reason}")]
    ElementType {
        /// What was asked for: `"an allocation"`, `"a kernel operand"`.
        operation: &'static str,
        /// The element type.
        dtype: DType,
        /// What its layout lacks.
        reason: &'static str,
    },

    /// A byte count beyond what the device addresses.
    #[error("{elements} elements of {dtype:?} exceed the bytes a device addresses")]
    TooLarge {
        /// The element count asked for.
        elements: u64,
        /// The element type.
        dtype: DType,
    },

    /// A tensor was asked for on a GPU other than the one the installed context computes on.
    #[error("a tensor was asked for on GPU {asked} under a context of GPU {context}")]
    WrongDevice {
        /// The ordinal of the device the caller named.
        asked: usize,
        /// The ordinal of the context installed on the thread.
        context: usize,
    },

    /// A meta tensor, which has no data, was given to a context that launches.
    #[error("a meta tensor has no data for a launching context to compute on")]
    MetaOperand,

    /// A launch captured over a view of no lease: an address no owner lent, which the graph
    /// would keep beyond any guarantee that it stays mapped (`platform::Lease`).
    #[error("a captured launch addresses {address:#x}, which no lease covers")]
    Unleased {
        /// The address the view starts at.
        address: u64,
    },

    /// A device-to-host read of a meta tensor, or under a meta context, which has no stream to
    /// copy on.
    #[error("a meta tensor has no data to read, and a meta context has no stream to read on")]
    MetaRead,

    /// A device-to-host read while the context's stream is being captured: the read would wait
    /// for kernels that have not run.
    #[error("a device-to-host read is refused while the stream is being captured")]
    CapturedRead,

    /// A graph break's host work failed, or the break was stated where nothing takes it.
    #[error("a graph break: {0}")]
    Break(#[source] Box<dyn std::error::Error + Send + Sync>),

    /// A tensor operation failed: operands of incompatible shapes, element types, or devices.
    #[error(transparent)]
    Tensor(tensor::Error),
}

impl Error {
    /// An argument mismatch of `operator`.
    pub fn argument(operator: &'static str, problem: impl Into<String>) -> Self {
        Self::Argument {
            operator,
            problem: problem.into(),
        }
    }

    /// A shape or layout disagreement reported by `owner`.
    pub fn shape(owner: &'static str, problem: impl Into<String>) -> Self {
        Self::Shape(format!("{owner}: {}", problem.into()))
    }
}

impl From<tensor::Error> for Error {
    /// The tensor library's failure, recovering the typed `ops::Error` when the tensor library
    /// carried one boxed across its backend trait boundary.
    fn from(error: tensor::Error) -> Self {
        match error {
            tensor::Error::WithBacktrace { inner, backtrace } => match Self::from(*inner) {
                Self::Tensor(inner) => Self::Tensor(tensor::Error::WithBacktrace {
                    inner: Box::new(inner),
                    backtrace,
                }),
                typed => typed,
            },
            tensor::Error::Backend(source) => match source.downcast::<Self>() {
                Ok(own) => *own,
                Err(source) => Self::Tensor(tensor::Error::Backend(source)),
            },
            other => Self::Tensor(other),
        }
    }
}

impl From<Error> for tensor::Error {
    /// The failure as the tensor library carries it across its backend traits.
    fn from(error: Error) -> Self {
        match error {
            Error::Tensor(error) => error,
            other => Self::Backend(Box::new(other)),
        }
    }
}

/// The result of an operator call or a device operation.
pub type Result<T, E = Error> = std::result::Result<T, E>;

// ---------------------------------------------------------------------------
// Allocator
// ---------------------------------------------------------------------------

/// The size every block is rounded up to, and the alignment of every address.
///
/// Kernels read their operands through vector loads; 256 bytes covers every element type and
/// vector width, and matches the alignment of the shadow outputs in `ops`.
pub const ALIGNMENT: u64 = 256;

/// The allocator of one region, or of none.
///
/// An allocator over a device range hands out addresses inside it. An allocator without a range
/// only counts: its addresses start at zero and mean nothing, and [`Allocator::peak`] is the size
/// of the region a forward of the same shapes needs.
///
/// An allocator over device memory holds the region's lease ([`Allocator::leased`]): every tensor
/// it allocates views memory of that lease, and a graph captured over them holds it
/// (`platform::Lease`). An allocator over addresses alone ([`Allocator::new`]) states where a meta
/// forward's tensors lie and backs none.
#[derive(Debug)]
pub struct Allocator {
    /// The region's first address; zero when the allocator only counts.
    base: u64,
    /// The region's size in bytes; unbounded when the allocator only counts.
    capacity: u64,
    /// The lease of the device memory the region is, for an allocator over device memory.
    region: Option<Lease>,
    blocks: Mutex<Blocks>,
}

/// The block state of a region: `top`, `reached` and `peak`, the free blocks below `top`, and the
/// parts of a cut step while they compute.
#[derive(Debug, Default)]
struct Blocks {
    /// How many resets the region has seen; a block names the reset it was allocated under.
    resets: u64,
    /// The offset below which blocks are in use or free; everything from here on is unused or
    /// was given back.
    top: u64,
    /// The furthest end of any block given out since the reset: no address from here on has
    /// been written by this forward.
    reached: u64,
    /// The furthest `top` reached under any reset.
    peak: u64,
    /// The free blocks any allocation may take.
    free: FreeList,
    /// The parts of a cut step whose blocks are kept apart while they compute
    /// ([`Allocator::begin_parts`]); `None` outside one.
    parts: Option<Parts>,
}

/// Free blocks indexed twice: by size for allocation and by offset for merging.
#[derive(Debug, Default)]
struct FreeList {
    /// `(bytes, offset)` of every free block, so the first entry at or above a size is the
    /// smallest block that holds it at the lowest address.
    by_size: BTreeSet<(u64, u64)>,
    /// `offset -> bytes` of the same blocks, so a freed block finds its neighbours.
    by_offset: BTreeMap<u64, u64>,
}

/// The blocks of a cut step's parts while they compute (`crate::microbatch`).
///
/// The parts' launches run beside each other on the device, ordered only where the step orders
/// them, so a block one part's tensor gave back may still be read by that part's launches when
/// another part's would write it. Each part therefore takes again only the blocks it gave back
/// itself, whose readers its own launches precede; a block freed before the parts began is free
/// to any of them, since every part's launches follow everything the step issued before them.
#[derive(Debug, Default)]
struct Parts {
    /// The part whose forward is being computed.
    current: usize,
    /// The blocks each part gave back, which that part alone takes again.
    free: Vec<FreeList>,
    /// The part each block given out since the parts began was given to, by offset.
    owners: BTreeMap<u64, usize>,
    /// `(offset, bytes)` of the blocks given back while the parts compute that no part takes
    /// again before they end: a block given out before them, which any part may read, and one a
    /// part gave back while another part computes.
    held: Vec<(u64, u64)>,
}

impl Allocator {
    /// The allocator of the `capacity` bytes at device address `base`, which no memory backs: a
    /// meta forward's, whose tensors have addresses and no bytes.
    pub fn new(base: u64, capacity: u64) -> Self {
        Self {
            base,
            capacity,
            region: None,
            blocks: Mutex::new(Blocks::default()),
        }
    }

    /// The allocator of the device memory `region` lends. Its first address is aligned up to
    /// [`ALIGNMENT`] and the same bytes are taken off its size: the allocator hands out offsets
    /// at that granularity, so a region that starts at the pool's own granularity would put
    /// every tensor of a forward at the same skew, and kernels compiled for aligned tensor
    /// pointers fault on it.
    pub fn leased(region: Lease) -> Self {
        let address = region.address();
        let base = address.next_multiple_of(ALIGNMENT);
        let capacity = region.bytes().saturating_sub(base - address);
        Self {
            base,
            capacity,
            region: Some(region),
            blocks: Mutex::new(Blocks::default()),
        }
    }

    /// An allocator with no memory behind it, which measures what a forward needs.
    pub fn counting() -> Self {
        Self::new(0, u64::MAX)
    }

    /// An empty allocator over this one's region: it hands out the addresses this one does for
    /// the same sequence of allocations, shares no block with it, and holds the same lease.
    pub fn alike(&self) -> Self {
        Self {
            base: self.base,
            capacity: self.capacity,
            region: self.region.clone(),
            blocks: Mutex::new(Blocks::default()),
        }
    }

    /// The lease of the device memory the allocator hands out; `None` for one that backs no
    /// memory.
    pub fn region(&self) -> Option<&Lease> {
        self.region.as_ref()
    }

    /// A block of at least `bytes` bytes: its address, and the reset it belongs to.
    ///
    /// The caller hands both back to [`Allocator::free`] with the same `bytes`.
    ///
    /// # Errors
    ///
    /// [`Error::OutOfMemory`] when neither a free block nor the unused end of the region holds
    /// the block.
    pub fn allocate(&self, bytes: u64) -> Result<(u64, u64)> {
        let needed = rounded(bytes);
        let mut blocks = self.lock();
        let blocks = &mut *blocks;

        // The smallest free block that holds the request, lowest address first: among the
        // blocks the computing part gave back, then among those free to every part.
        let own = blocks
            .parts
            .as_mut()
            .and_then(|parts| parts.free[parts.current].take(needed));
        if let Some(offset) = own.or_else(|| blocks.free.take(needed)) {
            blocks.give_out(offset);
            return Ok((self.base + offset, blocks.resets));
        }

        let offset = blocks.top;
        let end = offset
            .checked_add(needed)
            .filter(|end| *end <= self.capacity)
            .ok_or(Error::OutOfMemory {
                needed,
                used: blocks.top,
                capacity: self.capacity,
            })?;
        blocks.top = end;
        blocks.reached = blocks.reached.max(end);
        blocks.peak = blocks.peak.max(end);
        blocks.give_out(offset);
        Ok((self.base + offset, blocks.resets))
    }

    /// A block of at least `bytes` bytes at addresses no block has had since the reset.
    ///
    /// The destination of a host-to-device copy takes its memory here. A captured graph's input
    /// copies are issued before the graph replays, so their destinations must hold their values
    /// from before the first node until their consumers read them: an address an earlier tensor
    /// of the forward had would be overwritten by that tensor's kernels during the replay.
    ///
    /// # Errors
    ///
    /// [`Error::OutOfMemory`] when the unused end of the region does not hold the block.
    pub(crate) fn allocate_unused(&self, bytes: u64) -> Result<(u64, u64)> {
        let needed = rounded(bytes);
        let mut blocks = self.lock();

        let offset = blocks.reached;
        let end = offset
            .checked_add(needed)
            .filter(|end| *end <= self.capacity)
            .ok_or(Error::OutOfMemory {
                needed,
                used: blocks.reached,
                capacity: self.capacity,
            })?;

        // What was given back between `top` and the block stays available to later tensors.
        // No free block ends at `top`, so this one has no free neighbour to merge with. `top`
        // lies below `reached` only once a block at the top was given back to the common list,
        // which happens outside a cut step's parts alone, so every part may take it.
        let top = blocks.top;
        if offset > top {
            blocks.free.insert(top, offset - top);
        }

        blocks.top = end;
        blocks.reached = end;
        blocks.peak = blocks.peak.max(end);
        blocks.give_out(offset);
        Ok((self.base + offset, blocks.resets))
    }

    /// Returns the block [`Allocator::allocate`] gave for `bytes` at `address` under `reset`.
    ///
    /// A block of an earlier reset is no longer part of the region's state: the forward that
    /// follows a reset starts from an empty region whatever its predecessor's tensors do. While a
    /// cut step's parts compute, a block goes back to the part it was given to when that part is
    /// computing, and is held until the parts end otherwise (`Allocator::begin_parts`).
    pub fn free(&self, address: u64, bytes: u64, reset: u64) {
        let mut blocks = self.lock();
        if reset != blocks.resets {
            return;
        }

        let Some(offset) = address.checked_sub(self.base) else {
            return;
        };
        let size = rounded(bytes);
        match blocks.parts.as_mut() {
            Some(parts) => match parts.owners.remove(&offset) {
                Some(owner) if owner == parts.current => {
                    parts.free[owner].give(offset, size);
                }
                _ => parts.held.push((offset, size)),
            },
            None => blocks.give_back(offset, size),
        }
    }

    /// Empties the region: the start of a forward.
    pub fn reset(&self) {
        let mut blocks = self.lock();
        blocks.resets += 1;
        blocks.top = 0;
        blocks.reached = 0;
        blocks.free = FreeList::default();
        blocks.parts = None;
    }

    /// Begins the computation of a cut step's `parts` parts, part 0 first: until
    /// [`Allocator::end_parts`], each part takes again only the blocks it gave back itself
    /// (module documentation of `crate::microbatch`), and part [`Allocator::enter_part`] names
    /// takes the blocks allocated meanwhile.
    pub(crate) fn begin_parts(&self, parts: usize) {
        let mut blocks = self.lock();
        if parts == 0 {
            blocks.parts = None;
            return;
        }
        blocks.parts = Some(Parts {
            current: 0,
            free: std::iter::repeat_with(FreeList::default)
                .take(parts)
                .collect(),
            owners: BTreeMap::new(),
            held: Vec::new(),
        });
    }

    /// Makes `part` the part whose forward is being computed.
    pub(crate) fn enter_part(&self, part: usize) {
        if let Some(parts) = self.lock().parts.as_mut() {
            parts.current = part.min(parts.free.len().saturating_sub(1));
        }
    }

    /// Ends the parts' computation: every block a part gave back, and every block held while
    /// they computed, is free to every allocation again, since what the step issues from here on
    /// follows every part.
    pub(crate) fn end_parts(&self) {
        let mut blocks = self.lock();
        let Some(parts) = blocks.parts.take() else {
            return;
        };

        let freed = parts
            .free
            .into_iter()
            .flat_map(FreeList::into_blocks)
            .chain(parts.held);
        for (offset, size) in freed {
            blocks.give_back(offset, size);
        }
    }

    /// The furthest byte of the region any forward reached.
    pub fn peak(&self) -> u64 {
        self.lock().peak
    }

    /// The furthest byte of the region the forward since the last reset reached: what that
    /// forward alone needs of the region, where [`Allocator::peak`] is the most any forward did.
    pub fn reached(&self) -> u64 {
        self.lock().reached
    }

    /// The bytes of the region below which blocks are in use or free: zero when every tensor
    /// allocated since the reset has been dropped.
    pub fn used(&self) -> u64 {
        self.lock().top
    }

    /// The block state. One worker thread issues a device's work, so the lock is uncontended;
    /// it exists because a tensor may be dropped on another thread. A panic while it was held
    /// cannot leave the indexes inconsistent in a way a later forward observes, since every
    /// forward starts with a reset.
    fn lock(&self) -> MutexGuard<'_, Blocks> {
        self.blocks.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

impl Blocks {
    /// Records the block at `offset` as the computing part's, while a cut step's parts compute.
    fn give_out(&mut self, offset: u64) {
        if let Some(parts) = self.parts.as_mut() {
            parts.owners.insert(offset, parts.current);
        }
    }

    /// Returns `size` bytes at `offset` to the common free blocks, merged with their free
    /// neighbours, lowering `top` when the merged block ends there.
    fn give_back(&mut self, offset: u64, size: u64) {
        let (offset, size) = self.free.merged(offset, size);
        if offset + size == self.top {
            self.top = offset;
        } else {
            self.free.insert(offset, size);
        }
    }
}

impl FreeList {
    fn insert(&mut self, offset: u64, bytes: u64) {
        self.by_size.insert((bytes, offset));
        self.by_offset.insert(offset, bytes);
    }

    fn remove(&mut self, offset: u64, bytes: u64) {
        self.by_size.remove(&(bytes, offset));
        self.by_offset.remove(&offset);
    }

    /// Takes the smallest free block that holds `needed` bytes, lowest address first, leaving the
    /// rest of it free: its offset, or `None` when no free block holds them.
    fn take(&mut self, needed: u64) -> Option<u64> {
        let &(size, offset) = self.by_size.range((needed, 0)..).next()?;

        self.remove(offset, size);
        if size > needed {
            // The rest of the block has no free neighbour: the block was free as a whole, so
            // what surrounded it is in use.
            self.insert(offset + needed, size - needed);
        }
        Some(offset)
    }

    /// Removes the free neighbours of `size` bytes at `offset` and returns the block they make
    /// together, which the caller inserts or drops.
    fn merged(&mut self, mut offset: u64, mut size: u64) -> (u64, u64) {
        // Merge with the free block that ends where this one starts.
        if let Some((&left, &left_size)) = self.by_offset.range(..offset).next_back()
            && left + left_size == offset
        {
            self.remove(left, left_size);
            offset = left;
            size += left_size;
        }

        // Merge with the free block that starts where this one ends.
        if let Some(&right_size) = self.by_offset.get(&(offset + size)) {
            self.remove(offset + size, right_size);
            size += right_size;
        }
        (offset, size)
    }

    /// Returns `size` bytes at `offset`, merged with their free neighbours.
    fn give(&mut self, offset: u64, size: u64) {
        let (offset, size) = self.merged(offset, size);
        self.insert(offset, size);
    }

    /// Consumes the free list, yielding each `(offset, bytes)` block it holds.
    fn into_blocks(self) -> impl Iterator<Item = (u64, u64)> {
        self.by_offset.into_iter()
    }
}

/// `bytes` rounded up to whole blocks of [`ALIGNMENT`]; an empty tensor still takes one, so two
/// live tensors never share an address.
fn rounded(bytes: u64) -> u64 {
    bytes.max(1).next_multiple_of(ALIGNMENT)
}

/// A block taken from an [`Allocator`], returned to it when dropped.
#[derive(Debug)]
pub(crate) struct Allocation {
    allocator: Arc<Allocator>,
    /// The device address of the block's first byte.
    address: u64,
    /// The length asked of the allocator, in bytes.
    bytes: u64,
    /// The allocator's reset the block was allocated under.
    reset: u64,
}

impl Allocation {
    /// Allocates a block of `bytes` bytes from `allocator`.
    pub(crate) fn take(allocator: Arc<Allocator>, bytes: u64) -> Result<Self> {
        let (address, reset) = allocator.allocate(bytes)?;
        Ok(Self {
            allocator,
            address,
            bytes,
            reset,
        })
    }

    /// Allocates a block of `bytes` bytes at addresses unused since the last reset.
    pub(crate) fn take_unused(allocator: Arc<Allocator>, bytes: u64) -> Result<Self> {
        let (address, reset) = allocator.allocate_unused(bytes)?;
        Ok(Self {
            allocator,
            address,
            bytes,
            reset,
        })
    }

    /// The device address of the block's first byte.
    pub(crate) const fn address(&self) -> u64 {
        self.address
    }

    /// The lease of the memory the block lies in: its allocator's region; `None` for a block of
    /// an allocator that backs no memory.
    pub(crate) fn lease(&self) -> Option<&Lease> {
        self.allocator.region()
    }
}

impl Drop for Allocation {
    fn drop(&mut self) {
        self.allocator.free(self.address, self.bytes, self.reset);
    }
}

#[cfg(test)]
mod allocator_tests {
    use super::{ALIGNMENT, Allocator};
    use crate::Error;

    const BASE: u64 = 0x1000_0000;

    /// Runs a fixed forward-like sequence and returns every address it received.
    fn forward(allocator: &Allocator) -> Vec<u64> {
        let (a, reset) = allocator.allocate(1000).unwrap();
        let (b, _) = allocator.allocate(300).unwrap();
        allocator.free(a, 1000, reset);
        let (c, _) = allocator.allocate(512).unwrap();
        let (d, _) = allocator.allocate(4096).unwrap();
        allocator.free(b, 300, reset);
        let (e, _) = allocator.allocate(100).unwrap();
        vec![a, b, c, d, e]
    }

    #[test]
    fn addresses_are_aligned_and_inside_the_region() {
        let allocator = Allocator::new(BASE, 1 << 20);
        for address in forward(&allocator) {
            assert_eq!(address % ALIGNMENT, 0);
            assert!((BASE..BASE + (1 << 20)).contains(&address));
        }
    }

    #[test]
    fn the_same_sequence_after_a_reset_receives_the_same_addresses() {
        let allocator = Allocator::new(BASE, 1 << 20);
        let first = forward(&allocator);
        allocator.reset();
        let second = forward(&allocator);
        assert_eq!(first, second);
    }

    #[test]
    fn a_counting_allocator_places_blocks_as_a_region_does() {
        let region = Allocator::new(BASE, 1 << 20);
        let counting = Allocator::counting();
        let placed: Vec<u64> = forward(&region).iter().map(|a| a - BASE).collect();
        assert_eq!(placed, forward(&counting));
        assert_eq!(region.peak(), counting.peak());
    }

    #[test]
    fn a_freed_block_is_reused_by_the_smallest_fit_at_the_lowest_address() {
        let allocator = Allocator::new(BASE, 1 << 20);
        let (small, reset) = allocator.allocate(256).unwrap();
        let (_keep_a, _) = allocator.allocate(256).unwrap();
        let (large, _) = allocator.allocate(1024).unwrap();
        let (_keep_b, _) = allocator.allocate(256).unwrap();
        allocator.free(large, 1024, reset);
        allocator.free(small, 256, reset);

        // 256 bytes fit both holes; the smaller one is taken.
        assert_eq!(allocator.allocate(200).unwrap().0, small);
        // 512 bytes fit only the larger one, whose rest stays free for the next request.
        assert_eq!(allocator.allocate(512).unwrap().0, large);
        assert_eq!(allocator.allocate(512).unwrap().0, large + 512);
    }

    #[test]
    fn neighbouring_free_blocks_merge_and_the_end_of_the_region_is_given_back() {
        let allocator = Allocator::new(BASE, 1 << 20);
        let (a, reset) = allocator.allocate(256).unwrap();
        let (b, _) = allocator.allocate(256).unwrap();
        let (c, _) = allocator.allocate(256).unwrap();
        allocator.free(a, 256, reset);
        allocator.free(c, 256, reset);
        assert_eq!(allocator.used(), 512);
        allocator.free(b, 256, reset);
        assert_eq!(allocator.used(), 0);

        // The merged region serves one block as large as the three together.
        assert_eq!(allocator.allocate(768).unwrap().0, a);
        assert_eq!(allocator.peak(), 768);
    }

    #[test]
    fn a_block_of_an_earlier_reset_does_not_return_to_the_region() {
        let allocator = Allocator::new(BASE, 1 << 20);
        let (stale, reset) = allocator.allocate(256).unwrap();
        allocator.reset();
        let (first, _) = allocator.allocate(256).unwrap();
        let (second, _) = allocator.allocate(256).unwrap();
        allocator.free(stale, 256, reset);

        // Had the stale block been freed into the region, this would receive `first`'s address.
        let (third, _) = allocator.allocate(256).unwrap();
        assert_eq!((first, second, third), (BASE, BASE + 256, BASE + 512));
    }

    #[test]
    fn an_unused_block_takes_no_address_an_earlier_block_had() {
        let allocator = Allocator::new(BASE, 1 << 20);
        let (a, reset) = allocator.allocate(512).unwrap();
        let (b, _) = allocator.allocate(256).unwrap();
        allocator.free(b, 256, reset);
        allocator.free(a, 512, reset);
        assert_eq!(allocator.used(), 0);

        // An ordinary block reuses the start of the region; an unused one lies past both.
        let (unused, _) = allocator.allocate_unused(256).unwrap();
        assert_eq!(unused, BASE + 768);

        // The addresses given back before it still serve later tensors.
        assert_eq!(allocator.allocate(768).unwrap().0, BASE);
        assert_eq!(allocator.peak(), 1024);
    }

    #[test]
    fn unused_blocks_follow_one_another_and_repeat_after_a_reset() {
        let allocator = Allocator::new(BASE, 1 << 20);
        let sequence = |allocator: &Allocator| {
            let (a, reset) = allocator.allocate(300).unwrap();
            let (first, _) = allocator.allocate_unused(100).unwrap();
            allocator.free(a, 300, reset);
            let (second, _) = allocator.allocate_unused(100).unwrap();
            let (b, _) = allocator.allocate(300).unwrap();
            [a, first, second, b]
        };

        let before = sequence(&allocator);
        assert_eq!(before, [BASE, BASE + 512, BASE + 768, BASE]);
        allocator.reset();
        assert_eq!(sequence(&allocator), before);
    }

    #[test]
    fn a_part_of_a_cut_step_takes_again_only_the_blocks_it_gave_back() {
        let allocator = Allocator::new(BASE, 1 << 20);
        let (before, reset) = allocator.allocate(1024).unwrap();
        allocator.free(before, 1024, reset);

        allocator.begin_parts(2);
        // A block given back before the parts serves any of them.
        let (first, _) = allocator.allocate(1024).unwrap();
        assert_eq!(first, before);
        let (scratch, _) = allocator.allocate(4096).unwrap();
        let (kept, _) = allocator.allocate(256).unwrap();
        allocator.free(scratch, 4096, reset);
        // The part takes its own block again.
        assert_eq!(allocator.allocate(4096).unwrap().0, scratch);
        let (given, _) = allocator.allocate(512).unwrap();
        allocator.free(given, 512, reset);

        allocator.enter_part(1);
        // Part 1 takes neither the block part 0 gave back nor one part 0 gives back while part 1
        // computes, whose readers part 0's launches may still be.
        let (second, _) = allocator.allocate(512).unwrap();
        assert_ne!(second, given);
        allocator.free(kept, 256, reset);
        assert_ne!(allocator.allocate(256).unwrap().0, kept);

        // Once the parts end, every block they gave back is free again: the held block and the
        // one part 0 kept for itself lie side by side, and serve one block as large as both.
        allocator.end_parts();
        assert_eq!(given, kept + 256);
        assert_eq!(allocator.allocate(768).unwrap().0, kept);
    }

    #[test]
    fn an_allocation_beyond_the_region_is_refused_with_what_is_in_use() {
        let allocator = Allocator::new(BASE, 1024);
        allocator.allocate(768).unwrap();
        let refused = allocator.allocate(512).unwrap_err();
        assert!(matches!(
            refused,
            Error::OutOfMemory {
                needed: 512,
                used: 768,
                capacity: 1024
            }
        ));
    }

    #[test]
    fn empty_tensors_receive_distinct_addresses() {
        let allocator = Allocator::counting();
        let (a, _) = allocator.allocate(0).unwrap();
        let (b, _) = allocator.allocate(0).unwrap();
        assert_ne!(a, b);
    }

    #[test]
    fn begin_parts_zero_and_underflow_free_do_not_panic() {
        let allocator = Allocator::new(BASE, 1 << 20);
        allocator.begin_parts(0);
        let (addr, reset) = allocator.allocate(256).unwrap();
        assert_eq!(addr, BASE);
        // Freeing an address below `base` must be ignored rather than underflow.
        allocator.free(BASE - 256, 256, reset);
        allocator.free(addr, 256, reset);
        assert_eq!(allocator.used(), 0);
    }
}

// ---------------------------------------------------------------------------
// Execution hooks and handles
// ---------------------------------------------------------------------------

/// The host rendezvous of the ranks of one group that are threads of this process, around each
/// launch that waits on its device for the group's other ranks.
///
/// Each such launch takes two rounds of every rank. [`Meeting::meet`] returns on every rank once
/// each of them has called it.
///
/// - Before the launch, so no rank's device waits in a launch for a rank whose thread has not
///   reached it.
/// - After the launch, once every rank issued its part, so no rank goes on past the launch while
///   a peer has not issued it. The first use of a kernel (the first `cuKernelSetAttribute`, which
///   cuBLASLt issues inside a first `cublasLtMatmul` and a native launch inside
///   `cudaFuncSetAttribute`, and a lazily loaded module's first launch) takes a lock of the whole
///   process and waits for its device to drain. A rank that went on to such a call while a peer
///   in this process had not issued the launch would hold that lock for a device that waits for
///   the peer, and the peer would queue on the lock in front of its part. Once every rank issued
///   its part, every device that waits in the launch is waited for by kernels that are all
///   issued, so the lock's wait for a drain ends. Ranks in other processes take no lock of this
///   one.
///
/// The rounds wait for host threads, never for a device: the stream runs on behind the launch.
/// Every rank issues the group's launches in the same order, so the `n`-th call of every rank
/// belongs to the same round.
///
/// A rank that will not come would hold the others in the meeting for good. Whoever learns that
/// a rank stops (its epoch is cancelled, its worker retires, its device faults, its forward
/// failed for good) ends the meeting ([`Meeting::end`]): the ranks waiting in it, and every
/// later call, fail with the reason instead of waiting.
pub struct Meeting {
    /// The group's ranks in this process, which one round waits for.
    ranks: usize,
    state: Mutex<MeetingState>,
    /// Notified when a round completes and when the meeting ends.
    changed: Condvar,
}

#[derive(Default)]
struct MeetingState {
    /// The ranks waiting in the current round.
    waiting: usize,
    /// The rounds every rank has met in.
    rounds: u64,
    /// Why the meeting ended, once it has.
    ended: Option<String>,
}

impl Meeting {
    /// The meeting of a group with `ranks` ranks in this process.
    #[must_use]
    pub fn new(ranks: usize) -> Arc<Self> {
        Arc::new(Self {
            ranks,
            state: Mutex::default(),
            changed: Condvar::new(),
        })
    }

    /// The ranks one round of the meeting waits for.
    #[must_use]
    pub fn ranks(&self) -> usize {
        self.ranks
    }

    /// Returns once every rank of the meeting has called this for the current round.
    ///
    /// # Errors
    ///
    /// [`Error::Collective`] with the reason the meeting ended ([`Meeting::end`]), for a rank
    /// waiting in a round that did not complete and for every call after the end.
    pub fn meet(&self) -> Result<()> {
        let mut state = self.state();
        if let Some(reason) = &state.ended {
            return Err(Self::ended(reason));
        }

        state.waiting += 1;
        if state.waiting >= self.ranks {
            // The last rank to arrive completes the round and wakes the others.
            state.waiting = 0;
            state.rounds += 1;
            self.changed.notify_all();
            return Ok(());
        }

        let round = state.rounds;
        while state.rounds == round && state.ended.is_none() {
            state = self
                .changed
                .wait(state)
                .unwrap_or_else(PoisonError::into_inner);
        }

        // A round that completed released this rank, whether or not the meeting ended since: the
        // other ranks of the round launch, and so must this one.
        if state.rounds > round {
            return Ok(());
        }
        let reason = state.ended.as_deref().unwrap_or("the meeting ended");
        Err(Self::ended(reason))
    }

    /// Ends the meeting: the ranks waiting in it and every later [`Meeting::meet`] fail with
    /// `reason`. The first reason given is kept.
    pub fn end(&self, reason: &str) {
        let mut state = self.state();
        state.ended.get_or_insert_with(|| reason.to_owned());
        self.changed.notify_all();
    }

    fn state(&self) -> MutexGuard<'_, MeetingState> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn ended(reason: &str) -> Error {
        Error::Collective {
            collective: "meeting",
            problem: format!("the group's host meeting ended: {reason}"),
        }
    }
}

/// What execution implements to time a model's modules on the device.
///
/// Which classes carry markers is the deployment's choice, so [`Profiler::enter`] returns `None`
/// for a class it does not time and the module then runs as if no profiler were set.
pub trait Profiler: Send + Sync {
    /// The module instance at `path` of `class` is entered on `stream`: launches its entry
    /// marker and returns the instance [`Profiler::exit`] is given, or `None` when the class
    /// carries no marker.
    ///
    /// # Errors
    ///
    /// When the marker could not be launched.
    fn enter(
        &self,
        class: &str,
        path: &str,
        stream: &Stream,
    ) -> std::result::Result<Option<u32>, Box<dyn StdError + Send + Sync>>;

    /// The instance [`Profiler::enter`] returned ends on `stream`: launches its exit marker.
    ///
    /// # Errors
    ///
    /// When the marker could not be launched.
    fn exit(
        &self,
        instance: u32,
        stream: &Stream,
    ) -> std::result::Result<(), Box<dyn StdError + Send + Sync>>;

    /// A call of `operator` at `key` (the operator's name and the path its arguments specialize
    /// on, [`crate::call`]) is about to launch on `stream` inside the innermost range at `path`
    /// (empty outside every range, and under a context that records no launch table): launches a
    /// probe before it and returns the site [`Profiler::launched`] is given, or `None` when the
    /// call carries no probe. The default places none.
    ///
    /// # Errors
    ///
    /// When the probe could not be launched.
    fn launch(
        &self,
        operator: &str,
        key: &str,
        path: &str,
        stream: &Stream,
    ) -> std::result::Result<Option<u32>, Box<dyn StdError + Send + Sync>> {
        let _ = (operator, key, path, stream);
        Ok(None)
    }

    /// The call [`Profiler::launch`] returned `site` for was issued on `stream`: launches the
    /// probe behind it.
    ///
    /// # Errors
    ///
    /// When the probe could not be launched.
    fn launched(
        &self,
        site: u32,
        stream: &Stream,
    ) -> std::result::Result<(), Box<dyn StdError + Send + Sync>> {
        let _ = (site, stream);
        Ok(())
    }
}

/// The path of the innermost range the thread's forward is inside, or the empty path outside
/// every range: the module path of a launch.
pub(crate) fn path(paths: &[String]) -> String {
    paths.last().cloned().unwrap_or_default()
}

/// The transport an exchange runs over: a borrowed, non-owning, non-null handle.
///
/// The module's lifecycle entries create it on the device and keep it for the life of the expert
/// group; the worker owns that lifetime and passes the handle here. A handle is only valid on the
/// device and with the group it was created for, and only between its creation and its release.
#[derive(Clone, Copy)]
pub struct ExchangeTransport {
    handle: NonNull<c_void>,
}

// SAFETY: the handle is an opaque address the module reads on the thread that launches, and nothing
// here dereferences it; a forward that carries it may be built on one thread and used on another.
unsafe impl Send for ExchangeTransport {}
// SAFETY: as above: sharing the address reads nothing through it.
unsafe impl Sync for ExchangeTransport {}

impl ExchangeTransport {
    /// Borrows the module's transport from its non-null opaque handle.
    ///
    /// # Safety
    ///
    /// `handle` must be the non-null value the module's creation entry returned for this device
    /// and group, and must stay valid for every launch this transport is passed to.
    pub(crate) const unsafe fn from_non_null(handle: NonNull<c_void>) -> Self {
        Self { handle }
    }

    /// The opaque non-null handle the module reads.
    pub fn handle(self) -> *mut c_void {
        self.handle.as_ptr()
    }
}

impl fmt::Debug for ExchangeTransport {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_tuple("ExchangeTransport")
            .field(&format_args!("0x{:x}", self.handle.as_ptr() as usize))
            .finish()
    }
}

/// The counters a context lends its forwards' routed layers, by the layer's module path.
#[derive(Clone, Default)]
pub struct ExpertLoad {
    /// Per layer, its `[experts]` I64 counters, indexed by the model's own expert id.
    layers: Arc<BTreeMap<String, Tensor>>,
}

impl ExpertLoad {
    /// The load over `layers`: each routed layer's module path with its `[experts]` I64 counters,
    /// external tensors over memory the caller keeps valid, at their addresses, for as long as a
    /// context lends them or a graph captured under it replays.
    pub fn new(layers: BTreeMap<String, Tensor>) -> Self {
        Self {
            layers: Arc::new(layers),
        }
    }

    /// The counters of the routed layer at module path `module`, when the load holds them.
    pub fn layer(&self, module: &str) -> Option<&Tensor> {
        self.layers.get(module)
    }
}

// ---------------------------------------------------------------------------
// Thread-local graph capture session and lease retention
// ---------------------------------------------------------------------------

thread_local! {
    /// The capture in progress on this thread, or none.
    static SESSION: RefCell<Option<CaptureSession>> = const { RefCell::new(None) };
}

/// One capture in progress on the current thread: the active segment and the leases of every
/// memory range the captured work addresses.
pub(crate) struct CaptureSession {
    /// The driver's capture of the current segment; `None` once a failure ended it.
    capture: Option<Capture>,
    /// The leases held ([`hold`]), one per owner, which the recording keeps.
    leases: Vec<Lease>,
    owners: std::collections::HashSet<usize>,
}

/// Completed graph and retained leases returned by [`CaptureSession::finish`].
pub(crate) type FinishedCapture = (Graph, Vec<Lease>);

impl CaptureSession {
    /// Records `lease` once per owner so the resulting recording keeps its memory mapped.
    pub(crate) fn hold(&mut self, lease: &Lease) {
        if self.owners.insert(lease.id()) {
            self.leases.push(lease.clone());
        }
    }

    /// Installs a new capture session on the current thread, returning `false` if one is already
    /// active.
    pub(crate) fn install(capture: Capture, region: Option<&Lease>) -> bool {
        SESSION.with(|slot| {
            let mut slot = slot.borrow_mut();
            if slot.is_some() {
                return false;
            }
            let mut session = Self {
                capture: Some(capture),
                leases: Vec::new(),
                owners: std::collections::HashSet::new(),
            };
            if let Some(region) = region {
                session.hold(region);
            }
            *slot = Some(session);
            true
        })
    }

    /// Takes the active capture session from the current thread, if any.
    pub(crate) fn take() -> Option<Self> {
        SESSION.with(|slot| slot.borrow_mut().take())
    }

    /// Ends the captured segment and returns `(graph, held_leases)`.
    pub(crate) fn finish(mut self) -> Result<FinishedCapture> {
        let last = self
            .capture
            .take()
            .ok_or_else(|| Error::Break("the capture ended before its forward did".into()))?
            .end()?;
        Ok((last, self.leases))
    }
}

/// Holds `lease` for the capture in progress on this thread, if any: the recording the capture
/// makes keeps it until its last replay ended (`CudaRecording`). Outside a capture it does
/// nothing. Every device operand a forward makes passes its lease here (`CudaStorage::operand`),
/// and every launch its operands' (`kernel::hold_operand`).
///
/// # Errors
///
/// [`Error::Platform`] if this thread's capture session is re-entrantly borrowed (refuses rather
/// than silently dropping a lease required to keep captured device memory mapped).
pub(crate) fn hold(lease: &Lease) -> Result<()> {
    SESSION.with(|session| match session.try_borrow_mut() {
        Ok(mut session) => {
            if let Some(session) = session.as_mut() {
                session.hold(lease);
            }
            Ok(())
        }
        Err(_) => Err(platform::Error::InvalidArgument(
            "cannot retain a lease while this thread's capture session is already borrowed".into(),
        )
        .into()),
    })
}

/// The keeper of the capture in progress on this thread: what a copy or fill recorded into its
/// graph gives its leases to ([`platform::CopyRecorder`]), which the recording the capture makes
/// keeps until its last replay ended (`CudaRecording`).
pub(crate) struct Captured(());

impl Captured {
    /// The keeper of this thread's capture.
    ///
    /// # Errors
    ///
    /// [`Error::Platform`] when no capture is in progress on this thread: a copy recorded on a
    /// stream another thread captures has no recording here to keep its leases.
    pub(crate) fn current() -> Result<Self> {
        if !capturing() {
            return Err(platform::Error::InvalidArgument(
                "a copy recorded into a graph needs the capture in progress on its thread".into(),
            )
            .into());
        }
        Ok(Self(()))
    }
}

// SAFETY: the session of this thread's capture keeps every lease it accepts in the recording it
// makes, which returns them only after its last replay ended.
unsafe impl Keeper for Captured {
    fn keep(&mut self, lease: Lease) -> platform::Result<()> {
        SESSION.with(|session| match session.try_borrow_mut() {
            Ok(mut session) => match session.as_mut() {
                Some(session) => {
                    session.hold(&lease);
                    Ok(())
                }
                None => Err(platform::Error::InvalidArgument(
                    "a copy recorded into a graph after its thread's capture ended".into(),
                )),
            },
            Err(_) => Err(platform::Error::InvalidArgument(
                "a copy recorded into a graph while its capture is in use".into(),
            )),
        })
    }
}

/// Whether a capture is in progress on this thread.
pub(crate) fn capturing() -> bool {
    SESSION.with(|session| session.try_borrow().is_ok_and(|session| session.is_some()))
}

// ---------------------------------------------------------------------------
// Collective group and step barrier
// ---------------------------------------------------------------------------

// A group's side stream runs at the device's highest hardware CUDA stream priority
// (`Stream::with_side_priority`): a started collective's kernels are small and everything on the
// forward's serving stream waits for them sooner or later, so they take an SM as soon as one frees
// instead of queueing behind a whole projection.

/// How many started collectives a group keeps an end event for.
///
/// The events are taken in turn. A collective started after sixteen others that are not yet
/// finished takes the first one's event again, and finishing the first then waits for the later
/// one, which is later on the same side stream: the order still holds.
const ENDS: usize = 16;

/// A rank's NCCL communicator, with the side stream its started collectives run on.
///
/// Execution creates one group per communicator and sets it on the contexts of the runners that
/// share it ([`crate::Context::set_group`]); a context beside one of them for a capture on another
/// thread takes a group beside it ([`Group::beside`]), over the same communicator with a side
/// stream of its own. The communicator may be called from one thread at a time,
/// which the one worker thread of a device already keeps; the lock states it in the type, so
/// that contexts sharing a group move to their device's thread with their runners.
///
/// Dropping the last group over a communicator leaks the communicator, as dropping a
/// [`Communicator`] does: its owner destroys it in an orderly end with [`Group::destroy`].
/// `!Send` / `!Sync` RAII access to a [`Group`]'s [`Communicator`] bound to a specific [`Stream`].
///
/// When `stream` is actively capturing, acquires `driver_gate::try_enter_capture_nccl` (`GATE`
/// Side B, rank 4) **before** locking `Group::communicator`, and drops the communicator lock
/// strictly before releasing `GATE` (preserving the acyclic `CapturePlan (2) < DriverGate (4) <
/// Group::communicator` order shared with `GroupMode::Eager`). This makes concurrent host access
/// to the same `ncclComm_t` between background `Group::beside()` capture and foreground
/// `StepExecution::GraphLaunch` (`GroupMode::GraphSubmit`, `GATE` Side A) impossible.
///
/// ```compile_fail,E0277
/// fn require_send<T: Send>() {}
/// require_send::<ops::CommunicatorGuard<'static>>();
/// ```
///
/// ```compile_fail,E0277
/// fn require_sync<T: Sync>() {}
/// require_sync::<ops::CommunicatorGuard<'static>>();
/// ```
pub struct CommunicatorGuard<'a> {
    // Declared before `_capture_gate` so the mutex releases before `GATE Side B` exits.
    guard: MutexGuard<'a, Communicator>,
    _capture_gate: Option<platform::driver_gate::DriverOpGuard>,
}

impl std::ops::Deref for CommunicatorGuard<'_> {
    type Target = Communicator;

    fn deref(&self) -> &Self::Target {
        &self.guard
    }
}

pub struct Group {
    communicator: Arc<Mutex<Communicator>>,
    /// The stream a started collective runs on, beside the forward's own, so a module's compute
    /// overlaps the transfer. Inside a capture the events below make it a branch of the graph.
    side: Stream,
    /// Orders the side stream after what the forward's stream issued so far.
    fork: CudaEvent,
    /// The end of each started collective, which a forward's stream waits for.
    ends: Vec<CudaEvent>,
    /// Per-slot in-use state and capture frontier nodes (`None` while free, `Some(nodes)` while
    /// a started collective owns the slot).
    end_nodes: Mutex<Vec<Option<Vec<CaptureNode>>>>,
    /// Where the group's ranks in this process meet before each collective launch outside a
    /// capture ([`Group::with_meet`]); `None` for a group with no other rank in this process.
    meet: Option<Arc<Meeting>>,
    /// Whether this group was created via [`Group::beside`] for background stream capture.
    /// A beside group carries no host meeting, cannot destroy/abort the shared communicator, and
    /// refuses non-capturing NCCL launches.
    beside: bool,
}

impl Group {
    /// The group of `communicator` for live serving: its started-collective side stream runs at
    /// [`Stream::with_side_priority`] (the device's highest stream priority).
    ///
    /// # Errors
    ///
    /// [`Error::Platform`] when the side stream cannot be created on the communicator's device.
    pub fn new(communicator: Communicator) -> Result<Self> {
        let side = Stream::with_side_priority(communicator.device())?;
        Ok(Self::with_side(communicator, side))
    }

    /// The group of `communicator` for colocated in-process sanitizer work: its started-collective
    /// side stream runs at [`Stream::with_sanitizer_priority`] (the device's lowest stream
    /// priority) in `PrimaryContext` so sanitizer collectives never preempt live serving streams.
    ///
    /// # Errors
    ///
    /// [`Error::Platform`] when the side stream cannot be created on the communicator's device.
    pub fn with_least_priority(communicator: Communicator) -> Result<Self> {
        let side = Stream::with_sanitizer_priority(communicator.device())?;
        Ok(Self::with_side(communicator, side))
    }

    fn with_side(communicator: Communicator, side: Stream) -> Self {
        Self {
            communicator: Arc::new(Mutex::new(communicator)),
            side,
            fork: CudaEvent::new(EventFlags::default()),
            ends: (0..ENDS)
                .map(|_| CudaEvent::new(EventFlags::default()))
                .collect(),
            end_nodes: Mutex::new(vec![None; ENDS]),
            meet: None,
            beside: false,
        }
    }

    /// Makes `count` streams of `device` at the priority of a group's side stream and leaves them
    /// idle ([`Stream::reserve`]): the side streams of groups made beside serving later
    /// ([`Group::beside`]) reuse them.
    ///
    /// # Errors
    ///
    /// When a stream cannot be created.
    pub fn reserve_side_streams(device: platform::DeviceId, count: usize) -> Result<()> {
        let priority = Stream::side_priority(device)?;
        Ok(Stream::reserve(device, priority, count)?)
    }

    /// The group whose ranks in this process meet in `meeting` before each collective launch
    /// issued outside a capture that waits on its device for the other ranks
    /// ([`crate::collective`]): every launch of a group but a finish. Every rank issues the
    /// group's collectives in the same order and captures the same ones, so the `n`-th round of
    /// the meeting is the same launch of every rank.
    #[must_use]
    pub fn with_meet(self, meeting: Arc<Meeting>) -> Self {
        Self {
            meet: Some(meeting),
            ..self
        }
    }

    /// The meeting of this group's ranks in this process ([`Group::with_meet`]), if it has one.
    #[must_use]
    pub fn meeting(&self) -> Option<&Arc<Meeting>> {
        self.meet.as_ref()
    }

    /// A group over the same communicator with a side stream and events of its own, and no
    /// meeting: what a context beside one of this group's issues through
    /// ([`crate::Context::beside`]). Its started collectives join no stream of this group's, so a
    /// capture on another thread records none of the work this group's forwards issue meanwhile,
    /// and a captured launch holds no device, so it needs no meeting. The communicator's lock
    /// keeps the two groups' calls apart.
    ///
    /// # Errors
    ///
    /// [`Error::Platform`] when the side stream cannot be created on the communicator's device.
    pub fn beside(&self) -> Result<Self> {
        let device = self.lock_communicator().device();
        // Preserve the parent group's hardware stream priority so serving capture keeps
        // `side_priority` while colocated sanitizer groups remain strictly at `least` priority.
        let priority = self.side.priority()?;
        let side = Stream::with_priority(device, priority)?;

        Ok(Self {
            communicator: Arc::clone(&self.communicator),
            side,
            fork: CudaEvent::new(EventFlags::default()),
            ends: (0..ENDS)
                .map(|_| CudaEvent::new(EventFlags::default()))
                .collect(),
            end_nodes: Mutex::new(vec![None; ENDS]),
            meet: None,
            beside: true,
        })
    }

    /// Whether this group was created via [`Group::beside`] for background stream capture.
    #[must_use]
    pub fn is_beside(&self) -> bool {
        self.beside
    }

    /// This rank's index in the communicator and the communicator's member count.
    pub(crate) fn place(&self) -> (u64, u64) {
        let communicator = self.lock_communicator();

        // NCCL reports both as non-negative `int`s.
        (
            u64::try_from(communicator.rank()).unwrap_or(0),
            u64::try_from(communicator.size()).unwrap_or(0),
        )
    }

    /// This rank's index in the communicator.
    #[must_use]
    pub fn rank(&self) -> i32 {
        self.lock_communicator().rank()
    }

    /// Total member count of the communicator.
    #[must_use]
    pub fn size(&self) -> i32 {
        self.lock_communicator().size()
    }

    /// The communicator's shared symmetric heap, if NVSwitch multicast was initialized.
    #[must_use]
    pub fn symmetric(&self) -> Option<platform::nccl::SymmetricHeap> {
        self.lock_communicator().symmetric()
    }

    fn lock_communicator(&self) -> MutexGuard<'_, Communicator> {
        self.communicator
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
    }

    /// Acquires stream-gated access to this group's [`Communicator`] for issuing NCCL operations on
    /// `stream`.
    ///
    /// - When `stream` is actively capturing (`CaptureStatus::Active`), acquires
    ///   [`platform::driver_gate::try_enter_capture_nccl`] (`GATE` Side B) **before** locking the
    ///   communicator mutex, strictly serializing background NCCL graph capture against foreground
    ///   `GroupMode::GraphSubmit` (`StepExecution::GraphLaunch`) and solo `GraphExec::launch`.
    /// - When `stream` is not capturing (`CaptureStatus::None`), refuses calls on a [`Group::beside`]
    ///   group (which carries no host [`Meeting`] and is restricted exclusively to stream capture).
    /// - Refuses calls on an invalidated capturing stream.
    ///
    /// # Errors
    ///
    /// [`Error::Platform`] if reading capture status fails; [`Error::Collective`] if a capture
    /// call runs outside an active `platform::Capture` scope, if a `beside` group attempts an
    /// uncaptured NCCL call, or if `stream`'s capture is invalidated.
    pub fn communicator_for(&self, stream: &Stream) -> Result<CommunicatorGuard<'_>> {
        let capture_gate = match stream.capture_status()? {
            CaptureStatus::Active => {
                let gate = platform::driver_gate::try_enter_capture_nccl(
                    "ops::Group::communicator_for",
                )
                .map_err(|err| Error::Collective {
                    collective: "communicator_for",
                    problem: format!(
                        "NCCL capture on a capturing stream requires an active platform::Capture \
                         scope ({err:?})"
                    ),
                })?;
                Some(gate)
            }
            CaptureStatus::None => {
                if self.beside {
                    return Err(Error::Collective {
                        collective: "communicator_for",
                        problem: "a beside group cannot issue uncaptured NCCL collectives \
                                  (no host meeting; capture streams only)"
                            .to_owned(),
                    });
                }
                None
            }
            CaptureStatus::Invalidated => {
                return Err(Error::Collective {
                    collective: "communicator_for",
                    problem: "refused NCCL call on an invalidated capturing stream".to_owned(),
                });
            }
        };
        let guard = self.lock_communicator();
        Ok(CommunicatorGuard {
            guard,
            _capture_gate: capture_gate,
        })
    }

    /// Returns a non-owning, thread-safe [`platform::nccl::AbortHandle`] for this group's
    /// communicator so epoch shutdown can abort stuck collectives before joining worker threads
    /// without retaining an extra strong reference to [`Group`].
    pub fn abort_handle(&self) -> platform::nccl::AbortHandle {
        self.lock_communicator().abort_handle()
    }

    /// Whether this group's communicator has already been aborted via [`Self::abort`] or
    /// [`platform::nccl::AbortHandle::abort`].
    pub fn is_aborted(&self) -> bool {
        self.lock_communicator().is_aborted()
    }

    /// Destroys the group's communicator once its side stream completed
    /// ([`Communicator::try_destroy`]), which releases what NCCL holds for it: its device buffers,
    /// its proxy threads and the host shared memory its ranks on this host exchange through.
    ///
    /// The caller is the communicator's owner in an orderly end: every member destroys its own
    /// after all work of the group retired, and every graph that captured one of its
    /// collectives was destroyed before, since NCCL's destroy waits for those graphs. Each
    /// member destroys without waiting for the others, which it need not meet.
    ///
    /// If the communicator was already aborted asynchronously via
    /// [`platform::nccl::AbortHandle::abort`], skips synchronizing `side` and lets
    /// [`Communicator::try_destroy`] release remaining host/symmetric state idempotently.
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] while a group beside this one ([`Group::beside`]) is still held,
    /// which leaves the communicator to it; the side stream's or NCCL's failure, after which the
    /// communicator's remaining resources are leaked.
    pub fn destroy(self, background: &platform::Background) -> Result<()> {
        if self.beside {
            return Err(Error::Unsupported {
                operation: "destroying a group's communicator",
                reason: "a group beside another does not own communicator teardown".to_owned(),
            });
        }
        if !self.is_aborted() {
            self.side.synchronize()?;
        }

        let communicator =
            Arc::into_inner(self.communicator).ok_or_else(|| Error::Unsupported {
                operation: "destroying a group's communicator",
                reason: "a group beside it still holds the communicator".to_owned(),
            })?;
        let mut communicator = communicator
            .into_inner()
            .unwrap_or_else(PoisonError::into_inner);
        Ok(communicator.try_destroy(background)?)
    }

    /// Aborts the group's communicator locally without waiting on peers
    /// ([`Communicator::abort`]), releasing its NCCL buffers, proxy threads, symmetric buffers,
    /// and host shared memory when startup fails or cancels before workers start.
    ///
    /// Unlike [`Self::destroy`], this is non-collective and does not synchronize `side`, so a rank
    /// unwinds cleanly even when a peer rank failed or never reached the same collective.
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] while a group beside this one ([`Group::beside`]) is still held,
    /// or NCCL's abort failure.
    pub fn abort(self, background: &platform::Background) -> Result<()> {
        if self.beside {
            return Err(Error::Unsupported {
                operation: "aborting a group's communicator",
                reason: "a group beside another does not own communicator teardown".to_owned(),
            });
        }
        let communicator =
            Arc::into_inner(self.communicator).ok_or_else(|| Error::Unsupported {
                operation: "aborting a group's communicator",
                reason: "a group beside it still holds the communicator".to_owned(),
            })?;
        let communicator = communicator
            .into_inner()
            .unwrap_or_else(PoisonError::into_inner);
        Ok(communicator.abort(background)?)
    }

    /// Aborts the group's communicator from a deferred release callback on `cuda-reclaim`
    /// ([`Communicator::abort_deferred`]), without flushing `cuda-reclaim` or acquiring
    /// `MeasuredWindow`.
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] while a group beside this one ([`Group::beside`]) is still held,
    /// or NCCL's abort failure.
    pub fn abort_deferred(self, reclaim: &platform::Reclaim) -> Result<()> {
        if self.beside {
            return Err(Error::Unsupported {
                operation: "aborting a group's communicator",
                reason: "a group beside another does not own communicator teardown".to_owned(),
            });
        }
        let communicator =
            Arc::into_inner(self.communicator).ok_or_else(|| Error::Unsupported {
                operation: "aborting a group's communicator",
                reason: "a group beside it still holds the communicator".to_owned(),
            })?;
        let communicator = communicator
            .into_inner()
            .unwrap_or_else(PoisonError::into_inner);
        Ok(communicator.abort_deferred(reclaim)?)
    }

    /// Runs `issue` on the side stream, ordered after everything `stream` issued so far, and
    /// returns the index of the event that marks its end.
    ///
    /// # Errors
    ///
    /// [`Error::Collective`] when all [`ENDS`] started-collective slots are already occupied, so
    /// an unfinished collective's capture frontier nodes are never silently overwritten.
    pub(crate) fn start(
        &self,
        stream: &Stream,
        issue: impl FnOnce(&Stream) -> Result<()>,
    ) -> Result<usize> {
        let end = {
            let mut slots = self.end_nodes();
            let slot = slots
                .iter()
                .position(Option::is_none)
                .ok_or_else(|| Error::Collective {
                    collective: "start",
                    problem: format!("{ENDS} started collectives are already outstanding"),
                })?;
            slots[slot] = Some(Vec::new());
            slot
        };

        struct SlotGuard<'a> {
            group: &'a Group,
            slot: Option<usize>,
        }
        impl Drop for SlotGuard<'_> {
            fn drop(&mut self) {
                if let Some(slot) = self.slot.take() {
                    self.group.end_nodes()[slot] = None;
                }
            }
        }
        let mut guard = SlotGuard {
            group: self,
            slot: Some(end),
        };

        self.fork.record(stream)?;
        self.side.wait_event(&self.fork)?;
        issue(&self.side)?;
        self.ends[end].record(&self.side)?;
        let nodes = platform::frontier(&self.side)?;

        self.end_nodes()[end] = Some(nodes);
        guard.slot = None;
        Ok(end)
    }

    /// Orders `stream` after the started collective `started`: under a capture through one empty
    /// node ([`platform::join`]), as a started launch's branch joins ([`Branch::finish`]).
    pub(crate) fn wait_started(&self, stream: &Stream, started: usize) -> Result<()> {
        let end = self.ends.get(started).ok_or_else(|| Error::Collective {
            collective: "finish",
            problem: format!("{started} names no started collective"),
        })?;
        let Some(nodes) = self.end_nodes()[started].take() else {
            return Ok(());
        };

        stream.wait_event(end)?;
        Ok(platform::join(stream, &nodes)?)
    }

    fn end_nodes(&self) -> MutexGuard<'_, Vec<Option<Vec<CaptureNode>>>> {
        self.end_nodes
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
    }

    /// Meets the group's other ranks in this process before a collective launch on `stream`,
    /// when the group has a meeting and `stream` is not being captured.
    pub(crate) fn meet_host(&self, stream: &Stream) -> Result<()> {
        match &self.meet {
            Some(meeting) if stream.capture_status()? == CaptureStatus::None => meeting.meet(),
            _ => Ok(()),
        }
    }

    /// Meets the group's other ranks in this process again once each issued the collective it
    /// met for ([`Self::meet_host`]): the round after the launch of [`Meeting`]'s documentation.
    pub(crate) fn meet_launched(&self, stream: &Stream) -> Result<()> {
        self.meet_host(stream)
    }
}

// ---------------------------------------------------------------------------
// Started launches
// ---------------------------------------------------------------------------

/// How many streams a branch spreads its started launches over: as many as a forward has
/// outstanding at once (a layer's hyper-connection spread beside its router or its attention's
/// projections, a shared expert beside the routing), so started launches that are outstanding
/// together never queue behind one another.
pub const BRANCH_STREAMS: usize = 4;

/// The streams a launching context's started launches run on beside its own
/// ([`crate::compute::start`]), with the events that order them.
///
/// A started launch is issued on one of the branch's streams after everything the context's
/// stream issued so far (`fork`), and the stream waits for its end when the launch is finished
/// ([`crate::compute::finish`]). A launch reads only what the context's stream issued before it
/// started, never what another started launch writes before that one is finished, so launches
/// that are outstanding together are independent: each goes to the stream with the fewest
/// outstanding launches, and they run at once beside the forward rather than one after another.
/// Under a capture the events make each launch a branch of the captured graph that joins it again
/// where it is finished, through an empty node ([`platform::join`]) so that the kernel the stream
/// captures next keeps its programmatic dependent launch on the stream's own predecessor; outside
/// one they order the streams on the device. The branch is the context's alone: a context beside
/// it makes its own, so two forwards computing at once never share one.
pub(crate) struct Branch {
    sides: Vec<Stream>,
    fork: CudaEvent,
    ends: Vec<CudaEvent>,
    /// Which end events are taken and by which side, and each side's outstanding launches.
    held: Mutex<Held>,
}

/// The started launches a branch has not finished yet.
struct Held {
    /// For each end event, the side of the outstanding launch that took it.
    ends: Vec<Option<usize>>,
    /// For each end event under a capture, the nodes the outstanding launch ended its side with,
    /// which its finish joins the stream to; empty outside a capture.
    nodes: Vec<Vec<CaptureNode>>,
    /// For each side, its outstanding launches.
    sides: Vec<usize>,
}

impl Branch {
    /// A branch of [`BRANCH_STREAMS`] streams on `device` at `priority` (matching the owning
    /// context's main compute stream priority so live serving branches run at serving priority
    /// while background capture/planning/sanitizer branches stay at least priority), taken from
    /// the idle streams the worker reserved ([`Context::reserve_branch_streams`]) while any are
    /// left.
    pub(crate) fn with_priority(device: platform::DeviceId, priority: i32) -> Result<Self> {
        Ok(Self {
            sides: (0..BRANCH_STREAMS)
                .map(|_| Stream::with_priority(device, priority))
                .collect::<std::result::Result<_, _>>()?,
            fork: CudaEvent::new(EventFlags::default()),
            ends: (0..ENDS)
                .map(|_| CudaEvent::new(EventFlags::default()))
                .collect(),
            held: Mutex::new(Held {
                ends: vec![None; ENDS],
                nodes: vec![Vec::new(); ENDS],
                sides: vec![0; BRANCH_STREAMS],
            }),
        })
    }

    fn held(&self) -> MutexGuard<'_, Held> {
        self.held.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Runs `issue` on the side with the fewest outstanding launches, ordered after everything
    /// `stream` issued so far, and returns the index of the event that marks its end.
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] when [`ENDS`] launches are outstanding already; the driver's
    /// failure to order or issue.
    pub(crate) fn start(
        &self,
        stream: &Stream,
        issue: impl FnOnce(&Stream) -> Result<()>,
    ) -> Result<usize> {
        let mut held = self.held();
        let end = held
            .ends
            .iter()
            .position(Option::is_none)
            .ok_or_else(|| Error::Unsupported {
                operation: "starting a launch",
                reason: format!("{ENDS} started launches are outstanding"),
            })?;
        let side = (0..BRANCH_STREAMS)
            .min_by_key(|&side| held.sides[side])
            .unwrap_or_default();

        self.fork.record(stream)?;
        self.sides[side].wait_event(&self.fork)?;
        issue(&self.sides[side])?;
        self.ends[end].record(&self.sides[side])?;

        held.nodes[end] = platform::frontier(&self.sides[side])?;
        held.ends[end] = Some(side);
        held.sides[side] += 1;
        Ok(end)
    }

    /// Orders `stream` after the started launch whose end is `started`.
    pub(crate) fn finish(&self, stream: &Stream, started: usize) -> Result<()> {
        let unstarted = || Error::Unsupported {
            operation: "finishing a started launch",
            reason: format!("{started} names no started launch"),
        };
        let event = self.ends.get(started).ok_or_else(unstarted)?;
        let mut held = self.held();
        // A launch finished twice was ordered already the first time.
        let Some(side) = held.ends.get_mut(started).and_then(Option::take) else {
            return Ok(());
        };
        held.sides[side] -= 1;
        let nodes = std::mem::take(&mut held.nodes[started]);

        // The wait joins the side's capture to the stream's (or orders the device outside one);
        // under a capture the join then stands behind one empty node.
        stream.wait_event(event)?;
        Ok(platform::join(stream, &nodes)?)
    }
}
