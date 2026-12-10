//! The C heap's capture arena: where the CUDA driver's host memory of graph instantiation lives,
//! apart from every thread that serves steps.
//!
//! The engine's Rust allocations go to mimalloc, the executable's global allocator. What the
//! libraries beneath it allocate with `malloc` themselves (the CUDA driver above all, NCCL, the
//! native kernel modules) goes to jemalloc, which the executable links as its C allocator in the
//! C library's place. Graph capture and instantiation make the driver allocate the host side of a
//! generation's graphs, several GiB of it for a large model, and a generation switch holds two
//! generations' graphs at once: the capture threads instantiate the new generation's beside the
//! serving ones (`worker::capture`). Once the switch commits and the replaced graphs are
//! destroyed, that memory is free, and it must go back to the system without a serving thread
//! doing that work or waiting for it.
//!
//! The capture side therefore allocates in an arena of its own, the capture arena: every thread
//! that captures, plans, retargets or instantiates graphs is bound to it ([`bind`],
//! [`on_capture_side`]), and no other thread ever is, since jemalloc assigns a thread only its
//! automatic arenas. A serving thread allocates and frees in its own arenas, under their locks
//! only. The capture arena never purges on its own (its decay is disabled, which also keeps a
//! free that reaches it from another thread from purging it there): its free pages go back to the
//! system at two points, each on a capture-side thread and under the capture arena's locks alone:
//!
//! - when a capture thread ends a piece of work ([`purge`]), which returns what the capture and
//!   its planning walks freed;
//! - after a generation boundary flushed the releases of the graphs it replaced ([`release`],
//!   on a thread of its own), which returns the replaced generation's graphs.
//!
//! A serving thread purges nothing either, its own memory included. jemalloc's dedicated arena
//! for allocations past its oversize threshold purges each such block on the thread that frees
//! it (a thread bound to the capture arena never uses it); the executable's build disables it
//! (`oversize_threshold:0`, `.cargo/config.toml`), so a large block stays in its allocating
//! thread's own arena. The automatic arenas' decay runs on jemalloc's background threads
//! ([`start`]): with them enabled, a thread that allocates or frees never purges, and it only
//! tries the decay's lock, never waiting for it.
//!
//! Nothing here runs on the step path.

use std::ffi::{CString, c_void};
use std::ptr;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

/// Coalesces concurrent asynchronous capture-arena purge requests onto a single `MADV_DONTNEED`
/// pass on the background reaper thread instead of serializing multiple capture threads behind
/// redundant back-to-back arena locks.
static PURGE_QUEUED: AtomicBool = AtomicBool::new(false);

/// The capture arena, created at its first use; `None` when jemalloc refused to create it, in
/// which case the capture side allocates in the automatic arenas like every other thread.
static CAPTURE: OnceLock<Option<Arena>> = OnceLock::new();

/// The capture arena: its index, and the control that purges it, named once so that a purge
/// allocates nothing (an allocation right before it could take a freed page back into use).
struct Arena {
    index: u32,
    purge: CString,
}

/// The capture arena, created once: an arena of its own whose dirty and muzzy pages never decay,
/// so they are purged only where this module purges them.
fn arena() -> Option<&'static Arena> {
    CAPTURE
        .get_or_init(|| match create() {
            Ok(arena) => Some(arena),
            Err(error) => {
                tracing::warn!(
                    error,
                    "the capture arena could not be created: graph instantiation allocates in \
                     the automatic arenas"
                );
                None
            }
        })
        .as_ref()
}

/// Creates the capture arena and disables its decay (`-1`: pages stay until purged).
fn create() -> Result<Arena, i32> {
    let index: u32 = read(c"arenas.create")?;
    write(&control(index, "dirty_decay_ms"), -1_isize)?;
    write(&control(index, "muzzy_decay_ms"), -1_isize)?;
    Ok(Arena {
        index,
        purge: control(index, "purge"),
    })
}

/// Computes jemalloc's background decay thread ceiling from the process's worker concurrency,
/// clamped to available CPUs so constrained containers never oversubscribe cores while many-core
/// hosts (144–256 CPUs) never inflate a single engine/sanitizer process to hundreds of decay
/// threads.
fn background_thread_limit(workers: std::num::NonZeroUsize, available_cpus: usize) -> usize {
    workers.get().min(available_cpus.max(1))
}

/// Hands the decay of the automatic arenas to jemalloc's background threads, so that no thread
/// of the process purges pages as it allocates or frees. Starts with a single background decay
/// thread (sufficient to offload all automatic-arena decay off serving threads without scaling
/// linearly with host CPU count); callers with explicit rank concurrency may call
/// [`start_for_workers`]. Call it once, at the start of the engine or shadow process, after the
/// steps that must run before any thread exists (it starts threads).
pub(crate) fn start() {
    start_for_workers(std::num::NonZeroUsize::MIN);
}

/// Hands automatic-arena decay to at most `workers` jemalloc background threads, clamped to the
/// process's available CPU parallelism.
pub(crate) fn start_for_workers(workers: std::num::NonZeroUsize) {
    let available_cpus =
        std::thread::available_parallelism().map_or(1, std::num::NonZeroUsize::get);
    let limit = background_thread_limit(workers, available_cpus);
    if let Err(error) = write(c"max_background_threads", limit) {
        tracing::warn!(
            error,
            "the number of the C allocator's background threads was not set"
        );
    }
    if let Err(error) = write(c"background_thread", true) {
        tracing::warn!(
            error,
            "the C allocator's background threads did not start: threads that free memory purge \
             their arenas' decayed pages themselves"
        );
    }
}

/// Binds the calling thread to the capture arena for the rest of its life: every C allocation it
/// makes from here on comes from the arena. Call it first on a thread that captures, plans,
/// retargets or instantiates graphs, and never on a thread that serves steps.
pub(crate) fn bind() {
    let Some(arena) = arena() else {
        return;
    };
    if let Err(error) = write(c"thread.arena", arena.index) {
        tracing::warn!(
            error,
            "a capture thread could not be bound to the capture arena"
        );
    }
}

/// Runs `work` with the calling thread bound to the capture arena, and binds the thread back to
/// the arena it allocated in before (including on unwind via a RAII guard): for graph
/// instantiation that runs on a worker's own thread (the warm-up's, which precedes serving).
pub(crate) fn on_capture_side<T>(work: impl FnOnce() -> T) -> T {
    struct RestoreArena(u32);

    impl Drop for RestoreArena {
        fn drop(&mut self) {
            if let Err(error) = write(c"thread.arena", self.0) {
                tracing::warn!(error, "a worker could not be bound back to its own arena");
            }
        }
    }

    let _restore = arena().and_then(|arena| {
        let previous: u32 = read(c"thread.arena").ok()?;
        write(c"thread.arena", arena.index).ok()?;
        Some(RestoreArena(previous))
    });

    work()
}

/// Flushes the calling capture thread's jemalloc tcache back into the capture arena so none of
/// its cached blocks pin free pages.
fn flush_tcache() {
    // SAFETY: `thread.tcache.flush` takes no value and returns none; the name is a valid C string.
    let flushed = unsafe {
        tikv_jemalloc_sys::mallctl(
            c"thread.tcache.flush".as_ptr(),
            ptr::null_mut(),
            ptr::null_mut(),
            ptr::null_mut(),
            0,
        )
    };
    if flushed != 0 {
        tracing::warn!(
            error = flushed,
            "a capture thread's cache could not be flushed"
        );
    }
}

/// Returns the capture arena's free pages to the system, on the calling thread, which must be a
/// capture thread: first the calling thread's cache of freed blocks goes back to their arenas, so
/// the blocks it holds pin no page.
#[cfg(test)]
pub(crate) fn purge() {
    let Some(arena) = arena() else {
        return;
    };
    flush_tcache();
    purge_arena(arena);
}

/// Flushes the calling capture thread's tcache inline (sub-millisecond) and schedules a coalesced
/// asynchronous capture-arena `MADV_DONTNEED` purge on the low-priority background reaper thread
/// so the capture thread never stalls answering priority `CaptureNow` or `Renew` jobs.
pub(crate) fn release_from_capture() {
    if arena().is_none() {
        return;
    }
    flush_tcache();
    release();
}

/// Returns the capture arena's free pages to the system on the bounded background reaper thread,
/// so that neither the caller (a generation boundary, whose pause it would lengthen) nor any
/// serving or capture thread does the work. Concurrent requests coalesce into a single purge.
pub(crate) fn release() {
    let Some(arena) = arena() else {
        return;
    };
    if PURGE_QUEUED.swap(true, Ordering::AcqRel) {
        return;
    }
    crate::reaper::run(move || {
        // Clear before purging so pages freed concurrently with this pass schedule one follow-up.
        PURGE_QUEUED.store(false, Ordering::Release);
        purge_arena(arena);
    });
}

/// Purges every free page of `arena` (`MADV_DONTNEED`), holding the arena's own locks only.
fn purge_arena(arena: &Arena) {
    let began = Instant::now();

    // SAFETY: `arena.<i>.purge` takes no value and returns none; the name is a valid C string.
    let purged = unsafe {
        tikv_jemalloc_sys::mallctl(
            arena.purge.as_ptr(),
            ptr::null_mut(),
            ptr::null_mut(),
            ptr::null_mut(),
            0,
        )
    };
    if purged != 0 {
        tracing::warn!(error = purged, "the capture arena could not be purged");
        return;
    }
    tracing::info!(
        elapsed_ms = began.elapsed().as_secs_f64() * 1e3,
        "returned the capture arena's free pages to the system"
    );
}

/// The control name `arena.<index>.<leaf>`. It holds no NUL, as `leaf` is one of this module's
/// names; were it to, the empty name it falls back to names no control, and jemalloc refuses it.
fn control(index: u32, leaf: &str) -> CString {
    CString::new(format!("arena.{index}.{leaf}")).unwrap_or_default()
}

/// Reads the value of the control `name`, a `T` as jemalloc states it.
fn read<T: Copy + Default>(name: &std::ffi::CStr) -> Result<T, i32> {
    let mut value = T::default();
    let mut length = size_of::<T>();

    // SAFETY: `value` is a `T` of `length` bytes, the type and size the control holds; jemalloc
    // writes at most `length` bytes there and reports the length it wrote.
    let read = unsafe {
        tikv_jemalloc_sys::mallctl(
            name.as_ptr(),
            (&raw mut value).cast::<c_void>(),
            &raw mut length,
            ptr::null_mut(),
            0,
        )
    };
    if read == 0 { Ok(value) } else { Err(read) }
}

/// Writes `value` to the control `name`, a `T` as jemalloc states it.
fn write<T: Copy>(name: &std::ffi::CStr, value: T) -> Result<(), i32> {
    let mut value = value;

    // SAFETY: `value` is a `T` of `size_of::<T>()` bytes, the type and size the control takes;
    // jemalloc reads it and returns nothing.
    let written = unsafe {
        tikv_jemalloc_sys::mallctl(
            name.as_ptr(),
            ptr::null_mut(),
            ptr::null_mut(),
            (&raw mut value).cast::<c_void>(),
            size_of::<T>(),
        )
    };
    if written == 0 { Ok(()) } else { Err(written) }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What a thread bound to the capture arena allocated and freed goes back to the system with
    /// the arena's purge: none of the pages its blocks lay in stays resident.
    #[test]
    fn a_purge_returns_what_the_capture_side_freed() {
        // Small blocks, as the driver's host structures of a graph are: served from the thread's
        // arena (an allocation past jemalloc's oversize threshold is served apart).
        const BLOCK: usize = 4 << 10;
        const BLOCKS: usize = 64 << 10;

        let (before, after) = std::thread::spawn(|| {
            // What the measurement needs is allocated before the thread is bound: in a test, the
            // thread's Rust allocations come from the C allocator too, and one in the capture
            // arena would keep a page of the blocks' in use.
            // SAFETY: `sysconf` reads a constant of the system.
            let page = usize::try_from(unsafe { libc::sysconf(libc::_SC_PAGESIZE) }).unwrap();
            let mut blocks: Vec<usize> = Vec::with_capacity(BLOCKS);
            let mut pages: Vec<usize> = Vec::with_capacity(BLOCKS);
            let mut states = vec![0_u8; BLOCKS];

            bind();
            // A first purge, as a capture thread's previous work ended with: what its first use
            // allocates (the log's registration) is in place before the blocks are measured.
            purge();
            for _ in 0..BLOCKS {
                // SAFETY: `malloc` returns a block of `BLOCK` bytes or null, checked here; the
                // block is written whole and freed once, below.
                unsafe {
                    let block = libc::malloc(BLOCK).cast::<u8>();
                    assert!(!block.is_null());
                    block.write_bytes(1, BLOCK);
                    blocks.push(block as usize);
                }
            }
            pages.extend(blocks.iter().map(|&block| block / page * page));
            pages.sort_unstable();
            pages.dedup();
            let states = &mut states[..pages.len()];

            for &block in &blocks {
                // SAFETY: every block was returned by `malloc` above and is freed once.
                unsafe { libc::free(block as *mut c_void) };
            }

            let before = resident(&pages, page, states);
            purge();
            (before, resident(&pages, page, states))
        })
        .join()
        .unwrap();

        // The arena keeps what is freed into it until it is purged.
        assert!(
            before > 0,
            "the freed blocks' pages were returned before the purge"
        );
        assert_eq!(
            after, 0,
            "pages of freed blocks stay resident after the purge"
        );
    }

    /// A large block a thread allocated in its own arena and frees stays mapped once freed: the
    /// freeing thread does not purge it, which a serving thread would do on the step path.
    #[test]
    fn freeing_a_large_block_purges_nothing_on_the_freeing_thread() {
        // Past jemalloc's default oversize threshold (8 MiB).
        const BYTES: usize = 64 << 20;

        let (resident, pages) = std::thread::spawn(|| {
            // SAFETY: `sysconf` reads a constant of the system.
            let page = usize::try_from(unsafe { libc::sysconf(libc::_SC_PAGESIZE) }).unwrap();
            // Measurement buffers made before the block, so that nothing allocates in between.
            let mut pages: Vec<usize> = Vec::with_capacity(BYTES / page + 1);
            let mut states = vec![0_u8; BYTES / page + 1];

            // SAFETY: `malloc` returns a block of `BYTES` bytes or null, checked here; it is
            // written whole and freed once.
            let block = unsafe {
                let block = libc::malloc(BYTES).cast::<u8>();
                assert!(!block.is_null());
                block.write_bytes(1, BYTES);
                block as usize
            };
            pages.extend(
                (block..block + BYTES)
                    .step_by(page)
                    .map(|at| at / page * page),
            );
            let states = &mut states[..pages.len()];

            // SAFETY: the block was returned by `malloc` above and is freed once.
            unsafe { libc::free(block as *mut c_void) };
            (resident(&pages, page, states), pages.len())
        })
        .join()
        .unwrap();

        assert_eq!(
            resident, pages,
            "the freeing thread purged pages of the large block"
        );
    }

    /// How many of `pages`, each `page` bytes from its start, are resident in memory
    /// (`mincore`), with `states` as the one byte per page it writes.
    fn resident(pages: &[usize], page: usize, states: &mut [u8]) -> usize {
        for (&start, state) in pages.iter().zip(states.iter_mut()) {
            // SAFETY: `[start, start + page)` is a page of this process's address space that the
            // allocator mapped; `state` holds the one byte `mincore` writes for it.
            let read = unsafe { libc::mincore(start as *mut c_void, page, state) };
            assert_eq!(read, 0, "mincore failed");
        }
        states.iter().filter(|&&state| state & 1 == 1).count()
    }

    #[test]
    fn background_thread_limit_bounds_decay_threads_by_workers_and_available_cpus() {
        use std::num::NonZeroUsize;

        // Default single-worker cap never inflates to host CPU count on 144–256-core servers.
        assert_eq!(background_thread_limit(NonZeroUsize::MIN, 144), 1);
        assert_eq!(background_thread_limit(NonZeroUsize::MIN, 256), 1);

        // Multi-rank engine processes scale with explicit worker concurrency rather than host cores.
        let eight = NonZeroUsize::new(8).expect("8 is non-zero");
        assert_eq!(background_thread_limit(eight, 144), 8);

        // Constrained cpusets/cgroups clamp worker concurrency and never collapse below 1.
        assert_eq!(background_thread_limit(eight, 2), 2);
        assert_eq!(background_thread_limit(eight, 0), 1);
    }
}
