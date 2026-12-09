//! NVIDIA's CUPTI, loaded at runtime: one subscriber per process, shared by
//! every collector that observes the process's CUDA work.
//!
//! CUPTI admits one subscriber of its callback API per process, and one set
//! of activity buffer callbacks. A process therefore subscribes once
//! ([`subscriber::subscribe`]) and every collector reaches CUPTI through that
//! subscription:
//!
//! - [`blocking`]: the driver calls that make a marked thread wait for the
//!   device, counted by thread;
//! - [`activity`]: the device time of registered streams, from activity
//!   records.
//!
//! A profiler that injected CUPTI (Nsight Systems) holds the subscription:
//! [`subscriber::subscribe`] then fails with [`Error::Cupti`] (code 39) and
//! none of these collectors is available.
//!
//! The subscription lasts as long as the process: the collectors share it,
//! so none ends it, and a collector that stops disables what it enabled.
//!
//! The process loads the CUPTI of CUDA 13 by the soname its package installs
//! on the loader's default search path ([`library`]), and refuses one older
//! than [`MINIMUM_VERSION`] with [`Error::Version`]. The same library is
//! NVTX's injection: this crate registers [`initialize_nvtx_injection`] with
//! NVTX in every executable that links it, so the ranges reach this CUPTI
//! without the process naming a library in its environment.
//!
//! A process configured without CUPTI calls [`disable`] before any use:
//! CUPTI is then never opened, and every collector is unavailable.

pub mod activity;
pub mod blocking;
pub mod subscriber;

use std::ffi::{c_int, c_void};
use std::ptr::NonNull;
use std::sync::{Arc, OnceLock};

use libloading::Library;

use crate::sys::cupti as sys;
use crate::{Error, Result};

/// CUPTI of CUDA 13, by its soname.
const LIBCUPTI: &str = "libcupti.so.13";

/// The oldest CUPTI the process accepts, by the `CUPTI_API_VERSION` the
/// loaded library reports: release 13.4.92 (130401).
///
/// The bindings are generated from the CUPTI headers of CUDA 13.0
/// ([`sys::CUPTI_API_VERSION`]), whose entry points and records later
/// releases keep, but the earlier releases of CUDA 13 fail the work CUPTI
/// records. CUDA 13.0's own CUPTI (2025.3.0, 130000) faults inside
/// `cuGraphLaunch` once graph launches traced by node fill the device buffers
/// it pre-allocates, and stalls a serving worker that replays CUDA graphs
/// while kernels are recorded. Release 13.0.85 (130001) has the device write
/// software kernel timestamps into host records its worker thread may already
/// have freed, which on GB200 faults the device front end (Xid 31). Release
/// 13.4.92 records every kernel, copy and fill of 1,024 launches of a
/// 1,000-kernel graph with its timestamps.
pub const MINIMUM_VERSION: u32 = 130_401;

/// The newest `CUPTI_API_VERSION` this build accepts: the CUDA 13 ABI series
/// (`13xxxx`, below CUDA 14.0 at `140000`).
///
/// [`activity`] reads fixed-offset prefix fields from CUPTI activity records
/// (`CUpti_ActivityKernel*`, `CUpti_ActivityMemcpy*`, `CUpti_ActivityMemset*`,
/// `CUpti_ActivityGraphTrace2`), which remain ABI-compatible within major
/// version 13 (`libcupti.so.13`). Rejecting newer major versions prevents
/// silently misinterpreting incompatible future record layouts.
pub const MAXIMUM_VERSION: u32 = 139_999;

/// What a refused CUPTI is told to install.
const CUPTI_PACKAGE: &str = "CUPTI 13.4.92 or later (NVIDIA's cuda-cupti package of CUDA 13)";

/// The CUPTI library this process loads, by soname.
pub fn library() -> &'static str {
    LIBCUPTI
}

pub(crate) type CuptiResult = sys::CUptiResult;
pub(crate) type Callback = unsafe extern "C" fn(*mut c_void, u32, u32, *const c_void);
pub(crate) type BufferRequested = unsafe extern "C" fn(*mut *mut u8, *mut usize, *mut usize);
pub(crate) type BufferCompleted = unsafe extern "C" fn(*mut c_void, u32, *mut u8, usize, usize);

/// Declares the CUPTI table: one private typed field per entry point, every one
/// resolved at load (each is an entry point of every release from
/// [`MINIMUM_VERSION`] on). Raw C function pointers stay private to this module;
/// callers use the checked methods on [`Cupti`] below.
macro_rules! cupti_table {
    (
        api { $($field:ident = $symbol:literal: fn($($arg:ty),* $(,)?);)* }
    ) => {
        /// The `libcupti.so.13` entry points this crate calls.
        pub(crate) struct Cupti {
            $($field: unsafe extern "C" fn($($arg),*) -> CuptiResult,)*
            /// `InitializeInjectionNvtx2`, NVTX's injection entry.
            nvtx_injection: unsafe extern "C" fn(*const c_void) -> c_int,
            // Declared last: the library outlives every copied function pointer.
            _library: Library,
        }

        impl Cupti {
            fn resolve(library: Library) -> Result<Self> {
                // SAFETY: every signature is the C prototype of the named
                // entry point in the CUPTI 13 headers.
                unsafe {
                    Ok(Self {
                        $($field: symbol(&library, $symbol)?,)*
                        nvtx_injection: symbol(&library, "InitializeInjectionNvtx2")?,
                        _library: library,
                    })
                }
            }
        }
    };
}

cupti_table! {
    api {
        subscribe = "cuptiSubscribe": fn(*mut *mut c_void, Callback, *mut c_void);
        unsubscribe = "cuptiUnsubscribe": fn(*mut c_void);
        enable_callback = "cuptiEnableCallback": fn(u32, *mut c_void, u32, u32);
        register_buffers = "cuptiActivityRegisterCallbacks": fn(BufferRequested, BufferCompleted);
        activity_enable = "cuptiActivityEnable": fn(u32);
        activity_disable = "cuptiActivityDisable": fn(u32);
        flush_all = "cuptiActivityFlushAll": fn(u32);
        next_record = "cuptiActivityGetNextRecord": fn(*mut u8, usize, *mut *mut u8);
        stream_id = "cuptiGetStreamIdEx": fn(*mut c_void, *mut c_void, u8, *mut u32);
        context_id = "cuptiGetContextId": fn(*mut c_void, *mut u32);
        dropped_records = "cuptiActivityGetNumDroppedRecords": fn(*mut c_void, u32, *mut usize);
        version = "cuptiGetVersion": fn(*mut u32);
    }
}

// SAFETY: the table holds function pointers into a library that is never
// unloaded while the table lives; CUPTI's entry points are thread-safe.
unsafe impl Send for Cupti {}
// SAFETY: as above.
unsafe impl Sync for Cupti {}

impl Cupti {
    fn version(&self) -> Result<u32> {
        let mut version = 0;
        // SAFETY: CUPTI writes one `u32` version value to the local `version`.
        check(unsafe { (self.version)(&mut version) }, "cuptiGetVersion")?;
        Ok(version)
    }

    /// Registers `callback` as the process's CUPTI subscriber and returns its opaque handle.
    ///
    /// # Safety
    /// `callback` must conform to CUPTI's callback prototype and never unwind across FFI.
    pub(crate) unsafe fn subscribe(&self, callback: Callback) -> Result<NonNull<c_void>> {
        let mut handle = std::ptr::null_mut();
        check(
            // SAFETY: caller upholds `callback` FFI invariants; CUPTI writes `handle`.
            unsafe { (self.subscribe)(&mut handle, callback, std::ptr::null_mut()) },
            "cuptiSubscribe",
        )?;
        NonNull::new(handle).ok_or_else(|| Error::invalid("cuptiSubscribe returned a null handle"))
    }

    /// Releases a live `subscriber` handle obtained from [`Self::subscribe`].
    ///
    /// # Safety
    /// `subscriber` must be a live handle returned by [`Self::subscribe`] and unsubscribed once.
    pub(crate) unsafe fn unsubscribe(&self, subscriber: NonNull<c_void>) {
        // SAFETY: forwarded from caller.
        let _ = unsafe { (self.unsubscribe)(subscriber.as_ptr()) };
    }

    /// Enables or disables callback `cbid` in `domain` on `subscriber`.
    ///
    /// # Safety
    /// `subscriber` must be a live handle returned by [`Self::subscribe`].
    pub(crate) unsafe fn set_callback_enabled(
        &self,
        subscriber: NonNull<c_void>,
        enable: bool,
        domain: sys::CUpti_CallbackDomain,
        cbid: u32,
    ) -> Result<()> {
        check(
            // SAFETY: caller guarantees `subscriber` is live.
            unsafe { (self.enable_callback)(u32::from(enable), subscriber.as_ptr(), domain, cbid) },
            "cuptiEnableCallback",
        )
    }

    /// Registers CUPTI's activity buffer request/completion callbacks.
    ///
    /// # Safety
    /// Both callbacks must conform to CUPTI's prototypes and never unwind across FFI.
    pub(crate) unsafe fn register_buffer_callbacks(
        &self,
        requested: BufferRequested,
        completed: BufferCompleted,
    ) -> Result<()> {
        check(
            // SAFETY: forwarded from caller.
            unsafe { (self.register_buffers)(requested, completed) },
            "cuptiActivityRegisterCallbacks",
        )
    }

    pub(crate) fn enable_activity_kind(&self, kind: u32) -> Result<()> {
        check(
            // SAFETY: `kind` is passed by value to CUPTI's thread-safe activity registry.
            unsafe { (self.activity_enable)(kind) },
            "cuptiActivityEnable",
        )
    }

    pub(crate) fn disable_activity_kind(&self, kind: u32) {
        // SAFETY: disabling an activity kind is idempotent and thread-safe.
        let _ = unsafe { (self.activity_disable)(kind) };
    }

    pub(crate) fn flush_all(&self, forced: bool) {
        let flags = if forced {
            sys::CUPTI_ACTIVITY_FLAG_FLUSH_FORCED
        } else {
            0
        };
        // SAFETY: buffer callbacks stay registered for the process's life.
        let _ = unsafe { (self.flush_all)(flags) };
    }

    /// Advances `cursor` to the next CUPTI activity record inside `buffer`.
    ///
    /// Returns `true` when `cursor` now points to a valid non-null activity record inside
    /// `buffer`, and `false` when no records remain.
    ///
    /// # Safety
    /// `buffer` must be the exact readable slice handed to `BufferCompleted`, and `cursor` must be
    /// null on the first call or the pointer written by the previous call for the same `buffer`.
    pub(crate) unsafe fn next_activity_record(
        &self,
        buffer: &mut [u8],
        cursor: &mut *mut u8,
    ) -> bool {
        // SAFETY: forwarded from caller; CUPTI walks within `[buffer.as_mut_ptr(), +buffer.len())`.
        let status = unsafe { (self.next_record)(buffer.as_mut_ptr(), buffer.len(), cursor) };
        status == sys::CUPTI_SUCCESS && !cursor.is_null()
    }

    /// Resolves `(cupti_context_id, cupti_stream_id)` for a live [`crate::Stream`].
    pub(crate) fn stream_ids(&self, stream: &crate::Stream) -> Result<(u32, u32)> {
        let (mut context, mut id) = (0, 0);
        // SAFETY: `stream` owns a live CUDA stream and retained primary context; CUPTI writes one
        // `u32` id into each local out-parameter.
        unsafe {
            check(
                (self.context_id)(stream.context(), &mut context),
                "cuptiGetContextId",
            )?;
            check(
                (self.stream_id)(stream.context(), stream.handle(), 0, &mut id),
                "cuptiGetStreamIdEx",
            )?;
        }
        Ok((context, id))
    }

    /// Queries how many activity records CUPTI dropped for `(context, stream)`.
    ///
    /// # Safety
    /// `context` must be the exact context handle passed by CUPTI to `BufferCompleted` (or null).
    pub(crate) unsafe fn dropped_records(&self, context: *mut c_void, stream: u32) -> Option<u64> {
        let mut dropped = 0;
        // SAFETY: caller forwards CUPTI's `(context, stream)` and CUPTI writes one `usize`.
        let status = unsafe { (self.dropped_records)(context, stream, &mut dropped) };
        (status == sys::CUPTI_SUCCESS).then_some(dropped as u64)
    }
}

static CUPTI: OnceLock<Result<Cupti>> = OnceLock::new();

/// The process's CUPTI table, loading the library and checking its version on
/// first use. A failed load is cached and returned to every caller.
pub(crate) fn cupti() -> Result<&'static Cupti> {
    CUPTI
        .get_or_init(|| {
            // SAFETY: loading libcupti runs only CUPTI's own initializers.
            let library = unsafe { Library::new(LIBCUPTI) }.map_err(|source| Error::Load {
                library: LIBCUPTI,
                source: Arc::new(source),
            })?;
            let cupti = Cupti::resolve(library)?;
            require_version(cupti.version()?)?;
            Ok(cupti)
        })
        .as_ref()
        .map_err(Clone::clone)
}

/// Keeps the process from loading CUPTI: every later use, the subscription ([`subscriber::subscribe`])
/// and NVTX's injection ([`initialize_nvtx_injection`]) alike, fails with
/// [`Error::Disabled`] and `libcupti` is never opened. Call it before anything in the process
/// could use CUPTI.
///
/// Idempotent across co-resident epoch slots: returns `true` when CUPTI is now kept unloaded
/// (including when an earlier slot in this process already disabled it), and `false` only when an
/// earlier use already loaded CUPTI or failed to load it, which a process cannot undo.
pub fn disable() -> bool {
    disable_in(&CUPTI)
}

fn disable_in(cell: &OnceLock<Result<Cupti>>) -> bool {
    matches!(
        cell.get_or_init(|| Err(Error::Disabled { library: LIBCUPTI })),
        Err(Error::Disabled { .. })
    )
}

/// Refuses a CUPTI whose `CUPTI_API_VERSION` lies outside the supported CUDA 13
/// ABI range [`MINIMUM_VERSION`]..=[`MAXIMUM_VERSION`].
fn require_version(version: u32) -> Result<()> {
    if (MINIMUM_VERSION..=MAXIMUM_VERSION).contains(&version) {
        return Ok(());
    }
    Err(Error::Version {
        library: LIBCUPTI,
        found: format!("CUPTI API version {version}"),
        required: format!("CUPTI API version {MINIMUM_VERSION}..={MAXIMUM_VERSION}"),
        package: CUPTI_PACKAGE,
    })
}

/// NVTX's static injection: the strong definition of the weak
/// `InitializeInjectionNvtx2_fnptr` that NVTX's loader, compiled into every
/// executable that emits NVTX ranges, declares. NVTX consults it at the
/// process's first NVTX call, after a library named in its environment, so a
/// profiler that injects its own (Nsight Systems) keeps the ranges; otherwise
/// they reach the CUPTI the process loads ([`initialize_nvtx_injection`]).
///
/// `#[used]` keeps the definition in every executable that links this crate,
/// though nothing names it: the loader's weak reference does not.
#[unsafe(export_name = "InitializeInjectionNvtx2_fnptr")]
#[used]
static INITIALIZE_INJECTION_NVTX2_FNPTR: unsafe extern "C" fn(*const c_void) -> c_int =
    initialize_nvtx_injection;

/// NVTX's injection entry (`InitializeInjectionNvtx2`) for the CUPTI this
/// process loads: NVTX calls it at the process's first NVTX call with its
/// export table, and from then on hands its marks and ranges to CUPTI, which
/// records them in the timeline's activity records.
///
/// This crate registers the entry with NVTX's static injection
/// (`InitializeInjectionNvtx2_fnptr`), which NVTX consults after a library
/// named in its environment, so a profiler that injects its own library keeps
/// the marks. Returns 0, NVTX's failure, when CUPTI is missing or refused;
/// NVTX then emits nothing.
///
/// # Safety
///
/// Called only by NVTX's loader, with the export table function it passes.
pub unsafe extern "C" fn initialize_nvtx_injection(get_export_table: *const c_void) -> c_int {
    match cupti() {
        // SAFETY: forwarded from NVTX's loader, which passes its export table.
        Ok(cupti) => unsafe { (cupti.nvtx_injection)(get_export_table) },
        Err(_) => 0,
    }
}

/// # Safety
/// `T` must be the function-pointer type of the named symbol's C prototype.
unsafe fn symbol<T: Copy>(loaded: &Library, name: &'static str) -> Result<T> {
    // SAFETY: forwarded from the caller; the table keeps the library alive.
    unsafe { loaded.get::<T>(name.as_bytes()) }
        .map(|symbol| *symbol)
        .map_err(|source| Error::Symbol {
            library: LIBCUPTI,
            symbol: name,
            source: Arc::new(source),
        })
}

pub(crate) fn check(code: CuptiResult, call: &'static str) -> Result<()> {
    if code == sys::CUPTI_SUCCESS {
        Ok(())
    } else {
        // `CUptiResult` is a C enum; the error carries the value CUPTI documents.
        Err(Error::Cupti {
            call,
            code: code as i32,
        })
    }
}

/// Driver calls as `(callback id, name)` pairs: each id is the generated
/// `CUPTI_DRIVER_TRACE_CBID_<name>` of the call's name, so a call the headers
/// do not declare fails to compile and the name a collector reports is the
/// call's own.
macro_rules! driver_calls {
    ($($call:ident),* $(,)?) => {
        &[$((
            pastey::paste!(crate::sys::cupti::[<CUPTI_DRIVER_TRACE_CBID_ $call>]),
            stringify!($call),
        )),*]
    };
}
pub(crate) use driver_calls;

#[cfg(test)]
pub(crate) mod tests {
    use std::sync::Mutex;

    /// CUPTI is process-wide: its device tests run one at a time.
    pub(crate) static SERIAL: Mutex<()> = Mutex::new(());

    /// A CUPTI outside `[MINIMUM_VERSION, MAXIMUM_VERSION]` — either older
    /// CUDA 13.0 releases that fault graph replays or incompatible future major
    /// ABI versions (`>= 140000`) — is refused by name with the package to
    /// install; releases within the CUDA 13 ABI range are accepted.
    #[test]
    fn a_cupti_outside_the_supported_version_range_is_refused() {
        assert!(super::require_version(super::MINIMUM_VERSION).is_ok());
        assert!(super::require_version(super::MAXIMUM_VERSION).is_ok());

        for bad in [130_000, super::MAXIMUM_VERSION + 1] {
            let error = super::require_version(bad)
                .expect_err("CUPTI outside supported ABI range must be refused");
            let text = error.to_string();
            assert!(
                matches!(
                    error,
                    crate::Error::Version {
                        library: super::LIBCUPTI,
                        ..
                    }
                ),
                "{text}"
            );
            assert!(
                text.contains(&bad.to_string()) && text.contains(super::CUPTI_PACKAGE),
                "{text}"
            );
        }
    }

    /// Repeated `disable` calls across co-resident epoch slots remain idempotent (`true`), while
    /// a cell already populated by a non-disabled load error still reports `false`.
    #[test]
    fn disable_is_idempotent_across_co_resident_slots() {
        let disabled_cell = super::OnceLock::new();
        assert!(super::disable_in(&disabled_cell));
        assert!(super::disable_in(&disabled_cell));

        let loaded_err_cell = super::OnceLock::new();
        let _ = loaded_err_cell.set(Err(crate::Error::Version {
            library: super::LIBCUPTI,
            found: "130000".into(),
            required: "130400..=139999".into(),
            package: super::CUPTI_PACKAGE,
        }));
        assert!(!super::disable_in(&loaded_err_cell));
    }
}
