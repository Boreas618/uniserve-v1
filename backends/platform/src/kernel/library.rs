//! Device code loaded as a CUDA library with `cuLibraryLoadData`: cubin,
//! fatbin or PTX images, and the kernels resolved from them.
//!
//! A [`Library`] is a loaded kernel module: a compiled kernel
//! package for one descriptor, loaded on its device. Its kernels are
//! resolved with `cuLibraryGetKernel` and `cuKernelGetFunction`. Each
//! [`Function`] retains a shared reference to the loaded library, so
//! `cuLibraryUnload` runs only when the [`Library`] and every [`Function`]
//! resolved from it have been dropped; a captured graph that calls its
//! kernels must still be rebound or destroyed first, because CUDA does not define a captured kernel's behaviour once its
//! library is unloaded.

use std::ffi::{CString, c_void};
use std::sync::{Arc, Mutex, MutexGuard};

use super::launch::{FunctionAttribute, LaunchConfig, build_launch_attributes};
use crate::driver::{self, Handle};
use crate::driver_gate::{DriverOpGuard, PlanGuard};
use crate::sys::cuda as sys;
use crate::{Device, DeviceGuard, Error, Result, Stream, lock, reclaim};

/// Process-wide serializer for heavy CUDA library module loads, unloads, and attribute mutations
/// (`cuLibraryLoadData`, `cuLibraryUnload`, `cuFuncSetAttribute`).
///
/// Lock order is strictly acyclic:
/// `background_lane < LIBRARY_DRIVER_LOCK < capture_plan_gate < private::lock_device_window(device) < driver_gate < CUDA driver locks`.
///
/// Serializing outside `enter_plan` and `enter_driver_op` prevents multiple rank threads and
/// `cuda-reclaim` from entering `driver_gate` simultaneously and piling up inside the global CUDA
/// driver module lock (which previously caused ~80 ms `cuLibraryLoadData` / `cuLibraryUnload`
/// stalls blocking foreground `worker.execute`), while dropping `_gate` and `_plan` BEFORE
/// `_serial` ensures waiting foreground collectives and stream captures wake first.
/// `LoadedLibrary::drop` never acquires `background_lane` so reclaim cannot deadlock against
/// allocation paths.
static LIBRARY_DRIVER_LOCK: Mutex<()> = Mutex::new(());

/// RAII guard for one serialized library driver operation.
///
/// Field drop order is load-bearing: `_gate` drops first (waking foreground `collective_submit`),
/// then `_plan` (waking waiting `enter_capture`), then `_context`, and finally `_serial`
/// (releasing the next queued library load/unload).
struct LibraryDriverOp {
    _gate: DriverOpGuard,
    _plan: PlanGuard,
    _context: DeviceGuard,
    _serial: MutexGuard<'static, ()>,
}

impl LibraryDriverOp {
    #[track_caller]
    fn enter(device: &Device, tag: &'static str) -> Result<Self> {
        let budget = crate::driver_gate::HeavyDeferBudget::new();
        loop {
            budget.wait_idle();
            let serial = lock(&LIBRARY_DRIVER_LOCK);
            let context = device.enter()?;
            let plan = crate::driver_gate::enter_plan(tag);
            if let Some(gate) = crate::driver_gate::try_enter_driver_op_unless_heavy(tag, &budget) {
                return Ok(Self {
                    _gate: gate,
                    _plan: plan,
                    _context: context,
                    _serial: serial,
                });
            }
            // A heavy GPU step started on some device while we waited on `LIBRARY_DRIVER_LOCK`,
            // `capture_plan_gate`, or Side A; drop all locks in reverse order before parking so
            // foreground captures and collectives are never blocked.
            drop(plan);
            drop(context);
            drop(serial);
        }
    }
}

/// Owning driver handle for a loaded `CUlibrary`, shared between a [`Library`]
/// and every [`Function`] resolved from it so `CUfunction` handles never
/// dangle after the [`Library`] wrapper drops.
struct LoadedLibrary {
    raw: Handle,
    device: Device,
}

// SAFETY: a library handle is an immutable driver object usable from any
// thread with its context; the retained context is thread-safe.
unsafe impl Send for LoadedLibrary {}
// SAFETY: as for Send above; shared references only pass the immutable handle
// to driver calls.
unsafe impl Sync for LoadedLibrary {}

impl Drop for LoadedLibrary {
    fn drop(&mut self) {
        if reclaim::discarding() {
            return;
        }
        let (device, raw) = (self.device.clone(), self.raw as usize);
        // The release never blocks the dropping thread (see `reclaim`), and
        // the owner guarantees no executable graph still calls these kernels.
        reclaim::defer(move || {
            if reclaim::discarding() {
                return Ok(());
            }
            // Defer `cuLibraryUnload` (which implicitly syncs in-flight GPU work across contexts
            // inside `libcuda.so`) outside `LIBRARY_DRIVER_LOCK`, `capture_plan_gate`, and
            // `driver_gate` while any heavy GPU step is executing in this process.
            crate::driver_gate::wait_heavy_step_idle(device.id());
            if reclaim::discarding() {
                return Ok(());
            }
            let driver = driver::driver()?;
            let result = {
                let _op = LibraryDriverOp::enter(&device, "cuLibraryUnload")?;
                driver.check(
                    // SAFETY: the library is owned and unloaded once.
                    unsafe { driver.library_unload(raw as Handle) },
                    "cuLibraryUnload",
                )
            };
            // Yield after releasing `driver_gate`, `capture_plan_gate`, and `LIBRARY_DRIVER_LOCK`
            // so bursts of retiring epoch libraries interleave cleanly with live serving.
            std::thread::yield_now();
            result
        });
    }
}

/// A module of one device loaded as a library (`CUlibrary`).
///
/// The image may be a cubin, a fatbin, or PTX text: the driver tells the forms
/// apart, reading an ELF image by its own headers and compiling PTX for the
/// device. Loading retains the device's primary context, which every kernel
/// of the library is resolved in.
pub struct Library {
    loaded: Arc<LoadedLibrary>,
}

impl Library {
    /// Loads `image` on `device`.
    ///
    /// # Errors
    ///
    /// Fails with the driver's status when the image is not a valid library
    /// for the device — an empty image, another architecture's cubin, or PTX
    /// the driver cannot compile.
    pub fn load(device: &Device, image: &[u8]) -> Result<Self> {
        if image.is_empty() {
            return Err(Error::invalid("a library image is empty"));
        }

        // PTX text reaches the driver as a C string; a binary image's size
        // comes from its ELF headers, and the appended NUL lies outside them.
        let mut code = Vec::with_capacity(image.len() + 1);
        code.extend_from_slice(image);
        code.push(0);

        let driver = driver::driver()?;
        let mut raw = std::ptr::null_mut();
        {
            let _op = LibraryDriverOp::enter(device, "cuLibraryLoadData")?;
            driver.check(
                // SAFETY: the image is live for the call and NUL-terminated; the driver writes the
                // library handle to the local `raw`.
                unsafe { driver.library_load_data(&mut raw, code.as_ptr().cast()) },
                "cuLibraryLoadData",
            )?;
        }
        // Cooperatively yield after releasing `driver_gate`, `capture_plan_gate`, and
        // `LIBRARY_DRIVER_LOCK` so multi-module candidate loads interleave cleanly with serving.
        std::thread::yield_now();

        Ok(Self {
            loaded: Arc::new(LoadedLibrary {
                raw,
                device: device.clone(),
            }),
        })
    }

    /// The kernel named `name`, resolved in this device's primary context.
    ///
    /// The returned [`Function`] retains a reference to the loaded library, so
    /// it remains valid even if this [`Library`] handle is dropped first.
    pub fn kernel(&self, name: &str) -> Result<Function> {
        let name =
            CString::new(name).map_err(|error| Error::invalid(format!("kernel name: {error}")))?;
        let driver = driver::driver()?;
        let _context = self.loaded.device.enter()?;
        let mut kernel: Handle = std::ptr::null_mut();
        let mut function: Handle = std::ptr::null_mut();
        driver.check(
            // SAFETY: the library is loaded; the driver writes the kernel
            // handle to the local `kernel`.
            unsafe { (driver.library_get_kernel)(&mut kernel, self.loaded.raw, name.as_ptr()) },
            "cuLibraryGetKernel",
        )?;
        driver.check(
            // SAFETY: the kernel belongs to the library; the current context
            // is the library's device's, and the driver writes the function
            // handle to the local `function`.
            unsafe { (driver.kernel_get_function)(&mut function, kernel) },
            "cuKernelGetFunction",
        )?;
        Ok(Function::new(
            function,
            kernel,
            self.loaded.device.clone(),
            Arc::clone(&self.loaded),
        ))
    }
}

/// A kernel of a loaded [`Library`], resolved in its device's primary context.
///
/// The function retains a shared reference to the loaded library, so the
/// underlying `CUfunction` handle remains valid even if the [`Library`] it was
/// resolved from is dropped first. The handle is the same in every thread;
/// only the context it was resolved in matters.
#[derive(Clone)]
pub struct Function {
    /// Primary-context `CUfunction` handle (`cuKernelGetFunction`), used for primary-context
    /// launches, parameter/attribute queries, and CUDA graph kernel node rebinding.
    raw: Handle,
    /// Context-less `CUkernel` handle (`cuLibraryGetKernel`), passed to `cuLaunchKernelEx` when
    /// launching onto a CUDA Green Context stream so the driver resolves execution from the
    /// stream's Green Context partition without pushing it current on any host thread.
    kernel: Handle,
    device: Device,
    // Keeps the owning `CUlibrary` loaded for the lifetime of this handle.
    _library: Arc<LoadedLibrary>,
}

// SAFETY: a function handle is a driver object valid in every thread; the
// context and loaded library it retains are thread-safe.
unsafe impl Send for Function {}
// SAFETY: as for Send above; a shared reference only passes the immutable
// handle to driver calls.
unsafe impl Sync for Function {}

impl Function {
    fn new(raw: Handle, kernel: Handle, device: Device, library: Arc<LoadedLibrary>) -> Self {
        Self {
            raw,
            kernel,
            device,
            _library: library,
        }
    }

    pub(crate) fn raw(&self) -> Handle {
        self.raw
    }

    /// Launches the kernel on `stream` with `config` and `parameters`, which
    /// points at each kernel parameter's value in declaration order, and
    /// returns without waiting for the kernel. A launch on a capturing stream
    /// becomes a kernel node of the captured graph, carrying the same launch
    /// attributes.
    ///
    /// # Safety
    ///
    /// - `parameters` must contain valid, non-null pointers to properly aligned
    ///   values matching the kernel's parameter list in count, order, and type.
    /// - Every pointer in `parameters` must remain valid for the duration of
    ///   this call.
    /// - All device and host storage addressed by the kernel must outlive every
    ///   execution of the launch, including every replay of a CUDA graph that
    ///   captured it.
    pub unsafe fn launch_ex(
        &self,
        stream: &Stream,
        config: &LaunchConfig,
        parameters: &mut [*mut c_void],
    ) -> Result<()> {
        config.check()?;
        if stream.device() != self.device.id() {
            return Err(Error::invalid(format!(
                "the function belongs to {} but the stream to {}",
                self.device.id(),
                stream.device()
            )));
        }

        let driver = driver::driver()?;
        let _context = stream.enter()?;
        let (mut attributes, count) = build_launch_attributes(config);

        let config = sys::CUlaunchConfig {
            gridDimX: config.grid[0],
            gridDimY: config.grid[1],
            gridDimZ: config.grid[2],
            blockDimX: config.block[0],
            blockDimY: config.block[1],
            blockDimZ: config.block[2],
            sharedMemBytes: config.shared_memory,
            hStream: stream.handle().cast(),
            attrs: attributes.as_mut_ptr(),
            numAttrs: count as u32,
        };
        let entry = if stream.is_green_context() {
            self.kernel
        } else {
            self.raw
        };
        driver.check(
            // SAFETY: forwarded from the caller; the attribute array and the
            // parameter array outlive the call, the retained library keeps
            // `entry` (`CUfunction` or context-less `CUkernel`) alive, and the stream is live.
            unsafe {
                (driver.launch_kernel_ex)(
                    &config,
                    entry,
                    parameters.as_mut_ptr(),
                    std::ptr::null_mut(),
                )
            },
            "cuLaunchKernelEx",
        )
    }

    /// Sets one of the function's attributes, such as the largest dynamic
    /// shared-memory size it may be launched with.
    pub fn set_attribute(&self, attribute: FunctionAttribute, value: i32) -> Result<()> {
        let driver = driver::driver()?;
        let _op = LibraryDriverOp::enter(&self.device, "cuFuncSetAttribute")?;
        driver.check(
            // SAFETY: the function is live while its library is; the value is
            // passed by value.
            unsafe {
                (driver.func_set_attribute)(self.raw, attribute as sys::CUfunction_attribute, value)
            },
            "cuFuncSetAttribute",
        )
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use super::LIBRARY_DRIVER_LOCK;
    use crate::lock;

    #[test]
    fn library_driver_lock_order_matches_plan_and_driver_gate_without_convoy() {
        let active = Arc::new(AtomicUsize::new(0));
        let peak = Arc::new(AtomicUsize::new(0));
        let mut workers = Vec::new();
        for _ in 0..4 {
            let active = Arc::clone(&active);
            let peak = Arc::clone(&peak);
            workers.push(std::thread::spawn(move || {
                for _ in 0..40 {
                    let serial = lock(&LIBRARY_DRIVER_LOCK);
                    let plan = crate::driver_gate::enter_plan("cuLibraryLoadData");
                    let gate = crate::driver_gate::enter_driver_op("cuLibraryLoadData");
                    let now = active.fetch_add(1, Ordering::AcqRel) + 1;
                    peak.fetch_max(now, Ordering::AcqRel);
                    std::thread::yield_now();
                    active.fetch_sub(1, Ordering::AcqRel);
                    drop(gate);
                    drop(plan);
                    drop(serial);
                }
            }));
        }
        for w in workers {
            w.join().ok();
        }
        assert_eq!(peak.load(Ordering::Acquire), 1);

        // Acquiring inside `enter_background` obeys `background_lane < LIBRARY_DRIVER_LOCK <
        // capture_plan_gate < driver_gate`.
        let _bg = crate::driver_gate::enter_background("test_library_bg");
        let serial = lock(&LIBRARY_DRIVER_LOCK);
        let plan = crate::driver_gate::enter_plan("cuLibraryLoadData");
        let gate = crate::driver_gate::enter_driver_op("cuLibraryLoadData");
        drop(gate);
        drop(plan);
        drop(serial);
    }
}
