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
use std::sync::Arc;

use super::launch::{FunctionAttribute, LaunchConfig, build_launch_attributes};
use crate::driver::{self, Handle};
use crate::sys::cuda as sys;
use crate::{Device, Error, Result, Stream, reclaim};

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
            let driver = driver::driver()?;
            let _context = device.enter()?;
            let _plan_gate = crate::driver_gate::enter_plan("cuLibraryUnload");
            let _gate = crate::driver_gate::enter_driver_op("cuLibraryUnload");
            driver.check(
                // SAFETY: the library is owned and unloaded once.
                unsafe { driver.library_unload(raw as Handle) },
                "cuLibraryUnload",
            )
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
        let _context = device.enter()?;
        let _plan_gate = crate::driver_gate::enter_plan("cuLibraryLoadData");
        let _gate = crate::driver_gate::enter_driver_op("cuLibraryLoadData");
        let mut raw = std::ptr::null_mut();
        driver.check(
            // SAFETY: the image is live for the call and NUL-terminated; no
            // JIT or library options are given, and the driver writes the
            // library handle to the local `raw`.
            unsafe {
                driver.library_load_data(
                    &mut raw,
                    code.as_ptr().cast(),
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    0,
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    0,
                )
            },
            "cuLibraryLoadData",
        )?;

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

    /// The parameters of this kernel's signature, in declaration order, as the
    /// driver declares them (`cuFuncGetParamInfo`).
    ///
    /// [`Function::launch_ex`] takes one pointer per parameter, so a launch
    /// needs no more than the order it already has. This is for callers that
    /// must describe an entry point *outside* this process — a native
    /// package's manifest, a launch recorded for another process to replay —
    /// where copying a C declaration by hand is how a signature drifts from
    /// the code that loads it.
    ///
    /// The driver reports no count: it returns past the last parameter with
    /// `CUDA_ERROR_INVALID_VALUE`, which ends the traversal. A kernel with no
    /// parameters returns with an empty list.
    pub fn parameters(&self) -> Result<Vec<ParamInfo>> {
        let _context = self.device.enter()?;
        let mut parameters = Vec::new();
        while let Some(parameter) = param_at(self.raw, parameters.len())? {
            parameters.push(parameter);
        }
        Ok(parameters)
    }

    /// One parameter of the signature by index, and `None` past the last.
    pub fn parameter(&self, index: usize) -> Result<Option<ParamInfo>> {
        let _context = self.device.enter()?;
        param_at(self.raw, index)
    }

    /// Sets one of the function's attributes, such as the largest dynamic
    /// shared-memory size it may be launched with.
    pub fn set_attribute(&self, attribute: FunctionAttribute, value: i32) -> Result<()> {
        let driver = driver::driver()?;
        let _context = self.device.enter()?;
        let _plan_gate = crate::driver_gate::enter_plan("cuFuncSetAttribute");
        let _gate = crate::driver_gate::enter_driver_op("cuFuncSetAttribute");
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

/// One parameter of a kernel's signature, as the driver declares it.
///
/// `offset` is where the parameter's value sits in the packed layout a
/// captured kernel node stores, and `size` the bytes it occupies there. A
/// launcher that passes one pointer per parameter never needs the offset; a
/// caller that publishes a signature for another process to build parameters
/// from does.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ParamInfo {
    offset: usize,
    size: usize,
}

impl ParamInfo {
    /// The parameter's byte offset in the packed layout of a kernel node.
    pub const fn offset(&self) -> usize {
        self.offset
    }

    /// The bytes the parameter's value occupies.
    pub const fn size(&self) -> usize {
        self.size
    }
}

/// One parameter of `function`'s signature by index, or `None` past the last.
///
/// The caller is in the function's context: the driver returns a function
/// handle only there, and reports the end of the signature as
/// `CUDA_ERROR_INVALID_VALUE` rather than as a count.
fn param_at(function: Handle, index: usize) -> Result<Option<ParamInfo>> {
    let driver = driver::driver()?;
    let (mut offset, mut size) = (0usize, 0usize);
    // SAFETY: the function is live while its library is; the driver writes
    // the parameter's layout to the two locals.
    let status = unsafe { (driver.func_get_param_info)(function, index, &mut offset, &mut size) };
    if status == sys::CUDA_ERROR_INVALID_VALUE {
        return Ok(None);
    }
    driver.check(status, "cuFuncGetParamInfo")?;
    Ok(Some(ParamInfo { offset, size }))
}
