//! Device code loaded as a CUDA library with `cuLibraryLoadData`, backed by a per-device
//! content-addressed [`DeviceLibraryCache`] keyed by `sha256(image)` inside
//! [`crate::context::DeviceState`].
//!
//! Because `cuLibraryLoadData`, `cuLibraryUnload`, and `cuFuncSetAttribute` acquire global
//! `libcuda.so` module locks and synchronize contexts, caching loaded libraries, resolved
//! `CUfunction`/`CUkernel` handles, and configured shared-memory attributes by content digest
//! reduces repeated hot-switchover cubin loads and unloads to zero driver calls. Cached libraries
//! remain resident until [`crate::PrimaryContext::reset_all`] tears down contexts.

use std::collections::HashMap;
use std::ffi::{CString, c_void};
use std::sync::atomic::{AtomicI32, Ordering};
use std::sync::{Arc, Condvar, Mutex};

use super::launch::{FunctionAttribute, LaunchConfig, build_launch_attributes};
use crate::Background;
use crate::driver::{self, Handle};
use crate::sys::cuda as sys;
use crate::{Device, Error, Result, Stream, lock, reclaim};

/// Standard FIPS 180-4 SHA-256 over `data` (zero external dependencies so `platform` preserves
/// its minimal lockfile surface).
pub(crate) fn sha256(data: &[u8]) -> [u8; 32] {
    const K: [u32; 64] = [
        0x428a_2f98,
        0x7137_4491,
        0xb5c0_fbcf,
        0xe9b5_dba5,
        0x3956_c25b,
        0x59f1_11f1,
        0x923f_82a4,
        0xab1c_5ed5,
        0xd807_aa98,
        0x1283_5b01,
        0x2431_85be,
        0x550c_7dc3,
        0x72be_5d74,
        0x80de_b1fe,
        0x9bdc_06a7,
        0xc19b_f174,
        0xe49b_69c1,
        0xefbe_4786,
        0x0fc1_9dc6,
        0x240c_a1cc,
        0x2de9_2c6f,
        0x4a74_84aa,
        0x5cb0_a9dc,
        0x76f9_88da,
        0x983e_5152,
        0xa831_c66d,
        0xb003_27c8,
        0xbf59_7fc7,
        0xc6e0_0bf3,
        0xd5a7_9147,
        0x06ca_6351,
        0x1429_2967,
        0x27b7_0a85,
        0x2e1b_2138,
        0x4d2c_6dfc,
        0x5338_0d13,
        0x650a_7354,
        0x766a_0abb,
        0x81c2_c92e,
        0x9272_2c85,
        0xa2bf_e8a1,
        0xa81a_664b,
        0xc24b_8b70,
        0xc76c_51a3,
        0xd192_e819,
        0xd699_0624,
        0xf40e_3585,
        0x106a_a070,
        0x19a4_c116,
        0x1e37_6c08,
        0x2748_774c,
        0x34b0_bcb5,
        0x391c_0cb3,
        0x4ed8_aa4a,
        0x5b9c_ca4f,
        0x682e_6ff3,
        0x748f_82ee,
        0x78a5_636f,
        0x84c8_7814,
        0x8cc7_0208,
        0x90be_fffa,
        0xa450_6ceb,
        0xbef9_a3f7,
        0xc671_78f2,
    ];

    let mut state: [u32; 8] = [
        0x6a09_e667,
        0xbb67_ae85,
        0x3c6e_f372,
        0xa54f_f53a,
        0x510e_527f,
        0x9b05_688c,
        0x1f83_d9ab,
        0x5be0_cd19,
    ];

    let compress = |state: &mut [u32; 8], block: &[u8; 64]| {
        let mut w = [0_u32; 64];
        for (i, &chunk) in block.as_chunks::<4>().0.iter().enumerate() {
            w[i] = u32::from_be_bytes(chunk);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }

        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *state;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }

        state[0] = state[0].wrapping_add(a);
        state[1] = state[1].wrapping_add(b);
        state[2] = state[2].wrapping_add(c);
        state[3] = state[3].wrapping_add(d);
        state[4] = state[4].wrapping_add(e);
        state[5] = state[5].wrapping_add(f);
        state[6] = state[6].wrapping_add(g);
        state[7] = state[7].wrapping_add(h);
    };

    let (chunks, rem) = data.as_chunks::<64>();
    for block in chunks {
        compress(&mut state, block);
    }

    let mut tail = [0_u8; 64];
    tail[..rem.len()].copy_from_slice(rem);
    tail[rem.len()] = 0x80;
    if rem.len() >= 56 {
        compress(&mut state, &tail);
        tail = [0_u8; 64];
    }
    let bit_len = (data.len() as u64).wrapping_mul(8);
    tail[56..64].copy_from_slice(&bit_len.to_be_bytes());
    compress(&mut state, &tail);

    let mut out = [0_u8; 32];
    for (i, word) in state.iter().enumerate() {
        out[i * 4..(i + 1) * 4].copy_from_slice(&word.to_be_bytes());
    }
    out
}

/// Resolved kernel entry cached inside a [`LoadedLibrary`], tracking its configured dynamic
/// shared-memory watermark so repeated identical `set_attribute` requests skip CUDA driver calls.
struct CachedFunction {
    raw: Handle,
    kernel: Handle,
    max_dynamic_shared_memory: AtomicI32,
}

// SAFETY: `CUfunction` and `CUkernel` are immutable driver handles valid on every thread once
// resolved in their library's primary context.
unsafe impl Send for CachedFunction {}
// SAFETY: as above; `max_dynamic_shared_memory` uses atomic operations.
unsafe impl Sync for CachedFunction {}

/// Owning driver handle for a loaded `CUlibrary`, retained in [`DeviceLibraryCache`] for the
/// context's lifetime so identical cubins never trigger runtime `cuLibraryLoadData` or
/// `cuLibraryUnload`.
struct LoadedLibrary {
    raw: Handle,
    device: Device,
    functions: Mutex<HashMap<String, Arc<CachedFunction>>>,
}

// SAFETY: a library handle is an immutable driver object usable from any thread with its context.
unsafe impl Send for LoadedLibrary {}
// SAFETY: as for Send above; resolved functions live behind a `Mutex`.
unsafe impl Sync for LoadedLibrary {}

impl Drop for LoadedLibrary {
    fn drop(&mut self) {
        if reclaim::discarding() {
            return;
        }
        let (device, raw) = (self.device.clone(), self.raw as usize);
        reclaim::defer(move |background| {
            if reclaim::discarding() {
                return Ok(());
            }
            let driver = driver::driver()?;
            let _context = device.enter()?;
            let _plan = crate::driver_gate::enter_plan("cuLibraryUnload");
            let gate = crate::driver_gate::enter_driver_op(background, "cuLibraryUnload");
            driver.check(
                // SAFETY: the library is owned exclusively here and unloaded once on reset.
                unsafe { driver.library_unload(&gate, raw as Handle) },
                "cuLibraryUnload",
            )
        });
    }
}

/// Single-flight cache entry preventing two threads from loading the same `(DeviceId, sha256)`
/// image concurrently while allowing distinct digests or devices to proceed independently.
enum CacheSlot {
    Loading,
    Ready(Arc<LoadedLibrary>),
    Failed,
}

struct InFlight {
    state: Mutex<CacheSlot>,
    wake: Condvar,
}

impl InFlight {
    fn new() -> Self {
        Self {
            state: Mutex::new(CacheSlot::Loading),
            wake: Condvar::new(),
        }
    }
}

/// Per-device content-addressed CUDA library cache owned by [`crate::context::DeviceState`] and
/// cleared on [`crate::PrimaryContext::reset_all`].
pub(crate) struct DeviceLibraryCache {
    entries: Mutex<HashMap<[u8; 32], Arc<InFlight>>>,
}

impl DeviceLibraryCache {
    pub(crate) fn new() -> Self {
        Self {
            entries: Mutex::new(HashMap::new()),
        }
    }

    pub(crate) fn clear(&self) {
        let drained = std::mem::take(&mut *lock(&self.entries));
        drop(drained);
    }
}

/// A module of one device loaded as a library (`CUlibrary`).
///
/// Loading is content-addressed by `sha256(image)` on `device`: subsequent loads of an
/// identical cubin, fatbin, or PTX image on the same device return the already-resident handle
/// without invoking `cuLibraryLoadData`.
#[derive(Clone)]
pub struct Library {
    loaded: Arc<LoadedLibrary>,
}

impl Library {
    /// Loads `image` on `device`, reusing any already-loaded library with the identical content
    /// digest on `device`.
    ///
    /// # Errors
    ///
    /// Fails with the driver's status when `image` is empty or not a valid library for `device`.
    pub fn load(background: &Background, device: &Device, image: &[u8]) -> Result<Self> {
        if image.is_empty() {
            return Err(Error::invalid("a library image is empty"));
        }

        let library_cache = device.context().state().libraries();
        let digest = sha256(image);
        loop {
            let (slot, is_loader) = {
                let mut cache = lock(&library_cache.entries);
                if let Some(existing) = cache.get(&digest) {
                    (Arc::clone(existing), false)
                } else {
                    let slot = Arc::new(InFlight::new());
                    cache.insert(digest, Arc::clone(&slot));
                    (slot, true)
                }
            };

            if is_loader {
                match load_uncached(background, device, image) {
                    Ok(loaded) => {
                        let loaded = Arc::new(loaded);
                        let mut guard = lock(&slot.state);
                        *guard = CacheSlot::Ready(Arc::clone(&loaded));
                        slot.wake.notify_all();
                        return Ok(Self { loaded });
                    }
                    Err(err) => {
                        {
                            let mut cache = lock(&library_cache.entries);
                            if cache
                                .get(&digest)
                                .is_some_and(|cur| Arc::ptr_eq(cur, &slot))
                            {
                                cache.remove(&digest);
                            }
                        }
                        let mut guard = lock(&slot.state);
                        *guard = CacheSlot::Failed;
                        slot.wake.notify_all();
                        return Err(err);
                    }
                }
            }

            let mut guard = lock(&slot.state);
            loop {
                match &*guard {
                    CacheSlot::Loading => {
                        guard = slot
                            .wake
                            .wait(guard)
                            .unwrap_or_else(std::sync::PoisonError::into_inner);
                    }
                    CacheSlot::Ready(loaded) => {
                        return Ok(Self {
                            loaded: Arc::clone(loaded),
                        });
                    }
                    CacheSlot::Failed => break,
                }
            }
        }
    }

    /// The kernel named `name`, resolved in this device's primary context and cached on this
    /// loaded library.
    pub fn kernel(&self, name: &str) -> Result<Function> {
        if let Some(cached) = lock(&self.loaded.functions).get(name).cloned() {
            return Ok(Function::new(
                cached,
                self.loaded.device.clone(),
                Arc::clone(&self.loaded),
            ));
        }

        let c_name =
            CString::new(name).map_err(|error| Error::invalid(format!("kernel name: {error}")))?;
        let driver = driver::driver()?;
        let _context = self.loaded.device.enter()?;
        let mut kernel: Handle = std::ptr::null_mut();
        let mut function: Handle = std::ptr::null_mut();
        driver.check(
            // SAFETY: the library is loaded; the driver writes the kernel handle into `kernel`.
            unsafe { (driver.library_get_kernel)(&mut kernel, self.loaded.raw, c_name.as_ptr()) },
            "cuLibraryGetKernel",
        )?;
        driver.check(
            // SAFETY: the kernel belongs to the library; the current context is the device's.
            unsafe { (driver.kernel_get_function)(&mut function, kernel) },
            "cuKernelGetFunction",
        )?;

        let cached = {
            let mut table = lock(&self.loaded.functions);
            Arc::clone(table.entry(name.to_owned()).or_insert_with(|| {
                Arc::new(CachedFunction {
                    raw: function,
                    kernel,
                    max_dynamic_shared_memory: AtomicI32::new(-1),
                })
            }))
        };
        Ok(Function::new(
            cached,
            self.loaded.device.clone(),
            Arc::clone(&self.loaded),
        ))
    }
}

fn load_uncached(background: &Background, device: &Device, image: &[u8]) -> Result<LoadedLibrary> {
    // PTX text reaches the driver as a C string; a binary image's size comes from its ELF headers,
    // and the appended NUL lies outside them.
    let mut code = Vec::with_capacity(image.len() + 1);
    code.extend_from_slice(image);
    code.push(0);

    let driver = driver::driver()?;
    let mut raw = std::ptr::null_mut();
    {
        let _context = device.enter()?;
        let _plan = crate::driver_gate::enter_plan("cuLibraryLoadData");
        let _gate = crate::driver_gate::enter_driver_op(background, "cuLibraryLoadData");
        driver.check(
            // SAFETY: `code` is live and NUL-terminated; the driver writes the library handle.
            unsafe { driver.library_load_data(&mut raw, code.as_ptr().cast()) },
            "cuLibraryLoadData",
        )?;
    }

    Ok(LoadedLibrary {
        raw,
        device: device.clone(),
        functions: Mutex::new(HashMap::new()),
    })
}

/// A kernel of a loaded [`Library`], resolved in its device's primary context.
#[derive(Clone)]
pub struct Function {
    cached: Arc<CachedFunction>,
    device: Device,
    // Keeps the owning `CUlibrary` loaded for the lifetime of this handle.
    _library: Arc<LoadedLibrary>,
}

// SAFETY: a function handle is a driver object valid in every thread.
unsafe impl Send for Function {}
// SAFETY: as for Send above; shared references only pass immutable handles to driver calls.
unsafe impl Sync for Function {}

impl Function {
    fn new(cached: Arc<CachedFunction>, device: Device, library: Arc<LoadedLibrary>) -> Self {
        Self {
            cached,
            device,
            _library: library,
        }
    }

    pub(crate) fn raw(&self) -> Handle {
        self.cached.raw
    }

    /// Queries the maximum active thread blocks per multiprocessor for this kernel at `block_size`
    /// threads and `dynamic_shared_memory` bytes (`cuOccupancyMaxActiveBlocksPerMultiprocessor`).
    pub fn max_active_blocks_per_multiprocessor(
        &self,
        block_size: u32,
        dynamic_shared_memory: usize,
    ) -> Result<u32> {
        let block_size = i32::try_from(block_size)
            .map_err(|_| Error::invalid("occupancy block size exceeds i32"))?;
        let driver = driver::driver()?;
        let _context = self.device.enter()?;
        let mut blocks = 0_i32;
        driver.check(
            // SAFETY: `self.cached.raw` is a live `CUfunction` in the current primary context.
            unsafe {
                (driver.occupancy_max_active_blocks_per_multiprocessor)(
                    &mut blocks,
                    self.cached.raw,
                    block_size,
                    dynamic_shared_memory,
                )
            },
            "cuOccupancyMaxActiveBlocksPerMultiprocessor",
        )?;
        Ok(u32::try_from(blocks).unwrap_or(0))
    }

    /// Launches the kernel on `stream` with `config` and `parameters`.
    ///
    /// # Safety
    ///
    /// - `parameters` must contain valid, non-null pointers to properly aligned values matching
    ///   the kernel's parameter list in count, order, and type.
    /// - Every pointer in `parameters` must remain valid for the duration of this call.
    /// - All device and host storage addressed by the kernel must outlive every execution of the
    ///   launch, including every replay of a CUDA graph that captured it.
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
            self.cached.kernel
        } else {
            self.cached.raw
        };
        driver.check(
            // SAFETY: forwarded from the caller; the attribute and parameter arrays outlive the
            // call, the retained library keeps `entry` alive, and the stream is live.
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

    /// Sets one of the function's attributes, such as the largest dynamic shared-memory size it
    /// may be launched with.
    ///
    /// Repeated calls setting `MaxDynamicSharedMemory` to a value already covered by the cached
    /// watermark return immediately with zero CUDA driver calls.
    pub fn set_attribute(
        &self,
        background: &Background,
        attribute: FunctionAttribute,
        value: i32,
    ) -> Result<()> {
        if matches!(attribute, FunctionAttribute::MaxDynamicSharedMemory)
            && self
                .cached
                .max_dynamic_shared_memory
                .load(Ordering::Acquire)
                >= value
        {
            return Ok(());
        }

        let driver = driver::driver()?;
        let _context = self.device.enter()?;
        let _plan = crate::driver_gate::enter_plan("cuFuncSetAttribute");
        let _gate = crate::driver_gate::enter_driver_op(background, "cuFuncSetAttribute");
        driver.check(
            // SAFETY: the function is live while its library is; `value` is passed by value.
            unsafe {
                (driver.func_set_attribute)(
                    self.cached.raw,
                    attribute as sys::CUfunction_attribute,
                    value,
                )
            },
            "cuFuncSetAttribute",
        )?;
        if matches!(attribute, FunctionAttribute::MaxDynamicSharedMemory) {
            self.cached
                .max_dynamic_shared_memory
                .fetch_max(value, Ordering::AcqRel);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::sha256;

    fn hex(bytes: &[u8; 32]) -> String {
        bytes.iter().map(|b| format!("{b:02x}")).collect()
    }

    #[test]
    fn sha256_matches_nist_test_vectors() {
        assert_eq!(
            hex(&sha256(b"")),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            hex(&sha256(b"abc")),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(
            hex(&sha256(
                b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"
            )),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
        // Verify two-block padding path (>= 56 bytes remainder).
        let fifty_six = [b'a'; 56];
        assert_eq!(
            hex(&sha256(&fifty_six)),
            "b35439a4ac6f0948b6d6f9e3c6af0f5f590ce20f1bde7090ef7970686ec6738a"
        );
    }
}
