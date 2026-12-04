//! NVML bindings (`libnvidia-ml.so.1`): per-process and device storage usage,
//! which processes a device lists, the host's devices, and each device's
//! kernel utilization samples and PCIe and NVLink traffic counters.
//!
//! NVML is a management library and creates no CUDA context, so a process
//! that holds no context, such as the Storage Server, queries it too. It ships
//! with the driver and is opened by its soname; a session refuses an NVML whose
//! CUDA driver version is older than the `cuda.h` the crate's bindings are
//! generated from.

use std::ffi::{CStr, CString, c_char, c_void};
use std::sync::{Arc, OnceLock};

use libloading::Library;

use crate::sys::nvml as sys;
use crate::{DeviceId, DeviceUuid, Error, Result};

const LIBNVML: &str = "libnvidia-ml.so.1";

/// What a refused NVML is told to install: NVML ships with the driver.
const NVML_PACKAGE: &str = "the NVIDIA driver of CUDA 13.0 or later";

type NvmlReturn = sys::nvmlReturn_t;
type NvmlDevice = *mut c_void;
type ProcessInfo = sys::nvmlProcessInfo_t;

/// `NVML_STRUCT_VERSION(Memory, 2)`: the struct size with the version in the
/// top byte, as `nvml.h` defines the macro over `sizeof(nvmlMemory_v2_t)` (a
/// macro over `sizeof` has no value bindgen can generate).
const NVML_MEMORY_V2: u32 = size_of::<sys::nvmlMemory_v2_t>() as u32 | (2 << 24);

/// `usedGpuMemory` when the driver cannot attribute storage to the process:
/// the header's `NVML_VALUE_NOT_AVAILABLE` (`-1`) as the unsigned field holds it.
const NVML_VALUE_NOT_AVAILABLE: u64 = sys::NVML_VALUE_NOT_AVAILABLE as u64;

/// The signature of NVML's `_v3` process queries.
type ProcessQuery = unsafe extern "C" fn(NvmlDevice, *mut u32, *mut ProcessInfo) -> NvmlReturn;

/// `nvmlFieldValue_t.scopeId` for the NVLink throughput fields: the sum over every link of the
/// device, as `nvml.h` documents `UINT_MAX` for them.
const ALL_LINKS: u32 = u32::MAX;

struct Api {
    init: unsafe extern "C" fn() -> NvmlReturn,
    shutdown: unsafe extern "C" fn() -> NvmlReturn,
    error_string: unsafe extern "C" fn(NvmlReturn) -> *const c_char,
    cuda_driver_version: unsafe extern "C" fn(*mut i32) -> NvmlReturn,
    device_by_uuid: unsafe extern "C" fn(*const c_char, *mut NvmlDevice) -> NvmlReturn,
    compute_processes: ProcessQuery,
    graphics_processes: ProcessQuery,
    memory_info: unsafe extern "C" fn(NvmlDevice, *mut sys::nvmlMemory_v2_t) -> NvmlReturn,
    device_count: unsafe extern "C" fn(*mut u32) -> NvmlReturn,
    device_by_index: unsafe extern "C" fn(u32, *mut NvmlDevice) -> NvmlReturn,
    device_uuid: unsafe extern "C" fn(NvmlDevice, *mut c_char, u32) -> NvmlReturn,
    field_values: unsafe extern "C" fn(NvmlDevice, i32, *mut sys::nvmlFieldValue_t) -> NvmlReturn,
    samples: unsafe extern "C" fn(
        NvmlDevice,
        sys::nvmlSamplingType_t,
        u64,
        *mut sys::nvmlValueType_t,
        *mut u32,
        *mut sys::nvmlSample_t,
    ) -> NvmlReturn,
    // Declared last: the library outlives every copied function pointer.
    _library: Library,
}

fn api() -> Result<&'static Api> {
    static API: OnceLock<Result<Api>> = OnceLock::new();

    API.get_or_init(|| {
        // SAFETY: loading NVML runs only its own initializers.
        let library = unsafe { Library::new(LIBNVML) }.map_err(|source| Error::Load {
            library: LIBNVML,
            source: Arc::new(source),
        })?;
        // SAFETY: each signature matches the `nvml.h` prototype of the symbol.
        unsafe {
            Ok(Api {
                init: symbol(&library, "nvmlInit_v2")?,
                shutdown: symbol(&library, "nvmlShutdown")?,
                error_string: symbol(&library, "nvmlErrorString")?,
                cuda_driver_version: symbol(&library, "nvmlSystemGetCudaDriverVersion_v2")?,
                device_by_uuid: symbol(&library, "nvmlDeviceGetHandleByUUID")?,
                compute_processes: symbol(&library, "nvmlDeviceGetComputeRunningProcesses_v3")?,
                graphics_processes: symbol(&library, "nvmlDeviceGetGraphicsRunningProcesses_v3")?,
                memory_info: symbol(&library, "nvmlDeviceGetMemoryInfo_v2")?,
                device_count: symbol(&library, "nvmlDeviceGetCount_v2")?,
                device_by_index: symbol(&library, "nvmlDeviceGetHandleByIndex_v2")?,
                device_uuid: symbol(&library, "nvmlDeviceGetUUID")?,
                field_values: symbol(&library, "nvmlDeviceGetFieldValues")?,
                samples: symbol(&library, "nvmlDeviceGetSamples")?,
                _library: library,
            })
        }
    })
    .as_ref()
    .map_err(Clone::clone)
}

/// # Safety
/// `T` must be the function-pointer type of the symbol's C prototype.
unsafe fn symbol<T: Copy>(library: &Library, name: &'static str) -> Result<T> {
    // SAFETY: forwarded from the caller.
    unsafe { library.get::<T>(name.as_bytes()) }
        .map(|symbol| *symbol)
        .map_err(|source| Error::Symbol {
            library: LIBNVML,
            symbol: name,
            source: Arc::new(source),
        })
}

impl Api {
    fn check(&self, status: NvmlReturn, call: &'static str) -> Result<()> {
        if status == sys::NVML_SUCCESS {
            return Ok(());
        }
        // SAFETY: NVML returns a static, NUL-terminated description for every
        // code, owned by the never-unloaded library.
        let message = unsafe {
            let text = (self.error_string)(status);
            if text.is_null() {
                "unrecognized NVML return"
            } else {
                CStr::from_ptr(text)
                    .to_str()
                    .unwrap_or("non-UTF-8 NVML return")
            }
        };
        Err(Error::Nvml {
            call,
            // `nvmlReturn_t` is a C enum; the error carries the value NVML documents.
            code: status as i32,
            message,
        })
    }
}

/// Refuses an NVML whose CUDA driver version is older than the `cuda.h` the
/// crate's bindings are generated from. NVML ships with the driver, so the
/// version it reports is the driver's (a CUDA version code, as
/// `cuDriverGetVersion` states it).
fn require_version(version: i32) -> Result<()> {
    let required = crate::sys::cuda::CUDA_VERSION as i32;
    if version >= required {
        return Ok(());
    }
    Err(Error::Version {
        library: LIBNVML,
        found: crate::driver::cuda_release(version),
        required: crate::driver::cuda_release(required),
        package: NVML_PACKAGE,
    })
}

/// Device storage reported by NVML, in bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NvmlMemory {
    pub total: u64,
    /// Memory reserved by the driver and firmware.
    pub reserved: u64,
    pub free: u64,
    pub used: u64,
}

/// The traffic a device has moved since its counters started, in bytes, each counter `None`
/// where the device has none (NVML reports the field unsupported, as on a GPU without NVLink).
/// A counter may wrap, so two readings are compared by their wrapping difference.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Traffic {
    /// Bytes the device sent over PCIe (`NVML_FI_DEV_PCIE_COUNT_TX_BYTES`).
    pub pcie_tx: Option<u64>,
    /// Bytes the device received over PCIe (`NVML_FI_DEV_PCIE_COUNT_RX_BYTES`).
    pub pcie_rx: Option<u64>,
    /// Data bytes the device sent over all of its NVLink links
    /// (`NVML_FI_DEV_NVLINK_THROUGHPUT_DATA_TX`, which NVML counts in KiB).
    pub nvlink_tx: Option<u64>,
    /// Data bytes the device received over all of its NVLink links
    /// (`NVML_FI_DEV_NVLINK_THROUGHPUT_DATA_RX`, in KiB).
    pub nvlink_rx: Option<u64>,
}

/// An initialized NVML session (`nvmlInit` / `nvmlShutdown` on drop).
///
/// NVML is thread-safe, so the session is `Send + Sync`.
///
/// Devices are addressed by CUDA ordinal and matched to NVML through their
/// UUID, because NVML enumerates physical devices regardless of
/// `CUDA_VISIBLE_DEVICES`.
pub struct Nvml {
    api: &'static Api,
}

impl Nvml {
    /// Starts a session.
    ///
    /// # Errors
    ///
    /// [`Error::Load`] without the driver's NVML, and [`Error::Version`] when
    /// the CUDA driver version NVML reports is older than the `cuda.h` the
    /// crate's bindings are generated from.
    pub fn init() -> Result<Self> {
        let api = api()?;
        // SAFETY: nvmlInit takes no arguments and is reference counted.
        api.check(unsafe { (api.init)() }, "nvmlInit_v2")?;
        // The session exists from here on, so a refusal below shuts it down on the way out.
        let session = Self { api };

        let mut version = 0;
        api.check(
            // SAFETY: NVML writes one int to the local `version`.
            unsafe { (api.cuda_driver_version)(&mut version) },
            "nvmlSystemGetCudaDriverVersion_v2",
        )?;
        require_version(version)?;
        Ok(session)
    }

    fn device(&self, device: DeviceId) -> Result<NvmlDevice> {
        self.device_by_uuid(device.uuid()?)
    }

    /// The NVML handle of the physical device `uuid` names.
    fn device_by_uuid(&self, uuid: DeviceUuid) -> Result<NvmlDevice> {
        let uuid = CString::new(uuid.to_string())
            .map_err(|_| Error::invalid("device UUIDs contain no NUL byte"))?;
        let mut handle = std::ptr::null_mut();
        self.api.check(
            // SAFETY: the UUID is a NUL-terminated string that outlives the call;
            // NVML writes one handle to the local `handle`.
            unsafe { (self.api.device_by_uuid)(uuid.as_ptr(), &mut handle) },
            "nvmlDeviceGetHandleByUUID",
        )?;
        Ok(handle)
    }

    /// Device storage that NVML attributes to this process on `device`: every
    /// allocation of its context, including the allocator's graph and scratch
    /// pools, communicator buffers and loaded modules.
    ///
    /// Storage that this process creates and then re-imports from its exported
    /// descriptor stays off that account, because the creating handle is
    /// dropped; [`crate::Buffer::export`] is the half of it
    /// this crate provides.
    ///
    /// Fails with [`Error::ProcessNotFound`] when NVML lists no usage for this
    /// PID, as happens inside a PID namespace NVML does not report.
    pub fn process_storage(&self, device: DeviceId) -> Result<u64> {
        let handle = self.device(device)?;
        let processes = self.processes(self.api.compute_processes, handle)?;
        let pid = std::process::id();

        let usage: Vec<u64> = processes
            .iter()
            .filter(|process| process.pid == pid)
            .map(|process| process.usedGpuMemory)
            .collect();
        if usage.is_empty() || usage.contains(&NVML_VALUE_NOT_AVAILABLE) {
            return Err(Error::ProcessNotFound {
                pid,
                device: device.0,
            });
        }
        Ok(usage.iter().sum())
    }

    /// Whether the device `uuid` lists process `pid` as a compute or graphics
    /// process: whether the process still holds a context there.
    pub fn lists_process(&self, uuid: DeviceUuid, pid: u32) -> Result<bool> {
        let handle = self.device_by_uuid(uuid)?;
        for query in [self.api.compute_processes, self.api.graphics_processes] {
            if self
                .processes(query, handle)?
                .iter()
                .any(|process| process.pid == pid)
            {
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// The processes one of NVML's `_v3` queries lists for `handle`.
    fn processes(&self, query: ProcessQuery, handle: NvmlDevice) -> Result<Vec<ProcessInfo>> {
        let call = "nvmlDevice*RunningProcesses_v3";
        let mut processes = Vec::new();
        loop {
            // The process list can grow between the size query and the read;
            // NVML then reports INSUFFICIENT_SIZE with the new count.
            let mut count = processes.len() as u32;
            // SAFETY: the buffer holds `count` entries; NVML writes at most
            // that many and stores the number written (or needed) in count.
            let status = unsafe { query(handle, &mut count, processes.as_mut_ptr()) };
            if status == sys::NVML_ERROR_INSUFFICIENT_SIZE {
                processes.resize(count as usize + 4, ProcessInfo::default());
                continue;
            }
            self.api.check(status, call)?;
            processes.truncate(count as usize);
            return Ok(processes);
        }
    }

    /// Total, reserved, free and used storage of `device`.
    pub fn memory_info(&self, device: DeviceId) -> Result<NvmlMemory> {
        self.memory_info_of(self.device(device)?)
    }

    /// Total, reserved, free and used storage of the physical device `uuid` names, which this
    /// process need not see.
    pub fn storage_of(&self, uuid: DeviceUuid) -> Result<NvmlMemory> {
        self.memory_info_of(self.device_by_uuid(uuid)?)
    }

    /// Every GPU of the host, by UUID, in NVML's order: the physical devices, whatever
    /// `CUDA_VISIBLE_DEVICES` shows this process.
    pub fn devices(&self) -> Result<Vec<DeviceUuid>> {
        let mut count = 0;
        self.api.check(
            // SAFETY: NVML writes one unsigned int to the local `count`.
            unsafe { (self.api.device_count)(&mut count) },
            "nvmlDeviceGetCount_v2",
        )?;
        (0..count)
            .map(|index| {
                let mut handle = std::ptr::null_mut();
                self.api.check(
                    // SAFETY: NVML validates the index and writes one handle to `handle`.
                    unsafe { (self.api.device_by_index)(index, &mut handle) },
                    "nvmlDeviceGetHandleByIndex_v2",
                )?;
                let mut text = [0 as c_char; sys::NVML_DEVICE_UUID_V2_BUFFER_SIZE as usize];
                self.api.check(
                    // SAFETY: the buffer holds the length passed; NVML writes a NUL-terminated
                    // identifier no longer than `NVML_DEVICE_UUID_V2_BUFFER_SIZE`.
                    unsafe { (self.api.device_uuid)(handle, text.as_mut_ptr(), text.len() as u32) },
                    "nvmlDeviceGetUUID",
                )?;
                // SAFETY: NVML NUL-terminated the identifier within the buffer.
                let text = unsafe { CStr::from_ptr(text.as_ptr()) };
                text.to_str()
                    .map_err(|_| Error::invalid("NVML stated a non-UTF-8 device UUID"))?
                    .parse()
            })
            .collect()
    }

    /// The PCIe and NVLink traffic counters of the physical device `uuid` names, read together
    /// (`nvmlDeviceGetFieldValues`).
    pub fn traffic(&self, uuid: DeviceUuid) -> Result<Traffic> {
        let handle = self.device_by_uuid(uuid)?;
        let field = |id: u32, scope: u32| sys::nvmlFieldValue_t {
            fieldId: id,
            scopeId: scope,
            ..Default::default()
        };
        let mut fields = [
            field(sys::NVML_FI_DEV_PCIE_COUNT_TX_BYTES, 0),
            field(sys::NVML_FI_DEV_PCIE_COUNT_RX_BYTES, 0),
            field(sys::NVML_FI_DEV_NVLINK_THROUGHPUT_DATA_TX, ALL_LINKS),
            field(sys::NVML_FI_DEV_NVLINK_THROUGHPUT_DATA_RX, ALL_LINKS),
        ];
        self.api.check(
            // SAFETY: the array holds the count passed, each entry naming its field; NVML fills
            // each entry's return code, type and value.
            unsafe { (self.api.field_values)(handle, fields.len() as i32, fields.as_mut_ptr()) },
            "nvmlDeviceGetFieldValues",
        )?;
        let [pcie_tx, pcie_rx, nvlink_tx, nvlink_rx] = fields.map(|value| self.counter(&value));
        let kib = |counter: Option<u64>| counter.map(|kib| kib.wrapping_mul(1024));
        Ok(Traffic {
            pcie_tx: pcie_tx?,
            pcie_rx: pcie_rx?,
            nvlink_tx: kib(nvlink_tx?),
            nvlink_rx: kib(nvlink_rx?),
        })
    }

    /// A counter's reading from its field value: `None` when the device has no such counter.
    fn counter(&self, value: &sys::nvmlFieldValue_t) -> Result<Option<u64>> {
        if value.nvmlReturn == sys::NVML_ERROR_NOT_SUPPORTED {
            return Ok(None);
        }
        self.api
            .check(value.nvmlReturn, "nvmlDeviceGetFieldValues")?;
        // SAFETY: NVML stated the union's member by `valueType` and returned it with success.
        let reading = unsafe {
            match value.valueType {
                sys::NVML_VALUE_TYPE_UNSIGNED_LONG_LONG => value.value.ullVal,
                // `unsigned long` is 64 bits on the LP64 hosts the crate runs on.
                sys::NVML_VALUE_TYPE_UNSIGNED_LONG => value.value.ulVal,
                sys::NVML_VALUE_TYPE_UNSIGNED_INT => u64::from(value.value.uiVal),
                sys::NVML_VALUE_TYPE_SIGNED_LONG_LONG => value.value.sllVal as u64,
                other => {
                    return Err(Error::invalid(format!(
                        "NVML stated field {} as a value of type {other}, which counts nothing",
                        value.fieldId
                    )));
                }
            }
        };
        Ok(Some(reading))
    }

    /// The highest kernel utilization, in percent of the sample's period, that NVML sampled on the
    /// physical device `uuid` names after `since` (`nvmlDeviceGetSamples`,
    /// `NVML_GPU_UTILIZATION_SAMPLES`); `None` while NVML holds no sample taken after it.
    pub fn utilization_since(
        &self,
        uuid: DeviceUuid,
        since: std::time::SystemTime,
    ) -> Result<Option<u32>> {
        let handle = self.device_by_uuid(uuid)?;
        // NVML's timestamps are the host's clock in microseconds since the epoch.
        let since = since
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |elapsed| {
                u64::try_from(elapsed.as_micros()).unwrap_or(u64::MAX)
            });
        let call = "nvmlDeviceGetSamples";
        let mut kind = sys::NVML_VALUE_TYPE_UNSIGNED_INT;
        let mut count = 0;
        // SAFETY: with no buffer NVML writes the number of samples it holds to `count`.
        let status = unsafe {
            (self.api.samples)(
                handle,
                sys::NVML_GPU_UTILIZATION_SAMPLES,
                since,
                &mut kind,
                &mut count,
                std::ptr::null_mut(),
            )
        };
        if status == sys::NVML_ERROR_NOT_FOUND {
            return Ok(None);
        }
        self.api.check(status, call)?;
        let mut samples = vec![sys::nvmlSample_t::default(); count as usize];
        // SAFETY: the buffer holds `count` samples; NVML writes at most that many and stores the
        // number written in `count`.
        let status = unsafe {
            (self.api.samples)(
                handle,
                sys::NVML_GPU_UTILIZATION_SAMPLES,
                since,
                &mut kind,
                &mut count,
                samples.as_mut_ptr(),
            )
        };
        if status == sys::NVML_ERROR_NOT_FOUND {
            return Ok(None);
        }
        self.api.check(status, call)?;
        samples.truncate(count as usize);
        Ok(samples
            .iter()
            .filter(|sample| sample.timeStamp > since)
            // SAFETY: NVML returns utilization samples as unsigned ints (`nvmlDeviceGetSamples`).
            .map(|sample| unsafe { sample.sampleValue.uiVal })
            .max())
    }

    /// Total, reserved, free and used storage of the device NVML names by `handle`.
    fn memory_info_of(&self, handle: NvmlDevice) -> Result<NvmlMemory> {
        let mut storage = sys::nvmlMemory_v2_t {
            version: NVML_MEMORY_V2,
            ..Default::default()
        };
        self.api.check(
            // SAFETY: NVML fills the local struct, whose version field names its
            // `nvmlMemory_v2_t` layout; `handle` came from NVML for this device.
            unsafe { (self.api.memory_info)(handle, &mut storage) },
            "nvmlDeviceGetMemoryInfo_v2",
        )?;
        Ok(NvmlMemory {
            total: storage.total,
            reserved: storage.reserved,
            free: storage.free,
            used: storage.used,
        })
    }
}

impl Drop for Nvml {
    fn drop(&mut self) {
        // SAFETY: balances the nvmlInit of this session.
        let _ = unsafe { (self.api.shutdown)() };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An NVML of a driver older than the bindings is refused by name with the
    /// package to install; the bindings' release and later ones are accepted.
    #[test]
    fn an_nvml_older_than_the_bindings_is_refused() {
        assert!(require_version(crate::sys::cuda::CUDA_VERSION as i32).is_ok());

        let error = require_version(12090).expect_err("CUDA 12.9 predates the bindings");
        let text = error.to_string();
        assert!(
            matches!(
                error,
                Error::Version {
                    library: LIBNVML,
                    ..
                }
            ),
            "{text}"
        );
        assert!(
            text.contains("CUDA 12.9") && text.contains(NVML_PACKAGE),
            "{text}"
        );
    }
}
