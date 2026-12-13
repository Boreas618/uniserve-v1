//! NVML bindings (`libnvidia-ml.so.1`): per-process and device storage usage,
//! which processes a device lists, the host's devices, and each device's
//! kernel utilization samples and PCIe and NVLink traffic counters.
//!
//! NVML is a management library and creates no CUDA context, so a process
//! that holds no context, such as the Storage Server, queries it too. It ships
//! with the driver and is opened by its soname; a session refuses an NVML whose
//! CUDA driver version is older than the `cuda.h` the crate's bindings are
//! generated from.
//!
//! A session touches only the GPUs it is asked about. `nvmlInit_v2` initializes no
//! GPU: NVML discovers and attaches each in the `nvmlDeviceGetHandleBy*` lookup that
//! names it. A session finds each GPU it is asked about by the PCI location the
//! driver states for its UUID in `/proc/driver/nvidia/gpus`
//! (`nvmlDeviceGetHandleByPciBusId_v2`, which attaches that GPU alone), not by
//! NVML's UUID lookup, which may attach every GPU it searches past. So a process
//! that asks about the GPUs it was given opens no other GPU's device file, and
//! one given none starts no session.
//!
//! The session does not start with `NVML_INIT_FLAG_NO_ATTACH`, which leaves the GPUs
//! unattached for the lookups as well: `nvmlDeviceGetHandleByPciBusId_v2` then answers
//! `NVML_ERROR_NOT_FOUND` for a GPU the driver lists.

use std::ffi::{CStr, CString, c_char, c_void};
use std::sync::{Arc, Mutex, OnceLock};

use libloading::Library;

use crate::sys::nvml as sys;
use crate::{DeviceId, DeviceUuid, Error, Result, lock};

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
    device_by_pci_bus_id: unsafe extern "C" fn(*const c_char, *mut NvmlDevice) -> NvmlReturn,
    compute_processes: ProcessQuery,
    graphics_processes: ProcessQuery,
    memory_info: unsafe extern "C" fn(NvmlDevice, *mut sys::nvmlMemory_v2_t) -> NvmlReturn,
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
                device_by_pci_bus_id: symbol(&library, "nvmlDeviceGetHandleByPciBusId_v2")?,
                compute_processes: symbol(&library, "nvmlDeviceGetComputeRunningProcesses_v3")?,
                graphics_processes: symbol(&library, "nvmlDeviceGetGraphicsRunningProcesses_v3")?,
                memory_info: symbol(&library, "nvmlDeviceGetMemoryInfo_v2")?,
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

/// One kernel utilization sample NVML took of a device (`nvmlDeviceGetSamples`,
/// `NVML_GPU_UTILIZATION_SAMPLES`). The sample covers its period: the time since the device's
/// previous sample, from 1/6 s to 1 s by product.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UtilizationSample {
    /// When NVML took the sample, on the host's clock: the end of its period.
    pub taken: std::time::SystemTime,
    /// The percent of the period during which a kernel ran on the device.
    pub percent: u32,
}

/// Recovery action NVML reports for a GPU (`NVML_FI_DEV_GET_GPU_RECOVERY_ACTION`,
/// `nvmlDeviceGpuRecoveryAction_t`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum GpuRecoveryAction {
    /// No hardware recovery is required; the GPU can serve workloads.
    #[default]
    None,
    /// A GPU reset is required before workloads can run on the device again.
    GpuReset,
    /// A full node reboot is required, or NVML reports the GPU lost off the bus.
    NodeReboot,
    /// Existing peer-to-peer memory traffic must drain before recovery.
    DrainP2p,
    /// Existing workloads must drain and the GPU must be reset.
    DrainAndReset,
    /// A future NVML recovery action code unrecognized by this build.
    Unknown(u64),
}

impl GpuRecoveryAction {
    /// Decodes the raw integer value returned for `NVML_FI_DEV_GET_GPU_RECOVERY_ACTION`.
    pub fn from_raw(raw: u64) -> Self {
        match raw {
            v if v == u64::from(sys::NVML_GPU_RECOVERY_ACTION_NONE) => Self::None,
            v if v == u64::from(sys::NVML_GPU_RECOVERY_ACTION_GPU_RESET) => Self::GpuReset,
            v if v == u64::from(sys::NVML_GPU_RECOVERY_ACTION_NODE_REBOOT) => Self::NodeReboot,
            v if v == u64::from(sys::NVML_GPU_RECOVERY_ACTION_DRAIN_P2P) => Self::DrainP2p,
            v if v == u64::from(sys::NVML_GPU_RECOVERY_ACTION_DRAIN_AND_RESET) => {
                Self::DrainAndReset
            }
            other => Self::Unknown(other),
        }
    }

    /// Whether the GPU cannot run new workloads until hardware recovery completes.
    pub const fn requires_recovery(self) -> bool {
        !matches!(self, Self::None)
    }

    /// Stable machine-readable name of this recovery action.
    pub const fn name(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::GpuReset => "gpu_reset",
            Self::NodeReboot => "node_reboot",
            Self::DrainP2p => "drain_p2p",
            Self::DrainAndReset => "drain_and_reset",
            Self::Unknown(_) => "unknown",
        }
    }
}

impl std::fmt::Display for GpuRecoveryAction {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::None => formatter.write_str("none"),
            Self::GpuReset => formatter.write_str("GPU reset required"),
            Self::NodeReboot => formatter.write_str("node reboot required"),
            Self::DrainP2p => formatter.write_str("drain P2P required"),
            Self::DrainAndReset => formatter.write_str("drain and GPU reset required"),
            Self::Unknown(code) => write!(formatter, "unknown NVML recovery action (code {code})"),
        }
    }
}

/// One physical NVIDIA GPU listed by the host kernel driver (`/proc/driver/nvidia/gpus`),
/// read without opening any device file or attaching any CUDA context.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HostDevice {
    /// NVIDIA device minor number (the physical node ordinal).
    pub ordinal: u32,
    /// PCI bus location directory name under `/proc/driver/nvidia/gpus` (e.g. `0008:01:00.0`),
    /// stable even when a fallen GPU (such as Xid 79) no longer reports a valid UUID.
    pub pci_bus_id: String,
    /// Physical GPU UUID reported by the driver, or `None` when the device reports a placeholder
    /// such as `GPU-????????-...` after falling off the bus.
    pub uuid: Option<DeviceUuid>,
}

/// Lists every physical GPU reported in [`DRIVER_GPUS`], sorted by device minor ordinal.
///
/// Reading procfs opens no `/dev/nvidia*` device file. Returns an empty vector when the driver
/// procfs directory is absent (for example on a host without NVIDIA GPUs).
pub fn host_devices() -> Result<Vec<HostDevice>> {
    host_devices_from(std::path::Path::new(DRIVER_GPUS))
}

/// Sorts and deduplicates NVML compute and graphics running process PIDs.
fn distinct_process_pids(pids: impl IntoIterator<Item = u32>) -> Vec<u32> {
    let mut distinct: Vec<u32> = pids.into_iter().collect();
    distinct.sort_unstable();
    distinct.dedup();
    distinct
}

/// Maps NVML return codes that directly indicate hardware recovery into [`GpuRecoveryAction`].
fn recovery_from_status(status: NvmlReturn) -> Option<GpuRecoveryAction> {
    match status {
        sys::NVML_ERROR_RESET_REQUIRED => Some(GpuRecoveryAction::GpuReset),
        sys::NVML_ERROR_GPU_IS_LOST => Some(GpuRecoveryAction::NodeReboot),
        _ => None,
    }
}

/// Where the driver lists the host's GPUs: a directory for each, named by its
/// PCI location, whose `information` states its UUID (`GPU UUID:`). Reading it
/// opens no device file.
const DRIVER_GPUS: &str = "/proc/driver/nvidia/gpus";

/// An initialized NVML session (`nvmlInit_v2` / `nvmlShutdown` on drop) that
/// attaches each GPU only when asked about it (module documentation).
///
/// NVML is thread-safe, so the session is `Send + Sync`.
///
/// Devices are addressed by CUDA ordinal or by UUID and matched to NVML through
/// their PCI location, because NVML enumerates physical devices regardless of
/// `CUDA_VISIBLE_DEVICES`.
pub struct Nvml {
    api: &'static Api,
    /// Each GPU of the host by UUID, with its PCI location, read from
    /// [`DRIVER_GPUS`]. Only successful scans are cached so transient I/O
    /// failures recover on the next lookup.
    locations: Mutex<Option<Vec<(DeviceUuid, CString)>>>,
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
        // No GPU is attached at the start: each is attached by the lookup that first names it
        // ([`Self::device_by_uuid`]).
        // SAFETY: nvmlInit_v2 takes no arguments and is reference counted.
        api.check(unsafe { (api.init)() }, "nvmlInit_v2")?;
        // The session exists from here on, so a refusal below shuts it down on the way out.
        let session = Self {
            api,
            locations: Mutex::new(None),
        };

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

    /// The NVML handle of the physical device `uuid` names, found by the PCI
    /// location the driver states for it, which attaches that device alone.
    fn device_by_uuid(&self, uuid: DeviceUuid) -> Result<NvmlDevice> {
        let location = {
            let cached = lock(&self.locations)
                .as_ref()
                .and_then(|list| list.iter().find(|(known, _)| *known == uuid))
                .map(|(_, loc)| loc.clone());
            match cached {
                Some(loc) => loc,
                None => {
                    let scanned = driver_locations()?;
                    let found = scanned
                        .iter()
                        .find(|(known, _)| *known == uuid)
                        .map(|(_, loc)| loc.clone());
                    *lock(&self.locations) = Some(scanned);
                    found.ok_or_else(|| {
                        Error::invalid(format!("the driver lists no GPU {uuid} in {DRIVER_GPUS}"))
                    })?
                }
            }
        };
        let mut handle = std::ptr::null_mut();
        self.api.check(
            // SAFETY: the location is a NUL-terminated string that outlives the call;
            // NVML writes one handle to the local `handle`.
            unsafe { (self.api.device_by_pci_bus_id)(location.as_ptr(), &mut handle) },
            "nvmlDeviceGetHandleByPciBusId_v2",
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
        resolve_process_usage(std::process::id(), device, &processes)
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

    /// Returns the sorted, deduplicated PIDs of all compute and graphics processes currently
    /// running on `device` (`nvmlDeviceGetComputeRunningProcesses_v3` and
    /// `nvmlDeviceGetGraphicsRunningProcesses_v3`).
    pub fn running_process_pids(&self, device: DeviceId) -> Result<Vec<u32>> {
        let handle = self.device(device)?;
        let compute = self.processes(self.api.compute_processes, handle)?;
        let graphics = self.processes(self.api.graphics_processes, handle)?;
        Ok(distinct_process_pids(
            compute
                .iter()
                .chain(graphics.iter())
                .map(|process| process.pid),
        ))
    }

    /// Returns the number of distinct compute or graphics processes currently occupying `device`.
    pub fn active_process_count(&self, device: DeviceId) -> Result<usize> {
        Ok(self.running_process_pids(device)?.len())
    }

    /// The processes one of NVML's `_v3` queries lists for `handle`.
    fn processes(&self, query: ProcessQuery, handle: NvmlDevice) -> Result<Vec<ProcessInfo>> {
        let call = "nvmlDevice*RunningProcesses_v3";
        let mut processes = Vec::new();
        loop {
            // The process list can grow between the size query and the read;
            // NVML then reports INSUFFICIENT_SIZE with the new required count.
            let prev_len = processes.len();
            let mut count = u32::try_from(prev_len).map_err(|_| Error::Nvml {
                call,
                code: sys::NVML_ERROR_INSUFFICIENT_SIZE as i32,
                message: "process list exceeded u32 capacity",
            })?;
            // SAFETY: the buffer holds `count` entries; NVML writes at most
            // that many and stores the number written (or needed) in count.
            let status = unsafe { query(handle, &mut count, processes.as_mut_ptr()) };
            if status == sys::NVML_ERROR_INSUFFICIENT_SIZE {
                let needed = count as usize;
                // Require strict growth against the previous capacity so a non-converging driver
                // report terminates immediately instead of looping.
                let next_len = needed
                    .saturating_add(needed / 4)
                    .max(needed.saturating_add(1));
                if needed == 0 || next_len <= prev_len {
                    self.api.check(status, call)?;
                }
                processes.resize(next_len, ProcessInfo::default());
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

    /// Live hardware recovery action reported by NVML for `uuid`
    /// (`NVML_FI_DEV_GET_GPU_RECOVERY_ACTION`).
    ///
    /// Attaches only `uuid` via its PCI bus ID. Returns [`GpuRecoveryAction::GpuReset`] when NVML
    /// reports `NVML_ERROR_RESET_REQUIRED`, [`GpuRecoveryAction::NodeReboot`] when NVML reports
    /// `NVML_ERROR_GPU_IS_LOST`, and [`GpuRecoveryAction::None`] when the field is unsupported by
    /// the device or driver.
    pub fn recovery_action(&self, uuid: DeviceUuid) -> Result<GpuRecoveryAction> {
        let handle = match self.device_by_uuid(uuid) {
            Ok(handle) => handle,
            Err(Error::Nvml { code, .. }) => {
                if let Some(action) = recovery_from_status(code as NvmlReturn) {
                    return Ok(action);
                }
                return Err(Error::Nvml {
                    call: "nvmlDeviceGetHandleByPciBusId_v2",
                    code,
                    message: "NVML failed while attaching GPU for recovery-action query",
                });
            }
            Err(error) => return Err(error),
        };
        self.query_recovery_action(handle)
    }

    /// Live hardware recovery action reported by NVML for `pci_bus_id`
    /// (`NVML_FI_DEV_GET_GPU_RECOVERY_ACTION`).
    ///
    /// Attaches only the addressed GPU directly via `nvmlDeviceGetHandleByPciBusId_v2`, so even a
    /// fallen GPU (for example Xid 79, whose procfs `GPU UUID:` becomes `GPU-????????-...`)
    /// resolves directly into `NVML_ERROR_GPU_IS_LOST` -> [`GpuRecoveryAction::NodeReboot`].
    pub fn recovery_action_by_pci(&self, pci_bus_id: &str) -> Result<GpuRecoveryAction> {
        let location = CString::new(pci_bus_id)
            .map_err(|_| Error::invalid("a PCI location contains no NUL byte"))?;
        let mut handle: NvmlDevice = std::ptr::null_mut();
        // SAFETY: `location` is a NUL-terminated PCI bus ID and `handle` is an out-pointer.
        let status = unsafe { (self.api.device_by_pci_bus_id)(location.as_ptr(), &mut handle) };
        if let Some(action) = recovery_from_status(status) {
            return Ok(action);
        }
        self.api.check(status, "nvmlDeviceGetHandleByPciBusId_v2")?;
        self.query_recovery_action(handle)
    }

    fn query_recovery_action(&self, handle: NvmlDevice) -> Result<GpuRecoveryAction> {
        let mut field = sys::nvmlFieldValue_t {
            fieldId: sys::NVML_FI_DEV_GET_GPU_RECOVERY_ACTION,
            scopeId: 0,
            ..Default::default()
        };
        // SAFETY: `field` is a single initialized `nvmlFieldValue_t` naming
        // `NVML_FI_DEV_GET_GPU_RECOVERY_ACTION`; NVML writes its status, type, and value.
        let status = unsafe { (self.api.field_values)(handle, 1, &mut field) };
        if let Some(action) = recovery_from_status(status) {
            return Ok(action);
        }
        if status == sys::NVML_ERROR_NOT_SUPPORTED {
            return Ok(GpuRecoveryAction::None);
        }
        self.api.check(status, "nvmlDeviceGetFieldValues")?;
        if let Some(action) = recovery_from_status(field.nvmlReturn) {
            return Ok(action);
        }
        match self.counter(&field)? {
            Some(raw) => Ok(GpuRecoveryAction::from_raw(raw)),
            None => Ok(GpuRecoveryAction::None),
        }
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
                sys::NVML_VALUE_TYPE_SIGNED_INT => value.value.siVal as u64,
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

    /// The kernel utilization samples NVML took of the physical device `uuid` names after `since`,
    /// oldest first (`nvmlDeviceGetSamples`, `NVML_GPU_UTILIZATION_SAMPLES`); none while NVML
    /// holds no sample taken after it. The first sample's period began at the device's previous
    /// sample, at or before `since`.
    pub fn utilization_samples(
        &self,
        uuid: DeviceUuid,
        since: std::time::SystemTime,
    ) -> Result<Vec<UtilizationSample>> {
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
            return Ok(Vec::new());
        }
        self.api.check(status, call)?;
        let mut samples = vec![sys::nvmlSample_t::default(); count as usize];
        loop {
            let prev_len = samples.len();
            count = u32::try_from(prev_len).map_err(|_| Error::Nvml {
                call,
                code: sys::NVML_ERROR_INSUFFICIENT_SIZE as i32,
                message: "utilization sample list exceeded u32 capacity",
            })?;
            // SAFETY: the buffer holds `count` samples; NVML writes at most that many and stores
            // the number written (or needed) in `count`.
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
                return Ok(Vec::new());
            }
            if status == sys::NVML_ERROR_INSUFFICIENT_SIZE {
                let needed = count as usize;
                let next_len = needed
                    .saturating_add(needed / 4)
                    .max(needed.saturating_add(1));
                if needed == 0 || next_len <= prev_len {
                    self.api.check(status, call)?;
                }
                samples.resize(next_len, sys::nvmlSample_t::default());
                continue;
            }
            self.api.check(status, call)?;
            samples.truncate(count as usize);
            break;
        }
        // nvml.h states no order of the samples the driver's buffer returns: they are put in the
        // order they were taken.
        samples.sort_by_key(|sample| sample.timeStamp);
        Ok(samples
            .iter()
            .filter(|sample| sample.timeStamp > since)
            .map(|sample| UtilizationSample {
                taken: std::time::UNIX_EPOCH + std::time::Duration::from_micros(sample.timeStamp),
                // SAFETY: NVML returns utilization samples as unsigned ints
                // (`nvmlDeviceGetSamples`).
                percent: unsafe { sample.sampleValue.uiVal },
            })
            .collect())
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

/// Each GPU the driver lists in [`DRIVER_GPUS`], by the UUID its `information`
/// states, with the PCI location its directory is named by.
fn driver_locations() -> Result<Vec<(DeviceUuid, CString)>> {
    driver_locations_from(std::path::Path::new(DRIVER_GPUS))
}

/// Scans `dir` (layout of [`DRIVER_GPUS`]) for every GPU with a valid UUID, skipping entries whose
/// UUID became an unparseable placeholder (such as `GPU-????????-...` after Xid 79) so one fallen
/// GPU never breaks UUID resolution for healthy sibling GPUs on the same host.
fn driver_locations_from(dir: &std::path::Path) -> Result<Vec<(DeviceUuid, CString)>> {
    let unreadable =
        |error: std::io::Error| Error::invalid(format!("reading {}: {error}", dir.display()));
    let mut locations = Vec::new();
    for entry in std::fs::read_dir(dir).map_err(unreadable)? {
        let entry = entry.map_err(unreadable)?;
        let info_path = entry.path().join("information");
        let information = match std::fs::read_to_string(&info_path) {
            Ok(text) => text,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => continue,
            Err(error) => return Err(unreadable(error)),
        };
        let Some(Ok(uuid)) = stated_uuid(&information) else {
            continue;
        };
        let location = CString::new(entry.file_name().as_encoded_bytes())
            .map_err(|_| Error::invalid("a PCI location contains no NUL byte"))?;
        locations.push((uuid, location));
    }
    Ok(locations)
}

/// Parses every GPU entry under `dir` (the layout of [`DRIVER_GPUS`]) into sorted
/// [`HostDevice`] records. Missing `dir` yields an empty vector. Entries whose UUID became a
/// placeholder (for example `GPU-????????-...` after Xid 79) are retained with `uuid: None` and
/// their PCI bus ID so callers can still query NVML recovery actions directly by PCI bus ID
/// without hiding healthy sibling GPUs.
fn host_devices_from(dir: &std::path::Path) -> Result<Vec<HostDevice>> {
    let entries = match std::fs::read_dir(dir) {
        Ok(entries) => entries,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(error) => {
            return Err(Error::invalid(format!(
                "reading {}: {error}",
                dir.display()
            )));
        }
    };
    let mut devices = Vec::new();
    for entry in entries {
        let entry = entry.map_err(|error| {
            Error::invalid(format!("reading entry in {}: {error}", dir.display()))
        })?;
        let info_path = entry.path().join("information");
        let information = match std::fs::read_to_string(&info_path) {
            Ok(text) => text,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => continue,
            Err(error) => {
                return Err(Error::invalid(format!(
                    "reading {}: {error}",
                    info_path.display()
                )));
            }
        };
        let Some(ordinal) = stated_minor(&information) else {
            continue;
        };
        let pci_bus_id = entry.file_name().to_string_lossy().into_owned();
        if pci_bus_id.is_empty() {
            continue;
        }
        let uuid = stated_uuid(&information).and_then(std::result::Result::ok);
        devices.push(HostDevice {
            ordinal,
            pci_bus_id,
            uuid,
        });
    }
    devices.sort_by_key(|device| device.ordinal);
    Ok(devices)
}

/// The UUID a GPU's `information` in [`DRIVER_GPUS`] states on its `GPU UUID:`
/// line; `None` without one.
fn stated_uuid(information: &str) -> Option<Result<DeviceUuid>> {
    information
        .lines()
        .find_map(|line| line.strip_prefix("GPU UUID:"))
        .map(|uuid| uuid.trim().parse())
}

/// The NVIDIA `Device Minor:` ordinal stated in a GPU's `information` file; `None` without one.
fn stated_minor(information: &str) -> Option<u32> {
    information
        .lines()
        .find_map(|line| line.strip_prefix("Device Minor:"))
        .and_then(|minor| minor.trim().parse().ok())
}

impl Drop for Nvml {
    fn drop(&mut self) {
        // SAFETY: balances the nvmlInit of this session.
        let _ = unsafe { (self.api.shutdown)() };
    }
}

/// Resolves this process's GPU memory usage from NVML running-process entries.
///
/// Returns [`Error::ProcessNotFound`] only when `pid` is genuinely absent from the device's
/// compute-process list; when `pid` is present with `NVML_VALUE_NOT_AVAILABLE`, returns an
/// explicit [`Error::Nvml`] so callers never mistake an unreadable driver counter for `0`.
fn resolve_process_usage(pid: u32, device: DeviceId, processes: &[ProcessInfo]) -> Result<u64> {
    let usage: Vec<u64> = processes
        .iter()
        .filter(|process| process.pid == pid)
        .map(|process| process.usedGpuMemory)
        .collect();
    if usage.is_empty() {
        return Err(Error::ProcessNotFound {
            pid,
            device: device.0,
        });
    }
    if usage.contains(&NVML_VALUE_NOT_AVAILABLE) {
        return Err(Error::Nvml {
            call: "nvmlDeviceGetComputeRunningProcesses_v3",
            code: sys::NVML_ERROR_NOT_SUPPORTED as i32,
            message: "NVML reported NVML_VALUE_NOT_AVAILABLE for process GPU memory",
        });
    }
    Ok(usage.iter().sum())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A GPU's UUID is read from the driver's `information` of it as the driver
    /// writes the file; a file without the line states none.
    #[test]
    fn the_driver_information_states_the_gpus_uuid() {
        let information = "Model: \t\t NVIDIA Test GPU\nIRQ:   \t\t 1100\n\
            GPU UUID: \t GPU-4cebf65e-0ce2-15af-e26a-a8ff4c9d205d\n\
            Bus Location: \t 0008:01:00.0\nDevice Minor: \t 0\n";
        let uuid = stated_uuid(information).unwrap().unwrap();
        assert_eq!(uuid.to_string(), "GPU-4cebf65e-0ce2-15af-e26a-a8ff4c9d205d");
        assert!(stated_uuid("Model: \t\t NVIDIA Test GPU\n").is_none());
    }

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

    #[test]
    fn recovery_action_decodes_nvml_codes_and_preserves_unknown() {
        let cases = [
            (0, GpuRecoveryAction::None, false, "none"),
            (1, GpuRecoveryAction::GpuReset, true, "gpu_reset"),
            (2, GpuRecoveryAction::NodeReboot, true, "node_reboot"),
            (3, GpuRecoveryAction::DrainP2p, true, "drain_p2p"),
            (4, GpuRecoveryAction::DrainAndReset, true, "drain_and_reset"),
            (99, GpuRecoveryAction::Unknown(99), true, "unknown"),
        ];
        for (raw, expected, needs_recovery, name) in cases {
            let decoded = GpuRecoveryAction::from_raw(raw);
            assert_eq!(decoded, expected);
            assert_eq!(decoded.requires_recovery(), needs_recovery);
            assert_eq!(decoded.name(), name);
            assert!(!decoded.to_string().is_empty());
        }
    }

    #[test]
    fn recovery_status_maps_reset_required_and_gpu_lost() {
        assert_eq!(
            recovery_from_status(sys::NVML_ERROR_RESET_REQUIRED),
            Some(GpuRecoveryAction::GpuReset)
        );
        assert_eq!(
            recovery_from_status(sys::NVML_ERROR_GPU_IS_LOST),
            Some(GpuRecoveryAction::NodeReboot)
        );
        assert_eq!(recovery_from_status(sys::NVML_SUCCESS), None);
        assert_eq!(recovery_from_status(sys::NVML_ERROR_NOT_SUPPORTED), None);
    }

    #[test]
    fn host_devices_from_reads_driver_information_sorted_by_minor() {
        let root =
            std::env::temp_dir().join(format!("hlse-nvml-host-devices-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let gpu1 = root.join("0008:02:00.0");
        let gpu0 = root.join("0008:01:00.0");
        std::fs::create_dir_all(&gpu1).unwrap();
        std::fs::create_dir_all(&gpu0).unwrap();
        std::fs::write(
            gpu1.join("information"),
            "Model: NVIDIA Test GPU\nGPU UUID: GPU-11111111-1111-1111-1111-111111111111\nDevice Minor: 1\n",
        )
        .unwrap();
        std::fs::write(
            gpu0.join("information"),
            "Model: NVIDIA Test GPU\nGPU UUID: GPU-00000000-0000-0000-0000-000000000000\nDevice Minor: 0\n",
        )
        .unwrap();

        let listed = host_devices_from(&root).unwrap();
        assert_eq!(listed.len(), 2);
        assert_eq!(listed[0].ordinal, 0);
        assert_eq!(listed[0].pci_bus_id, "0008:01:00.0");
        assert_eq!(
            listed[0].uuid.unwrap().to_string(),
            "GPU-00000000-0000-0000-0000-000000000000"
        );
        assert_eq!(listed[1].ordinal, 1);
        assert_eq!(listed[1].pci_bus_id, "0008:02:00.0");
        assert_eq!(
            listed[1].uuid.unwrap().to_string(),
            "GPU-11111111-1111-1111-1111-111111111111"
        );

        let missing = root.join("does-not-exist");
        assert!(host_devices_from(&missing).unwrap().is_empty());
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn host_devices_and_driver_locations_tolerate_fallen_xid79_placeholder_uuid() {
        let root = std::env::temp_dir().join(format!(
            "hlse-nvml-host-devices-xid79-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&root);
        let healthy = root.join("0008:01:00.0");
        let fallen = root.join("0008:02:00.0");
        std::fs::create_dir_all(&healthy).unwrap();
        std::fs::create_dir_all(&fallen).unwrap();
        std::fs::write(
            healthy.join("information"),
            "Model: NVIDIA Test GPU\nGPU UUID: GPU-00000000-0000-0000-0000-000000000000\nDevice Minor: 0\n",
        )
        .unwrap();
        // Linux NVIDIA driver replaces a fallen GPU's UUID with question marks on Xid 79 while
        // keeping its PCI directory and `Device Minor`.
        std::fs::write(
            fallen.join("information"),
            "Model: NVIDIA Test GPU\nGPU UUID: GPU-????????-????-????-????-????????????\nDevice Minor: 1\n",
        )
        .unwrap();

        let listed = host_devices_from(&root).unwrap();
        assert_eq!(listed.len(), 2);
        assert_eq!(listed[0].ordinal, 0);
        assert_eq!(listed[0].pci_bus_id, "0008:01:00.0");
        assert_eq!(
            listed[0].uuid.unwrap().to_string(),
            "GPU-00000000-0000-0000-0000-000000000000"
        );
        assert_eq!(listed[1].ordinal, 1);
        assert_eq!(listed[1].pci_bus_id, "0008:02:00.0");
        assert_eq!(listed[1].uuid, None);

        // `driver_locations_from` must skip the fallen placeholder rather than failing healthy
        // sibling UUID lookups.
        let locations = driver_locations_from(&root).unwrap();
        assert_eq!(locations.len(), 1);
        assert_eq!(
            locations[0].0.to_string(),
            "GPU-00000000-0000-0000-0000-000000000000"
        );
        assert_eq!(locations[0].1.to_str().unwrap(), "0008:01:00.0");

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn resolve_process_usage_rejects_unavailable_value_instead_of_reporting_process_not_found() {
        let device = DeviceId(0);
        assert!(matches!(
            resolve_process_usage(42, device, &[]),
            Err(Error::ProcessNotFound { pid: 42, device: 0 })
        ));

        let unavailable = [ProcessInfo {
            pid: 42,
            usedGpuMemory: NVML_VALUE_NOT_AVAILABLE,
            ..ProcessInfo::default()
        }];
        assert!(matches!(
            resolve_process_usage(42, device, &unavailable),
            Err(Error::Nvml { .. })
        ));

        let valid = [
            ProcessInfo {
                pid: 42,
                usedGpuMemory: 128,
                ..ProcessInfo::default()
            },
            ProcessInfo {
                pid: 42,
                usedGpuMemory: 256,
                ..ProcessInfo::default()
            },
            ProcessInfo {
                pid: 99,
                usedGpuMemory: NVML_VALUE_NOT_AVAILABLE,
                ..ProcessInfo::default()
            },
        ];
        assert_eq!(resolve_process_usage(42, device, &valid).unwrap(), 384);
    }

    #[test]
    fn distinct_process_pids_deduplicates_compute_and_graphics_processes() {
        assert_eq!(distinct_process_pids([]), Vec::<u32>::new());
        assert_eq!(
            distinct_process_pids([4200, 1001, 4200, 2048, 1001]),
            vec![1001, 2048, 4200]
        );
    }
}
