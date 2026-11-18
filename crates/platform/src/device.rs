//! Devices, their ordinals, attributes, identity and storage information.

use std::fmt;
use std::sync::Arc;

use crate::driver::driver;
use crate::sys::cuda as sys;
use crate::{DeviceGuard, PrimaryContext, Result, Stream};

/// A CUDA device ordinal as numbered by the driver in this process (after
/// `CUDA_VISIBLE_DEVICES`). The same ordinal names the device in DLPack.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct DeviceId(pub i32);

impl fmt::Display for DeviceId {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "cuda:{}", self.0)
    }
}

/// The `CUdevice_attribute` values the worker queries.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum DeviceAttribute {
    /// Largest row pitch, in bytes, accepted by pitched copies.
    MaxPitch = sys::CU_DEVICE_ATTRIBUTE_MAX_PITCH,
    /// Shared memory one block may use without opting into more, in bytes: the limit a kernel's
    /// dynamic shared memory may reach before its function attribute must raise it.
    MaxSharedMemoryPerBlock = sys::CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK,
    MultiprocessorCount = sys::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT,
    ComputeCapabilityMajor = sys::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,
    ComputeCapabilityMinor = sys::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,
    VirtualMemoryManagementSupported = sys::CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED,
    /// Whether host storage registers for reads alone
    /// (`CU_MEMHOSTREGISTER_READ_ONLY`, [`crate::HostRegistration::read_only`]).
    ReadOnlyHostRegisterSupported = sys::CU_DEVICE_ATTRIBUTE_READ_ONLY_HOST_REGISTER_SUPPORTED,
    HandleTypePosixFileDescriptorSupported =
        sys::CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR_SUPPORTED,
    HandleTypeFabricSupported = sys::CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_FABRIC_SUPPORTED,
    /// Whether kernels launch in thread block clusters (`cuLaunchKernelEx` with a cluster
    /// dimension).
    ClusterLaunch = sys::CU_DEVICE_ATTRIBUTE_CLUSTER_LAUNCH,
    /// The host NUMA node closest to the device, or -1 when the host has no
    /// NUMA affinity for it.
    HostNumaId = sys::CU_DEVICE_ATTRIBUTE_HOST_NUMA_ID,
}

/// Device storage reported by `cuMemGetInfo`, in bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MemoryInfo {
    pub free: u64,
    pub total: u64,
}

/// A device's 16-byte UUID. It identifies the same physical device in NVML,
/// whose ordinals ignore `CUDA_VISIBLE_DEVICES`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct DeviceUuid(pub [u8; 16]);

impl fmt::Display for DeviceUuid {
    /// Formats as NVML's identifier, `GPU-xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx`.
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("GPU-")?;
        for (index, byte) in self.0.iter().enumerate() {
            if matches!(index, 4 | 6 | 8 | 10) {
                formatter.write_str("-")?;
            }
            write!(formatter, "{byte:02x}")?;
        }
        Ok(())
    }
}

/// A device this process uses: its ordinal, its compute capability and a
/// retained reference to its primary context.
///
/// Cloning shares the retained context; the last handle releases the driver's
/// reference. Everything in this crate that creates a driver object takes a
/// `&Device`, so a caller never passes an ordinal whose context this process
/// did not retain, and the retention outlives every object made through it.
#[derive(Clone)]
pub struct Device {
    id: DeviceId,
    /// (major, minor) of the compute capability, fixed for the device.
    architecture: (i32, i32),
    context: Arc<PrimaryContext>,
}

impl Device {
    /// Retains `id`'s primary context and reads the device's fixed attributes.
    pub fn new(id: DeviceId) -> Result<Self> {
        let context = PrimaryContext::retain(id)?;
        let architecture = id.compute_capability()?;
        // The first call that needs the context finishes its initialization here, on this thread
        // and outside any capture. Without it the expert exchange cells (alltoall, megamoe) never
        // finish capturing their `expert_join` bucket: most likely the initialization then falls
        // inside one device thread's capture while the other device waits on it.
        id.memory_info()?;

        Ok(Self {
            id,
            architecture,
            context: Arc::new(context),
        })
    }

    /// The number of devices visible to this process.
    pub fn count() -> Result<i32> {
        DeviceId::count()
    }

    pub fn id(&self) -> DeviceId {
        self.id
    }

    /// The compute capability as (major, minor), such as (10, 0) for sm_100.
    pub fn architecture(&self) -> (i32, i32) {
        self.architecture
    }

    /// Free and total storage now, queried in this device's primary context.
    pub fn memory_info(&self) -> Result<MemoryInfo> {
        self.id.memory_info()
    }

    /// Makes this device's primary context current on the calling thread until
    /// the guard drops, for driver calls that need a current context on a fresh
    /// host thread.
    pub fn enter(&self) -> Result<DeviceGuard> {
        self.context.enter()
    }

    /// Creates a new non-blocking stream on this device.
    pub fn stream(&self) -> Result<Stream> {
        Stream::new(self.id)
    }
}

/// Start the CUDA profiler's capture range for `device`'s primary context
/// (`cuProfilerStart`), for external profilers launched with capture ranges.
pub fn profiler_start(device: DeviceId) -> Result<()> {
    let _guard = DeviceGuard::new(device)?;
    let driver = driver()?;
    // SAFETY: takes no arguments; applies to the current context.
    driver.check(unsafe { (driver.profiler_start)() }, "cuProfilerStart")
}

/// End the CUDA profiler's capture range (`cuProfilerStop`).
pub fn profiler_stop(device: DeviceId) -> Result<()> {
    let _guard = DeviceGuard::new(device)?;
    let driver = driver()?;
    // SAFETY: takes no arguments; applies to the current context.
    driver.check(unsafe { (driver.profiler_stop)() }, "cuProfilerStop")
}

impl DeviceId {
    /// The number of devices visible to this process: zero when the driver shows it none (it
    /// initializes with `CUDA_ERROR_NO_DEVICE` then, as when `CUDA_VISIBLE_DEVICES` names no
    /// device), which is a count, not a failure.
    ///
    /// # Errors
    ///
    /// Fails when the driver cannot be loaded or fails otherwise.
    pub fn count() -> Result<i32> {
        let no_device = sys::CUDA_ERROR_NO_DEVICE as i32;
        let driver = match driver() {
            Ok(driver) => driver,
            Err(crate::Error::Driver { code, .. }) if code == no_device => return Ok(0),
            Err(error) => return Err(error),
        };
        let mut count = 0;
        // SAFETY: the driver writes one int to the local `count`.
        let status = unsafe { (driver.device_get_count)(&mut count) };
        if status == sys::CUDA_ERROR_NO_DEVICE {
            return Ok(0);
        }
        driver.check(status, "cuDeviceGetCount")?;
        Ok(count)
    }

    /// The driver's `CUdevice` handle for this ordinal.
    pub(crate) fn handle(self) -> Result<i32> {
        let driver = driver()?;
        let mut device = 0;
        driver.check(
            // SAFETY: the driver writes one CUdevice to the local `device` and
            // validates the ordinal.
            unsafe { (driver.device_get)(&mut device, self.0) },
            "cuDeviceGet",
        )?;
        Ok(device)
    }

    pub fn attribute(self, attribute: DeviceAttribute) -> Result<i32> {
        let driver = driver()?;
        let device = self.handle()?;
        let mut value = 0;
        driver.check(
            // SAFETY: the driver writes one int to the local `value` for a valid
            // attribute and device.
            unsafe {
                (driver.device_get_attribute)(
                    &mut value,
                    attribute as sys::CUdevice_attribute,
                    device,
                )
            },
            "cuDeviceGetAttribute",
        )?;
        Ok(value)
    }

    /// The device's compute capability as `(major, minor)`: two attributes, read without
    /// creating a context.
    pub fn compute_capability(self) -> Result<(i32, i32)> {
        Ok((
            self.attribute(DeviceAttribute::ComputeCapabilityMajor)?,
            self.attribute(DeviceAttribute::ComputeCapabilityMinor)?,
        ))
    }

    /// The device's multiprocessors (`MultiprocessorCount`), read without creating a context:
    /// what a grid of one block per multiprocessor launches, and what a module compiled for the
    /// whole device states.
    ///
    /// # Errors
    ///
    /// The driver's failure, and [`crate::Error::InvalidArgument`] for a count that is not
    /// positive, which no device reports.
    pub fn multiprocessors(self) -> Result<u32> {
        let count = self.attribute(DeviceAttribute::MultiprocessorCount)?;
        u32::try_from(count)
            .ok()
            .filter(|count| *count > 0)
            .ok_or_else(|| crate::Error::invalid(format!("{self} reports {count} multiprocessors")))
    }

    pub fn uuid(self) -> Result<DeviceUuid> {
        let driver = driver()?;
        let device = self.handle()?;
        let mut uuid = sys::CUuuid::default();
        driver.check(
            // SAFETY: the driver writes the 16-byte CUuuid to the local `uuid`.
            unsafe { (driver.device_get_uuid)(&mut uuid, device) },
            "cuDeviceGetUuid_v2",
        )?;
        // `c_char` is signed on some targets; the identifier's bytes are the same either way.
        Ok(DeviceUuid(uuid.bytes.map(|byte| byte.to_ne_bytes()[0])))
    }

    /// The device's model as the driver names it, such as `NVIDIA GB200`: what a compiled
    /// module is keyed by beside its architecture.
    pub fn name(self) -> Result<String> {
        let driver = driver()?;
        let device = self.handle()?;
        let mut name = [0 as std::ffi::c_char; 256];
        driver.check(
            // SAFETY: the driver writes a NUL-terminated name of at most the buffer's length.
            unsafe { (driver.device_get_name)(name.as_mut_ptr(), name.len() as i32, device) },
            "cuDeviceGetName",
        )?;
        // SAFETY: the driver terminated the name within the buffer.
        let name = unsafe { std::ffi::CStr::from_ptr(name.as_ptr()) };
        Ok(name.to_string_lossy().into_owned())
    }

    /// Whether this device can directly address storage resident on `peer`.
    pub fn can_access_peer(self, peer: DeviceId) -> Result<bool> {
        let driver = driver()?;
        let (device, peer) = (self.handle()?, peer.handle()?);
        let mut accessible = 0;
        driver.check(
            // SAFETY: the driver writes one int to the local `accessible` for two
            // valid devices.
            unsafe { (driver.device_can_access_peer)(&mut accessible, device, peer) },
            "cuDeviceCanAccessPeer",
        )?;
        Ok(accessible != 0)
    }

    /// Free and total device storage, queried in the device's primary context.
    pub fn memory_info(self) -> Result<MemoryInfo> {
        let _guard = DeviceGuard::new(self)?;
        let driver = driver()?;
        let (mut free, mut total) = (0, 0);
        driver.check(
            // SAFETY: the driver writes two size_t values to the locals `free` and
            // `total` for the context the guard made current.
            unsafe { (driver.mem_get_info)(&mut free, &mut total) },
            "cuMemGetInfo_v2",
        )?;
        Ok(MemoryInfo {
            free: free as u64,
            total: total as u64,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn uuids_format_as_nvml_identifiers() {
        let uuid = DeviceUuid([
            0x12, 0x34, 0x56, 0x78, 0x9a, 0xbc, 0xde, 0xf0, 0x01, 0x23, 0x45, 0x67, 0x89, 0xab,
            0xcd, 0xef,
        ]);

        assert_eq!(uuid.to_string(), "GPU-12345678-9abc-def0-0123-456789abcdef");
    }
}
