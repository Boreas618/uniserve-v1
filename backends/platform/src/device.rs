//! Devices, their ordinals, attributes, identity and storage information.

use crate::Background;
use crate::driver::driver;
use crate::sys::cuda as sys;
use crate::{Error, Result};
use std::fmt;

/// A CUDA device ordinal as numbered by the driver in this process (after
/// `CUDA_VISIBLE_DEVICES`). The same ordinal names the device in DLPack.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct DeviceId(pub i32);

impl fmt::Display for DeviceId {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "cuda:{}", self.0)
    }
}

/// Whether `visible`, the value of `CUDA_VISIBLE_DEVICES`, names no device: CUDA reads the list
/// up to its first entry that is neither an ordinal (a decimal number, not negative) nor a device's
/// UUID (`GPU-…`) or MIG instance (`MIG-…`), so a list that is empty or starts with such an entry
/// shows the process no device. Unset, the variable shows every device.
fn names_no_device(visible: Option<&std::ffi::OsStr>) -> bool {
    let Some(visible) = visible else {
        return false;
    };
    let visible = visible.to_string_lossy();
    let first = visible.split(',').next().unwrap_or("").trim();
    let ordinal = !first.is_empty() && first.bytes().all(|byte| byte.is_ascii_digit());
    !(ordinal || first.starts_with("GPU-") || first.starts_with("MIG-"))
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
    /// The multiprocessors' peak clock, in kHz.
    ClockRate = sys::CU_DEVICE_ATTRIBUTE_CLOCK_RATE,
    /// The device memory's peak clock, in kHz.
    MemoryClockRate = sys::CU_DEVICE_ATTRIBUTE_MEMORY_CLOCK_RATE,
    /// The device memory's bus width, in bits.
    GlobalMemoryBusWidth = sys::CU_DEVICE_ATTRIBUTE_GLOBAL_MEMORY_BUS_WIDTH,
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
    /// Whether the device supports NVSwitch multicast objects (`cuMulticastCreate`).
    MulticastSupported = sys::CU_DEVICE_ATTRIBUTE_MULTICAST_SUPPORTED,
    /// The host NUMA node closest to the device, or -1 when the host has no
    /// NUMA affinity for it.
    HostNumaId = sys::CU_DEVICE_ATTRIBUTE_HOST_NUMA_ID,
}

/// An operand format of the tensor cores' dense products, whose rate the hardware description
/// states ([`dense_per_clock`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TensorFormat {
    /// BF16 operands accumulated in FP32.
    Bf16,
    /// NVFP4 operands (E2M1 codes with FP8 block scales) accumulated in FP32.
    Nvfp4,
}

/// The dense multiply-adds one multiprocessor's tensor cores retire a clock in `format`, by
/// compute capability: the hardware rate the driver does not report. Each is the architecture's
/// peak dense rate over its multiprocessors and boost clock in NVIDIA's architecture white
/// papers, two FLOPs a multiply-add: BF16 is 312 TFLOPS over the A100's (`sm_80`) 108
/// multiprocessors at 1410 MHz, 989.4 TFLOPS over the H100 SXM's (`sm_90`) 132 at 1830 MHz, and
/// twice Hopper's rate a multiprocessor on Blackwell (`sm_100`, fifth-generation tensor cores);
/// NVFP4, which only Blackwell's tensor cores compute, is four times its BF16 rate (9 PFLOPS
/// against 2.25 PFLOPS dense on the B200). `None` for a format or an architecture the table does
/// not describe.
pub const fn dense_per_clock(capability: (i32, i32), format: TensorFormat) -> Option<u64> {
    match (capability, format) {
        ((8, 0), TensorFormat::Bf16) => Some(1024),
        ((9, 0), TensorFormat::Bf16) => Some(2048),
        ((10, 0), TensorFormat::Bf16) => Some(4096),
        ((10, 0), TensorFormat::Nvfp4) => Some(16384),
        _ => None,
    }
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

impl std::str::FromStr for DeviceUuid {
    type Err = Error;

    /// Parses NVML's identifier of a physical device, `GPU-` and 32 hexadecimal digits in any
    /// grouping by `-`, as `nvmlDeviceGetUUID` states it and `Display` writes it.
    fn from_str(text: &str) -> Result<Self> {
        let invalid = || Error::invalid(format!("{text:?} is no GPU UUID"));
        let digits: Vec<u8> = text
            .strip_prefix("GPU-")
            .ok_or_else(invalid)?
            .bytes()
            .filter(|&byte| byte != b'-')
            .collect();
        if digits.len() != 32 {
            return Err(invalid());
        }
        let mut uuid = [0; 16];
        for (byte, pair) in uuid.iter_mut().zip(digits.chunks(2)) {
            let pair = std::str::from_utf8(pair).map_err(|_| invalid())?;
            *byte = u8::from_str_radix(pair, 16).map_err(|_| invalid())?;
        }
        Ok(Self(uuid))
    }
}

impl DeviceId {
    /// The number of devices visible to this process: zero when the driver shows it none (it
    /// initializes with `CUDA_ERROR_NO_DEVICE` then, as when `CUDA_VISIBLE_DEVICES` names no
    /// device, which the driver is then not loaded for), which is a count, not a failure.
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

    /// Whether `CUDA_VISIBLE_DEVICES` gives this process no device, read from the variable
    /// alone, without loading the driver: set and empty, or its first entry no device the
    /// driver could name (CUDA reads the list up to its first invalid entry).
    pub fn none_visible() -> bool {
        names_no_device(std::env::var_os("CUDA_VISIBLE_DEVICES").as_deref())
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

    /// A positive attribute of the device, read without creating a context.
    fn positive(self, attribute: DeviceAttribute) -> Result<u64> {
        let value = self.attribute(attribute)?;
        u64::try_from(value)
            .ok()
            .filter(|value| *value > 0)
            .ok_or_else(|| crate::Error::invalid(format!("{self} reports {attribute:?} {value}")))
    }

    /// The device memory's peak bandwidth in bytes per second: two transfers a memory clock
    /// (double data rate, as the driver's memory clock is stated for every GDDR and HBM device)
    /// over the bus's width, `2 · MemoryClockRate · GlobalMemoryBusWidth / 8`, read without
    /// creating a context.
    ///
    /// # Errors
    ///
    /// The driver's failure, and [`crate::Error::InvalidArgument`] for a clock or a width that is
    /// not positive.
    pub fn memory_bandwidth(self) -> Result<u64> {
        let clock_hz = self.positive(DeviceAttribute::MemoryClockRate)? * 1000;
        let bus_bits = self.positive(DeviceAttribute::GlobalMemoryBusWidth)?;
        Ok(2 * clock_hz * bus_bits / 8)
    }

    /// The device's peak dense tensor-core throughput in `format`, in multiply-adds per second:
    /// its multiprocessors at their peak clock (`ClockRate`), each retiring
    /// [`dense_per_clock`]'s multiply-adds a clock. `None` for a format or an architecture the
    /// table does not describe.
    ///
    /// # Errors
    ///
    /// The driver's failure, and [`crate::Error::InvalidArgument`] for a clock or a count that is
    /// not positive.
    pub fn tensor_throughput(self, format: TensorFormat) -> Result<Option<u64>> {
        let Some(per_clock) = dense_per_clock(self.compute_capability()?, format) else {
            return Ok(None);
        };
        let clock_hz = self.positive(DeviceAttribute::ClockRate)? * 1000;
        let multiprocessors = u64::from(self.multiprocessors()?);
        Ok(Some(multiprocessors * clock_hz * per_clock))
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

    /// Total device memory in bytes via `cuDeviceTotalMem_v2` without retaining or creating a
    /// primary CUDA context.
    pub fn total_memory(self) -> Result<u64> {
        let driver = driver()?;
        let handle = self.handle()?;
        let mut total = 0usize;
        driver.check(
            // SAFETY: `handle` is a valid CUdevice and `total` receives one `size_t`.
            unsafe { (driver.device_total_mem)(&mut total, handle) },
            "cuDeviceTotalMem_v2",
        )?;
        Ok(total as u64)
    }

    /// Free and total device storage, queried in the device's primary context.
    pub fn memory_info(self) -> Result<MemoryInfo> {
        let context = crate::PrimaryContext::retain(self)?;
        let _guard = context.enter()?;
        query_current_memory_info()
    }

    /// Releases unused device memory held by the CUDA graphs allocator on this
    /// device back to the OS/driver (`cuDeviceGraphMemTrim`).
    pub fn trim_graph_memory(self, background: &Background) -> Result<()> {
        let driver = driver()?;
        let device = self.handle()?;
        let _gate = crate::driver_gate::enter_driver_op(background, "cuDeviceGraphMemTrim");
        driver.check(
            // SAFETY: `device` is a valid CUdevice handle obtained above.
            unsafe { driver.device_graph_mem_trim(device) },
            "cuDeviceGraphMemTrim",
        )
    }

    /// Returns `(used, reserved)` device bytes currently tracked by the CUDA
    /// graphs asynchronous allocator on this device (`cuDeviceGetGraphMemAttribute`).
    pub fn graph_memory_bytes(self) -> Result<(u64, u64)> {
        let driver = driver()?;
        let device = self.handle()?;
        let mut used = 0_u64;
        let mut reserved = 0_u64;
        driver.check(
            // SAFETY: `used` is a valid `u64` out-parameter matching `CU_GRAPH_MEM_ATTR_USED_MEM_CURRENT`.
            unsafe {
                (driver.device_get_graph_mem_attribute)(
                    device,
                    sys::CU_GRAPH_MEM_ATTR_USED_MEM_CURRENT,
                    (&raw mut used).cast(),
                )
            },
            "cuDeviceGetGraphMemAttribute",
        )?;
        driver.check(
            // SAFETY: `reserved` is a valid `u64` out-parameter matching `CU_GRAPH_MEM_ATTR_RESERVED_MEM_CURRENT`.
            unsafe {
                (driver.device_get_graph_mem_attribute)(
                    device,
                    sys::CU_GRAPH_MEM_ATTR_RESERVED_MEM_CURRENT,
                    (&raw mut reserved).cast(),
                )
            },
            "cuDeviceGetGraphMemAttribute",
        )?;
        Ok((used, reserved))
    }
}

/// Queries free and total memory in the calling thread's current CUDA context.
fn query_current_memory_info() -> Result<MemoryInfo> {
    let driver = driver()?;
    let (mut free, mut total) = (0, 0);
    driver.check(
        // SAFETY: the driver writes two `size_t` values to `free` and `total` for the
        // calling thread's current CUDA context.
        unsafe { driver.mem_get_info(&mut free, &mut total) },
        "cuMemGetInfo_v2",
    )?;
    Ok(MemoryInfo {
        free: free as u64,
        total: total as u64,
    })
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
    context: crate::PrimaryContext,
}

impl Device {
    /// Retains `id`'s primary context and reads the device's fixed attributes.
    pub fn new(id: DeviceId) -> Result<Self> {
        let context = crate::PrimaryContext::retain(id)?;
        let architecture = id.compute_capability()?;
        // Enter the retained primary context once outside capture so its driver-side
        // state is initialized before any concurrent worker stream capture begins.
        let _guard = context.enter()?;

        Ok(Self {
            id,
            architecture,
            context,
        })
    }

    /// The number of devices visible to this process.
    pub fn count() -> Result<i32> {
        DeviceId::count()
    }

    pub fn id(&self) -> DeviceId {
        self.id
    }

    pub(crate) fn context(&self) -> &crate::PrimaryContext {
        &self.context
    }

    /// The compute capability as (major, minor), such as (10, 0) for sm_100.
    pub fn architecture(&self) -> (i32, i32) {
        self.architecture
    }

    /// Free and total storage now, queried in this device's primary context.
    pub fn memory_info(&self) -> Result<MemoryInfo> {
        let _guard = self.context.enter()?;
        query_current_memory_info()
    }

    /// Makes this device's primary context current on the calling thread until
    /// the guard drops, for driver calls that need a current context on a fresh
    /// host thread.
    pub fn enter(&self) -> Result<crate::DeviceGuard> {
        self.context.enter()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `CUDA_VISIBLE_DEVICES` names no device when it is set and empty or starts with an entry
    /// that names none; unset, or starting with an ordinal, a UUID or a MIG instance, it names
    /// some.
    #[test]
    fn a_visible_devices_list_without_a_device_hides_every_device() {
        let names_none = |value: &str| names_no_device(Some(std::ffi::OsStr::new(value)));
        assert!(!names_no_device(None));
        for none in ["", " ", "-1", "none", "NoDevFiles", ",0"] {
            assert!(names_none(none), "{none:?} names no device");
        }
        for some in ["0", "3,1", " 2", "GPU-4cebf65e-0ce2", "MIG-1", "0,-1"] {
            assert!(!names_none(some), "{some:?} names a device");
        }
    }

    #[test]
    fn uuids_format_and_parse_as_nvml_identifiers() {
        let uuid = DeviceUuid([
            0x12, 0x34, 0x56, 0x78, 0x9a, 0xbc, 0xde, 0xf0, 0x01, 0x23, 0x45, 0x67, 0x89, 0xab,
            0xcd, 0xef,
        ]);

        assert_eq!(uuid.to_string(), "GPU-12345678-9abc-def0-0123-456789abcdef");
        assert_eq!(uuid.to_string().parse::<DeviceUuid>().unwrap(), uuid);
        for refused in ["12345678-9abc-def0-0123-456789abcdef", "GPU-1234", "GPU-zz"] {
            assert!(refused.parse::<DeviceUuid>().is_err(), "{refused} parsed");
        }
    }

    #[test]
    fn an_offset_past_the_end_of_the_address_space_is_refused() {
        let end = DevicePtr::from_address(u64::MAX - 4);
        assert_eq!(end.offset(4).unwrap().address(), u64::MAX);
        assert!(end.offset(8).is_err());
    }

    #[test]
    fn a_device_range_keeps_its_address_and_its_byte_count_apart() {
        let range = DeviceRange::new(DevicePtr::from_address(0x1000), 24);
        assert_eq!(range.ptr().address(), 0x1000);
        assert_eq!(range.bytes(), 24);
    }
}

/// A device address passed to a kernel, a collective or a library call.
///
/// It is a plain address, not an owner: nothing here keeps the storage it
/// points into alive. Only this crate makes or moves one, for memory it
/// allocates, maps or registers. Code outside it reads an address from the
/// memory's owner (`DeviceRange::from(&owner)`) or from a lease of it
/// ([`crate::Lease::ptr`]) as a value; the device work that addresses the
/// memory takes the lease ([`crate::Lease`]), which keeps the storage mapped
/// for as long as the work needs it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct DevicePtr(u64);

impl DevicePtr {
    /// Names the device address `address`: memory this crate allocated, mapped
    /// or registered, which states its own address.
    pub(crate) const fn from_address(address: u64) -> Self {
        Self(address)
    }

    /// The address itself.
    pub const fn address(self) -> u64 {
        self.0
    }

    /// The address `bytes` further on, failing rather than wrapping around the
    /// end of the address space. Outside this crate a range narrows only through
    /// [`DeviceRange::slice`], which stays inside what its owner stated.
    pub(crate) fn offset(self, bytes: usize) -> Result<Self> {
        let bytes = u64::try_from(bytes)
            .map_err(|_| Error::invalid(format!("{bytes} bytes do not fit an address offset")))?;
        self.0.checked_add(bytes).map(Self).ok_or_else(|| {
            Error::invalid(format!(
                "{bytes} bytes past {:#x} run past the address space",
                self.0
            ))
        })
    }
}

impl fmt::Display for DevicePtr {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> std::fmt::Result {
        write!(formatter, "{:#x}", self.0)
    }
}

/// A stretch of device memory: where it starts and how many bytes from there
/// are valid. Like [`DevicePtr`] it owns nothing; it exists so a caller states
/// the length an operation may touch, which this crate checks against what the
/// operation needs before it runs.
///
/// Only this crate makes one from an address. Outside it a range is what an
/// owner states of its own memory (`From<&owner>`), what a lease spans
/// ([`crate::Lease::range`]), a slice of one of those, or [`DeviceRange::EMPTY`];
/// an owner mints the lease of such a range under the lease's contract.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DeviceRange {
    ptr: DevicePtr,
    bytes: usize,
}

impl DeviceRange {
    /// The range of no bytes at address zero: it names no memory, and slices to nothing else.
    pub const EMPTY: Self = Self {
        ptr: DevicePtr(0),
        bytes: 0,
    };

    /// The range of `bytes` from `ptr`.
    pub(crate) const fn new(ptr: DevicePtr, bytes: usize) -> Self {
        Self { ptr, bytes }
    }

    /// The `bytes` from byte `offset` of this range.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidArgument`] when those bytes do not lie inside this range: a slice only
    /// narrows.
    pub fn slice(self, offset: usize, bytes: usize) -> Result<Self> {
        let inside = offset
            .checked_add(bytes)
            .is_some_and(|end| end <= self.bytes);
        if !inside {
            return Err(Error::invalid(format!(
                "{bytes} bytes from byte {offset} lie outside the range of {} bytes at {}",
                self.bytes, self.ptr
            )));
        }
        Ok(Self {
            ptr: self.ptr.offset(offset)?,
            bytes,
        })
    }

    /// Where the range starts.
    pub const fn ptr(self) -> DevicePtr {
        self.ptr
    }

    /// How many bytes from [`Self::ptr`] are valid.
    pub const fn bytes(self) -> usize {
        self.bytes
    }
}
