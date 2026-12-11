//! The GPUs the Transfer Server copies on, as this process numbers them: the GPUs its host's
//! calibration states ([`super::calibration`]), found among those the driver shows by their
//! UUIDs, or every GPU the driver shows when the calibration step measures them.
//!
//! Discovery creates no CUDA context: it reads each GPU's identity, its closest host NUMA node,
//! the GPUs whose copy engines can address its storage, and whether it registers host storage for
//! reads alone.

use platform::{DeviceAttribute, DeviceId, HostRegistration};

use super::transport::RemoteHardware;

/// Linux device directory where the NVIDIA driver exposes active IMEX channels required for
/// `CU_MEM_HANDLE_TYPE_FABRIC` exports.
const IMEX_CHANNELS_DIR: &str = "/dev/nvidia-caps-imex-channels";

/// Whether this host exposes at least one IMEX channel device node without opening a CUDA
/// context.
fn has_imex_channel() -> bool {
    std::fs::read_dir(IMEX_CHANNELS_DIR)
        .ok()
        .is_some_and(|mut entries| entries.any(|entry| entry.is_ok()))
}

/// One GPU, as this process numbers it.
pub(super) struct Gpu {
    pub(super) device: DeviceId,
    pub(super) uuid: [u8; 16],
    /// Its model as the driver names it, used to derive the host platform descriptor
    /// (`storage::hardware::platform`).
    pub(super) product: String,
    /// The host NUMA node closest to it.
    pub(super) numa_node: Option<u32>,
    /// The GPUs whose copy engines can address its storage, itself first.
    pub(super) readers: Vec<DeviceId>,
    /// Whether it registers host storage for reads alone
    /// (`CU_DEVICE_ATTRIBUTE_READ_ONLY_HOST_REGISTER_SUPPORTED`).
    pub(super) read_only_registration: bool,
    /// Whether this GPU supports NVLink fabric handles (`HandleTypeFabricSupported`) on a host
    /// with an active IMEX channel.
    pub(super) fabric_supported: bool,
}

/// The GPUs this process copies on.
pub(super) struct Gpus {
    gpus: Vec<Gpu>,
}

impl Gpus {
    /// The GPUs of `uuids`, among those the driver shows; none without loading the driver when
    /// `uuids` is empty, so a Transfer Server calibrated without GPUs copies host storage alone.
    ///
    /// # Errors
    ///
    /// Fails when the driver cannot be loaded, does not show a GPU of `uuids`, or a GPU's
    /// identity or peers cannot be read.
    pub(super) fn of(uuids: &[[u8; 16]]) -> Result<Self, crate::Error> {
        if uuids.is_empty() {
            tracing::info!("no GPU is calibrated: the Transfer Server copies host storage alone");
            return Ok(Self { gpus: Vec::new() });
        }
        let shown = Self::shown()?;
        let mut devices = Vec::with_capacity(uuids.len());
        for uuid in uuids {
            let found = shown.iter().find(|gpu| gpu.uuid == *uuid).ok_or_else(|| {
                crate::Error::Calibration(format!(
                    "names GPU {}, which the driver does not show",
                    platform::DeviceUuid(*uuid)
                ))
            })?;
            devices.push(found.device);
        }
        Ok(Self::describe(&devices)?)
    }

    /// Every GPU the driver shows; empty without loading the driver when
    /// `CUDA_VISIBLE_DEVICES` names no device.
    ///
    /// # Errors
    ///
    /// Fails when the driver cannot be loaded or a GPU's identity, attributes, or peers cannot
    /// be read.
    pub(super) fn shown() -> Result<Self, platform::Error> {
        if DeviceId::none_visible() {
            return Ok(Self { gpus: Vec::new() });
        }
        let devices: Vec<DeviceId> = (0..DeviceId::count()?).map(DeviceId).collect();
        Self::describe(&devices)
    }

    /// `devices`, each with its identity, NUMA node, readers among `devices`, registration
    /// capability, and NVLink fabric support.
    fn describe(devices: &[DeviceId]) -> Result<Self, platform::Error> {
        let imex_channel = !devices.is_empty() && has_imex_channel();
        let mut gpus = Vec::with_capacity(devices.len());
        for &device in devices {
            let mut readers = vec![device];
            for &peer in devices {
                if peer != device && peer.can_access_peer(device)? {
                    readers.push(peer);
                }
            }
            let fabric_supported =
                imex_channel && device.attribute(DeviceAttribute::HandleTypeFabricSupported)? != 0;
            gpus.push(Gpu {
                device,
                uuid: device.uuid()?.0,
                product: device.name()?,
                numa_node: device
                    .attribute(DeviceAttribute::HostNumaId)
                    .ok()
                    .and_then(|node| u32::try_from(node).ok()),
                readers,
                read_only_registration: HostRegistration::read_only_supported(device)?,
                fabric_supported,
            });
        }
        Ok(Self { gpus })
    }

    pub(super) fn by_uuid(&self, uuid: [u8; 16]) -> Option<&Gpu> {
        self.gpus.iter().find(|gpu| gpu.uuid == uuid)
    }

    pub(super) fn by_device(&self, device: DeviceId) -> Option<&Gpu> {
        self.gpus.iter().find(|gpu| gpu.device == device)
    }

    /// The visible GPU inventory passed to `storage::hardware`.
    pub(super) fn inventory(&self) -> Vec<::storage::hardware::Gpu> {
        self.gpus
            .iter()
            .map(|gpu| ::storage::hardware::Gpu {
                uuid: gpu.uuid,
                product: gpu.product.clone(),
                numa_node: gpu.numa_node,
            })
            .collect()
    }

    /// Every GPU.
    pub(super) fn iter(&self) -> impl Iterator<Item = &Gpu> + '_ {
        self.gpus.iter()
    }

    pub(super) fn is_empty(&self) -> bool {
        self.gpus.is_empty()
    }

    /// Hardware facts for cross-host path selection and calibration derived from this GPU set.
    pub(super) fn remote_hardware(&self) -> RemoteHardware {
        let has_gpus = !self.gpus.is_empty();
        let fabric = has_gpus && self.gpus.iter().all(|gpu| gpu.fabric_supported);
        RemoteHardware { has_gpus, fabric }
    }
}

impl RemoteHardware {
    /// Detects this host's visible GPU and NVLink fabric capability without creating a CUDA
    /// context.
    ///
    /// Returns `RemoteHardware { has_gpus: false, fabric: false }` without loading the driver when
    /// `CUDA_VISIBLE_DEVICES` names no device, or when the driver reports 0 visible GPUs.
    ///
    /// # Errors
    ///
    /// Fails when the CUDA driver fails to load or query visible devices.
    pub fn detect() -> Result<Self, platform::Error> {
        Ok(Gpus::shown()?.remote_hardware())
    }
}
