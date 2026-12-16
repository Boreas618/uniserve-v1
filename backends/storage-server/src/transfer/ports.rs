//! The host's RDMA ports the network agents can open, as the kernel states them.
//!
//! Both NIXL (UCX's `NET_DEVICES`) and Mooncake Transfer Engine discover RDMA ports through the
//! same fabric policy ([`fabric`], [`fabric_ucx_names`]): InfiniBand ports when the host has any,
//! otherwise RoCE Ethernet ports, excluding inactive ports or ports without a non-zero GID
//! interface identifier. A port connects only to ports of its own link layer, so filtering both
//! transports to the host's fabric prevents UCX and Mooncake from opening disconnected Ethernet
//! ports on an InfiniBand host. The kernel states both link state and GIDs in the InfiniBand
//! class's sysfs attributes (`Documentation/ABI/stable/sysfs-class-infiniband`), the interface
//! `libibverbs` reads them through.

use std::io;
use std::path::Path;

/// Where the kernel states the InfiniBand class's devices.
pub(crate) const CLASS: &str = "/sys/class/infiniband";

/// The state attribute's value of a port whose link is active (`IB_PORT_ACTIVE`).
const ACTIVE: &str = "4: ACTIVE";

/// A usable port: its device, its number, the link layer it runs (`InfiniBand`, or `Ethernet`
/// for RoCE) and the host NUMA node its device lies on, when the kernel states one.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Port {
    pub(crate) device: String,
    pub(crate) number: String,
    pub(crate) link_layer: String,
    pub(crate) numa: Option<u32>,
}

impl Port {
    /// Formats this port as UCX names it (`<device>:<port>`, e.g. `mlx5_0:1`).
    pub(crate) fn ucx_name(&self) -> String {
        format!("{}:{}", self.device, self.number)
    }
}

/// The usable ports of the devices under `class`, sorted by device and number.
///
/// Unreadable or incomplete individual devices/ports are skipped with a warning so a single
/// transient or non-RDMA sysfs entry does not hide the host's remaining healthy RDMA ports.
///
/// # Errors
///
/// Fails when `class` itself cannot be read; a host without the class's directory has no RDMA
/// device and fails with `NotFound`.
pub(crate) fn ports(class: &Path) -> io::Result<Vec<Port>> {
    let mut usable = Vec::new();
    for entry in std::fs::read_dir(class)? {
        let device = match entry {
            Ok(device) => device,
            Err(error) => {
                tracing::warn!(%error, class = %class.display(), "skipping unreadable RDMA device entry");
                continue;
            }
        };
        let device_name = device.file_name().to_string_lossy().into_owned();
        // The kernel states -1 for a device without NUMA affinity.
        let numa = std::fs::read_to_string(device.path().join("device").join("numa_node"))
            .ok()
            .and_then(|node| node.trim().parse::<u32>().ok());
        let port_entries = match std::fs::read_dir(device.path().join("ports")) {
            Ok(entries) => entries,
            Err(error) => {
                tracing::warn!(%error, device = %device_name, "skipping RDMA device without readable ports directory");
                continue;
            }
        };
        for port_entry in port_entries {
            let port = match port_entry {
                Ok(port) => port,
                Err(error) => {
                    tracing::warn!(%error, device = %device_name, "skipping unreadable RDMA port entry");
                    continue;
                }
            };
            let port_name = port.file_name().to_string_lossy().into_owned();
            let path = port.path();
            let state = match std::fs::read_to_string(path.join("state")) {
                Ok(state) => state,
                Err(error) => {
                    tracing::warn!(%error, device = %device_name, port = %port_name, "skipping RDMA port with unreadable state");
                    continue;
                }
            };
            let has_address = match holds_address(&path.join("gids")) {
                Ok(has) => has,
                Err(error) => {
                    tracing::warn!(%error, device = %device_name, port = %port_name, "skipping RDMA port with unreadable GIDs");
                    continue;
                }
            };
            if state.trim() != ACTIVE || !has_address {
                continue;
            }
            let link_layer = match std::fs::read_to_string(path.join("link_layer")) {
                Ok(layer) => layer,
                Err(error) => {
                    tracing::warn!(%error, device = %device_name, port = %port_name, "skipping RDMA port with unreadable link_layer");
                    continue;
                }
            };
            usable.push(Port {
                device: device_name.clone(),
                number: port_name,
                link_layer: link_layer.trim().to_owned(),
                numa,
            });
        }
    }
    usable.sort_by(|a, b| (&a.device, &a.number).cmp(&(&b.device, &b.number)));
    Ok(usable)
}

/// The usable ports of the host's RDMA fabric under `class`: its InfiniBand ports when it has
/// any, its RoCE ports otherwise. A port connects only to ports of its own link layer, so a host
/// whose fabric is InfiniBand reaches other hosts through those ports alone, whatever Ethernet
/// port it also has.
///
/// # Errors
///
/// As [`ports`].
pub(crate) fn fabric(class: &Path) -> io::Result<Vec<Port>> {
    let ports = ports(class)?;
    let infiniband = ports.iter().any(|port| port.link_layer == INFINIBAND);
    Ok(ports
        .into_iter()
        .filter(|port| (port.link_layer == INFINIBAND) == infiniband)
        .collect())
}

/// The ports of the host's RDMA fabric under `class`, formatted as UCX `NET_DEVICES` names
/// (`mlx5_0:1`), sorted by device and port number.
///
/// # Errors
///
/// As [`fabric`].
pub(crate) fn fabric_ucx_names(class: &Path) -> io::Result<Vec<String>> {
    Ok(fabric(class)?.iter().map(Port::ucx_name).collect())
}

/// Whether this host currently exposes at least one active, addressed RDMA fabric port under
/// [`CLASS`]. Hosts without usable RDMA ports fall back to the built-in TCP data-plane transport
/// under `Transports::Selected`.
pub(crate) fn has_usable_fabric() -> bool {
    fabric(Path::new(CLASS)).is_ok_and(|ports| !ports.is_empty())
}

/// The link layer attribute's value of an InfiniBand port.
const INFINIBAND: &str = "InfiniBand";

/// Whether a port's GID table (`gids`, one file per index, each a GID as eight groups of four
/// hexadecimal digits) holds a GID whose interface identifier, its last 64 bits, is not zero.
fn holds_address(gids: &Path) -> io::Result<bool> {
    for gid in std::fs::read_dir(gids)? {
        let text = std::fs::read_to_string(gid?.path())?;
        // The interface identifier is the last four groups.
        let identifier = text.trim().split(':').skip(4);
        if identifier
            .map(|group| u16::from_str_radix(group, 16))
            .any(|group| group.is_ok_and(|group| group != 0))
        {
            return Ok(true);
        }
    }
    Ok(false)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One port of `device` under `class`, in `state`, with `gids`, an InfiniBand port unless
    /// its first GID is IP-derived.
    fn port(class: &Path, device: &str, number: u32, state: &str, gids: &[&str]) {
        let path = class.join(device).join("ports").join(number.to_string());
        std::fs::create_dir_all(path.join("gids")).unwrap();
        std::fs::write(path.join("state"), format!("{state}\n")).unwrap();
        let ethernet = gids.first().is_some_and(|gid| gid.starts_with("0000"));
        let layer = if ethernet { "Ethernet" } else { INFINIBAND };
        std::fs::write(path.join("link_layer"), format!("{layer}\n")).unwrap();
        for (index, gid) in gids.iter().enumerate() {
            std::fs::write(
                path.join("gids").join(index.to_string()),
                format!("{gid}\n"),
            )
            .unwrap();
        }
    }

    const ZERO: &str = "0000:0000:0000:0000:0000:0000:0000:0000";

    /// Active ports that hold an address are usable: an InfiniBand port by its GUID, a RoCE port
    /// by an IP-derived GID past the first index; an active Ethernet port without an address and
    /// a port whose link is down are not, even with a GID prefix.
    #[test]
    fn active_ports_that_hold_an_address_are_usable() {
        let class = tempfile::tempdir().unwrap();
        let root = class.path();
        port(
            root,
            "mlx5_0",
            1,
            ACTIVE,
            &["fe80:0000:0000:0000:5000:e603:0049:dc5c"],
        );
        port(root, "mlx5_1", 1, ACTIVE, &[ZERO, ZERO]);
        port(
            root,
            "mlx5_2",
            1,
            ACTIVE,
            &[ZERO, "0000:0000:0000:0000:0000:ffff:0a00:0002"],
        );
        port(
            root,
            "mlx5_3",
            1,
            "1: DOWN",
            &["fe80:0000:0000:0000:0000:0000:0000:0000"],
        );
        port(
            root,
            "mlx5_4",
            1,
            "1: DOWN",
            &["fe80:0000:0000:0000:5000:e603:0049:dc60"],
        );

        let all: Vec<String> = ports(root).unwrap().iter().map(Port::ucx_name).collect();
        assert_eq!(all, ["mlx5_0:1", "mlx5_2:1"]);
        // Both NIXL (UCX) and Mooncake share the same fabric policy: on an InfiniBand host,
        // the RoCE Ethernet port is excluded from the fabric.
        let fabric_devices: Vec<String> = fabric(root)
            .unwrap()
            .into_iter()
            .map(|port| port.device)
            .collect();
        assert_eq!(fabric_devices, ["mlx5_0"]);
        assert_eq!(fabric_ucx_names(root).unwrap(), ["mlx5_0:1"]);
    }

    /// A RoCE-only host exposes its active, addressed Ethernet ports for both UCX and Mooncake.
    #[test]
    fn roce_only_host_selects_ethernet_fabric_ports() {
        let class = tempfile::tempdir().unwrap();
        let root = class.path();
        port(root, "mlx5_0", 1, ACTIVE, &[ZERO, ZERO]);
        port(
            root,
            "mlx5_2",
            1,
            ACTIVE,
            &[ZERO, "0000:0000:0000:0000:0000:ffff:0a00:0002"],
        );
        assert_eq!(fabric_ucx_names(root).unwrap(), ["mlx5_2:1"]);
    }

    /// A host without the class's directory has no RDMA device.
    #[test]
    fn a_host_without_the_class_has_no_rdma_device() {
        let directory = tempfile::tempdir().unwrap();
        let error = fabric_ucx_names(&directory.path().join("infiniband")).unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::NotFound);
    }

    /// One malformed or incomplete device/port does not prevent healthy ports from enumerating.
    #[test]
    fn unreadable_port_does_not_abort_healthy_port_enumeration() {
        let class = tempfile::tempdir().unwrap();
        let root = class.path();
        // Device without `ports` directory and port missing `link_layer`.
        std::fs::create_dir_all(root.join("broken_no_ports")).unwrap();
        std::fs::create_dir_all(root.join("broken_port/ports/1/gids")).unwrap();
        std::fs::write(
            root.join("broken_port/ports/1/state"),
            format!("{ACTIVE}\n"),
        )
        .unwrap();
        std::fs::write(
            root.join("broken_port/ports/1/gids/0"),
            "fe80:0000:0000:0000:5000:e603:0049:dc5c\n",
        )
        .unwrap();
        // Healthy port beside the broken ones.
        port(
            root,
            "mlx5_0",
            1,
            ACTIVE,
            &["fe80:0000:0000:0000:5000:e603:0049:dc5c"],
        );
        assert_eq!(fabric_ucx_names(root).unwrap(), ["mlx5_0:1"]);
    }
}
