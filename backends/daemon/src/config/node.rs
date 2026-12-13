//! How a node finds its own entry in the deployment's `hosts`, and the address the other nodes
//! reach it at.
//!
//! Each entry of `hosts` is a node's address, a DNS name or an IP literal that every other node
//! of the deployment resolves to reach it, and the node's name in the deployment: the ranks a
//! layout places on it, `engine_host`, its Storage Server's reports and every record of its
//! processes name it by that entry. A machine's own host name (`uname -n`) names no node: the
//! host names of different machines can be equal, and a short host name need not resolve
//! anywhere but on its own machine.
//!
//! A node is the entry it is started as (`hlse serve --node <entry>`), or else the one entry
//! that resolves to an address of its own ([`LocalAddresses`]). Several entries can resolve to one
//! machine's addresses, as when two nodes of a deployment share a machine: such a node is started
//! as its entry.

use std::net::{IpAddr, ToSocketAddrs as _};

use anyhow::Context as _;

/// This host's own addresses: those its network interfaces hold, and the loopback range, which is
/// every host's own.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct LocalAddresses {
    addresses: Vec<IpAddr>,
}

impl LocalAddresses {
    /// The addresses `addresses` names, as a host holds them.
    pub fn new(addresses: Vec<IpAddr>) -> Self {
        Self { addresses }
    }

    /// The addresses this host's network interfaces hold, as the kernel lists them
    /// (`getifaddrs(3)`).
    ///
    /// # Errors
    ///
    /// Fails when the kernel does not list them.
    pub fn of_host() -> anyhow::Result<Self> {
        let addresses = service::host_interface_addrs()
            .context("listing the addresses of this host's network interfaces")?;
        Ok(Self { addresses })
    }

    /// Whether `address` is one of this host's own.
    pub fn holds(&self, address: IpAddr) -> bool {
        address.is_loopback() || self.addresses.contains(&address)
    }
}

/// The addresses `entry` names: the address itself for an IP literal, else what the system
/// resolver resolves the name to; none when it does not resolve.
pub fn resolve(entry: &str) -> Vec<IpAddr> {
    if let Ok(address) = entry.parse::<IpAddr>() {
        return vec![address];
    }
    (entry, 0)
        .to_socket_addrs()
        .map(|addresses| addresses.map(|address| address.ip()).collect())
        .unwrap_or_default()
}

/// Which entry of `hosts` this node is: `stated`, the entry it was started as, when it states
/// one; else the one entry `resolve` resolves to an address `interfaces` holds.
///
/// # Errors
///
/// Fails when `stated` is not an entry of `hosts`, or, without it, when no entry or several
/// entries resolve to this host's addresses: each error names the entries and what they resolve
/// to.
pub fn find(
    hosts: &[String],
    stated: Option<&str>,
    resolve: impl Fn(&str) -> Vec<IpAddr>,
    interfaces: &LocalAddresses,
) -> anyhow::Result<String> {
    if let Some(stated) = stated {
        anyhow::ensure!(
            hosts.iter().any(|host| host == stated),
            "this node was started as {stated}, which is not one of the deployment's hosts ({}): \
             start it as one of them",
            hosts.join(", ")
        );
        return Ok(stated.to_owned());
    }
    let resolved: Vec<(&String, Vec<IpAddr>)> =
        hosts.iter().map(|host| (host, resolve(host))).collect();
    let own: Vec<&String> = resolved
        .iter()
        .filter(|(_, addresses)| addresses.iter().any(|address| interfaces.holds(*address)))
        .map(|(host, _)| *host)
        .collect();
    match own.as_slice() {
        [own] => Ok((*own).clone()),
        [] => anyhow::bail!(
            "none of the deployment's hosts resolves to an address of this node ({}): list this \
             node in `hosts` by an address of its own, or start it as its entry with `--node`",
            described(&resolved)
        ),
        several => anyhow::bail!(
            "several of the deployment's hosts resolve to addresses of this node ({}): start it \
             as its entry with `--node`",
            several
                .iter()
                .map(|host| host.as_str())
                .collect::<Vec<_>>()
                .join(", ")
        ),
    }
}

/// Each entry with the addresses it resolved to, for an error.
fn described(resolved: &[(&String, Vec<IpAddr>)]) -> String {
    resolved
        .iter()
        .map(|(host, addresses)| {
            if addresses.is_empty() {
                format!("{host} resolves to nothing")
            } else {
                let addresses: Vec<String> = addresses.iter().map(ToString::to_string).collect();
                format!("{host} is {}", addresses.join(" "))
            }
        })
        .collect::<Vec<_>>()
        .join("; ")
}

/// The address the other nodes reach the node of `entry` at, of `resolved`, the addresses the
/// entry resolves to: one this host holds that is not a loopback address, else one other than a
/// loopback address (a node behind an address translation), else a loopback address, which only
/// nodes sharing this machine reach.
///
/// # Errors
///
/// Fails when `entry` resolves to no address other than the unspecified one.
pub fn address(
    entry: &str,
    resolved: &[IpAddr],
    interfaces: &LocalAddresses,
) -> anyhow::Result<IpAddr> {
    let candidates = || {
        resolved
            .iter()
            .copied()
            .filter(|address| !address.is_unspecified())
    };
    candidates()
        .find(|address| !address.is_loopback() && interfaces.holds(*address))
        .or_else(|| candidates().find(|address| !address.is_loopback()))
        .or_else(|| candidates().next())
        .with_context(|| format!("the host {entry} resolves to no address another node can reach"))
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use super::*;

    /// A resolver of the names `names` states, every IP literal resolving to itself.
    fn resolver(names: &[(&str, &[&str])]) -> impl Fn(&str) -> Vec<IpAddr> {
        let names: BTreeMap<String, Vec<IpAddr>> = names
            .iter()
            .map(|(name, addresses)| {
                let addresses = addresses.iter().map(|address| address.parse().unwrap());
                ((*name).to_owned(), addresses.collect())
            })
            .collect();
        move |entry| {
            entry
                .parse()
                .map(|address| vec![address])
                .unwrap_or_else(|_| names.get(entry).cloned().unwrap_or_default())
        }
    }

    fn hosts(entries: &[&str]) -> Vec<String> {
        entries.iter().map(|entry| (*entry).to_owned()).collect()
    }

    fn interfaces(addresses: &[&str]) -> LocalAddresses {
        LocalAddresses::new(
            addresses
                .iter()
                .map(|address| address.parse().unwrap())
                .collect(),
        )
    }

    /// Two machines whose host names are equal and resolve only on themselves: each finds its
    /// entry, a cluster-wide DNS name, by the address it resolves to, whatever its host name.
    #[test]
    fn a_node_is_the_entry_that_resolves_to_its_own_address() {
        let hosts = hosts(&["rank-0.pods.cluster", "rank-1.pods.cluster"]);
        let resolve = resolver(&[
            ("rank-0.pods.cluster", &["10.0.0.1"]),
            ("rank-1.pods.cluster", &["10.0.0.2"]),
        ]);
        let first = interfaces(&["10.0.0.1"]);
        let second = interfaces(&["10.0.0.2", "192.168.0.7"]);
        assert_eq!(
            find(&hosts, None, &resolve, &first).unwrap(),
            "rank-0.pods.cluster"
        );
        assert_eq!(
            find(&hosts, None, &resolve, &second).unwrap(),
            "rank-1.pods.cluster"
        );
        // An IP literal is its own address.
        let hosts = self::hosts(&["10.0.0.1", "10.0.0.2"]);
        assert_eq!(find(&hosts, None, &resolve, &second).unwrap(), "10.0.0.2");
    }

    /// A machine none of whose addresses an entry resolves to is no node of the deployment, and
    /// the refusal names what each entry resolved to.
    #[test]
    fn a_machine_no_entry_resolves_to_is_refused() {
        let hosts = hosts(&["rank-0.pods.cluster", "rank-1"]);
        let resolve = resolver(&[("rank-0.pods.cluster", &["10.0.0.1"])]);
        let error = find(&hosts, None, &resolve, &interfaces(&["10.0.0.9"]))
            .unwrap_err()
            .to_string();
        assert!(error.contains("rank-0.pods.cluster is 10.0.0.1"), "{error}");
        assert!(error.contains("rank-1 resolves to nothing"), "{error}");
        assert!(error.contains("--node"), "{error}");
    }

    /// Entries that each resolve to the machine, as when two nodes share it, leave the node to
    /// be started as its entry; the entry it is started as must be one of `hosts`.
    #[test]
    fn a_node_several_entries_resolve_to_is_started_as_its_entry() {
        let hosts = hosts(&["127.0.0.1", "127.0.0.2"]);
        let resolve = resolver(&[]);
        let here = interfaces(&["10.0.0.1"]);
        let error = find(&hosts, None, &resolve, &here).unwrap_err().to_string();
        assert!(error.contains("127.0.0.1, 127.0.0.2"), "{error}");
        assert_eq!(
            find(&hosts, Some("127.0.0.2"), &resolve, &here).unwrap(),
            "127.0.0.2"
        );
        let error = find(&hosts, Some("127.0.0.3"), &resolve, &here)
            .unwrap_err()
            .to_string();
        assert!(error.contains("127.0.0.3"), "{error}");
    }

    /// The address others reach a node at is the one of its entry's that the node holds,
    /// before an address it does not hold and before a loopback address.
    #[test]
    fn a_node_is_reached_at_its_own_address_of_its_entry() {
        let resolved = |addresses: &[&str]| -> Vec<IpAddr> {
            addresses
                .iter()
                .map(|address| address.parse().unwrap())
                .collect()
        };
        let here = interfaces(&["10.0.0.2"]);
        let at = |addresses: &[&str]| address("node", &resolved(addresses), &here).unwrap();
        assert_eq!(
            at(&["127.0.1.1", "203.0.113.5", "10.0.0.2"]),
            resolved(&["10.0.0.2"])[0]
        );
        assert_eq!(
            at(&["127.0.1.1", "203.0.113.5"]),
            resolved(&["203.0.113.5"])[0]
        );
        assert_eq!(at(&["127.0.0.2"]), resolved(&["127.0.0.2"])[0]);
        assert!(address("node", &resolved(&["0.0.0.0"]), &here).is_err());
        assert!(address("node", &[], &here).is_err());
    }

    /// This host holds the loopback addresses and those its interfaces list.
    #[test]
    fn this_host_holds_its_loopback_addresses() {
        let interfaces = LocalAddresses::of_host().unwrap();
        assert!(interfaces.holds("127.0.0.1".parse().unwrap()));
        assert!(interfaces.holds("127.0.0.2".parse().unwrap()));
        assert!(!interfaces.holds("192.0.2.1".parse().unwrap()));
    }
}
