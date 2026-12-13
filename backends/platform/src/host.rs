//! Facts of the host the process runs on, as opposed to its devices.

use std::io;
use std::path::Path;
use std::sync::OnceLock;

/// The operating system virtual memory page size in bytes (`sysconf(_SC_PAGESIZE)`), cached once
/// per process (e.g. 4 KiB on x86_64, 64 KiB on 64K-page ARM64).
pub fn page_size() -> usize {
    static PAGE_SIZE: OnceLock<usize> = OnceLock::new();
    *PAGE_SIZE.get_or_init(|| {
        // SAFETY: `sysconf(_SC_PAGESIZE)` is thread-safe and reads an immutable kernel constant.
        let raw = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
        #[expect(
            clippy::expect_used,
            reason = "POSIX guarantees a positive OS page size; fabricating 1 byte would corrupt alignment"
        )]
        usize::try_from(raw)
            .ok()
            .filter(|&n| n > 0)
            .expect("sysconf(_SC_PAGESIZE) returned a non-positive page size")
    })
}

/// The host memory available to new work of this process without swapping, in
/// bytes: the kernel's `MemAvailable` estimate (`/proc/meminfo`), bounded by
/// what the process's cgroup (v2) still lets it allocate when the cgroup has a
/// memory limit.
///
/// # Errors
///
/// Fails when `/proc/meminfo` cannot be read or states no `MemAvailable`: a
/// caller that gates work on host memory refuses the work rather than run it
/// ungated.
pub fn available_memory() -> io::Result<u64> {
    let meminfo = std::fs::read_to_string("/proc/meminfo")?;
    let available = meminfo
        .lines()
        .find_map(|line| line.strip_prefix("MemAvailable:"))
        .and_then(|value| value.trim().strip_suffix("kB"))
        .and_then(|kib| kib.trim().parse::<u64>().ok())
        .map(|kib| kib * 1024)
        .ok_or_else(|| io::Error::other("/proc/meminfo states no MemAvailable"))?;
    Ok(cgroup_room().map_or(available, |room| available.min(room)))
}

/// What the process's cgroup (v2) hierarchy lets it allocate beyond current
/// usage: the smallest `memory.max - memory.current` headroom across the leaf
/// cgroup and all of its ancestor cgroups up to the cgroup root; `None` when
/// no level enforces a finite limit or no unified hierarchy is present.
fn cgroup_room() -> Option<u64> {
    let membership = std::fs::read_to_string("/proc/self/cgroup").ok()?;
    let path = membership
        .lines()
        .find_map(|line| line.strip_prefix("0::"))?
        .trim();
    cgroup_room_under(Path::new("/sys/fs/cgroup"), path)
}

/// Walks from `root/<relative>` up to `root` inclusive, returning the tightest
/// effective memory headroom (`memory.max - memory.current`) enforced by any
/// cgroup directory along the chain.
fn cgroup_room_under(root: &Path, relative: &str) -> Option<u64> {
    let mut leaf = root.to_path_buf();
    for component in Path::new(relative).components() {
        if let std::path::Component::Normal(part) = component {
            leaf.push(part);
        }
    }

    let mut tightest: Option<u64> = None;
    let mut current: Option<&Path> = Some(leaf.as_path());
    while let Some(directory) = current {
        if let Some(room) = directory_room(directory) {
            tightest = Some(tightest.map_or(room, |best| best.min(room)));
        }
        if directory == root {
            break;
        }
        current = directory.parent().filter(|parent| parent.starts_with(root));
    }
    tightest
}

fn directory_room(directory: &Path) -> Option<u64> {
    // `memory.max` is `max` without a limit, which does not parse as a number.
    let limit = std::fs::read_to_string(directory.join("memory.max"))
        .ok()?
        .trim()
        .parse::<u64>()
        .ok()?;
    let usage = std::fs::read_to_string(directory.join("memory.current"))
        .ok()?
        .trim()
        .parse::<u64>()
        .ok()?;
    Some(limit.saturating_sub(usage))
}

/// The NUMA nodes of the host, by number, as a set of nodes 0 to 1023.
pub type NumaNodes = [u64; 16];

/// `get_mempolicy(2)`'s flags (`linux/mempolicy.h`): ask for the node of a page, of the policy
/// of an address, or of the nodes the process may allocate on.
const MPOL_F_NODE: libc::c_ulong = 1;
const MPOL_F_ADDR: libc::c_ulong = 1 << 1;
const MPOL_F_MEMS_ALLOWED: libc::c_ulong = 1 << 2;

/// `get_mempolicy(2)` with `flags` at `address`: the mode word and the set of nodes.
fn mempolicy(address: usize, flags: libc::c_ulong) -> io::Result<(libc::c_int, NumaNodes)> {
    let mut mode: libc::c_int = 0;
    let mut nodes: NumaNodes = [0; 16];
    let bits = libc::c_ulong::try_from(nodes.len() * 64).map_err(io::Error::other)?;
    // SAFETY: the kernel writes the mode word and at most `bits` bits of the node set, the sizes
    // passed; it reads nothing at `address`.
    let result = unsafe {
        libc::syscall(
            libc::SYS_get_mempolicy,
            &raw mut mode,
            nodes.as_mut_ptr(),
            bits,
            address,
            flags,
        )
    };
    if result != 0 {
        return Err(io::Error::last_os_error());
    }
    Ok((mode, nodes))
}

/// The NUMA nodes the process may allocate memory on.
///
/// # Errors
///
/// Fails when the kernel refuses the question (a kernel without NUMA support).
pub fn allowed_numa_nodes() -> io::Result<NumaNodes> {
    Ok(mempolicy(0, MPOL_F_MEMS_ALLOWED)?.1)
}

/// The memory policy of the mapped page at `address`: its mode (`libc::MPOL_*`) and its nodes.
///
/// # Errors
///
/// Fails when `address` is not mapped.
pub fn page_policy(address: usize) -> io::Result<(libc::c_int, NumaNodes)> {
    mempolicy(address, MPOL_F_ADDR)
}

/// The NUMA node the page at `address` lies on; the page is allocated when it is not yet.
///
/// # Errors
///
/// Fails when `address` is not mapped.
pub fn page_node(address: usize) -> io::Result<u32> {
    let (node, _) = mempolicy(address, MPOL_F_ADDR | MPOL_F_NODE)?;
    u32::try_from(node).map_err(io::Error::other)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A Linux host states its available memory, and it is never zero for a running process.
    #[test]
    fn the_host_states_its_available_memory() {
        assert!(available_memory().unwrap() > 0);
    }

    #[test]
    fn cgroup_room_walks_ancestors_for_tightest_limit() {
        let root = tempfile::tempdir().unwrap();
        let slice = root.path().join("kubepods.slice");
        let pod = slice.join("pod-1");
        let leaf = pod.join("container-1");
        std::fs::create_dir_all(&leaf).unwrap();

        // Leaf has no limit (`max`), pod has 600 headroom, slice has 250 headroom.
        std::fs::write(leaf.join("memory.max"), "max\n").unwrap();
        std::fs::write(leaf.join("memory.current"), "100\n").unwrap();
        std::fs::write(pod.join("memory.max"), "1000\n").unwrap();
        std::fs::write(pod.join("memory.current"), "400\n").unwrap();
        std::fs::write(slice.join("memory.max"), "2000\n").unwrap();
        std::fs::write(slice.join("memory.current"), "1750\n").unwrap();

        assert_eq!(
            cgroup_room_under(root.path(), "/kubepods.slice/pod-1/container-1"),
            Some(250)
        );

        // Tighter leaf limit wins over looser ancestors.
        std::fs::write(leaf.join("memory.max"), "200\n").unwrap();
        assert_eq!(
            cgroup_room_under(root.path(), "/kubepods.slice/pod-1/container-1"),
            Some(100)
        );

        // Ancestor usage exceeding max saturates to 0.
        std::fs::write(pod.join("memory.current"), "1200\n").unwrap();
        assert_eq!(
            cgroup_room_under(root.path(), "/kubepods.slice/pod-1/container-1"),
            Some(0)
        );

        // No finite limits anywhere in the chain yields `None`.
        let unlimited = root.path().join("unlimited/leaf");
        std::fs::create_dir_all(&unlimited).unwrap();
        std::fs::write(unlimited.join("memory.max"), "max\n").unwrap();
        std::fs::write(unlimited.join("memory.current"), "42\n").unwrap();
        assert_eq!(cgroup_room_under(root.path(), "/unlimited/leaf"), None);
    }
}
