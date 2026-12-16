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
/// what the process's cgroup (v2 `memory.max`/`memory.high`, or v1
/// `memory.limit_in_bytes`) still lets it allocate when the cgroup has a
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

/// The host memory this process can safely fault and page-lock (`cuMemHostRegister_v2`), in
/// bytes: [`available_memory`] further bounded by `RLIMIT_MEMLOCK` minus the process's current
/// `VmLck` (`/proc/self/status`) when `RLIMIT_MEMLOCK` is finite.
///
/// # Errors
///
/// Propagates errors from [`available_memory`].
pub fn available_pin_memory() -> io::Result<u64> {
    let available = available_memory()?;
    Ok(memlock_room().map_or(available, |room| available.min(room)))
}

/// Remaining `RLIMIT_MEMLOCK` headroom for this process (`rlim_cur - VmLck`), or `None` when
/// `RLIMIT_MEMLOCK` is unlimited (`RLIM_INFINITY`) or unavailable.
fn memlock_room() -> Option<u64> {
    let mut limit = std::mem::MaybeUninit::<libc::rlimit>::zeroed();
    // SAFETY: `getrlimit(RLIMIT_MEMLOCK, ...)` writes to `limit` and is thread-safe.
    let rc = unsafe { libc::getrlimit(libc::RLIMIT_MEMLOCK, limit.as_mut_ptr()) };
    if rc != 0 {
        return None;
    }
    // SAFETY: `getrlimit` returned 0 and initialized `limit`.
    let limit = unsafe { limit.assume_init() };
    if limit.rlim_cur == libc::RLIM_INFINITY {
        return None;
    }
    let locked = proc_self_vmlck_bytes().unwrap_or(0);
    Some(memlock_room_from(limit.rlim_cur, locked))
}

fn memlock_room_from(rlim_cur: u64, vmlck_bytes: u64) -> u64 {
    rlim_cur.saturating_sub(vmlck_bytes)
}

fn proc_self_vmlck_bytes() -> Option<u64> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    parse_vmlck_bytes(&status)
}

fn parse_vmlck_bytes(status: &str) -> Option<u64> {
    status
        .lines()
        .find_map(|line| line.strip_prefix("VmLck:"))
        .and_then(|value| value.trim().strip_suffix("kB"))
        .and_then(|kib| kib.trim().parse::<u64>().ok())
        .map(|kib| kib.saturating_mul(1024))
}

/// What the process's cgroup hierarchy lets it allocate beyond current usage:
/// - In cgroup v2 (`0::` in `/proc/self/cgroup`), the smallest `min(memory.max, memory.high) -
///   memory.current` headroom across the leaf cgroup and all of its ancestor cgroups up to the
///   cgroup root; bounding by `memory.high` prevents entering multi-minute kernel reclaim
///   throttling stalls in addition to hard `memory.max` OOM kills.
/// - Otherwise, in cgroup v1 (`:memory:` controller in `/proc/self/cgroup`), the smallest
///   `memory.limit_in_bytes - memory.usage_in_bytes` across the memory cgroup chain.
/// - `None` when no level enforces a finite limit.
fn cgroup_room() -> Option<u64> {
    let membership = std::fs::read_to_string("/proc/self/cgroup").ok()?;
    if let Some(path) = membership
        .lines()
        .find_map(|line| line.strip_prefix("0::"))
        .map(str::trim)
        && let Some(room) = cgroup_room_under(Path::new("/sys/fs/cgroup"), path)
    {
        return Some(room);
    }
    let v1_path = membership.lines().find_map(|line| {
        let mut parts = line.splitn(3, ':');
        let _id = parts.next()?;
        let controllers = parts.next()?;
        let path = parts.next()?.trim();
        controllers
            .split(',')
            .any(|controller| controller == "memory")
            .then_some(path)
    })?;
    cgroup_v1_room_under(Path::new("/sys/fs/cgroup/memory"), v1_path)
}

/// Walks from `root/<relative>` up to `root` inclusive, returning the tightest
/// effective cgroup v2 memory headroom (`min(memory.max, memory.high) - memory.current`)
/// enforced by any cgroup directory along the chain.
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
    // Both `memory.max` (hard OOM ceiling) and `memory.high` (kernel reclaim throttle ceiling)
    // read as `"max"` when unlimited, which does not parse as a `u64`. Taking the tighter finite
    // ceiling prevents both OOM kills and severe direct-reclaim throttling stalls.
    let parse_limit = |file: &str| {
        std::fs::read_to_string(directory.join(file))
            .ok()
            .and_then(|raw| raw.trim().parse::<u64>().ok())
    };
    let limit = match (parse_limit("memory.max"), parse_limit("memory.high")) {
        (Some(max), Some(high)) => max.min(high),
        (Some(max), None) => max,
        (None, Some(high)) => high,
        (None, None) => return None,
    };
    let usage = std::fs::read_to_string(directory.join("memory.current"))
        .ok()?
        .trim()
        .parse::<u64>()
        .ok()?;
    Some(limit.saturating_sub(usage))
}

/// Cgroup v1 sentinel threshold: kernels report unlimited `memory.limit_in_bytes` as
/// `PAGE_COUNTER_MAX * PAGE_SIZE` (`~2^63`), well above any real host RAM.
const CGROUP_V1_UNLIMITED_FLOOR: u64 = 1 << 60;

/// Walks from `root/<relative>` up to `root` inclusive, returning the tightest finite cgroup v1
/// memory headroom (`memory.limit_in_bytes - memory.usage_in_bytes`) along the chain.
fn cgroup_v1_room_under(root: &Path, relative: &str) -> Option<u64> {
    let mut leaf = root.to_path_buf();
    for component in Path::new(relative).components() {
        if let std::path::Component::Normal(part) = component {
            leaf.push(part);
        }
    }

    let mut tightest: Option<u64> = None;
    let mut current: Option<&Path> = Some(leaf.as_path());
    while let Some(directory) = current {
        if let Some(limit) = std::fs::read_to_string(directory.join("memory.limit_in_bytes"))
            .ok()
            .and_then(|raw| raw.trim().parse::<u64>().ok())
            .filter(|&limit| limit < CGROUP_V1_UNLIMITED_FLOOR)
            && let Some(usage) = std::fs::read_to_string(directory.join("memory.usage_in_bytes"))
                .ok()
                .and_then(|raw| raw.trim().parse::<u64>().ok())
        {
            let room = limit.saturating_sub(usage);
            tightest = Some(tightest.map_or(room, |best| best.min(room)));
        }
        if directory == root {
            break;
        }
        current = directory.parent().filter(|parent| parent.starts_with(root));
    }
    tightest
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

        // `memory.high` tighter than `memory.max` (or with `memory.max = max`) bounds headroom
        // so callers never slam into kernel direct-reclaim throttling.
        std::fs::write(unlimited.join("memory.high"), "142\n").unwrap();
        assert_eq!(cgroup_room_under(root.path(), "/unlimited/leaf"), Some(100));
        std::fs::write(unlimited.join("memory.max"), "500\n").unwrap();
        assert_eq!(cgroup_room_under(root.path(), "/unlimited/leaf"), Some(100));
    }

    #[test]
    fn cgroup_v1_room_walks_ancestors_and_ignores_unlimited_sentinels() {
        let root = tempfile::tempdir().unwrap();
        let pod = root.path().join("kubepods/pod-1");
        let leaf = pod.join("container-1");
        std::fs::create_dir_all(&leaf).unwrap();

        std::fs::write(leaf.join("memory.limit_in_bytes"), "9223372036854771712\n").unwrap();
        std::fs::write(leaf.join("memory.usage_in_bytes"), "100\n").unwrap();
        std::fs::write(pod.join("memory.limit_in_bytes"), "1000\n").unwrap();
        std::fs::write(pod.join("memory.usage_in_bytes"), "700\n").unwrap();

        assert_eq!(
            cgroup_v1_room_under(root.path(), "/kubepods/pod-1/container-1"),
            Some(300)
        );
        std::fs::write(leaf.join("memory.limit_in_bytes"), "250\n").unwrap();
        assert_eq!(
            cgroup_v1_room_under(root.path(), "/kubepods/pod-1/container-1"),
            Some(150)
        );
    }

    #[test]
    fn available_pin_memory_and_vmlck_parsing() {
        let avail = available_memory().unwrap();
        let pin = available_pin_memory().unwrap();
        assert!(pin > 0);
        assert!(pin <= avail);

        assert_eq!(
            parse_vmlck_bytes("Name:\thlse\nVmLck:\t    1024 kB\nVmRSS:\t2048 kB\n"),
            Some(1024 * 1024)
        );
        assert_eq!(memlock_room_from(4096, 1024), 3072);
        assert_eq!(memlock_room_from(1024, 2048), 0);
    }
}
