//! The NCCL shared memory a supervised process maps, which the daemon that supervises it removes
//! once it reaped the process.
//!
//! NCCL keeps parts of a communicator's host state in files of `/dev/shm` (`nccl-*`). It unlinks
//! some once every local peer mapped them, but others stay linked for as long as the communicator
//! lives, as with the transports an engine connects when its communicators form
//! (`NCCL_RUNTIME_CONNECT=0`, `proto::ENGINE_RUNTIME_ENV`): NCCL removes those when the
//! communicator is destroyed or aborted, and only then. A process that ends without that teardown
//! (killed, crashed, or ended at once after a failure) leaves them, about 33 MB each, and no
//! library and no part of the host reclaims them; once they fill `/dev/shm`, every later
//! communicator's init on the host fails.
//!
//! The daemon therefore gives every process it starts an anonymous file of its own ([`create`]),
//! inherited at the descriptor the environment variable [`VARIABLE`] names ([`inherit`]). The
//! process takes the file as it starts ([`take`]) and states there the NCCL files it maps that
//! are still linked ([`state`]) as each of its communicators forms, and whenever it may hold more,
//! each statement replacing the one before. The daemon reads the file once it reaped the process, when nothing of the process's
//! session is left, and removes each stated file that is still linked and that no process of the
//! host maps ([`release`]): a process that ended in order left none of them, and a file a living
//! process maps (another process's rank of the same communicator) is that process's to release.
//!
//! Only NCCL's files are stated and removed: other files of `/dev/shm`, such as the host storage
//! a Storage Server keeps for the processes after this one, outlive the process by design.
//!
//! The file is bounded on both sides: a process states at most [`LIMIT`] bytes, and the daemon
//! reads no more whatever the process wrote. A process its supervisor passed no file states
//! nothing, and a process that ignores the variable leaves the file empty, so either side may be
//! of another build.

use std::fs::File;
use std::io;
use std::os::fd::{AsFd as _, AsRawFd as _, FromRawFd as _, OwnedFd, RawFd};
use std::os::unix::fs::FileExt as _;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::OnceLock;

/// The environment variable that names the descriptor of a process's shared memory file.
pub const VARIABLE: &str = "EVOSERVE_SHARED_MEMORY_FD";

/// The most bytes a process states, and its supervisor reads: room for about a thousand files.
pub const LIMIT: usize = 64 * 1024;

/// The prefix of the path of every file of NCCL's host shared memory.
const NCCL: &str = "/dev/shm/nccl-";

/// The shared memory file this process took ([`take`]), which [`state`] writes.
static FILE: OnceLock<File> = OnceLock::new();

/// A new shared memory file for one process to inherit ([`inherit`]): an empty anonymous file,
/// close-on-exec in this process.
///
/// # Errors
///
/// Fails when the file cannot be created.
pub fn create() -> io::Result<OwnedFd> {
    // SAFETY: the name is a NUL-terminated literal; a successful call returns a descriptor this
    // function owns.
    let descriptor =
        unsafe { libc::memfd_create(c"evoserve-shared-memory".as_ptr(), libc::MFD_CLOEXEC) };
    if descriptor < 0 {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: the descriptor was just created and is owned by nothing else.
    Ok(unsafe { OwnedFd::from_raw_fd(descriptor) })
}

/// Has the process `command` starts inherit `file` at its descriptor number, which [`VARIABLE`]
/// names in its environment.
///
/// The caller keeps `file` open until the spawn returned, and goes on holding it to [`release`]
/// what the process stated once it reaped the process. Close-on-exec is cleared only in the
/// forked child: no other process this one starts meanwhile inherits the file.
pub fn inherit(command: &mut Command, file: &OwnedFd) {
    command.env(VARIABLE, file.as_raw_fd().to_string());
    crate::inherit(command, [file.as_fd()]);
}

/// Takes the shared memory file this process's supervisor passed it, at the descriptor
/// [`VARIABLE`] names, so that [`state`] writes it; does nothing when the variable names none.
///
/// Call it first in `main`, before any thread starts: it removes the variable from the
/// environment, and the descriptor turns close-on-exec, so no process this one starts takes the
/// file for its own.
pub fn take() {
    let Some(descriptor) = std::env::var(VARIABLE)
        .ok()
        .and_then(|value| value.parse::<RawFd>().ok())
    else {
        return;
    };
    // SAFETY: no other thread exists yet to read the environment (the caller's obligation).
    unsafe { std::env::remove_var(VARIABLE) };
    // SAFETY: fcntl takes integers only; a descriptor this process does not hold fails the call.
    if unsafe { libc::fcntl(descriptor, libc::F_SETFD, libc::FD_CLOEXEC) } == -1 {
        return;
    }
    // SAFETY: the supervisor passed this descriptor for the shared memory file, and nothing else
    // in the process owns it.
    let _ = FILE.set(unsafe { File::from_raw_fd(descriptor) });
}

/// States the NCCL files this process maps that are still linked as the ones its supervisor
/// removes once it reaped the process: the file holds them alone from here on, one path a line,
/// as many as [`LIMIT`] holds. Does nothing in a process that took no file ([`take`]).
///
/// Call it as soon as each communicator formed, which is when NCCL creates the files of the
/// transports it connects as it forms, and whenever the process may hold more: every statement
/// reads the process's mappings anew. Threads may state at once: statements are taken one at a
/// time, so the file holds the newest one whole.
///
/// # Errors
///
/// Fails when the process's mappings cannot be read or the file cannot be written; the process
/// goes on, its files then left to the host.
pub fn state() -> io::Result<()> {
    let Some(file) = FILE.get() else {
        return Ok(());
    };
    // The mappings are read under the lock too, so a later statement never holds an older view.
    let _stating = crate::lock(&STATING);
    let maps = std::fs::read_to_string("/proc/self/maps")?;
    write(file, &linked(&maps))
}

/// Taken by each statement ([`state`]) for its read of the mappings and its write.
static STATING: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// The NCCL files that `maps`, a process's `/proc/<pid>/maps`, maps and that are still linked,
/// each once, in order.
fn linked(maps: &str) -> Vec<PathBuf> {
    let mut paths: Vec<PathBuf> = maps
        .lines()
        .filter_map(mapped)
        // A file unlinked since it was mapped is named with " (deleted)" after its path.
        .filter(|(path, rest)| path.starts_with(NCCL) && rest.is_empty())
        .map(|(path, _)| PathBuf::from(path))
        .collect();
    paths.sort();
    paths.dedup();
    paths
}

/// The path of the file a line of `/proc/<pid>/maps` maps, and what the line states after it;
/// `None` for an anonymous mapping. The path is the sixth field, after the address range, the
/// permissions, the offset, the device and the inode.
fn mapped(line: &str) -> Option<(&str, &str)> {
    let mut rest = line;
    for _ in 0..5 {
        rest = rest.trim_start().split_once(char::is_whitespace)?.1;
    }
    let rest = rest.trim_start();
    if rest.is_empty() {
        return None;
    }
    // NCCL's paths hold no white space, so the path ends at the first.
    Some(match rest.split_once(char::is_whitespace) {
        Some((path, after)) => (path, after.trim()),
        None => (rest, ""),
    })
}

/// Writes `paths`, one a line, as `file`'s whole content, as many as fit in [`LIMIT`] bytes.
fn write(file: &File, paths: &[PathBuf]) -> io::Result<()> {
    let mut text = String::new();
    for path in paths {
        let line = format!("{}\n", path.display());
        if text.len() + line.len() > LIMIT {
            break;
        }
        text.push_str(&line);
    }
    file.write_all_at(text.as_bytes(), 0)?;
    file.set_len(text.len() as u64)
}

/// Removes every NCCL file that the process that inherited `file` stated ([`state`]), which its
/// supervisor reaped, that is still linked and that no process of the host maps; returns the ones
/// it removed. Call it once nothing of the process's session is left.
///
/// A stated path outside NCCL's files is ignored, and so is every file a process this one may
/// read the mappings of still maps: a rank of the same communicator in another process holds it
/// until it ends in turn. A file that cannot be read or removed is left as it is.
pub fn release(file: &OwnedFd) -> Vec<PathBuf> {
    // A stated file is removed only as a regular file directly in `/dev/shm` named as NCCL names
    // its files: a statement never makes the daemon remove anything else.
    let stated: Vec<PathBuf> = read(file)
        .lines()
        .map(PathBuf::from)
        .filter(|path| is_nccl_file(path))
        .filter(|path| {
            std::fs::symlink_metadata(path).is_ok_and(|metadata| metadata.file_type().is_file())
        })
        .collect();
    if stated.is_empty() {
        return Vec::new();
    }

    let mapped = mapped_anywhere();
    stated
        .into_iter()
        .filter(|path| !mapped.contains(path))
        .filter(|path| std::fs::remove_file(path).is_ok())
        .collect()
}

/// Whether `path` names a file directly in `/dev/shm` whose name is NCCL's.
fn is_nccl_file(path: &Path) -> bool {
    path.parent() == Some(Path::new("/dev/shm"))
        && path
            .file_name()
            .and_then(|name| name.to_str())
            .is_some_and(|name| name.starts_with("nccl-") && name.len() > "nccl-".len())
}

/// The NCCL files, still linked, that any process this one may read the mappings of maps now.
fn mapped_anywhere() -> std::collections::BTreeSet<PathBuf> {
    let Ok(processes) = std::fs::read_dir("/proc") else {
        return std::collections::BTreeSet::new();
    };
    processes
        .filter_map(|entry| {
            let entry = entry.ok()?;
            entry.file_name().to_str()?.parse::<u32>().ok()?;
            std::fs::read_to_string(entry.path().join("maps")).ok()
        })
        .flat_map(|maps| linked(&maps))
        .collect()
}

/// At most [`LIMIT`] bytes of what the process that inherited `file` stated, read as UTF-8 with
/// any invalid sequence replaced; empty when it stated nothing or the file cannot be read.
fn read(file: &OwnedFd) -> String {
    let Ok(reading) = file.try_clone().map(File::from) else {
        return String::new();
    };
    let mut bytes = vec![0; LIMIT];
    let mut filled = 0;
    while filled < bytes.len() {
        match reading.read_at(&mut bytes[filled..], filled as u64) {
            Ok(0) => break,
            Ok(read) => filled += read,
            Err(error) if error.kind() == io::ErrorKind::Interrupted => {}
            Err(_) => break,
        }
    }
    bytes.truncate(filled);
    String::from_utf8_lossy(&bytes).into_owned()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A statement names each NCCL file a process maps once, and only those still linked: a file
    /// NCCL unlinked once every peer mapped it is gone already, and other mappings are not NCCL's.
    #[test]
    fn a_statement_names_the_linked_nccl_files_once() {
        let maps = "\
7f00000000-7f02000000 rw-s 00000000 00:1a 101 /dev/shm/nccl-AbC123
7f02000000-7f04000000 rw-s 00000000 00:1a 101 /dev/shm/nccl-AbC123
7f04000000-7f06000000 rw-s 00000000 00:1a 102 /dev/shm/nccl-Gone12 (deleted)
7f06000000-7f08000000 rw-s 00000000 00:1a 103 /dev/shm/cuda.shm.0.42.1
7f08000000-7f0a000000 r--p 00000000 08:01 104 /usr/lib/libnccl.so.2
7f0a000000-7f0c000000 rw-p 00000000 00:00 0
7f0c000000-7f0e000000 rw-s 00000000 00:1a 105 /dev/shm/nccl-Zz9yX8
";
        assert_eq!(
            linked(maps),
            [
                PathBuf::from("/dev/shm/nccl-AbC123"),
                PathBuf::from("/dev/shm/nccl-Zz9yX8"),
            ]
        );
    }

    /// A file in `/dev/shm` of this test, named as NCCL names its files, removed when dropped.
    struct Segment(PathBuf);

    impl Segment {
        fn new(name: &str) -> Self {
            let path = PathBuf::from(format!(
                "/dev/shm/nccl-evoserve-{}-{name}",
                std::process::id()
            ));
            std::fs::write(&path, [0_u8; 4096]).unwrap();
            Self(path)
        }
    }

    impl Drop for Segment {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    /// The daemon removes the NCCL files a reaped process stated that no process maps, and keeps
    /// one a living process maps, which is that process's to release, and anything that is not
    /// one of NCCL's files, whatever the process stated.
    #[test]
    fn a_release_removes_the_stated_files_no_process_maps() {
        let left = Segment::new("left");
        let shared = Segment::new("shared");
        let unstated = Segment::new("unstated");
        let other = tempfile::NamedTempFile::new().unwrap();

        // This process maps `shared`, as a living rank of the same communicator would.
        let file = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(&shared.0)
            .unwrap();
        // SAFETY: maps a 4096-byte file this test created, shared, for the test's duration.
        let mapping = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                4096,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED,
                file.as_raw_fd(),
                0,
            )
        };
        assert_ne!(mapping, libc::MAP_FAILED);

        let statement = create().unwrap();
        let writer = File::from(statement.try_clone().unwrap());
        write(
            &writer,
            &[left.0.clone(), shared.0.clone(), other.path().to_owned()],
        )
        .unwrap();

        assert_eq!(release(&statement), std::slice::from_ref(&left.0));
        assert!(!left.0.exists());
        assert!(shared.0.exists());
        assert!(unstated.0.exists());
        assert!(other.path().exists());

        // SAFETY: unmaps the mapping made above, which nothing else uses.
        unsafe { libc::munmap(mapping, 4096) };
    }
}
