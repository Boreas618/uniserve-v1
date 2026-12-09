//! Host shared memory primitives: physically backed anonymous memory files ([`anonymous`],
//! [`seal`], [`sealed`]) and supervised-process NCCL `/dev/shm` tracking ([`create`], [`inherit`],
//! [`take`], [`state`], [`ChildSection`], [`release`]).
//!
//! # Anonymous sealed memory files
//!
//! [`anonymous`] allocates a physically reserved unnamed `memfd` (`memfd_create` + `fallocate`)
//! that crosses processes strictly by descriptor (`SCM_RIGHTS`) and is freed by the kernel with
//! its last descriptor or mapping. [`seal`] freezes its contents against writes and resizing, and
//! [`sealed`] verifies those seals before mapping.
//!
//! # NCCL shared memory reclamation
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
//! each statement replacing the one before. The daemon reads the file once it reaped the process,
//! when nothing of the process's session is left, and removes each stated file that is still
//! linked and that no process of the host maps ([`release`]): a process that ended in order left
//! none of them, and a file a living process maps (another process's rank of the same
//! communicator) is that process's to release.
//!
//! A supervised process that starts a child of its own forming communicators of its own (an
//! engine's shadow/sanitizer worker, which stays in the engine's session) lends it the file's
//! second section ([`ChildSection`]): the child takes it as the process took the file, and its
//! statements fill that section alone. The process releases what the child stated each time it
//! reaped one ([`ChildSection::release`]), and the daemon's release reads both sections, so the
//! child's files are removed however the child or the process ends.
//!
//! The file holds two sections of [`SECTION`] bytes, the process's first and its child's second;
//! each statement fills its section whole, the paths one a line and the rest of the section line
//! ends, so the file reads as lines of paths from its start whichever sections were stated. Only
//! NCCL's files are stated and removed: other files of `/dev/shm`, such as the host storage a
//! Storage Server keeps for the processes after this one, outlive the process by design.
//!
//! The file is bounded on both sides: a process states at most [`SECTION`] bytes, and the daemon
//! reads no more than [`LIMIT`] whatever the processes wrote. A process its supervisor passed no
//! file states nothing, and a process that ignores the variable leaves the file empty, so either
//! side may be of another build.

use std::fs::File;
use std::io;
use std::os::fd::{AsFd, AsRawFd as _, BorrowedFd, OwnedFd, RawFd};
use std::os::unix::fs::FileExt as _;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::OnceLock;

use rustix::fs::{FallocateFlags, MemfdFlags, SealFlags};

/// The seals of a file whose contents are final: no write, no growth, no shrinking, and no seal
/// removed or added after them.
const FINAL_SEALS: SealFlags = SealFlags::WRITE
    .union(SealFlags::GROW)
    .union(SealFlags::SHRINK)
    .union(SealFlags::SEAL);

/// A physically reserved writable anonymous memory file (`memfd_create` + `fallocate`) wrapped by
/// `service` so higher-layer crates (such as `proto`) can stream bytes into shared memory and seal
/// it into an immutable [`OwnedFd`] without touching `std::fs::File` directly.
#[derive(Debug)]
pub struct AnonymousFile(File);

impl AnonymousFile {
    /// Allocates `size` bytes of physically reserved anonymous shared memory (`memfd_create`).
    ///
    /// # Errors
    ///
    /// Fails as [`anonymous`] does.
    pub fn new(size: usize) -> io::Result<Self> {
        anonymous(size).map(Self)
    }

    /// Seals the file against further writes, resizing, and seal changes, returning its owned
    /// descriptor for read-only mapping or `SCM_RIGHTS` transfer.
    ///
    /// # Errors
    ///
    /// Fails as [`seal`] does.
    pub fn seal(self) -> io::Result<OwnedFd> {
        seal(&self.0)?;
        Ok(OwnedFd::from(self.0))
    }
}

impl io::Write for AnonymousFile {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.0.write(buf)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.0.flush()
    }
}

impl AsFd for AnonymousFile {
    fn as_fd(&self) -> BorrowedFd<'_> {
        self.0.as_fd()
    }
}

/// Allocates `size` bytes of physically reserved anonymous shared memory (`memfd_create`) and
/// returns its writable descriptor.
///
/// The memory has no name: it reaches another process only as a descriptor passed beside a
/// message (`SCM_RIGHTS`), and the kernel frees it once the last descriptor and the last mapping
/// of it are gone, so nothing outlives a process that crashes. The file admits seals ([`seal`]).
///
/// # Errors
///
/// Fails when `size` is zero or does not fit a file offset, or when the kernel refuses the file or
/// its storage.
pub fn anonymous(size: usize) -> io::Result<File> {
    if size == 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "shared memory must not be empty",
        ));
    }
    // A file's length is a signed offset (`off_t`).
    if i64::try_from(size).is_err() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "shared memory is too large",
        ));
    }

    let descriptor = rustix::fs::memfd_create(
        c"hlse-media",
        MemfdFlags::CLOEXEC | MemfdFlags::ALLOW_SEALING,
    )?;
    let file = File::from(descriptor);
    reserve(&file, size as u64)?;
    Ok(file)
}

/// Seals `file`, an [`anonymous`] file whose contents are final, against writes, size changes and
/// further seals. A writable shared mapping of it must not exist.
///
/// # Errors
///
/// When the kernel refuses a seal: the file admits none, or a writable mapping of it exists.
pub fn seal(file: &File) -> io::Result<()> {
    rustix::fs::fcntl_add_seals(file, FINAL_SEALS)?;
    Ok(())
}

/// Whether the file `descriptor` names is sealed against writes and size changes, as [`seal`]
/// leaves it.
///
/// # Errors
///
/// When the kernel cannot read the file's seals.
pub fn sealed(descriptor: &impl AsFd) -> io::Result<bool> {
    let seals = rustix::fs::fcntl_get_seals(descriptor)?;
    Ok(seals.contains(SealFlags::WRITE | SealFlags::GROW | SealFlags::SHRINK))
}

/// Reserves `length` bytes of pages for `file` before anyone maps it writable: a sparse
/// allocation can otherwise raise SIGBUS during a later mapped write. A memory file supports
/// `fallocate` itself, which is what `posix_fallocate` calls for it.
fn reserve(file: &File, length: u64) -> io::Result<()> {
    rustix::fs::fallocate(file, FallocateFlags::empty(), 0, length)?;
    Ok(())
}

/// The environment variable that names the descriptor of a process's shared memory file.
pub const VARIABLE: &str = "HLSE_SHARED_MEMORY_FD";

/// The environment variable that names the section of the file a process states in: `1` for a
/// child its supervised process lent the file's second section ([`ChildSection`]); a process
/// whose environment names none states in the first.
pub const SECTION_VARIABLE: &str = "HLSE_SHARED_MEMORY_SECTION";

/// The most bytes the processes state together, and the supervisor reads: room for about two
/// thousand files.
pub const LIMIT: usize = 64 * 1024;

/// The bytes of each of the file's two sections: the supervised process's, at the file's start,
/// and its child's, after it.
pub const SECTION: usize = LIMIT / 2;

/// The prefix of the path of every file of NCCL's host shared memory.
const NCCL: &str = "/dev/shm/nccl-";

/// The shared memory file this process took ([`take`]), which [`state`] writes, and the offset of
/// the section it states in.
static FILE: OnceLock<(File, u64)> = OnceLock::new();

/// A new shared memory file for one process to inherit ([`inherit`]): an empty anonymous file,
/// close-on-exec in this process.
///
/// # Errors
///
/// Fails when the file cannot be created.
pub fn create() -> io::Result<OwnedFd> {
    crate::memfd(c"hlse-shared-memory")
}

/// Has the process `command` starts inherit `file` at its descriptor number, which [`VARIABLE`]
/// names in its environment.
///
/// The caller keeps `file` open until the spawn returned, and goes on holding it to [`release`]
/// what the process stated once it reaped the process. Close-on-exec is cleared only in the
/// forked child: no other process this one starts meanwhile inherits the file.
pub fn inherit(command: &mut impl crate::ProcessCommand, file: &OwnedFd) {
    let number = file.as_raw_fd().to_string();
    command
        .env(VARIABLE.as_ref(), number.as_ref())
        .env_remove(SECTION_VARIABLE.as_ref())
        .inherit(file.as_fd());
}

/// Takes the shared memory file this process's supervisor passed it, at the descriptor
/// [`VARIABLE`] names, in the section [`SECTION_VARIABLE`] names, so that [`state`] writes it;
/// does nothing when the variable names none.
///
/// Call it first in `main`, before any thread starts: it removes both variables from the
/// environment, and the descriptor turns close-on-exec, so no process this one starts takes the
/// file for its own.
pub fn take() {
    let descriptor = std::env::var(VARIABLE)
        .ok()
        .and_then(|value| value.parse::<RawFd>().ok());
    let section = std::env::var(SECTION_VARIABLE)
        .ok()
        .map_or(Some(0), |value| value.parse::<u64>().ok());
    crate::os::remove_env_if_single_threaded(VARIABLE);
    crate::os::remove_env_if_single_threaded(SECTION_VARIABLE);
    let (Some(descriptor), Some(section @ (0 | 1))) = (descriptor, section) else {
        return;
    };
    let Ok(owned) = crate::take_inherited_fd(descriptor) else {
        return;
    };
    let _ = FILE.set((File::from(owned), section * SECTION as u64));
}

/// States the NCCL files this process maps that are still linked as the ones its supervisor
/// removes once it reaped the process: its section of the file holds them alone from here on,
/// one path a line, as many as [`SECTION`] holds. Does nothing in a process that took no file
/// ([`take`]).
///
/// Call it as soon as each communicator formed, which is when NCCL creates the files of the
/// transports it connects as it forms, and whenever the process may hold more: every statement
/// reads the process's mappings anew. Threads may state at once: statements are taken one at a
/// time, so the section holds the newest one whole.
///
/// # Errors
///
/// Fails when the process's mappings cannot be read or the file cannot be written; the process
/// goes on, its files then left to the host.
pub fn state() -> io::Result<()> {
    let Some((file, offset)) = FILE.get() else {
        return Ok(());
    };
    // The mappings are read under the lock too, so a later statement never holds an older view.
    let _stating = crate::lock(&STATING);
    let maps = std::fs::read_to_string("/proc/self/maps")?;
    write(file, *offset, &linked(&maps))
}

/// Taken by each statement ([`state`]) for its read of the mappings and its write.
static STATING: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// The second section of this process's shared memory file, which a child process of its own
/// states in, as a process states in the first ([`state`]).
///
/// The child is the process's to supervise: it inherits the section with [`Self::inherit`], and
/// the process removes what the child stated once it reaped it ([`Self::release`]). Should the
/// process end first, its own supervisor's [`release`] reads the child's section with the
/// process's, once nothing of the process's session is left.
pub struct ChildSection {
    file: File,
}

impl ChildSection {
    /// The child section of the file this process took ([`take`]); `None` when it took none, or
    /// when it is itself a child that states in a child section.
    pub fn of_this_process() -> Option<Self> {
        let (file, offset) = FILE.get()?;
        if *offset != 0 {
            return None;
        }
        file.try_clone().ok().map(|file| Self { file })
    }

    /// The child section of `file`, a shared memory file the caller holds ([`create`]), as a
    /// supervisor that lends one section of its own file holds it.
    pub fn new(file: OwnedFd) -> Self {
        Self {
            file: File::from(file),
        }
    }

    /// Has the process `command` starts inherit the file, stating in this section ([`take`]).
    /// Close-on-exec is cleared only in the forked child, as [`inherit`] clears it.
    pub fn inherit(&self, command: &mut Command) {
        command.env(VARIABLE, self.file.as_raw_fd().to_string());
        command.env(SECTION_VARIABLE, "1");
        crate::inherit(command, [self.file.as_fd()]);
    }

    /// Adds to the section the NCCL files process `pid`, the child, maps or holds open now and
    /// that are still linked: the files of a communicator it was forming when it is to be killed,
    /// which NCCL creates before the child can state them. Call it with the child stopped
    /// (`SIGSTOP`), so it creates none between this reading and its end.
    ///
    /// # Errors
    ///
    /// Fails when the section cannot be written; a process this one cannot read adds nothing.
    pub fn state_held_by(&self, pid: i32) -> io::Result<()> {
        let process = PathBuf::from(format!("/proc/{pid}"));
        let mut held = std::fs::read_to_string(process.join("maps"))
            .map(|maps| linked(&maps))
            .unwrap_or_default();
        // A file NCCL created and has not mapped yet is held by a descriptor alone.
        if let Ok(descriptors) = std::fs::read_dir(process.join("fd")) {
            held.extend(
                descriptors
                    .flatten()
                    .filter_map(|entry| std::fs::read_link(entry.path()).ok())
                    .filter(|path| is_nccl_file(path)),
            );
        }
        if held.is_empty() {
            return Ok(());
        }

        let _stating = crate::lock(&STATING);
        let bytes = read_at(&self.file, SECTION as u64, SECTION);
        let mut paths: Vec<PathBuf> = stated(&String::from_utf8_lossy(&bytes)).collect();
        paths.extend(held);
        paths.sort();
        paths.dedup();
        write(&self.file, SECTION as u64, &paths)
    }

    /// Removes every NCCL file the child stated that is still linked and that no process of the
    /// host maps, as [`release`] does, and keeps in the section only what is left of them, so a
    /// child started after it states into a section that names nothing it did not map. Returns
    /// the files it removed.
    ///
    /// Call it once the child that stated in the section was reaped.
    pub fn release(&self) -> Vec<PathBuf> {
        let bytes = read_at(&self.file, SECTION as u64, SECTION);
        let text = String::from_utf8_lossy(&bytes);
        let removed = remove_unmapped(&text);

        let _stating = crate::lock(&STATING);
        let kept: Vec<PathBuf> = stated(&text).filter(|path| path.exists()).collect();
        // A section that cannot be written still names files that are gone or still mapped: a
        // later release skips both.
        let _ = write(&self.file, SECTION as u64, &kept);
        removed
    }
}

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

/// Writes `paths`, one a line, as the whole section of `file` that starts at `offset`: as many as
/// fit in [`SECTION`] bytes, the rest of the section line ends, so the section never leaves a
/// fragment of a longer statement before it or a hole before the section after it.
fn write(file: &File, offset: u64, paths: &[PathBuf]) -> io::Result<()> {
    let mut text = Vec::with_capacity(SECTION);
    for path in paths {
        let line = format!("{}\n", path.display());
        if text.len() + line.len() > SECTION {
            break;
        }
        text.extend_from_slice(line.as_bytes());
    }
    text.resize(SECTION, b'\n');
    file.write_all_at(&text, offset)
}

/// Removes every NCCL file that the process that inherited `file` stated ([`state`]), and the
/// child it lent the file's second section ([`ChildSection`]), which its supervisor reaped, that
/// is still linked and that no process of the host maps; returns the ones it removed. Call it
/// once nothing of the process's session is left.
///
/// A stated path outside NCCL's files is ignored, and so is every file a process this one may
/// read the mappings of still maps: a rank of the same communicator in another process holds it
/// until it ends in turn. A file that cannot be read or removed is left as it is.
pub fn release(file: &OwnedFd) -> Vec<PathBuf> {
    let Ok(reading) = file.try_clone().map(File::from) else {
        return Vec::new();
    };
    let bytes = read_at(&reading, 0, LIMIT);
    remove_unmapped(&String::from_utf8_lossy(&bytes))
}

/// The NCCL files `text`, statements, names: a file removed only as a regular file directly in
/// `/dev/shm` named as NCCL names its files, so a statement never makes the supervisor remove
/// anything else. The part of a section never written reads as NUL bytes, which no path holds.
fn stated(text: &str) -> impl Iterator<Item = PathBuf> + '_ {
    text.lines()
        .map(|line| PathBuf::from(line.trim_matches('\0')))
        .filter(|path| is_nccl_file(path))
        .filter(|path| {
            std::fs::symlink_metadata(path).is_ok_and(|metadata| metadata.file_type().is_file())
        })
}

/// Removes each file `text` states ([`stated`]) that no process of the host maps; returns the
/// ones it removed.
fn remove_unmapped(text: &str) -> Vec<PathBuf> {
    let stated: Vec<PathBuf> = stated(text).collect();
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

/// At most `length` bytes of `file` from `offset`, fewer where the file ends; empty when it cannot
/// be read.
fn read_at(file: &File, offset: u64, length: usize) -> Vec<u8> {
    let mut bytes = vec![0; length];
    let mut filled = 0;
    while filled < bytes.len() {
        match file.read_at(&mut bytes[filled..], offset + filled as u64) {
            Ok(0) => break,
            Ok(read) => filled += read,
            Err(error) if error.kind() == io::ErrorKind::Interrupted => {}
            Err(_) => break,
        }
    }
    bytes.truncate(filled);
    bytes
}

#[cfg(test)]
mod tests {
    use std::io::Write as _;

    use super::*;

    #[test]
    fn anonymous_file_seals_against_writes() {
        assert_eq!(
            anonymous(0).unwrap_err().kind(),
            io::ErrorKind::InvalidInput
        );
        let mut file = anonymous(16).unwrap();
        assert!(!sealed(&file).unwrap());
        file.write_all(b"0123456789abcdef").unwrap();
        seal(&file).unwrap();
        assert!(sealed(&file).unwrap());
        assert!(file.write_all(b"x").is_err());
    }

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
            let path = PathBuf::from(format!("/dev/shm/nccl-hlse-{}-{name}", std::process::id()));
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
            0,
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

    /// A child's statements fill the file's second section and leave the process's first: the
    /// process removes what its reaped child stated and nothing the process stated itself, and a
    /// supervisor's release of the whole file removes both, whichever section was stated first.
    #[test]
    fn a_child_states_in_its_own_section_which_both_releases_read() {
        let own = Segment::new("own");
        let child = Segment::new("child");
        let statement = create().unwrap();
        let section = ChildSection::new(statement.try_clone().unwrap());
        let writer = File::from(statement.try_clone().unwrap());

        // The child states before the process does: the first section is a hole until then.
        write(&writer, SECTION as u64, std::slice::from_ref(&child.0)).unwrap();
        write(&writer, 0, std::slice::from_ref(&own.0)).unwrap();

        assert_eq!(section.release(), std::slice::from_ref(&child.0));
        assert!(!child.0.exists());
        assert!(own.0.exists());
        // The section names nothing once released; the process's statement stands.
        assert_eq!(release(&statement), std::slice::from_ref(&own.0));

        // A child that states into a file whose first section was never written is still read.
        let child = Segment::new("child-alone");
        let statement = create().unwrap();
        let writer = File::from(statement.try_clone().unwrap());
        write(&writer, SECTION as u64, std::slice::from_ref(&child.0)).unwrap();
        assert_eq!(release(&statement), std::slice::from_ref(&child.0));
    }
}
