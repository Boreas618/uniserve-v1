//! The executable image of an HLSE process: the path it was installed at, and a copy of it
//! resident in this host's memory that an exec runs.
//!
//! An installation may lie on a network file system, whose client drops the cached pages of a
//! file it has not read for a while (a Lustre client discards them when it cancels the file's
//! idle lock), however much memory the host has. A process started from such a file reads every
//! page it has not touched yet from the file system's servers as it touches it, one page fault
//! at a time, for as long as those servers take. A daemon's exec starts the next image with the
//! deployment stopped at a boundary and its members' leases running, so the next image is
//! executed from a [`resident`] copy instead: a sealed memory file holding the image's bytes,
//! named by the path the image was installed at. A process copies its own image once, as it
//! starts and on a thread of its own ([`prepare_running`]), while the image's pages are still
//! cached from its start.
//!
//! A process running from a resident copy names itself by that installed path
//! ([`installed_path`]): the programs installed beside it, its sysroot's prefix and the image the
//! members of a deployment execute are found from there, as for a process started from the file
//! itself. The kernel names the executable of such a process `/memfd:<installed path> (deleted)`
//! (`/proc/self/exe`); so does it for the processes the process starts from its own executable,
//! which run from the same resident copy.

use std::ffi::CString;
use std::fs::File;
use std::io;
use std::os::fd::OwnedFd;
use std::os::unix::ffi::OsStrExt as _;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use rustix::fs::{MemfdFlags, SealFlags};

/// What the kernel prefixes the name of a memory file with where it names the file as a path.
const MEMORY_FILE: &[u8] = b"/memfd:";

/// What the kernel appends to the path of an executable whose file has no name in a directory,
/// as a memory file has none.
const UNLINKED: &[u8] = b" (deleted)";

/// The longest name a memory file takes (`NAME_MAX` less the kernel's `memfd:` prefix).
const NAME_LIMIT: usize = 249;

/// The path the running process's executable was installed at: the file itself, or the file a
/// [`resident`] copy it runs from was made of.
///
/// # Errors
///
/// Fails when the kernel does not name the running executable (`/proc/self/exe`).
pub fn installed_path() -> io::Result<PathBuf> {
    std::env::current_exe().map(|running| installed_path_of(&running))
}

/// The path an executable the kernel names `running` (a `/proc/<pid>/exe` link's target) was
/// installed at: the path of the file a [`resident`] copy was made of, or `running` itself for
/// any other executable.
pub fn installed_path_of(running: &Path) -> PathBuf {
    running
        .as_os_str()
        .as_bytes()
        .strip_prefix(MEMORY_FILE)
        .and_then(|name| name.strip_suffix(UNLINKED))
        // Only an absolute path names an installation; another memory file is not a copy.
        .filter(|name| name.starts_with(b"/"))
        .map_or_else(
            || running.to_path_buf(),
            |name| PathBuf::from(std::ffi::OsStr::from_bytes(name)),
        )
}

/// A copy of the executable installed at `path`, resident in this host's memory: a memory file
/// named by `path` that holds the file's bytes, sealed against any change, which an exec runs
/// (`fexecve`) without reading the file system `path` lies on again.
///
/// # Errors
///
/// Fails when `path` is not absolute or is longer than a memory file's name holds
/// (`InvalidInput`), when the file cannot be read, and when the host cannot create an executable
/// memory file (`MFD_EXEC`, Linux 6.3) or has not the memory for it.
pub fn resident(path: &Path) -> io::Result<OwnedFd> {
    let name = memory_name(path)?;
    let mut source = File::open(path)?;
    copy(&mut source, &name, path)
}

/// A copy of the running executable resident in this host's memory ([`resident`]), named by the
/// path it was installed at ([`installed_path`]): the running executable itself when it runs
/// from such a copy already. Its bytes are the running executable's, also when the file at the
/// installed path was replaced since.
///
/// The copy is made once per process, by [`prepare_running`] at its start or else by the first
/// call, and each call returns a descriptor of it: the copy is sealed, so every descriptor runs
/// and reads the same bytes. A call made before the copy is complete waits for it.
///
/// # Errors
///
/// As [`resident`], and when the running executable cannot be opened.
pub fn resident_running() -> io::Result<OwnedFd> {
    match RUNNING.get_or_init(|| copy_running().map_err(|error| (error.kind(), error.to_string())))
    {
        Ok(copy) => copy.try_clone(),
        Err((kind, message)) => Err(io::Error::new(*kind, message.clone())),
    }
}

/// Makes the running executable's resident copy ([`resident_running`]) on a thread of its own,
/// so that no later step waits on reading the image: a process calls this as it starts, while
/// the pages of its image are still cached from its own start, rather than at an exec that may
/// come after the file system dropped them.
pub fn prepare_running() {
    let prepared = std::thread::Builder::new()
        .name("image".to_owned())
        .spawn(|| {
            if let Err(error) = resident_running() {
                tracing::warn!(%error, "the running image could not be copied into memory");
            }
        });
    if let Err(error) = prepared {
        tracing::warn!(%error, "no thread copies the running image into memory ahead of time");
    }
}

/// The running executable's resident copy, once made, or why it could not be: the error's kind
/// and message, which every later call reports again.
static RUNNING: OnceLock<Result<OwnedFd, (io::ErrorKind, String)>> = OnceLock::new();

/// Copies the running executable into memory, or opens it when it runs from a copy already.
fn copy_running() -> io::Result<OwnedFd> {
    let running = std::env::current_exe()?;
    let installed = installed_path_of(&running);
    let mut own = File::open("/proc/self/exe")?;
    if installed != running {
        return Ok(own.into());
    }
    let name = memory_name(&installed)?;
    copy(&mut own, &name, &installed)
}

/// The name of the memory file a resident copy of the executable installed at `installed` is:
/// the path itself, which must be absolute and fit a memory file's name.
fn memory_name(installed: &Path) -> io::Result<CString> {
    let name = installed.as_os_str().as_bytes();
    if !installed.is_absolute() || name.len() > NAME_LIMIT {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!(
                "{} is no absolute path of at most {NAME_LIMIT} bytes, which a resident copy of \
                 an executable is named by",
                installed.display()
            ),
        ));
    }
    CString::new(name).map_err(|error| io::Error::new(io::ErrorKind::InvalidInput, error))
}

/// Copies `source`, the executable installed at `installed`, into a sealed memory file named
/// `name`.
fn copy(source: &mut File, name: &CString, installed: &Path) -> io::Result<OwnedFd> {
    // Executable, and sealable so that nothing changes the image once copied.
    let memory = rustix::fs::memfd_create(
        name.as_c_str(),
        MemfdFlags::CLOEXEC | MemfdFlags::ALLOW_SEALING | MemfdFlags::EXEC,
    )?;
    let mut copied = File::from(memory);
    // The whole image is allocated before a byte is copied, so a host without the memory fails
    // here rather than at a page the exec touches later.
    let length = source.metadata()?.len();
    rustix::fs::fallocate(&copied, rustix::fs::FallocateFlags::empty(), 0, length)?;
    let written = io::copy(source, &mut copied)?;
    if written != length {
        return Err(io::Error::new(
            io::ErrorKind::UnexpectedEof,
            format!(
                "{} changed while it was copied: {written} bytes of {length}",
                installed.display()
            ),
        ));
    }
    rustix::fs::fcntl_add_seals(
        &copied,
        SealFlags::SEAL | SealFlags::SHRINK | SealFlags::GROW | SealFlags::WRITE | SealFlags::EXEC,
    )?;
    // Its reader starts at the image's first byte, as it would on the file.
    io::Seek::rewind(&mut copied)?;
    Ok(copied.into())
}

#[cfg(test)]
mod tests {
    use std::os::fd::AsRawFd as _;
    use std::process::Command;

    use super::*;

    /// A resident copy of an executable runs as the file does, from memory, and the process it
    /// runs as names itself by the path the copy was made of; an executable the kernel names
    /// otherwise is named as it is.
    #[test]
    fn a_resident_copy_runs_and_names_the_path_it_was_installed_at() {
        let installed = Path::new("/bin/readlink");
        let copy = resident(installed).unwrap();
        // The kernel resolves the path before the exec closes the descriptor in the child.
        let program = format!("/proc/self/fd/{}", copy.as_raw_fd());
        let output = Command::new(&program)
            .arg("/proc/self/exe")
            .output()
            .unwrap();
        assert!(output.status.success(), "{output:?}");
        let named = PathBuf::from(std::ffi::OsStr::from_bytes(output.stdout.trim_ascii_end()));
        assert!(
            named.as_os_str().as_bytes().starts_with(MEMORY_FILE),
            "the copy runs from memory: {}",
            named.display()
        );
        assert_eq!(installed_path_of(&named), installed);

        for other in ["/usr/bin/true", "/memfd:hlse-media (deleted)"] {
            assert_eq!(installed_path_of(Path::new(other)), Path::new(other));
        }
    }

    /// A resident copy holds the file's bytes and takes no change.
    #[test]
    fn a_resident_copy_holds_the_file_s_bytes_and_is_sealed() {
        use std::io::{Read as _, Seek as _, Write as _};

        let installed = Path::new("/bin/readlink");
        let mut copy = File::from(resident(installed).unwrap());
        let mut bytes = Vec::new();
        copy.read_to_end(&mut bytes).unwrap();
        assert!(
            bytes == std::fs::read(installed).unwrap(),
            "the copy differs from the file"
        );

        copy.rewind().unwrap();
        copy.write_all(b"changed")
            .expect_err("a sealed copy takes no write");
        copy.set_len(1).expect_err("a sealed copy keeps its length");
    }

    /// A path a memory file cannot be named by is refused before anything is copied.
    #[test]
    fn a_relative_or_overlong_path_is_refused() {
        for refused in [
            PathBuf::from("bin/readlink"),
            Path::new("/").join("d".repeat(NAME_LIMIT)),
        ] {
            let error = resident(&refused).unwrap_err();
            assert_eq!(
                error.kind(),
                io::ErrorKind::InvalidInput,
                "{}",
                refused.display()
            );
        }
    }
}
