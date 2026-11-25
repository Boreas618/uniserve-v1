//! The programs an EvoServe process starts that are installed apart from it, and how a process
//! finds one ([`Program::locate`]).
//!
//! A program is found by the first of:
//!
//! 1. the path its environment variable names ([`Program::variable`]): a path named there that is
//!    not an executable file is an error, never a reason to look elsewhere;
//! 2. the directory of the running executable (its own file, `/proc/self/exe`), where an
//!    installation into the same environment places it;
//! 3. the directories of `PATH`, in order.
//!
//! A program found nowhere is a [`Missing`] error, which names where it was looked for and how the
//! program is provided ([`Program::provision`]); no caller substitutes anything for it.

use std::ffi::OsString;
use std::fmt;
use std::os::unix::fs::PermissionsExt as _;
use std::path::{Path, PathBuf};

/// A program an EvoServe process starts as its child and that may be installed apart from it.
#[derive(Clone, Copy, Debug)]
pub struct Program {
    /// The program's file name.
    pub name: &'static str,
    /// The environment variable that names the program's path explicitly.
    pub variable: &'static str,
    /// What the program serves and how a host provides it, stated in every [`Missing`] error.
    pub provision: &'static str,
}

/// The media component: the `evoserve-media` process that probes, decodes, encodes and muxes
/// audio and video through FFmpeg (images are read in the calling process, without it). It
/// links an FFmpeg built with libx264, which makes it a work under the GNU GPL, version 3 or
/// later, so it is distributed apart from EvoServe and installed only by a host that serves
/// video (`backends/media/README.md`).
pub const MEDIA: Program = Program {
    name: "evoserve-media",
    variable: "EVOSERVE_MEDIA_BIN",
    provision: "video generation and audio or video inputs need the media component \
                `evoserve-media`, an optional component licensed under the \
                GPL-3.0-or-later and distributed apart from EvoServe; install the \
                `evoserve-media` package into this environment, or build it from source \
                (`cargo build --release -p media --bin evoserve-media --features vendored`) and \
                put it on PATH or name it with EVOSERVE_MEDIA_BIN (docs/configuration.md, \
                \"Media component\")",
};

/// Why a [`Program`] was not found.
#[derive(Debug, thiserror::Error)]
pub enum Missing {
    /// The program's environment variable names a path that is not an executable file.
    #[error("{variable} names {path}, which is not an executable file; {provision}", path = path.display())]
    Named {
        /// The environment variable.
        variable: &'static str,
        /// The path it names.
        path: PathBuf,
        /// The program's [`Program::provision`].
        provision: &'static str,
    },
    /// The program is neither named, beside the running executable, nor on `PATH`.
    #[error(
        "`{name}` is not installed: {variable} is unset and it is neither beside this \
         executable{beside} nor on PATH; {provision}",
        beside = Beside(beside.as_deref())
    )]
    Absent {
        /// The program's file name.
        name: &'static str,
        /// The environment variable.
        variable: &'static str,
        /// The directory of the running executable, when the process could read it.
        beside: Option<PathBuf>,
        /// The program's [`Program::provision`].
        provision: &'static str,
    },
}

/// The running executable's directory as [`Missing::Absent`] states it: ` (DIRECTORY)`, or
/// nothing when it is unknown.
struct Beside<'a>(Option<&'a Path>);

impl fmt::Display for Beside<'_> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.0 {
            Some(directory) => write!(formatter, " ({})", directory.display()),
            None => Ok(()),
        }
    }
}

impl Program {
    /// The program's path, found as the [module](self) states, from this process's environment
    /// and executable.
    ///
    /// # Errors
    ///
    /// [`Missing::Named`] when the program's variable names a path that is not an executable
    /// file, and [`Missing::Absent`] when it is unset and the program is found nowhere else.
    pub fn locate(&self) -> Result<PathBuf, Missing> {
        let beside = std::env::current_exe()
            .ok()
            .and_then(|executable| executable.parent().map(Path::to_path_buf));
        self.locate_in(
            std::env::var_os(self.variable),
            beside,
            std::env::var_os("PATH"),
        )
    }

    /// [`Program::locate`] in the environment `named` (the program's variable), `beside` (the
    /// running executable's directory) and `search` (`PATH`).
    fn locate_in(
        &self,
        named: Option<OsString>,
        beside: Option<PathBuf>,
        search: Option<OsString>,
    ) -> Result<PathBuf, Missing> {
        if let Some(named) = named.filter(|named| !named.is_empty()) {
            let path = PathBuf::from(named);
            return if executable(&path) {
                Ok(path)
            } else {
                Err(Missing::Named {
                    variable: self.variable,
                    path,
                    provision: self.provision,
                })
            };
        }

        let searched = search
            .as_deref()
            .map(|search| std::env::split_paths(search).collect::<Vec<_>>())
            .unwrap_or_default();
        beside
            .iter()
            .chain(&searched)
            // An empty entry of `PATH` is the working directory, which a server never searches.
            .filter(|directory| !directory.as_os_str().is_empty())
            .map(|directory| directory.join(self.name))
            .find(|candidate| executable(candidate))
            .ok_or(Missing::Absent {
                name: self.name,
                variable: self.variable,
                beside,
                provision: self.provision,
            })
    }
}

/// Whether `path` is a regular file (after symbolic links) that some user may execute.
fn executable(path: &Path) -> bool {
    std::fs::metadata(path)
        .is_ok_and(|metadata| metadata.is_file() && metadata.permissions().mode() & 0o111 != 0)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Writes an executable file `name` into `directory`.
    fn install(directory: &Path, name: &str) -> PathBuf {
        let path = directory.join(name);
        std::fs::write(&path, "#!/bin/sh\n").unwrap();
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).unwrap();
        path
    }

    /// The named path wins over the executable's directory and `PATH`, and is taken only when it
    /// is an executable file: a named path that is not one is refused, naming the variable, even
    /// when the program is installed elsewhere.
    #[test]
    fn a_named_path_is_taken_or_refused_and_never_bypassed() {
        let named = tempfile::tempdir().unwrap();
        let elsewhere = tempfile::tempdir().unwrap();
        let chosen = install(named.path(), "chosen");
        install(elsewhere.path(), MEDIA.name);

        let found = MEDIA.locate_in(
            Some(chosen.clone().into()),
            Some(elsewhere.path().to_path_buf()),
            Some(elsewhere.path().into()),
        );
        assert_eq!(found.unwrap(), chosen);

        let plain = named.path().join("plain");
        std::fs::write(&plain, "").unwrap();
        for refused in [
            plain,
            named.path().join("absent"),
            named.path().to_path_buf(),
        ] {
            let error = MEDIA
                .locate_in(
                    Some(refused.clone().into()),
                    Some(elsewhere.path().to_path_buf()),
                    Some(elsewhere.path().into()),
                )
                .unwrap_err();
            assert!(matches!(&error, Missing::Named { path, .. } if *path == refused));
            assert!(error.to_string().contains("EVOSERVE_MEDIA_BIN"), "{error}");
        }
    }

    /// Unnamed, the program is found beside the running executable before `PATH`, and in the
    /// first directory of `PATH` that holds it as an executable file.
    #[test]
    fn an_unnamed_program_is_found_beside_the_executable_then_on_path() {
        let beside = tempfile::tempdir().unwrap();
        let first = tempfile::tempdir().unwrap();
        let second = tempfile::tempdir().unwrap();
        let search = std::env::join_paths([first.path(), second.path()]).unwrap();

        let on_path = install(second.path(), MEDIA.name);
        std::fs::write(first.path().join(MEDIA.name), "").unwrap();
        let found = MEDIA.locate_in(
            None,
            Some(beside.path().to_path_buf()),
            Some(search.clone()),
        );
        assert_eq!(found.unwrap(), on_path);

        let installed = install(beside.path(), MEDIA.name);
        let found = MEDIA.locate_in(
            Some(OsString::new()),
            Some(beside.path().to_path_buf()),
            Some(search),
        );
        assert_eq!(found.unwrap(), installed);
    }

    /// A program found nowhere is an error that names it, its variable, where it was looked for,
    /// and how a host provides it.
    #[test]
    fn an_absent_program_names_how_it_is_provided() {
        let beside = tempfile::tempdir().unwrap();
        let error = MEDIA
            .locate_in(
                None,
                Some(beside.path().to_path_buf()),
                Some(beside.path().into()),
            )
            .unwrap_err();
        assert!(matches!(error, Missing::Absent { .. }));
        let message = error.to_string();
        for stated in [
            "`evoserve-media` is not installed",
            "EVOSERVE_MEDIA_BIN",
            &beside.path().display().to_string(),
            "GPL-3.0-or-later",
            "--features vendored",
        ] {
            assert!(message.contains(stated), "{message} lacks {stated}");
        }
    }
}
