//! How the base runs cargo on a package's crate: which cargo, with which toolchain, as a
//! toolchain child ([`crate::child`]).
//!
//! A package states the toolchain its crate is built with by a channel in a `rust-toolchain.toml`
//! of its directory or one above; a crate that pins none is built
//! with the toolchain the base itself is built with. The base reads that file itself and names the
//! channel to rustup (`RUSTUP_TOOLCHAIN`), so rustup never reads a package's toolchain file: a
//! toolchain file that names a `path` would have rustup run the package's own binaries in place
//! of cargo and rustc, and is refused. rustup takes a path in `RUSTUP_TOOLCHAIN` as well (any value
//! with a `/`, and `.`), so a channel is only a name: an ASCII letter or digit, then letters,
//! digits, `.`, `-` and `_`, as rustup's channels (`stable`, `1.99.1`, `nightly-2026-01-01`,
//! `stable-aarch64-unknown-linux-gnu`) are.
//!
//! cargo reads its configuration, which names programs it runs (`build.rustc-wrapper`,
//! `build.rustc`), from the `.cargo` directory of its working directory and of each directory
//! above it, besides the user's cargo home. cargo therefore runs in `/`, whose `.cargo` only the
//! administrator writes, unless its caller names a directory whose configuration it means cargo
//! to read (a package's build runs in the package's directory, as package code of its own): never
//! in a directory under the host's shared temporary directory, where any user may write a `.cargo`.

use std::path::{Path, PathBuf};
use std::time::Duration;

use crate::child::Child;

/// The repository's `rust-toolchain.toml`, which rustup selects for every cargo command in the
/// tree: the toolchain the base is built with.
const BASE_TOOLCHAIN: &str = include_str!("../../../rust-toolchain.toml");

/// Resolves `CARGO_BUILD_JOBS` from the caller's configured `max_jobs` budget, honoring any lower
/// positive `CARGO_BUILD_JOBS` inherited from the environment.
fn resolve_build_jobs(max_jobs: usize, inherited: Option<&str>) -> usize {
    let cap = max_jobs.max(1);
    inherited
        .and_then(|value| value.trim().parse::<usize>().ok())
        .filter(|&jobs| jobs > 0)
        .map_or(cap, |jobs| jobs.min(cap))
}

/// A child running cargo (the one the process's `CARGO` names, else rustup's in
/// `$HOME/.cargo/bin`, else `cargo` on the `PATH`) in `/` with the toolchain the crate in
/// `directory` pins ([`toolchain`]), ended once it runs `timeout` or holds `memory` bytes, with
/// `CARGO_BUILD_JOBS` and `RAYON_NUM_THREADS` bounded by `max_jobs`.
///
/// # Errors
///
/// The crate's toolchain file names no channel, or names a path.
pub fn child_with_jobs(
    directory: &Path,
    timeout: Duration,
    memory: u64,
    max_jobs: usize,
) -> Result<Child, String> {
    let cargo = std::env::var_os("CARGO")
        .map(PathBuf::from)
        .filter(|cargo| cargo.exists())
        .or_else(|| {
            std::env::var_os("CARGO_HOME")
                .map(|home| PathBuf::from(home).join("bin/cargo"))
                .filter(|cargo| cargo.exists())
        })
        .or_else(|| {
            std::env::var_os("HOME")
                .map(|home| PathBuf::from(home).join(".cargo/bin/cargo"))
                .filter(|cargo| cargo.exists())
        })
        .unwrap_or_else(|| PathBuf::from("cargo"));
    let inherited = std::env::var("CARGO_BUILD_JOBS").ok();
    let jobs = resolve_build_jobs(max_jobs, inherited.as_deref()).to_string();
    Ok(Child::new(cargo, timeout, memory)
        .current_dir("/")
        .env("RUSTUP_TOOLCHAIN", toolchain(directory)?)
        .env("CARGO_BUILD_JOBS", &jobs)
        .env("RAYON_NUM_THREADS", &jobs))
}

/// As [`child_with_jobs`] using [`proto::config::BuilderConfig::default`]'s `max_jobs`.
///
/// # Errors
///
/// As [`child_with_jobs`].
pub fn child(directory: &Path, timeout: Duration, memory: u64) -> Result<Child, String> {
    child_with_jobs(
        directory,
        timeout,
        memory,
        proto::config::BuilderConfig::default().max_jobs.get(),
    )
}

/// The toolchain channel the crate in `directory` is built with: the one the nearest
/// `rust-toolchain.toml` at or above `directory` states, or the base's when there is none.
///
/// # Errors
///
/// The nearest toolchain file names no channel, names a path, or cannot be read.
pub fn toolchain(directory: &Path) -> Result<String, String> {
    let pinned = directory
        .ancestors()
        .map(|ancestor| ancestor.join("rust-toolchain.toml"))
        .find(|file| file.is_file());
    let (file, text) = match pinned {
        Some(file) => {
            let text = std::fs::read_to_string(&file)
                .map_err(|error| format!("reading {}: {error}", file.display()))?;
            (file.display().to_string(), text)
        }
        None => (
            "the base's rust-toolchain.toml".to_owned(),
            BASE_TOOLCHAIN.to_owned(),
        ),
    };
    channel(&text).ok_or_else(|| {
        format!(
            "{file} states no toolchain channel: a package's toolchain is a channel rustup \
             installs, never a path"
        )
    })
}

/// The channel a `rust-toolchain.toml` file `text` states: the value of its `[toolchain]` table's
/// `channel` when it is a safe identifier ([`is_safe_name`]). A file that names a `path`, is not
/// valid TOML, or has an invalid channel states none.
fn channel(text: &str) -> Option<String> {
    let table = text.parse::<toml::Table>().ok()?;
    let toolchain = table.get("toolchain")?.as_table()?;
    if toolchain.contains_key("path") {
        return None;
    }
    let stated = toolchain.get("channel")?.as_str()?;
    is_safe_name(stated).then(|| stated.to_owned())
}

/// Whether `name` is a safe single-component identifier (starts with an ASCII alphanumeric and
/// contains only ASCII alphanumerics, `.`, `-`, `_`): never a path or option flag.
pub(crate) fn is_safe_name(name: &str) -> bool {
    name.bytes()
        .next()
        .is_some_and(|first| first.is_ascii_alphanumeric())
        && name
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || b".-_".contains(&byte))
}

#[cfg(test)]
mod tests {
    use super::{BASE_TOOLCHAIN, channel, resolve_build_jobs, toolchain};

    #[test]
    fn cargo_build_jobs_follows_configured_max_jobs_and_honors_lower_override() {
        assert_eq!(resolve_build_jobs(4, None), 4);
        assert_eq!(resolve_build_jobs(16, None), 16);
        assert_eq!(resolve_build_jobs(0, None), 1);
        assert_eq!(resolve_build_jobs(8, Some("3")), 3);
        assert_eq!(resolve_build_jobs(8, Some("64")), 8);
        assert_eq!(resolve_build_jobs(8, Some("0")), 8);
    }

    /// A `rust-toolchain.toml` file's channel is the value of its `channel` key; a file without
    /// the key, a non-TOML legacy file, or one naming a path states none.
    #[test]
    fn a_toolchain_file_states_its_channel_and_never_a_path() {
        let file = "# The toolchain.\n[toolchain]\nchannel = \"1.99.1\"\ntargets = [\"wasm32\"]\n";
        assert_eq!(channel(file).as_deref(), Some("1.99.1"));
        assert_eq!(
            channel("[toolchain]\n  channel=\"nightly-2026-01-01\"\n").as_deref(),
            Some("nightly-2026-01-01")
        );
        assert_eq!(channel("nightly-2026-01-01\n"), None);
        assert_eq!(channel("[toolchain]\ncomponents = [\"clippy\"]\n"), None);
        assert_eq!(channel("[toolchain]\npath = \"/package/tc\"\n"), None);
        assert_eq!(channel("/package/tc\n"), None);
        // rustup takes a value with a `/`, and `.`, in `RUSTUP_TOOLCHAIN` for a path.
        assert_eq!(channel("[toolchain]\nchannel = \"/package/tc\"\n"), None);
        assert_eq!(channel("[toolchain]\nchannel = \"tc/../tc\"\n"), None);
        assert_eq!(channel("[toolchain]\nchannel = \".\"\n"), None);
        assert_eq!(channel(".\n"), None);
        assert_eq!(channel("[toolchain]\nchannel = \"\"\n"), None);
        assert_eq!(
            channel("[toolchain]\nchannel = \"stable-aarch64-unknown-linux-gnu\"\n").as_deref(),
            Some("stable-aarch64-unknown-linux-gnu")
        );
        assert!(channel(BASE_TOOLCHAIN).is_some());
    }

    /// A crate pins the toolchain of the nearest file at or above its directory, a crate under no
    /// file the base's, and a crate whose file names a path, as its `path` or as its `channel`,
    /// none at all.
    #[test]
    fn a_crate_is_built_with_the_toolchain_it_pins() {
        let root = tempfile::tempdir().unwrap();
        let crate_directory = root.path().join("workspace/package");
        std::fs::create_dir_all(&crate_directory).unwrap();
        assert_eq!(
            toolchain(&crate_directory),
            Ok(channel(BASE_TOOLCHAIN).unwrap())
        );

        std::fs::write(
            root.path().join("workspace/rust-toolchain.toml"),
            "[toolchain]\nchannel = \"1.98.0\"\n",
        )
        .unwrap();
        assert_eq!(toolchain(&crate_directory).as_deref(), Ok("1.98.0"));

        std::fs::write(
            crate_directory.join("rust-toolchain.toml"),
            "[toolchain]\npath = \"/package/tc\"\n",
        )
        .unwrap();
        assert!(toolchain(&crate_directory).is_err());

        std::fs::write(
            crate_directory.join("rust-toolchain.toml"),
            format!(
                "[toolchain]\nchannel = \"{}\"\n",
                crate_directory.join("tc").display()
            ),
        )
        .unwrap();
        assert!(toolchain(&crate_directory).is_err());
    }
}
