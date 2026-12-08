//! The identity of the checkpoint a deployment serves, captured while it runs.
//!
//! A comparison that claims two runs served one checkpoint needs more than equal
//! model labels: a label, a path or a Hub reference can name other weights on
//! another day or host. The identity is the content: the SHA-256 of every file of
//! the checkpoint's directory as the deployment resolved it, read once the
//! deployment serves, and their digest.
//!
//! The checkpoint is the one the server's HLSE command states: `serve
//! <package>` reads `model` or `model_dir` from the package's `Cargo.toml`
//! (`[package.metadata.hlse]`). `model_dir` and a `model` that names a
//! directory are read in place; any other `model` is a Hugging Face locator
//! (`<owner>/<name>[@<revision>][/<folder>]`), resolved as the server resolves
//! it, through the same cache lookup, under the server's environment
//! (`HF_HUB_CACHE`, `HF_HOME`), to the snapshot the server downloaded before
//! it served.

use std::collections::BTreeMap;
use std::ffi::OsStr;
use std::io::Read as _;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use serde_json::{Value, json};
use sha2::{Digest as _, Sha256};

use crate::record::hex;
use crate::spec::Launch;

/// How many files are read at once: the checkpoint's shards are independent,
/// and a parallel file system delivers more to several readers than to one.
const READERS: usize = 8;

/// The identity record of the checkpoint `launch` serves: `locator` (the value
/// its command's configuration states, and under which key), `directory` (where
/// it resolved), `commit` (the Hub snapshot's commit, for a Hub locator),
/// `files` (each file's SHA-256 by its path in the directory) and `sha256` (the
/// digest of the sorted `path\0sha256\n` lines). Files and directories whose
/// names begin with `.` (a VCS or download tool's own state) are not part of a
/// checkpoint.
///
/// # Errors
///
/// When the command names no configuration that states a checkpoint, the
/// checkpoint does not resolve, or a file cannot be read.
pub fn identity(launch: &Launch) -> Result<Value> {
    let (key, locator) = locator(launch)?;
    let (directory, commit) = resolve(&key, &locator, launch)?;
    let directory = directory
        .canonicalize()
        .with_context(|| format!("the checkpoint directory {}", directory.display()))?;
    let files = digests(&directory)?;
    anyhow::ensure!(
        !files.is_empty(),
        "the checkpoint directory {} holds no file",
        directory.display()
    );
    let mut lines = String::new();
    for (path, digest) in &files {
        lines.push_str(&format!("{path}\0{digest}\n"));
    }
    Ok(json!({
        "locator": {key: locator},
        "directory": directory,
        "commit": commit,
        "files": files,
        "sha256": hex(&Sha256::digest(lines.as_bytes())),
    }))
}

/// Options accepted by `hlse serve` (and global `hlse` options) that take a
/// separate value argument when not written as `--option=value`.
const SERVE_VALUE_OPTIONS: &[&str] = &[
    "--node",
    "--ready-fd",
    "--succeed",
    "--shell",
    "--log-level",
    "--log-level-connections",
];

/// Extracts the positional `<package>` argument following `serve`, skipping
/// known value-taking options and `--option=value` flags.
fn package_argument(command: &[String]) -> Result<&str> {
    let serve = command
        .iter()
        .position(|word| word == "serve")
        .context("the server's command runs no `serve`")?;
    let mut args = command[serve + 1..].iter();
    while let Some(word) = args.next() {
        if word == "--" {
            return args
                .next()
                .map(String::as_str)
                .context("the server's `serve` names no package");
        }
        if SERVE_VALUE_OPTIONS.contains(&word.as_str()) {
            args.next()
                .with_context(|| format!("the server's `serve` option {word} requires a value"))?;
            continue;
        }
        if word.starts_with('-') {
            continue;
        }
        return Ok(word.as_str());
    }
    bail!("the server's `serve` names no package")
}

/// The configuration key (`model` or `model_dir`) and its value that the
/// command's deployment package states.
fn locator(launch: &Launch) -> Result<(String, String)> {
    let package = launch
        .working_directory
        .join(package_argument(&launch.command)?);
    anyhow::ensure!(
        package.is_dir(),
        "{} is not a deployment package directory",
        package.display()
    );
    let manifest = package.join("Cargo.toml");
    let text = std::fs::read_to_string(&manifest)
        .with_context(|| format!("reading {}", manifest.display()))?;
    let parsed: toml::Table = text
        .parse()
        .with_context(|| format!("parsing {}", manifest.display()))?;
    let table = parsed
        .get("package")
        .and_then(|package| package.get("metadata"))
        .and_then(|metadata| metadata.get("hlse"))
        .and_then(toml::Value::as_table)
        .with_context(|| format!("{} states no [package.metadata.hlse]", manifest.display()))?;
    for key in ["model_dir", "model"] {
        if let Some(value) = table.get(key).and_then(toml::Value::as_str) {
            return Ok((key.to_owned(), value.to_owned()));
        }
    }
    bail!("{} states neither model nor model_dir", package.display())
}

/// The directory the checkpoint resolves to, and its Hub commit for a Hub
/// locator. A relative directory reads against the server's working directory,
/// where the server reads it.
fn resolve(key: &str, locator: &str, launch: &Launch) -> Result<(PathBuf, Option<String>)> {
    let path = launch.working_directory.join(locator);
    if key == "model_dir" || path.is_dir() {
        return Ok((path, None));
    }
    let asset = download::hub::HubAsset::parse_locator(locator)
        .map_err(|error| anyhow::anyhow!("{error}"))
        .with_context(|| format!("model {locator:?} is neither a directory nor a Hub locator"))?;
    let settings = download::hub::HubSettings::from_variables(|name| launch.variable(name))
        .map_err(|error| anyhow::anyhow!("{error}"))?;
    let hub = download::hub::Hub::new(settings).map_err(|error| anyhow::anyhow!("{error}"))?;
    let snapshot = hub
        .try_cached_snapshot(&asset)
        .map_err(|error| anyhow::anyhow!("{error}"))?
        .with_context(|| format!("no cache of the server holds a snapshot of {locator}"))?;
    let directory = snapshot.directory().to_path_buf();
    // A snapshot lies at `snapshots/<commit>[/<folder>]` of its repository's cache.
    let commit = directory
        .ancestors()
        .find(|ancestor| {
            ancestor
                .parent()
                .and_then(Path::file_name)
                .is_some_and(|name| name == OsStr::new("snapshots"))
        })
        .and_then(Path::file_name)
        .map(|name| name.to_string_lossy().into_owned());
    Ok((directory, commit))
}

/// Every regular file under `directory` (links followed), by its path relative
/// to it, with its SHA-256; names beginning with `.` are skipped.
fn digests(directory: &Path) -> Result<BTreeMap<String, String>> {
    let mut files = Vec::new();
    let mut pending = vec![directory.to_path_buf()];
    while let Some(current) = pending.pop() {
        for entry in
            std::fs::read_dir(&current).with_context(|| format!("listing {}", current.display()))?
        {
            let path = entry?.path();
            if path
                .file_name()
                .is_some_and(|name| name.to_string_lossy().starts_with('.'))
            {
                continue;
            }
            let metadata =
                std::fs::metadata(&path).with_context(|| format!("reading {}", path.display()))?;
            if metadata.is_dir() {
                pending.push(path);
            } else if metadata.is_file() {
                files.push(path);
            }
        }
    }
    files.sort();
    let chunk = files.len().div_ceil(READERS).max(1);
    let digested: Vec<Result<Vec<(String, String)>>> = std::thread::scope(|scope| {
        let readers: Vec<_> = files
            .chunks(chunk)
            .map(|paths| {
                scope.spawn(move || {
                    paths
                        .iter()
                        .map(|path| {
                            let relative = path
                                .strip_prefix(directory)
                                .unwrap_or(path)
                                .to_string_lossy()
                                .into_owned();
                            Ok((relative, file_digest(path)?))
                        })
                        .collect()
                })
            })
            .collect();
        readers
            .into_iter()
            .map(|reader| {
                reader
                    .join()
                    .unwrap_or_else(|_| Err(anyhow::anyhow!("a checkpoint reader panicked")))
            })
            .collect()
    });
    let mut all = BTreeMap::new();
    for files in digested {
        all.extend(files?);
    }
    Ok(all)
}

/// The SHA-256 of one file's bytes, lowercase hexadecimal.
fn file_digest(path: &Path) -> Result<String> {
    let mut file =
        std::fs::File::open(path).with_context(|| format!("opening {}", path.display()))?;
    let mut hasher = Sha256::new();
    let mut buffer = vec![0_u8; 8 << 20];
    loop {
        let read = file
            .read(&mut buffer)
            .with_context(|| format!("reading {}", path.display()))?;
        if read == 0 {
            break;
        }
        hasher.update(&buffer[..read]);
    }
    Ok(hex(&hasher.finalize()))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(words: &[&str]) -> Vec<String> {
        words.iter().map(|word| (*word).to_owned()).collect()
    }

    #[test]
    fn package_argument_skips_serve_flags_and_options() {
        assert_eq!(
            package_argument(&args(&["hlse", "serve", "--node", "host-0", "./pkg"])).unwrap(),
            "./pkg"
        );
        assert_eq!(
            package_argument(&args(&[
                "hlse",
                "--log-level",
                "debug",
                "serve",
                "--node=host-0",
                "--ready-fd",
                "5",
                "./pkg"
            ]))
            .unwrap(),
            "./pkg"
        );
        assert_eq!(
            package_argument(&args(&["hlse", "serve", "--", "-pkg"])).unwrap(),
            "-pkg"
        );
        assert!(package_argument(&args(&["hlse", "serve", "--node", "host-0"])).is_err());
        assert!(package_argument(&args(&["hlse", "status"])).is_err());
    }

    #[test]
    fn locator_requires_deployment_package_directory() {
        let dir = tempfile::tempdir().unwrap();
        let plain_file = dir.path().join("legacy.toml");
        std::fs::write(&plain_file, "model = \"/tmp/model\"\n").unwrap();
        let launch = Launch {
            command: args(&["hlse", "serve", &plain_file.display().to_string()]),
            published_command: Vec::new(),
            working_directory: dir.path().to_path_buf(),
            environment: BTreeMap::new(),
            inherited: BTreeMap::new(),
            published: std::collections::BTreeSet::new(),
        };
        let err = locator(&launch).expect_err("non-directory serve argument must fail");
        assert!(err.to_string().contains("deployment package directory"));
    }
}
