//! Each node's copy of the source a deployment's module is built from (`docs/architecture.md`,
//! "The deployment's module").
//!
//! A deployment of several nodes serves one package, which the command names on the leader's host.
//! The leader keeps a copy of what the package's module is built from (the root package, the path
//! packages it depends on, their workspaces' manifests, the lockfile, and the toolchain and cargo
//! configuration of its directory: `builder::package::source`) under its digest
//! ([`builder::seal::source_copy`]), and sends it, with every kernel source the packages name, to
//! every other node before an engine there builds the module or reads those kernel sources: before
//! each engine's launch on a node, before the leader asks a serving engine which weights the model
//! of the target's modules reads (to every host of that engine's world), and before each
//! generation's preparation or program swap (`proto::process::CopySource`, which the updater asks
//! of every host of the update's engines first). Every process of a node builds the module of a
//! digest from that node's copy ([`builder::package::copy::read`]), so a node builds what the
//! leader read whatever its own copy of the package holds, an update that changes the module's
//! code reaches every node, and a rollback or a relaunch builds the source its launch names however
//! the leader's directory changed since.
//!
//! The copy itself, written whole and sealed, is this host's store of module sources
//! (`builder::package::copy`), which the built-in packages' copy is kept in too: the daemon
//! carries it between nodes, and every engine of a node builds from it.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use anyhow::{Context as _, ensure};
use builder::package::copy::{held, read, write};
use builder::package::wasm;
use sha2::Digest as _;

use super::Package;

/// Keeps the leader's copy of the source a module with `digest` in `directory` is built from,
/// using `files` already collected so the package tree and `cargo metadata` are never resolved
/// twice for one submission.
///
/// # Errors
///
/// Fails when the copy cannot be written.
pub(super) fn keep_source(
    digest: &str,
    directory: &Path,
    files: BTreeMap<PathBuf, builder::package::Content>,
) -> anyhow::Result<()> {
    if held(digest, directory)? {
        return Ok(());
    }
    builder::package::copy::keep(digest, files)
}

/// Keeps the leader's copy of the source `package`'s module is built from, when the package
/// has a module and its deployment several nodes, which the leader sends the other nodes: the
/// source read again from its directory, which must still be of the package's digest.
///
/// # Errors
///
/// The package's directory changed since it was read, or the copy cannot be written.
pub fn keep(package: &Package) -> anyhow::Result<()> {
    let Some(module) = &package.config.engine.package else {
        return Ok(());
    };
    if held(&module.digest, &package.source.directory)? {
        return Ok(());
    }
    let builder::package::Read { digest, files, .. } = builder::package::source(
        &package.source.directory,
        builder::sysroot::locate()?.path(),
    )
    .with_context(|| {
        format!(
            "reading the package in {}",
            package.source.directory.display()
        )
    })?;
    ensure!(
        digest == module.digest,
        "the package in {} changed since it was read: its source is of digest {digest}, and the \
         package read is of {}",
        package.source.directory.display(),
        module.digest
    );
    keep_source(&module.digest, &package.source.directory, files)
}

/// Deduplicated `BuiltArtifact` placeholders for non-empty hexadecimal source digests in `digests`.
fn module_placeholders<'a>(
    digests: impl IntoIterator<Item = &'a str>,
) -> Vec<proto::process::BuiltArtifact> {
    let mut seen = BTreeSet::new();
    digests
        .into_iter()
        .filter(|digest| {
            !digest.is_empty()
                && digest.bytes().all(|byte| byte.is_ascii_hexdigit())
                && seen.insert(*digest)
        })
        .map(|digest| proto::process::BuiltArtifact {
            digest: digest.to_owned(),
            wasm: Vec::new(),
            slice: None,
            abi: String::new(),
        })
        .collect()
}

/// The request that has node `host` hold the copy of the source `package`'s module is built
/// from (none for a deployment of no module), every kernel source of `package` and `builtins`,
/// and any precompiled sealed `.wasm` + `.slice` artifacts the leader already holds for them:
/// each named by its digest with no bytes, which the leader fills from its own ([`fill`]).
pub(crate) fn request(
    host: &str,
    package: Option<&proto::config::Package>,
    builtins: &proto::config::Package,
) -> proto::process::CopySource {
    let kernels = package
        .into_iter()
        .chain([builtins])
        .flat_map(|package| package.kernels.values())
        .flat_map(|files| files.values())
        .map(|digest| (digest.clone(), Vec::new()))
        .collect();
    let modules = module_placeholders(
        package
            .into_iter()
            .chain([builtins])
            .map(|package| package.digest.as_str()),
    );
    proto::process::CopySource {
        host: host.to_owned(),
        digest: package
            .map(|package| package.digest.clone())
            .unwrap_or_default(),
        files: std::collections::HashMap::new(),
        kernels,
        directory: package
            .map(|package| package.directory.clone())
            .unwrap_or_default(),
        modules,
    }
}

/// Builds a module-only [`proto::process::CopySource`] request asking the leader to replicate
/// already-sealed `.wasm` + `.slice` artifacts for `digests` to `host` over the supervision link
/// without resending package source files or kernel sources.
pub(crate) fn modules_request(host: &str, digests: &[String]) -> proto::process::CopySource {
    proto::process::CopySource {
        host: host.to_owned(),
        digest: String::new(),
        files: std::collections::HashMap::new(),
        kernels: std::collections::HashMap::new(),
        directory: String::new(),
        modules: module_placeholders(digests.iter().map(String::as_str)),
    }
}

/// `copy`, a request the leader carries to another node, with the bytes the leader keeps: the
/// files of its copy of the source, each kernel source the request names, and any sealed `.wasm`
/// + `.slice` module artifacts already present in the leader's package cache.
///
/// # Errors
///
/// The leader holds no copy of the source, or no kernel source of a digest the request names.
pub(crate) fn fill(copy: &mut proto::process::CopySource) -> anyhow::Result<()> {
    if !copy.digest.is_empty() {
        // The copy placed at the request's root package: the leader's tree of the digest holds
        // every placement of the source it kept, and the node verifies the files as that one.
        copy.files = read(&copy.digest, std::path::Path::new(&copy.directory))?
            .into_iter()
            .collect();
    }
    for (digest, bytes) in &mut copy.kernels {
        let kept = service::kernel_source(digest).context("naming a kernel source")?;
        *bytes = std::fs::read(&kept).with_context(|| format!("reading {}", kept.display()))?;
    }
    if !copy.modules.is_empty()
        && let Ok(cache_root) = service::cache_directory()
    {
        fill_modules(&mut copy.modules, &cache_root.join("packages"));
    }
    Ok(())
}

/// Maximum cumulative replicated `.wasm` payload attached to a single `CopySource` frame, leaving
/// generous headroom below `proto::MESSAGE_BYTES` (64 MiB) for source trees and kernel sources.
const MAX_REPLICATED_MODULES_BYTES: usize = 32 << 20;

/// Populates `modules` from verified sealed artifacts stored under `packages_cache`. Missing or
/// oversized artifacts are left empty so the receiving node can fall back to compiling from source.
fn fill_modules(modules: &mut [proto::process::BuiltArtifact], packages_cache: &Path) {
    let mut attached_bytes = 0usize;
    for artifact in modules {
        if !artifact.wasm.is_empty() {
            attached_bytes = attached_bytes.saturating_add(artifact.wasm.len());
            continue;
        }
        let Some(path) = wasm::cached_path(packages_cache, &artifact.digest, hlse::abi::IDENTITY)
        else {
            continue;
        };
        if let Some(bytes) = wasm::read_sealed_wasm(&path) {
            if attached_bytes.saturating_add(bytes.len()) > MAX_REPLICATED_MODULES_BYTES {
                continue;
            }
            attached_bytes += bytes.len();
            artifact.wasm = bytes;
            artifact.slice = wasm::read_sealed_slice(&path);
            artifact.abi = hlse::abi::IDENTITY.to_owned();
        }
    }
}

/// Keeps what `copy`, a request the leader filled ([`fill`]), carries to this node: the copy of
/// the source, every kernel source by its digest, and any ABI-matching precompiled `.wasm` +
/// `.slice` artifacts sealed into this host's package cache.
///
/// # Errors
///
/// A copy or a kernel source that cannot be written, or bytes of another digest than they are
/// named by.
pub(crate) fn keep_copy(copy: &proto::process::CopySource) -> anyhow::Result<()> {
    if !copy.files.is_empty() {
        let files = copy.files.clone().into_iter().collect();
        write(&copy.digest, std::path::Path::new(&copy.directory), &files)?;
    }
    for (digest, bytes) in &copy.kernels {
        // The leader's own node, which the request reaches with no bytes, holds every kernel
        // source it read.
        let kept = service::kernel_source(digest).context("naming a kernel source")?;
        if kept.is_file() {
            continue;
        }
        let read = super::hex(&sha2::Sha256::digest(bytes));
        ensure!(
            read == *digest,
            "a kernel source named {digest} holds bytes of digest {read}"
        );
        builder::package::keep_kernel(digest, bytes)?;
    }
    if copy
        .modules
        .iter()
        .any(|artifact| !artifact.wasm.is_empty() && artifact.abi == hlse::abi::IDENTITY)
    {
        let packages_cache = service::cache_directory()
            .context("locating package cache")?
            .join("packages");
        keep_modules(&copy.modules, &packages_cache)?;
    }
    Ok(())
}

/// Seals each non-empty, ABI-matching artifact from `modules` into `packages_cache`, skipping
/// digests already sealed on this node.
fn keep_modules(
    modules: &[proto::process::BuiltArtifact],
    packages_cache: &Path,
) -> anyhow::Result<()> {
    for artifact in modules {
        if artifact.wasm.is_empty() || artifact.abi != hlse::abi::IDENTITY {
            continue;
        }
        let Some(path) = wasm::cached_path(packages_cache, &artifact.digest, hlse::abi::IDENTITY)
        else {
            continue;
        };
        if wasm::read_sealed_wasm(&path).is_some()
            && (artifact.slice.is_none() || wasm::read_sealed_slice(&path).is_some())
        {
            continue;
        }
        wasm::write_sealed(&path, &artifact.wasm, artifact.slice.as_deref())
            .with_context(|| format!("sealing replicated module {}", path.display()))?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn modules_request_deduplicates_and_filters_invalid_digests() {
        let digest = "a".repeat(64);
        let req = modules_request(
            "rank-1",
            &[
                String::new(),
                "not-hex!".to_owned(),
                digest.clone(),
                digest.clone(),
            ],
        );
        assert_eq!(req.host, "rank-1");
        assert!(req.digest.is_empty());
        assert!(req.files.is_empty());
        assert!(req.kernels.is_empty());
        assert_eq!(req.modules.len(), 1);
        assert_eq!(req.modules[0].digest, digest);
        assert!(req.modules[0].wasm.is_empty());
    }

    #[test]
    fn sealed_modules_round_trip_between_host_caches_and_ignore_abi_mismatch() {
        let leader_cache = tempfile::tempdir().unwrap();
        let peer_cache = tempfile::tempdir().unwrap();
        let digest = "b".repeat(64);
        let other_digest = "c".repeat(64);

        let leader_path =
            wasm::cached_path(leader_cache.path(), &digest, hlse::abi::IDENTITY).unwrap();
        wasm::write_sealed(&leader_path, b"\0asm\x01\0\0\0", Some("")).unwrap();

        let mut req = modules_request("rank-1", &[digest.clone(), other_digest.clone()]);
        fill_modules(&mut req.modules, leader_cache.path());
        assert_eq!(req.modules[0].wasm, b"\0asm\x01\0\0\0");
        assert_eq!(req.modules[0].slice.as_deref(), Some(""));
        assert_eq!(req.modules[0].abi, hlse::abi::IDENTITY);
        assert!(
            req.modules[1].wasm.is_empty(),
            "uncached digests remain empty without failing CopySource"
        );

        // An ABI-mismatched artifact must not be written into the peer's cache.
        req.modules.push(proto::process::BuiltArtifact {
            digest: other_digest.clone(),
            wasm: b"wrong-abi".to_vec(),
            slice: Some("bad".to_owned()),
            abi: "mismatched-abi".to_owned(),
        });
        keep_modules(&req.modules, peer_cache.path()).unwrap();

        let peer_path = wasm::cached_path(peer_cache.path(), &digest, hlse::abi::IDENTITY).unwrap();
        assert_eq!(
            wasm::read_sealed_wasm(&peer_path).as_deref(),
            Some(&b"\0asm\x01\0\0\0"[..])
        );
        assert_eq!(wasm::read_sealed_slice(&peer_path).as_deref(), Some(""));

        let ignored_path =
            wasm::cached_path(peer_cache.path(), &other_digest, hlse::abi::IDENTITY).unwrap();
        assert!(wasm::read_sealed_wasm(&ignored_path).is_none());
    }
}
