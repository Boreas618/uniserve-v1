//! Builds through the server (design sections 5.3 and 6.2): a program is built
//! from its installed workspace snapshot, a failed build stays failed for the
//! server's life, and a store build (`build_server::build`) fills and extends
//! a store from package directories.

use std::path::{Path, PathBuf};

use build_server::builder::BuildState;
use build_server::manifest::{Manifest, SINGLE_KEY};
use build_server::server::{BuildServer, ServerConfig};
use build_server::source::MODULE_WASM;
use build_server::target::Target;
use proto::module::PROGRAM;

use crate::support::{self, BACKEND, program_workspace};

/// A program crate's source that does not compile.
const BROKEN: &[u8] = b"pub extern \"C\" fn decide( -> i32 {}\n";

/// A failed build stays failed for the server's life, so a broken package
/// cannot spin; a server opened again builds it anew.
#[test]
fn a_failed_build_stays_failed_for_the_servers_life() {
    let _exclusive = support::exclusive();
    let temporary = tempfile::tempdir().unwrap();
    let config = support::config(temporary.path());
    let server = BuildServer::open(&config).unwrap();
    let package = program_workspace(&temporary.path().join("source"));
    support::write(&package, &[("src/lib.rs", BROKEN)]);
    let installed = server.install(&package).unwrap();
    let revision = support::revision(BACKEND, installed.revision);
    // The error as its text: what a client is told of a failed build.
    let resolve = |server: &BuildServer, progress: &mut Vec<_>| {
        server
            .resolve(
                PROGRAM,
                &revision,
                &Target::wasm(),
                SINGLE_KEY,
                &mut |step| progress.push(step),
            )
            .map_err(|error| error.to_string())
    };

    let mut progress = Vec::new();
    let failed = resolve(&server, &mut progress).expect_err("a crate that does not compile");
    assert!(
        failed.starts_with(&format!("building {PROGRAM} {BACKEND} revision 1 for")),
        "{failed}"
    );
    assert!(failed.contains("cargo build failed"), "{failed}");
    assert!(matches!(progress[..], [ref step] if matches!(step.state, BuildState::Failed(_))));

    // An installed revision is never edited in service; the test repairs this
    // one so that a build retried now would succeed, which leaves the
    // remembered failure as the only reason for another.
    let installed_directory = support::revision_directory(&config.package_root, installed.revision);
    support::write(
        &installed_directory.join("workspace/policy"),
        &[("src/lib.rs", support::SOURCE)],
    );

    let mut retried = Vec::new();
    let again = resolve(&server, &mut retried).expect_err("the failure stays");
    assert_eq!(again, failed);
    assert!(retried.is_empty(), "no build ran again");

    drop(server);
    let reopened = BuildServer::open(&config).unwrap();
    let mut rebuilt = Vec::new();
    resolve(&reopened, &mut rebuilt).expect("a server opened again builds the revision anew");
    assert!(matches!(rebuilt[..], [ref step] if step.state == BuildState::Committed));
}

/// The configuration of a server over the store directory `store`.
fn store_config(store: &Path, cache: &Path) -> ServerConfig {
    let mut config = support::config(store);
    config.cache = cache.to_path_buf();
    config
}

/// What a server over the store directory `store` serves: each revision with
/// the number of its modules.
fn served(store: &Path, cache: &Path) -> Vec<(u32, usize)> {
    let server = BuildServer::open(&store_config(store, cache)).unwrap();
    server
        .list()
        .unwrap()
        .into_iter()
        .map(|entry| (entry.package.revision, entry.modules.len()))
        .collect()
}

/// Builds `packages` into the store directory `store`, and returns the
/// failures and what was reported of each package: its backend and the number
/// of files its module holds.
fn store_build(
    store: &Path,
    cache: &Path,
    packages: &[PathBuf],
) -> (Vec<String>, Vec<(String, Option<usize>)>) {
    let mut reports = Vec::new();
    let failures = build_server::build::build(
        &store_config(store, cache),
        packages,
        &mut |op, backend, files| {
            assert_eq!(op, PROGRAM);
            reports.push((backend.to_owned(), files));
        },
    )
    .unwrap();
    (failures, reports)
}

/// A store is extended by building into it: a package whose files are
/// unchanged keeps its installed revision, so the module built earlier stays
/// the one the store serves, and a changed package is installed as a new
/// revision with a module of its own. A package that does not build is
/// reported among the failures, and the rest still build.
#[test]
fn a_build_into_an_existing_store_keeps_the_revision_of_an_unchanged_package() {
    let _exclusive = support::exclusive();
    let temporary = tempfile::tempdir().unwrap();
    let (store, cache) = (
        temporary.path().join("store"),
        temporary.path().join("cache"),
    );
    let package = program_workspace(&temporary.path().join("source"));

    let (failures, reports) = store_build(&store, &cache, std::slice::from_ref(&package));
    assert!(failures.is_empty(), "{failures:?}");
    assert_eq!(reports, [(BACKEND.to_owned(), Some(1))]);
    assert_eq!(served(&store, &cache), [(1, 1)]);

    store_build(&store, &cache, std::slice::from_ref(&package));
    assert_eq!(
        served(&store, &cache),
        [(1, 1)],
        "an unchanged package was installed again"
    );

    support::write(&package, &[("src/lib.rs", BROKEN)]);
    let (failures, reports) = store_build(&store, &cache, std::slice::from_ref(&package));
    assert_eq!(reports, [(BACKEND.to_owned(), None)]);
    assert_eq!(failures.len(), 1, "{failures:?}");
    assert_eq!(
        served(&store, &cache),
        [(1, 1), (2, 0)],
        "a changed package kept its revision"
    );
}

/// Every program of the release (`crates/scheduling/policies/<name>` and the
/// processing program `crates/processing/program`, the packages the server
/// installs from a source tree) is built by the server from the snapshot its
/// installation took of its whole workspace, with the lockfile's sources
/// vendored and nothing fetched, into a module that states its kind; a second
/// server over the same roots resolves the committed modules without building
/// them.
#[test]
#[ignore = "builds the workspace's programs for wasm32 with cargo: run with --ignored"]
fn the_release_programs_are_built_from_their_installed_snapshots() {
    let _exclusive = support::exclusive();
    let temporary = tempfile::tempdir().unwrap();
    let config = support::config(temporary.path());
    let programs = build_server::tree::packages(&support::repository()).unwrap();
    let names: Vec<String> = programs
        .iter()
        .map(|directory| Manifest::load(directory).unwrap().backend)
        .collect();
    assert_eq!(
        names,
        [
            "arrival",
            "chunk",
            "expert-order",
            "layout",
            "role",
            "ttft",
            "processing"
        ]
    );

    let server = BuildServer::open(&config).unwrap();
    let mut revisions = Vec::new();
    for directory in &programs {
        let installed = server.install(directory).unwrap();
        let revision = support::revision(&installed.backend, installed.revision);
        server
            .resolve(PROGRAM, &revision, &Target::wasm(), SINGLE_KEY, &mut |_| {})
            .unwrap_or_else(|error| {
                panic!(
                    "the server builds {} from its snapshot: {error}",
                    installed.backend
                )
            });
        revisions.push(revision);
    }
    drop(server);

    let server = BuildServer::open(&config).unwrap();
    for revision in &revisions {
        let mut progress = Vec::new();
        let module = server
            .resolve(
                PROGRAM,
                revision,
                &Target::wasm(),
                SINGLE_KEY,
                &mut |step| progress.push(step),
            )
            .unwrap();
        assert!(progress.is_empty(), "the committed module was built again");
        assert!(
            support::file_of(&module, MODULE_WASM).starts_with(b"\0asm"),
            "the module is a wasm32 binary"
        );
    }
}
