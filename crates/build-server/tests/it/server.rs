//! The server's operations (design section 6.3): what an installation numbers
//! and holds, the package root an upstream server owns, what a server that is
//! not the upstream returns, the errors a request gets before any build
//! starts, a program's one module, and a store a release ships.

use std::fs;
use std::path::Path;

use build_server::Error;
use build_server::inputs::{Inputs, RECORD};
use build_server::manifest::SINGLE_KEY;
use build_server::protocol::{PackageRequest, Selector};
use build_server::server::BuildServer;
use build_server::store::Root;
use build_server::target::Target;
use proto::module::{PROGRAM, PackageRevision};

use crate::support::{self, BACKEND, program_workspace, revision_directory, write};

/// The installed revisions a server lists, as `op backend revision`.
fn listed(server: &BuildServer) -> Vec<String> {
    server
        .list()
        .unwrap()
        .into_iter()
        .map(|entry| {
            let package = entry.package;
            format!("{} {} {}", package.op, package.backend, package.revision)
        })
        .collect()
}

/// The error a server that cannot open returns.
fn refused_open(config: &build_server::ServerConfig) -> Error {
    match BuildServer::open(config) {
        Ok(_) => panic!("the server opened"),
        Err(error) => error,
    }
}

#[test]
fn the_server_opens_over_the_packages_installed_before_it_started() {
    let _exclusive = support::exclusive();
    let temporary = tempfile::tempdir().unwrap();
    let config = support::config(temporary.path());
    let source = program_workspace(&temporary.path().join("source"));
    let first = BuildServer::open(&config).unwrap();
    first.install(&source).unwrap();
    first.install(&source).unwrap();
    drop(first);

    let server = BuildServer::open(&config).unwrap();
    let listing = server.list().unwrap();
    assert_eq!(listed(&server), ["program fixture 1", "program fixture 2"]);
    assert!(listing.iter().all(|entry| entry.modules.is_empty()));
}

/// Each installation of one interface and backend is the next revision, which
/// holds the package's manifest and the snapshot of its whole workspace with
/// the record of its build inputs: cargo's release on this host. Nothing is
/// built.
#[test]
fn an_installation_numbers_the_next_revision_and_holds_its_workspace() {
    let _exclusive = support::exclusive();
    let temporary = tempfile::tempdir().unwrap();
    let config = support::config(temporary.path());
    let server = BuildServer::open(&config).unwrap();
    let source = program_workspace(&temporary.path().join("source"));

    assert_eq!(server.install(&source).unwrap().revision, 1);
    assert_eq!(server.install(&source).unwrap().revision, 2);

    for revision in [1, 2] {
        let directory = revision_directory(&config.package_root, revision);
        for file in [
            "package.toml",
            "workspace/Cargo.toml",
            "workspace/Cargo.lock",
            "workspace/policy/Cargo.toml",
            "workspace/policy/src/lib.rs",
            "workspace/policy/package.toml",
        ] {
            assert!(
                directory.join(file).is_file(),
                "revision {revision} holds no {file}"
            );
        }
        assert!(!directory.join("module.wasm").exists());
        let toolchain = Inputs::read(&directory).unwrap().toolchain;
        assert!(toolchain.starts_with("cargo "), "{toolchain}");
    }
    assert_eq!(server.list().unwrap().len(), 2);
}

/// Runs git in `repository` and returns what it printed.
fn git(repository: &Path, arguments: &[&str]) -> String {
    let output = std::process::Command::new("git")
        .arg("-C")
        .arg(repository)
        .args([
            "-c",
            "user.name=Build Server",
            "-c",
            "user.email=build@server",
        ])
        .args(arguments)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "git {arguments:?}: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    String::from_utf8_lossy(&output.stdout).trim().to_owned()
}

/// Commits everything in `repository` and returns the commit.
fn commit(repository: &Path) -> String {
    git(repository, &["add", "--all"]);
    git(repository, &["commit", "--quiet", "--message", "package"]);
    git(repository, &["rev-parse", "HEAD"])
}

/// A revision records the commit of the tree it was installed from and whether that tree held
/// the commit's files, which the listing and a resolved module state and a server that opens
/// again reads back; a package outside any repository has no commit. A revision installed from
/// a modified tree becomes the commit's once the same files are installed from a clean one.
#[test]
fn a_revision_records_the_commit_it_was_installed_from() {
    let _exclusive = support::exclusive();
    let temporary = tempfile::tempdir().unwrap();
    let config = support::config(temporary.path());
    let server = BuildServer::open(&config).unwrap();
    let origins = |server: &BuildServer| {
        server
            .list()
            .unwrap()
            .into_iter()
            .map(|entry| {
                (
                    entry.package.revision,
                    entry.origin.commit,
                    entry.origin.clean,
                )
            })
            .collect::<Vec<_>>()
    };

    let outside = program_workspace(&temporary.path().join("outside"));
    server.install(&outside).unwrap();
    assert_eq!(origins(&server), [(1, None, false)]);

    let repository = temporary.path().join("repository");
    let source = program_workspace(&repository);
    git(&repository, &["init", "--quiet"]);
    let first = commit(&repository);
    let installed = server.install_if_changed(&source).unwrap();
    assert_eq!(
        installed.revision, 1,
        "the files are the outside revision's"
    );
    server.install(&source).unwrap();

    write(
        &source,
        &[(
            "src/lib.rs",
            b"#[unsafe(no_mangle)]\npub extern \"C\" fn decide() -> i32 {\n    2\n}\n",
        )],
    );
    assert_eq!(server.install_if_changed(&source).unwrap().revision, 3);
    assert_eq!(
        origins(&server),
        [
            (1, Some(first.clone()), true),
            (2, Some(first.clone()), true),
            (3, Some(first.clone()), false),
        ]
    );

    let second = commit(&repository);
    assert_eq!(server.install_if_changed(&source).unwrap().revision, 3);
    support::publish(&config, 3, b"\0asm the third revision");
    let resolved = server
        .resolve(
            PROGRAM,
            &support::revision(BACKEND, 3),
            &Target::wasm(),
            SINGLE_KEY,
            &mut |_| {},
        )
        .unwrap();
    assert_eq!(resolved.origin.commit.as_deref(), Some(second.as_str()));
    assert!(resolved.origin.clean);
    drop(server);

    let server = BuildServer::open(&config).unwrap();
    assert_eq!(
        origins(&server),
        [
            (1, Some(first.clone()), true),
            (2, Some(first), true),
            (3, Some(second), true),
        ]
    );
}

/// Every installed revision records its build inputs, which name its modules
/// in the store: a package root holding a revision without its record cannot
/// say what that revision's modules were built from, and the server refuses
/// to open over it rather than serve modules of unknown inputs.
#[test]
fn a_revision_without_the_record_of_its_inputs_refuses_the_server() {
    let _exclusive = support::exclusive();
    let temporary = tempfile::tempdir().unwrap();
    let config = support::config(temporary.path());
    let first = BuildServer::open(&config).unwrap();
    first
        .install(&program_workspace(&temporary.path().join("source")))
        .unwrap();
    drop(first);

    fs::remove_file(revision_directory(&config.package_root, 1).join(RECORD)).unwrap();
    let refused = refused_open(&config).to_string();
    assert!(refused.contains(RECORD), "{refused}");
}

#[test]
fn a_server_that_is_not_the_upstream_refuses_an_installation_and_names_it() {
    let _exclusive = support::exclusive();
    let temporary = tempfile::tempdir().unwrap();
    let upstream = temporary.path().join("leader.sock");
    let mut config = support::config(temporary.path());
    config.upstream = Some(upstream.clone());
    let server = BuildServer::open(&config).unwrap();

    match server.install(&program_workspace(&temporary.path().join("source"))) {
        Err(Error::Refused {
            upstream: named, ..
        }) => assert_eq!(
            named.as_deref(),
            Some(upstream.to_str().unwrap()),
            "the refusal names where the upstream is"
        ),
        other => panic!("unexpected response {other:?}"),
    }
    assert!(server.list().unwrap().is_empty());
}

/// An open upstream server is the one writer of its package root: a second
/// upstream server over the root, and a store build into it, are refused
/// before they install anything, while a downstream server, which installs
/// nothing, opens beside it and serves its revisions. Once the upstream is
/// closed, another may open.
#[test]
fn an_open_upstream_server_is_the_one_writer_of_its_package_root() {
    let _exclusive = support::exclusive();
    let temporary = tempfile::tempdir().unwrap();
    let config = support::config(temporary.path());
    let upstream = BuildServer::open(&config).unwrap();
    let source = program_workspace(&temporary.path().join("source"));
    upstream.install(&source).unwrap();

    let refused = refused_open(&config);
    assert!(
        matches!(&refused, Error::Io(error) if error.kind() == std::io::ErrorKind::WouldBlock),
        "{refused}"
    );

    build_server::build::build(&config, &[source], &mut |_, _, _| {})
        .expect_err("a store build into an open upstream's package root is refused");
    assert_eq!(listed(&upstream), ["program fixture 1"]);

    let mut downstream = config.clone();
    downstream.upstream = Some(temporary.path().join("leader.sock"));
    downstream.store_roots = vec![Root {
        path: temporary.path().join("downstream-modules"),
        writable: true,
    }];
    assert_eq!(
        listed(&BuildServer::open(&downstream).unwrap()),
        ["program fixture 1"]
    );

    drop(upstream);
    BuildServer::open(&config).unwrap();
}

/// A manifest that states more than a program's interface, implementation and
/// parameters is refused, and nothing is installed.
#[test]
fn a_package_the_manifest_refuses_is_not_installed() {
    let _exclusive = support::exclusive();
    let temporary = tempfile::tempdir().unwrap();
    let config = support::config(temporary.path());
    let server = BuildServer::open(&config).unwrap();
    let directory = program_workspace(&temporary.path().join("broken"));
    write(
        &directory,
        &[(
            "package.toml",
            b"op = \"program\"\nbackend = \"fixture\"\n\n[kernel]\nrequires = []\n",
        )],
    );

    assert!(matches!(
        server.install(&directory),
        Err(Error::Manifest { .. })
    ));
    assert!(server.list().unwrap().is_empty());
    assert!(!revision_directory(&config.package_root, 1).exists());
}

#[test]
fn a_package_root_with_an_invalid_package_is_refused_when_the_server_opens() {
    let _exclusive = support::exclusive();
    let temporary = tempfile::tempdir().unwrap();
    let config = support::config(temporary.path());
    write(
        &revision_directory(&config.package_root, 1),
        &[("package.toml", b"op = \"program\"\n")],
    );

    assert!(matches!(refused_open(&config), Error::Manifest { .. }));
}

/// A program's module resolves for wasm32 and its one key, and for no other
/// target and no other key; it is listed as the package's one module.
#[test]
fn a_program_module_resolves_for_wasm32_and_its_one_key_only() {
    let _exclusive = support::exclusive();
    let temporary = tempfile::tempdir().unwrap();
    let config = support::config(temporary.path());
    let server = BuildServer::open(&config).unwrap();
    server
        .install(&program_workspace(&temporary.path().join("source")))
        .unwrap();
    let path = support::publish(&config, 1, b"\0asm a policy");
    let revision = support::revision(BACKEND, 1);

    let resolved = server
        .resolve(PROGRAM, &revision, &Target::wasm(), SINGLE_KEY, &mut |_| {})
        .unwrap();
    assert_eq!(
        support::file_of(&resolved, "module.wasm"),
        b"\0asm a policy"
    );
    assert_eq!(resolved.files.len(), 1);

    let listing = server.list().unwrap();
    let modules = &listing[0].modules;
    assert_eq!(modules.len(), 1);
    assert_eq!(modules[0].target, Target::wasm());
    assert_eq!(modules[0].descriptor, path.descriptor);

    assert!(matches!(
        server.resolve(PROGRAM, &revision, &Target::host(), SINGLE_KEY, &mut |_| {}),
        Err(Error::Build { .. })
    ));
    assert!(matches!(
        server.resolve(
            PROGRAM,
            &revision,
            &Target::wasm(),
            "dtype_bf16",
            &mut |_| {}
        ),
        Err(Error::Build { .. })
    ));
}

/// A server with the program package installed twice.
fn two_revisions(temporary: &Path) -> BuildServer {
    let server = BuildServer::open(&support::config(temporary)).unwrap();
    let source = program_workspace(&temporary.join("source"));
    server.install(&source).unwrap();
    server.install(&source).unwrap();
    server
}

#[test]
fn prepare_refuses_a_backend_with_no_installed_revision() {
    let _exclusive = support::exclusive();
    let temporary = tempfile::tempdir().unwrap();
    let server = two_revisions(temporary.path());

    assert!(matches!(
        server.prepare(&[support::latest(PROGRAM, "arrival")]),
        Err(Error::NotInstalled { .. })
    ));
}

#[test]
fn prepare_refuses_a_revision_that_is_not_installed() {
    let _exclusive = support::exclusive();
    let temporary = tempfile::tempdir().unwrap();
    let server = two_revisions(temporary.path());
    let request = PackageRequest {
        op: PROGRAM.to_owned(),
        selector: Selector::Fixed(support::revision(BACKEND, 9)),
    };

    match server.prepare(&[request]) {
        Err(Error::UnknownRevision { revision, .. }) => assert_eq!(revision, 9),
        other => panic!("unexpected response {other:?}"),
    }
}

/// `prepare` selects a backend's latest revision, and what it returns is the
/// package revision that will run: the package's parameter defaults fill
/// every argument the request leaves out, and an argument it states replaces
/// its default. Nothing is built.
#[test]
fn prepare_selects_the_latest_revision_with_its_parameter_defaults() {
    let _exclusive = support::exclusive();
    let temporary = tempfile::tempdir().unwrap();
    let server = two_revisions(temporary.path());
    let mut arguments = toml::Table::new();
    arguments.insert("tile".to_owned(), toml::Value::Integer(512));
    let request = PackageRequest {
        op: PROGRAM.to_owned(),
        selector: Selector::Latest {
            backend: BACKEND.to_owned(),
            arguments,
        },
    };

    let prepared = server.prepare(&[request]).unwrap();
    assert_eq!(prepared[0].0, PROGRAM);
    let revision: &PackageRevision = &prepared[0].1;
    assert_eq!(revision.revision, 2);
    assert_eq!(
        revision.arguments.get("tile"),
        Some(&toml::Value::Integer(512))
    );
    assert_eq!(
        revision.arguments.get("epsilon"),
        Some(&toml::Value::Float(1e-6))
    );
    assert!(
        server
            .list()
            .unwrap()
            .iter()
            .all(|entry| entry.modules.is_empty())
    );
}

/// A module set resolves from a store a release shipped: the server serves
/// the store's package revisions and their modules read-only, selects among
/// them, builds nothing, writes nothing into the shipped store, and numbers
/// its own installations after the shipped revisions.
#[test]
fn a_module_set_resolves_from_a_shipped_store() {
    let _exclusive = support::exclusive();
    let temporary = tempfile::tempdir().unwrap();
    let source = program_workspace(&temporary.path().join("source"));

    // What a release ships: a store holding a revision and its module.
    let shipped = temporary.path().join("shipped");
    let mut store = support::config(&shipped);
    store.cache = temporary.path().join("cache");
    BuildServer::open(&store).unwrap().install(&source).unwrap();
    support::publish(&store, 1, b"\0asm the shipped module");

    // A host whose own roots hold nothing.
    let mut config = support::config(&temporary.path().join("host"));
    config.read_only_stores = vec![shipped.clone()];
    let server = BuildServer::open(&config).unwrap();

    // The apply's selection takes the shipped revision.
    let prepared = server
        .prepare(&[support::latest(PROGRAM, BACKEND)])
        .unwrap();
    assert_eq!(prepared[0].1.revision, 1);

    // Its module resolves from the shipped store; nothing is built.
    let mut progress = Vec::new();
    let module = server
        .resolve(
            PROGRAM,
            &support::revision(BACKEND, 1),
            &Target::wasm(),
            SINGLE_KEY,
            &mut |step| progress.push(step),
        )
        .expect("the shipped module resolves");
    assert_eq!(
        support::file_of(&module, "module.wasm"),
        b"\0asm the shipped module"
    );
    assert!(module.files[0].path.starts_with(&shipped));
    assert!(progress.is_empty(), "a module the store holds is not built");

    // The host's own store root stays empty.
    assert!(
        fs::read_dir(&config.store_roots[0].path)
            .unwrap()
            .next()
            .is_none()
    );

    // An installation on this host numbers after the shipped revision and
    // lands in its own package root.
    let installed = server.install(&source).unwrap();
    assert_eq!(installed.revision, 2);
    assert!(
        revision_directory(&config.package_root, 2)
            .join("package.toml")
            .is_file()
    );
    assert!(!revision_directory(&shipped.join("packages"), 2).exists());
}
