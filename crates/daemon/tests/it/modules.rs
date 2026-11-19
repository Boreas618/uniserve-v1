//! The module set an apply fixes at a real Build Server: every program the deployment names at
//! the revision it states, else at its latest installed one, so a newer installed package moves
//! the set, and a revision that is not installed is refused.

use std::io::Write as _;
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::thread::JoinHandle;

use build_server::server::{BuildServer, ServerConfig};
use build_server::store::Root;
use daemon::config::Config;
use daemon::engine::control::{self, with_store_modules};
use daemon::epoch::{Change, Epoch, change};

/// Writes each file under `root`, creating its directories.
fn write(root: &Path, files: &[(&str, &str)]) {
    for (name, text) in files {
        let path = root.join(name);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, text).unwrap();
    }
}

/// A source tree of the two programs every apply fixes, as a workspace of two crates: the default
/// scheduling policy's program package and the default processing program's package. Neither is
/// built: fixing a module set selects among installed revisions and builds nothing. Two writes
/// with other `contents` of the policy's source are two revisions of its package.
struct Tree {
    policy: PathBuf,
    processing: PathBuf,
}

impl Tree {
    fn write(root: &Path, contents: &str) -> Self {
        let policy = format!(
            "op = \"program\"\nbackend = \"{}\"\n",
            proto::config::DEFAULT_SCHEDULING
        );
        let processing = format!(
            "op = \"program\"\nbackend = \"{}\"\n",
            proto::config::DEFAULT_PROCESSING
        );
        write(
            root,
            &[
                (
                    "Cargo.toml",
                    "[workspace]\nmembers = [\"policy\", \"processing\"]\nresolver = \"2\"\n",
                ),
                (
                    "policy/Cargo.toml",
                    "[package]\nname = \"policy-fixture\"\nversion = \"0.1.0\"\n\
                     edition = \"2024\"\npublish = false\n\n[lib]\ncrate-type = [\"cdylib\"]\n",
                ),
                ("policy/src/lib.rs", contents),
                ("policy/package.toml", &policy),
                (
                    "processing/Cargo.toml",
                    "[package]\nname = \"processing-fixture\"\nversion = \"0.1.0\"\n\
                     edition = \"2024\"\npublish = false\n\n[lib]\ncrate-type = [\"cdylib\"]\n",
                ),
                ("processing/src/lib.rs", ""),
                ("processing/package.toml", &processing),
            ],
        );
        Self {
            policy: root.join("policy"),
            processing: root.join("processing"),
        }
    }
}

/// A Build Server of fresh roots serving on its socket on a thread of its own, the upstream that
/// takes installations, until it is dropped.
struct Serving {
    socket: PathBuf,
    /// The other end of the descriptor the server stops on.
    stop: UnixStream,
    thread: Option<JoinHandle<()>>,
}

impl Serving {
    /// Opens a server over roots in `directory`, installs `packages` before it serves, and binds
    /// its socket before this returns, so a client connects at once.
    fn start(directory: &Path, packages: &[&Path]) -> Self {
        let server = BuildServer::open(&ServerConfig {
            package_root: directory.join("packages"),
            store_roots: vec![Root {
                path: directory.join("modules"),
                writable: true,
            }],
            upstream: None,
            read_only_stores: Vec::new(),
            limits: build_server::Limits::default(),
            cache: directory.join("cache"),
            // No source tree: nothing here is compiled.
            source: None,
        })
        .unwrap();
        for package in packages {
            server.install(package).unwrap();
        }

        let socket = directory.join("build-server.sock");
        let (listener, starting) = service::host::bind::<build_server::command::Settings>(&socket)
            .unwrap()
            .owned(&socket)
            .expect("no other server owns the socket");
        let lock = starting
            .finish(&build_server::readiness(
                &socket,
                &build_server::command::Settings::default(),
            ))
            .unwrap();
        let (stop, stopped) = UnixStream::pair().unwrap();
        let server = Arc::new(server);
        let thread = std::thread::spawn(move || server.serve_on(listener, lock, &stopped).unwrap());
        Self {
            socket,
            stop,
            thread: Some(thread),
        }
    }

    /// The server as the leader's daemon reaches it when it fixes a module set.
    fn local(&self) -> control::BuildServer {
        control::BuildServer {
            host: "leader".to_owned(),
            socket: self.socket.clone(),
        }
    }
}

impl Drop for Serving {
    fn drop(&mut self) {
        (&self.stop).write_all(&[1]).unwrap();
        if let Some(thread) = self.thread.take() {
            thread.join().unwrap();
        }
    }
}

/// A deployment of the default programs.
fn deployment() -> Config {
    Config {
        model: Some("org/model".to_owned()),
        ..Config::default()
    }
}

/// The module set is fixed at the latest installed revision of every program the deployment
/// leaves unset, a newer installed package moves it as a generation, and a revision the
/// deployment states that is not installed is refused, naming it.
#[test]
fn the_module_set_is_fixed_at_the_installed_revisions() {
    let directory = tempfile::tempdir().unwrap();
    let tree = Tree::write(&directory.path().join("tree"), "");
    let serving = Serving::start(
        &directory.path().join("server"),
        &[&tree.policy, &tree.processing],
    );

    let config = deployment();
    let named = daemon::epoch::modules_of(&config);
    let fixed = with_store_modules(&serving.local(), &named).unwrap();
    assert_eq!(fixed.policy.revision, 1);
    assert_eq!(
        fixed.processing.as_ref().map(|package| package.revision),
        Some(1)
    );

    // A newer policy is installed: the next apply of the same configuration fixes it, a change
    // of the modules alone, which the serving engines take as a generation.
    let newer = Tree::write(&directory.path().join("tree"), "// the second revision\n");
    let installed = build_server::Client::connect(&serving.socket)
        .unwrap()
        .install(&newer.policy)
        .unwrap();
    assert_eq!(installed.revision, 2);
    let refixed = with_store_modules(&serving.local(), &named).unwrap();
    assert_eq!(refixed.policy.revision, 2);
    assert_eq!(
        change(
            &Epoch::with_modules(config.clone(), fixed).unwrap(),
            &Epoch::with_modules(config.clone(), refixed).unwrap()
        ),
        Change::Generation
    );

    // A processing revision the deployment states and the Build Server does not hold is refused.
    let mut stated = config;
    stated.worker_config.processing_revision = Some(9);
    let refused = with_store_modules(&serving.local(), &daemon::epoch::modules_of(&stated))
        .expect_err("no such revision is installed");
    let refused = format!("{refused:#}");
    assert!(refused.contains("revision 9"), "{refused}");
}
