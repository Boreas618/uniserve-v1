//! The module set an apply fixes at a real Build Server, over this build's operators: the engines a
//! daemon starts run its own image, so an operator of the build's vocabulary
//! (`proto::module::operator`) is fixed, pinnable and moved by a newer installed package, and an
//! operator the build does not launch is refused. Each operator's packages are fixed among the
//! revisions of the interface version this build launches (`proto::module::operator::version`),
//! so a revision installed for another version is fixed for no epoch of this build.

use std::io::Write as _;
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::thread::JoinHandle;

use build_server::server::{BuildServer, ServerConfig};
use build_server::store::Root;
use daemon::config::{Config, Stated};
use daemon::engine::control::{self, with_store_modules};
use daemon::epoch::{Change, Epoch, change};
use proto::module::{ModuleSlot, PackageRevision, Pin};

/// An operator of this build, whose packages the tests install.
const OP: &str = proto::module::operator::RMS_NORM;

/// An operator no build of this tree launches.
const UNKNOWN: &str = "later_attention";

/// The descriptor key the deployment pins [`OP`]'s package for.
const KEY: &str = "dtype_bf16";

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
/// built: fixing a module set selects among installed revisions and builds nothing.
struct Tree {
    policy: PathBuf,
    processing: PathBuf,
}

impl Tree {
    fn write(root: &Path) -> Self {
        let policy = format!(
            "op = \"program\"\nbackend = \"{}\"\n\n[source]\nkind = \"wasm\"\n",
            proto::config::DEFAULT_SCHEDULING
        );
        let processing = format!(
            "op = \"program\"\nbackend = \"{}\"\n\n[source]\nkind = \"wasm\"\n",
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
                ("policy/src/lib.rs", ""),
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

/// Writes a vendor cubin package of `op`'s backend `vendor` covering [`KEY`] into `directory`,
/// implementing version `interface` of the operator's interface, whose cubin holds `bytes`: two
/// calls with other bytes are two revisions of one package.
fn kernel_package(directory: &Path, op: &str, interface: u32, bytes: &str) -> PathBuf {
    let manifest = format!(
        "op = \"{op}\"\nbackend = \"vendor\"\ninterface_version = {interface}\n\n\
         [module]\nmetadata = \"metadata_{{descriptor}}.json\"\n\n\
         [source]\nkind = \"cubin\"\ncubin = \"artifact/module_{{descriptor}}.cubin\"\n\
         metadata = \"artifact/metadata_{{descriptor}}.json\"\n\n\
         [kernel]\ndescriptors = [{{ dimensions = {{ dtype = [\"bf16\"] }} }}]\n"
    );
    write(
        directory,
        &[
            ("package.toml", &manifest),
            (&format!("artifact/module_{KEY}.cubin"), bytes),
            (
                &format!("artifact/metadata_{KEY}.json"),
                r#"{"name": "vendor_kernel"}"#,
            ),
        ],
    );
    directory.to_path_buf()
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
            targets: Vec::new(),
            cache: directory.join("cache"),
            // No Python environment: nothing here is compiled.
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
            targets: Vec::new(),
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

/// A deployment whose `[kernels]` table pins `op`'s key [`KEY`] to `vendor@latest`.
fn pinning(op: &str) -> Config {
    let mut config = Config {
        model: Some("org/model".to_owned()),
        ..Config::default()
    };
    config.kernels.insert(
        op.to_owned(),
        [(
            KEY.to_owned(),
            Pin {
                backend: "vendor".to_owned(),
                revision: None,
            },
        )]
        .into(),
    );
    config
}

/// The package `fixed` holds in `slot`, by its backend and revision.
fn held(fixed: &proto::module::ModuleSet, slot: &ModuleSlot) -> Option<(String, u32)> {
    fixed
        .kernels
        .get(slot)
        .map(|package: &PackageRevision| (package.backend.clone(), package.revision))
}

/// The slot of [`OP`]'s `vendor` package among the operator's candidates.
fn candidate() -> ModuleSlot {
    ModuleSlot {
        op: OP.to_owned(),
        key: None,
        part: Some("vendor".to_owned()),
    }
}

/// An operator of this build is pinned and fixed in the epoch's module set, a newer installed
/// package of it moves the set as a kernel generation, and a pin of an operator this build does
/// not launch is refused, naming it.
#[test]
fn the_module_set_is_fixed_over_this_build_s_operators() {
    let directory = tempfile::tempdir().unwrap();
    let tree = Tree::write(&directory.path().join("tree"));
    let version = proto::module::operator::version(OP);
    let kernel = kernel_package(&directory.path().join("kernel"), OP, version, "first");
    let serving = Serving::start(
        &directory.path().join("server"),
        &[&tree.policy, &tree.processing, &kernel],
    );

    let config = pinning(OP);
    config
        .validate(&Stated::from_paths(Vec::new()))
        .expect("a pin of an operator of this build is a valid configuration");
    let named = daemon::epoch::modules_of(&config);
    let fixed = with_store_modules(&serving.local(), &named).unwrap();
    let pinned = ModuleSlot::key(OP, KEY);
    assert_eq!(held(&fixed, &pinned), Some(("vendor".to_owned(), 1)));
    assert_eq!(held(&fixed, &candidate()), Some(("vendor".to_owned(), 1)));

    // A newer package of the operator is installed: the next apply of the same configuration
    // fixes it, a change of the kernels alone, which the serving engines take as a generation.
    let newer = kernel_package(&directory.path().join("kernel"), OP, version, "second");
    let installed = build_server::Client::connect(&serving.socket)
        .unwrap()
        .install(&newer)
        .unwrap();
    assert_eq!(installed.revision, 2);
    let refixed = with_store_modules(&serving.local(), &named).unwrap();
    assert_eq!(held(&refixed, &pinned), Some(("vendor".to_owned(), 2)));
    assert_eq!(held(&refixed, &candidate()), Some(("vendor".to_owned(), 2)));
    assert_eq!(
        change(
            &Epoch::with_modules(config.clone(), fixed).unwrap(),
            &Epoch::with_modules(config, refixed).unwrap()
        ),
        Change::Generation
    );

    // An operator this build does not launch is no operator of the epoch: its pin is refused.
    let refused = with_store_modules(
        &serving.local(),
        &daemon::epoch::modules_of(&pinning(UNKNOWN)),
    )
    .expect_err("this build launches no such operator");
    let refused = format!("{refused:#}");
    assert!(
        refused.contains(UNKNOWN) && refused.contains("this build"),
        "{refused}"
    );
}

/// The operator's packages are fixed among the revisions of the version of its interface this
/// build launches: a later revision of another version is no candidate, and a pin of it is
/// refused, naming both versions.
#[test]
fn kernels_are_fixed_at_the_interface_versions_this_build_launches() {
    let directory = tempfile::tempdir().unwrap();
    let tree = Tree::write(&directory.path().join("tree"));
    let version = proto::module::operator::version(OP);
    let packages = directory.path().join("kernel");
    let launched = kernel_package(&packages, OP, version, "first");
    let serving = Serving::start(
        &directory.path().join("server"),
        &[&tree.policy, &tree.processing, &launched],
    );
    let other = kernel_package(&packages, OP, version + 1, "second");
    let mut client = build_server::Client::connect(&serving.socket).unwrap();
    assert_eq!(client.install(&other).unwrap().revision, 2);

    let fixed = with_store_modules(
        &serving.local(),
        &daemon::epoch::modules_of(&Config {
            model: Some("org/model".to_owned()),
            ..Config::default()
        }),
    )
    .unwrap();
    assert_eq!(held(&fixed, &candidate()), Some(("vendor".to_owned(), 1)));

    // A pin of the latest revision is the revision of the launched version, and a pin of the
    // revision of the other version is refused, naming both versions.
    let mut pinned = pinning(OP);
    let latest = with_store_modules(&serving.local(), &daemon::epoch::modules_of(&pinned)).unwrap();
    assert_eq!(
        held(&latest, &ModuleSlot::key(OP, KEY)),
        Some(("vendor".to_owned(), 1))
    );
    let kernels = pinned.kernels.get_mut(OP).unwrap();
    kernels.get_mut(KEY).unwrap().revision = Some(2);
    let refused = with_store_modules(&serving.local(), &daemon::epoch::modules_of(&pinned))
        .expect_err("this build launches another version than revision 2 implements");
    let refused = format!("{refused:#}");
    assert!(
        refused.contains(&format!("implements version {}", version + 1))
            && refused.contains(&format!("launches version {version}")),
        "{refused}"
    );
}
