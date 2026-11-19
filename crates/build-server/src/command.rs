//! The `uniserve build-server` command (design sections 6.1 and 6.3).
//!
//! Its subcommands:
//!
//! - `serve --deployment NAME`: runs the deployment's Build Server on this node
//!   until it is stopped. With `--daemon` it leaves its starter's session first
//!   (`service::host::detach`), which is how the deployment's daemon starts it
//!   when none serves (`service::host::start`).
//! - `install <package>`: installs one package on the upstream
//!   Build Server and prints its revision. Only the upstream accepts it;
//!   another server names where the upstream is.
//! - `list`: prints the installed packages, their revisions and their
//!   modules.
//! - `resolve <op> <backend> <revision>`: prints where the store holds a
//!   package revision's module files, building the module first when it is
//!   missing.
//! - `build --package <dir> --store <dir>`: fills a store directory with the
//!   modules of package directories, with a Build Server of its own for the
//!   length of the build ([`crate::build`]). The store's `packages` and
//!   `modules` are then a `serve`'s package root and store root, or the
//!   read-only store a release ships.
//!
//! The server allocates no device memory (design section 6.1). Its toolchain
//! is cargo's (`crate::toolchain`): no option names a compiler. The source
//! tree it is given (`--source`, [`crate::tree`]) holds the serving packages
//! the upstream server installs when it starts and the program SDK.

use std::io::Write;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::builder::Limits;
use crate::protocol::Client;
use crate::server::{BuildServer, ServerConfig};
use crate::store::Root;
use crate::target::Target;
use crate::{Error, Result};

/// The `build-server` command's arguments.
#[derive(Debug, clap::Parser)]
#[command(
    name = "build-server",
    about = "Compile packages, keep the modules, and hand them out"
)]
pub struct Args {
    #[command(subcommand)]
    pub command: Command,
}

/// The `build-server` subcommands.
#[derive(Debug, clap::Subcommand)]
pub enum Command {
    /// Run a deployment's Build Server on this node until stopped.
    Serve(Box<ServeArgs>),
    /// Install a package on the upstream Build Server.
    Install {
        #[command(flatten)]
        server: Address,
        /// The package directory, as the Build Server's host sees it.
        package: PathBuf,
        /// Print the installed package as one JSON object ([`InstalledPackage`])
        /// instead of its text line.
        #[arg(long)]
        json: bool,
    },
    /// List the installed packages, revisions and modules.
    List {
        #[command(flatten)]
        server: Address,
        /// Print the listing as one JSON array ([`ListedPackage`]) instead of
        /// its text rendering.
        #[arg(long)]
        json: bool,
    },
    /// Resolve one module and print the path of each of its files in the
    /// store, building the module first when the store misses it.
    Resolve {
        #[command(flatten)]
        server: Address,
        /// The interface the package implements, such as `program` or an operator's name.
        op: String,
        /// The package's implementation name.
        backend: String,
        /// The package's revision.
        revision: u32,
        /// Print the module as one JSON object ([`ResolvedModule`]) instead of
        /// one file path per line.
        #[arg(long)]
        json: bool,
    },
    /// Build the modules of package directories into a store directory.
    Build(Box<BuildArgs>),
}

/// The arguments of `build`.
#[derive(Debug, Clone, clap::Args)]
pub struct BuildArgs {
    /// The directory of a package: it is installed and its module built;
    /// repeatable.
    #[arg(long = "package", value_name = "DIR", required = true)]
    pub package: Vec<PathBuf>,
    /// The store directory: installed packages under `packages`, modules
    /// under `modules`. An existing store is extended.
    #[arg(long, value_name = "DIR")]
    pub store: PathBuf,
    /// How many builds may run at once, and how many compiler processes each
    /// may run (4 when unset).
    #[arg(long, value_name = "COUNT")]
    pub max_jobs: Option<usize>,
    /// The peak host memory one build reserves, in bytes.
    #[arg(long, value_name = "BYTES")]
    pub peak_memory: Option<u64>,
}

/// The Build Server an operator's command reaches: the one on the socket it names, or the Build
/// Server of the deployment it names on this node ([`crate::socket`]).
#[derive(Debug, Clone, PartialEq, Eq, clap::Args)]
#[group(required = true, multiple = false)]
pub struct Address {
    /// The Build Server's socket.
    #[arg(long, value_name = "PATH")]
    pub socket: Option<PathBuf>,
    /// The deployment whose Build Server on this node is meant.
    #[arg(long, value_name = "NAME")]
    pub deployment: Option<String>,
}

impl Address {
    /// The socket the address names, made absolute.
    ///
    /// # Errors
    ///
    /// Fails when a deployment is named and the user has no runtime directory, or the name is no
    /// deployment's.
    pub fn socket(&self) -> std::io::Result<PathBuf> {
        match (&self.socket, &self.deployment) {
            (Some(socket), _) => Ok(absolute(socket.clone())),
            (None, Some(deployment)) => {
                crate::socket(&service::RuntimeDirectory::of_user()?, deployment)
            }
            (None, None) => Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "name the Build Server's deployment (--deployment) or its socket (--socket)",
            )),
        }
    }
}

/// The arguments of `serve`.
#[derive(Debug, Clone, clap::Args)]
pub struct ServeArgs {
    /// The deployment this Build Server builds for: its socket, packages, modules and caches are
    /// the deployment's own on this node.
    #[arg(long, value_name = "NAME")]
    pub deployment: String,
    /// The socket to listen on; the deployment's ([`crate::socket`]) when unset.
    #[arg(long, value_name = "PATH")]
    pub socket: Option<PathBuf>,
    /// Leave the starter's session, log beside the socket, and return to the
    /// starter once serving, printing the server's readiness record.
    #[arg(long)]
    pub daemon: bool,
    /// The inherited descriptor the server writes its readiness record to
    /// (`service::Readiness`, one JSON line) once it serves.
    #[arg(long, value_name = "FD")]
    pub ready_fd: Option<i32>,
    #[command(flatten)]
    pub settings: Settings,
}

/// How a Build Server serves: its roots, its upstream, its source tree and its limits.
///
/// The same settings are `serve`'s flags and a deployment's `build_config` table. The
/// deployment's daemon starts the deployment's Build Server on its node with these settings
/// ([`Settings::arguments`]) when none serves there, and replaces one that serves with others.
#[derive(Debug, Clone, Default, PartialEq, Eq, clap::Args, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Settings {
    /// The installed packages; writable only on the upstream server.
    /// `build-server/packages` in the deployment's data directory when unset.
    #[arg(long, value_name = "DIR")]
    #[serde(skip_serializing_if = "Option::is_none")]
    pub package_root: Option<PathBuf>,
    /// A module store root; the first is writable, the rest are read-only
    /// (design section 5.3). `build-server/modules` in the deployment's data
    /// directory when none is given.
    #[arg(long = "store-root", value_name = "DIR")]
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub store_roots: Vec<PathBuf>,
    /// The upstream Build Server's socket, when this server is not it.
    #[arg(long, value_name = "PATH")]
    #[serde(skip_serializing_if = "Option::is_none")]
    pub upstream: Option<PathBuf>,
    /// The UniServe source tree this server builds from ([`crate::tree`]):
    /// the upstream server installs its serving packages when it starts, and
    /// a policy package's program crates are built in its workspace. Unset,
    /// the server installs nothing by itself and refuses a program crate.
    #[arg(long, value_name = "DIR")]
    #[serde(skip_serializing_if = "Option::is_none")]
    pub source: Option<PathBuf>,
    /// A store this server serves and never writes: a directory `build
    /// --store` made, such as the one a release ships. Its packages and
    /// modules are served with no toolchain; repeatable.
    #[arg(long = "read-only-store", value_name = "DIR")]
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub read_only_stores: Vec<PathBuf>,
    /// How many builds may run at once, and how many compiler processes each
    /// may run (4 when unset).
    #[arg(long, value_name = "COUNT")]
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_jobs: Option<usize>,
    /// Host memory, in bytes, that must stay free before a build starts
    /// (8 GiB when unset).
    #[arg(long, value_name = "BYTES")]
    #[serde(skip_serializing_if = "Option::is_none")]
    pub host_reserve: Option<u64>,
    /// The peak host memory one build reserves, in bytes; the larger of
    /// `max_jobs` × 2 GiB and 16 GiB unless stated
    /// ([`Limits::peak_memory_for`]).
    #[arg(long, value_name = "BYTES")]
    #[serde(skip_serializing_if = "Option::is_none")]
    pub peak_memory: Option<u64>,
}

impl Settings {
    /// The `serve` flags that state these settings: a starter passes them after `--socket`
    /// and `--daemon` (`service::host::start`), with the deployment's name.
    pub fn arguments(&self) -> Vec<String> {
        let mut arguments = Vec::new();
        let mut push = |flag: &str, value: String| {
            arguments.push(format!("--{flag}"));
            arguments.push(value);
        };
        let path = |path: &Path| path.to_string_lossy().into_owned();

        if let Some(root) = &self.package_root {
            push("package-root", path(root));
        }
        for root in &self.store_roots {
            push("store-root", path(root));
        }
        if let Some(upstream) = &self.upstream {
            push("upstream", path(upstream));
        }
        if let Some(source) = &self.source {
            push("source", path(source));
        }
        for store in &self.read_only_stores {
            push("read-only-store", path(store));
        }
        if let Some(jobs) = self.max_jobs {
            push("max-jobs", jobs.to_string());
        }
        if let Some(reserve) = self.host_reserve {
            push("host-reserve", reserve.to_string());
        }
        if let Some(bytes) = self.peak_memory {
            push("peak-memory", bytes.to_string());
        }
        arguments
    }

    /// The server configuration these settings describe for a server of `deployment`.
    ///
    /// Every path is made absolute, and an unset root is the deployment's own:
    /// `build-server/packages` and `build-server/modules` in the deployment's directory of the
    /// user's data directory (`deployments/<name>`, [`service::deployment`]). The server's cache
    /// (cargo's target directory, the vendored sources and the builds' workspaces) is
    /// `build-server` in the deployment's directory of the user's cache directory
    /// ([`service::cache_directory`]): no deployment builds in or reads another's. A server of no
    /// deployment (`build`, which names its store) keeps its cache in the user's cache directory.
    ///
    /// # Errors
    ///
    /// Fails when the user's data or cache directory cannot be resolved, or `deployment` names
    /// no deployment's directory.
    pub fn config(&self, deployment: Option<&str>) -> Result<ServerConfig> {
        let of = |directory: PathBuf| -> std::io::Result<PathBuf> {
            let directory = match deployment {
                Some(deployment) => service::deployment(&directory, deployment)?,
                None => directory,
            };
            Ok(directory.join(crate::SERVICE))
        };
        let data = of(service::data_directory()?)?;
        let package_root = self
            .package_root
            .clone()
            .unwrap_or_else(|| data.join("packages"));
        let store_roots = if self.store_roots.is_empty() {
            vec![data.join("modules")]
        } else {
            self.store_roots.clone()
        };

        // The first store root is the one this host writes; the rest are
        // shared read-only roots (design section 5.3).
        let store_roots = store_roots
            .into_iter()
            .enumerate()
            .map(|(index, path)| Root {
                path: absolute(path),
                writable: index == 0,
            })
            .collect();

        let mut limits = Limits::default();
        if let Some(jobs) = self.max_jobs {
            limits.max_jobs = jobs;
            limits.peak_memory = Limits::peak_memory_for(jobs);
        }
        if let Some(reserve) = self.host_reserve {
            limits.host_reserve = reserve;
        }
        if let Some(bytes) = self.peak_memory {
            limits.peak_memory = bytes;
        }

        Ok(ServerConfig {
            package_root: absolute(package_root),
            store_roots,
            upstream: self.upstream.clone().map(absolute),
            read_only_stores: self
                .read_only_stores
                .iter()
                .cloned()
                .map(absolute)
                .collect(),
            limits,
            cache: of(service::cache_directory()?)?,
            source: self.source.clone().map(absolute),
        })
    }
}

/// Runs the command. `serve --daemon` forks, so the caller has started no
/// thread.
///
/// # Errors
///
/// Fails when the server cannot start, the package cannot be installed, or the
/// running server cannot be reached.
pub fn run(args: Args, levels: &service::logging::Levels) -> Result<()> {
    match args.command {
        Command::Serve(serve) => run_serve(*serve, levels),
        Command::Install {
            server,
            package,
            json,
        } => {
            let mut client = Client::connect(&server.socket()?)?;
            let installed = client.install(&absolute(package))?;
            if json {
                write_line(
                    &mut std::io::stdout().lock(),
                    &InstalledPackage {
                        op: &installed.op,
                        backend: &installed.backend,
                        revision: installed.revision,
                    },
                )?;
            } else {
                println!(
                    "{} {} revision {}",
                    installed.op, installed.backend, installed.revision
                );
            }
            Ok(())
        }
        Command::List { server, json } => {
            let mut client = Client::connect(&server.socket()?)?;
            let listing = client.list()?;
            if json {
                let packages: Vec<ListedPackage<'_>> = listing
                    .iter()
                    .map(|entry| ListedPackage {
                        op: &entry.package.op,
                        backend: &entry.package.backend,
                        revision: entry.package.revision,
                        commit: entry.origin.commit.as_deref(),
                        clean: entry.origin.clean,
                        modules: entry
                            .modules
                            .iter()
                            .map(|module| ListedModule {
                                target: module.target.to_string(),
                                descriptor: &module.descriptor,
                                interface_version: module.interface.newest(),
                                interface_oldest: module.interface.oldest(),
                            })
                            .collect(),
                    })
                    .collect();
                write_line(&mut std::io::stdout().lock(), &packages)?;
                return Ok(());
            }
            for entry in listing {
                let (package, origin) = (&entry.package, &entry.origin);
                // The commit the revision was installed from, marked when its tree was not clean.
                let commit = match (&origin.commit, origin.clean) {
                    (Some(commit), true) => format!(" commit {commit}"),
                    (Some(commit), false) => format!(" commit {commit} (modified)"),
                    (None, _) => String::new(),
                };
                println!(
                    "{} {} revision {}{commit}",
                    package.op, package.backend, package.revision
                );
                for module in entry.modules {
                    println!("    {} {}", module.target, module.descriptor);
                }
            }
            Ok(())
        }
        Command::Resolve {
            server,
            op,
            backend,
            revision,
            json,
        } => {
            let mut client = Client::connect(&server.socket()?)?;
            let module = client.resolve(
                &op,
                &proto::module::PackageRevision {
                    backend,
                    revision,
                    arguments: toml::Table::new(),
                },
                &Target::wasm(),
                crate::manifest::SINGLE_KEY,
                &mut |progress| {
                    eprintln!("{} {:?}", progress.path, progress.state);
                },
            )?;
            if json {
                write_line(
                    &mut std::io::stdout().lock(),
                    &ResolvedModule {
                        files: module
                            .files
                            .iter()
                            .map(|file| file.path.as_path())
                            .collect(),
                        commit: module.origin.commit.as_deref(),
                        clean: module.origin.clean,
                    },
                )?;
                return Ok(());
            }
            for file in module.files {
                println!("{}", file.path.display());
            }
            Ok(())
        }
        Command::Build(build) => run_build(*build),
    }
}

/// What `install --json` prints: the package the server installed and the revision it numbered.
#[derive(Serialize)]
pub struct InstalledPackage<'a> {
    pub op: &'a str,
    pub backend: &'a str,
    pub revision: u32,
}

/// One element of what `list --json` prints: an installed package revision, the commit of the
/// tree it was installed from and whether that tree was clean, and the modules its store holds.
#[derive(Serialize)]
pub struct ListedPackage<'a> {
    pub op: &'a str,
    pub backend: &'a str,
    pub revision: u32,
    pub commit: Option<&'a str>,
    pub clean: bool,
    pub modules: Vec<ListedModule<'a>>,
}

/// One module of a [`ListedPackage`]: the target it was built for, its key and the interface
/// versions it was built for, from its oldest to its newest (equal for a package of one version).
#[derive(Serialize)]
pub struct ListedModule<'a> {
    pub target: String,
    pub descriptor: &'a str,
    pub interface_version: u32,
    pub interface_oldest: u32,
}

/// What `resolve --json` prints: the path of each of the module's files in the store, and the
/// commit of the tree its package revision was installed from with whether that tree was clean.
#[derive(Serialize)]
pub struct ResolvedModule<'a> {
    pub files: Vec<&'a Path>,
    pub commit: Option<&'a str>,
    pub clean: bool,
}

/// Writes `value` to `writer` as one JSON line and flushes it.
fn write_line(writer: &mut impl Write, value: &impl Serialize) -> std::io::Result<()> {
    serde_json::to_writer(&mut *writer, value)?;
    writer.write_all(b"\n")?;
    writer.flush()
}

/// Builds the named packages' modules into the store and prints one line per package: `ok`,
/// its interface, its backend and the number of files its module holds, or `FAILED`, its
/// interface and its backend. Every line is tab-separated.
fn run_build(args: BuildArgs) -> Result<()> {
    // The store's two directories are the roots a `serve` is given.
    let store = absolute(args.store);
    std::fs::create_dir_all(&store)?;
    let settings = Settings {
        package_root: Some(store.join(crate::build::PACKAGES)),
        store_roots: vec![store.join(crate::build::MODULES)],
        max_jobs: args.max_jobs,
        peak_memory: args.peak_memory,
        ..Settings::default()
    };
    let config = settings.config(None)?;

    let packages: Vec<PathBuf> = args.package.into_iter().map(absolute).collect();
    let total = packages.len();
    let mut unbuilt = Vec::new();
    let failures =
        crate::build::build(&config, &packages, &mut |op, backend, files| match files {
            Some(files) => println!("ok\t{op}\t{backend}\t{files} files"),
            None => {
                println!("FAILED\t{op}\t{backend}");
                unbuilt.push(format!("{op} {backend}"));
            }
        })?;

    println!(
        "\n{} of {total} modules built into the store at {}",
        total - unbuilt.len(),
        config.store_roots[0].path.display()
    );
    if failures.is_empty() {
        return Ok(());
    }
    eprintln!("\n{} failure(s):", failures.len());
    for failure in &failures {
        eprintln!("  {failure}");
    }
    Err(Error::Unbuilt {
        packages: unbuilt,
        total,
        failures: failures.len(),
    })
}

/// Serves until the process is stopped.
fn run_serve(serve: ServeArgs, levels: &service::logging::Levels) -> Result<()> {
    let socket = match &serve.socket {
        Some(socket) => absolute(socket.clone()),
        None => crate::socket(&service::RuntimeDirectory::of_user()?, &serve.deployment)?,
    };
    let inherited = serve
        .ready_fd
        // SAFETY: the starter passed this descriptor for the readiness record; nothing else in
        // this process owns it.
        .map(|fd| unsafe { service::ReadyFd::inherit(fd) })
        .transpose()?;

    // Forked before any thread exists.
    let mut ready = if serve.daemon {
        Some(service::host::detach(&socket, inherited)?)
    } else {
        inherited
    };
    service::logging::init("BuildServer", levels, service::logging::Output::Stderr);
    // A stop signal makes this descriptor readable, which ends the serving.
    let (stop, _flag) = service::stop_signals()?;

    let (listener, starting) = match service::host::bind::<Settings>(&socket)? {
        service::host::Bound::Owner { listener, starting } => (listener, starting),
        service::host::Bound::Serving(record) => {
            tracing::info!(socket = %socket.display(), pid = record.pid, "another build server serves this socket");
            if let Some(ready) = &mut ready {
                ready.report(&record)?;
            }
            return Ok(());
        }
    };

    let config = serve.settings.config(Some(&serve.deployment))?;
    let server = std::sync::Arc::new(BuildServer::open(&config)?);
    // The upstream installs its source tree's serving packages before it
    // serves, so the first deployment that asks selects from them.
    if let (Some(source), None) = (&config.source, &config.upstream) {
        server.install_tree(source)?;
    }
    let record = crate::readiness(&socket, &serve.settings);
    let lock = starting.finish(&record)?;
    if let Some(mut ready) = ready {
        ready.report(&record)?;
    }
    tracing::info!(socket = %socket.display(), "build server serving");
    let served = server.serve_on(listener, lock, &stop);
    tracing::info!("build server stopped");
    served
}

/// A path made absolute against the directory the command was started in:
/// every path the command takes is absolute before it reaches the server,
/// whose builds run in other directories (the store's copy of a package).
fn absolute(path: PathBuf) -> PathBuf {
    if path.is_absolute() {
        return path;
    }
    std::path::absolute(&path).unwrap_or(path)
}
