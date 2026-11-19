//! The `uniserve build-server` command (design section 6.1): the arguments
//! an operator types and a daemon passes, and a deployment's `build_config`,
//! read into the server's configuration. No server runs here.

use std::path::PathBuf;

use build_server::builder::Limits;
use build_server::command::{Args, Command, ServeArgs, Settings};
use build_server::store::Root;
use clap::Parser as _;

const GIB: u64 = 1 << 30;

/// The deployment the commands of these cases serve.
const DEPLOYMENT: &str = "qwen3";

/// The `serve` command of [`DEPLOYMENT`]'s Build Server with `arguments`.
fn serve(arguments: &[&str]) -> ServeArgs {
    let args = Args::try_parse_from(
        ["build-server", "serve", "--deployment", DEPLOYMENT]
            .iter()
            .chain(arguments),
    )
    .expect("the serve command parses");
    match args.command {
        Command::Serve(serve) => *serve,
        other => panic!("a serve command, not {other:?}"),
    }
}

#[test]
fn serve_takes_the_roots_and_the_limits() {
    let serve = serve(&[
        "--socket",
        "/run/uniserve/build-server.sock",
        "--package-root",
        "/var/lib/uniserve/packages",
        "--store-root",
        "/var/lib/uniserve/modules",
        "--store-root",
        "/shared/uniserve/modules",
        "--max-jobs",
        "4",
        "--host-reserve",
        "8589934592",
        "--peak-memory",
        "34359738368",
    ]);
    assert!(!serve.daemon);
    assert_eq!(serve.deployment, DEPLOYMENT);
    assert_eq!(
        serve.socket,
        Some(PathBuf::from("/run/uniserve/build-server.sock"))
    );

    let config = serve.settings.config(Some(DEPLOYMENT)).unwrap();
    assert_eq!(
        config.package_root,
        PathBuf::from("/var/lib/uniserve/packages")
    );
    // The first store root is the one this host writes; a shared root after
    // it is read-only (design section 5.3).
    assert_eq!(
        config.store_roots,
        vec![
            Root {
                path: PathBuf::from("/var/lib/uniserve/modules"),
                writable: true,
            },
            Root {
                path: PathBuf::from("/shared/uniserve/modules"),
                writable: false,
            },
        ]
    );
    assert_eq!(config.limits.max_jobs, 4);
    assert_eq!(config.limits.host_reserve, 8 * GIB);
    assert_eq!(config.limits.peak_memory, 32 * GIB);
    assert!(config.upstream.is_none(), "the upstream is optional");
}

/// A build reserves the larger of `max_jobs` × 2 GiB and 16 GiB unless the
/// settings state its peak.
#[test]
fn a_builds_peak_memory_follows_its_jobs_unless_stated() {
    let unstated = serve(&["--max-jobs", "16"]).settings;
    let config = unstated.config(Some(DEPLOYMENT)).unwrap();
    assert_eq!(config.limits.peak_memory, 32 * GIB);
    assert_eq!(Limits::default().peak_memory, 16 * GIB);
}

/// The settings a daemon starts a host's Build Server with.
fn deployment() -> Settings {
    Settings {
        package_root: Some(PathBuf::from("/var/lib/uniserve/packages")),
        store_roots: vec![
            PathBuf::from("/var/lib/uniserve/modules"),
            PathBuf::from("/shared/uniserve/modules"),
        ],
        upstream: Some(PathBuf::from("/run/uniserve/leader.sock")),
        source: Some(PathBuf::from("/srv/uniserve")),
        read_only_stores: vec![PathBuf::from("/opt/uniserve/store")],
        max_jobs: Some(2),
        host_reserve: Some(GIB),
        peak_memory: Some(32 * GIB),
    }
}

/// A daemon starts a host's Build Server from its deployment's settings: the
/// flags it passes after the socket read back as the same settings.
#[test]
fn settings_survive_the_command_line() {
    let settings = deployment();
    let arguments = settings.arguments();
    let arguments: Vec<&str> = arguments.iter().map(String::as_str).collect();
    assert_eq!(serve(&arguments).settings, settings);
    assert!(Settings::default().arguments().is_empty());
}

/// A deployment's `build_config` reads back as written, and a key no setting
/// has is refused.
#[test]
fn a_deployments_build_config_reads_back_as_written() {
    let written = toml::to_string(&deployment()).unwrap();
    assert_eq!(toml::from_str::<Settings>(&written).unwrap(), deployment());
    assert!(toml::from_str::<Settings>("compilers = [\"nvcc\"]\n").is_err());
    assert!(
        Args::try_parse_from(["build-server", "serve", "--peak-memory", "cargo=1"]).is_err(),
        "--peak-memory is a number of bytes"
    );
}

/// A Build Server serves one deployment, which it is told; told nothing else, its roots and its
/// cache are that deployment's own, and two deployments' never meet.
#[test]
fn serve_needs_its_deployment_alone() {
    assert!(
        Args::try_parse_from(["build-server", "serve"]).is_err(),
        "a Build Server serves a deployment it is told"
    );
    let serve = serve(&[]);
    assert_eq!(serve.socket, None);

    let config = serve.settings.config(Some(DEPLOYMENT)).unwrap();
    assert!(
        config
            .package_root
            .ends_with("uniserve/deployments/qwen3/build-server/packages")
    );
    assert_eq!(config.store_roots.len(), 1);
    assert!(
        config.store_roots[0]
            .path
            .ends_with("uniserve/deployments/qwen3/build-server/modules")
    );
    assert!(config.store_roots[0].writable);
    assert!(
        config
            .cache
            .ends_with("uniserve/deployments/qwen3/build-server")
    );

    let other = serve.settings.config(Some("other")).unwrap();
    assert_ne!(other.package_root, config.package_root);
    assert_ne!(other.store_roots, config.store_roots);
    assert_ne!(other.cache, config.cache);
}

/// Every path the command takes is absolute before the server sees it.
///
/// A build runs with its working directory set to the store's copy of a
/// package, so a path typed relative to the shell's directory would name
/// something under that copy. The command is where a person types those
/// paths, so the command makes them absolute against the directory it was
/// typed in.
#[test]
fn the_command_makes_every_path_absolute_before_the_server_sees_it() {
    let serve = serve(&[
        "--package-root",
        "relative/packages",
        "--store-root",
        "relative/modules",
        "--upstream",
        "relative/leader.sock",
        "--read-only-store",
        "relative/shipped",
    ]);
    // The directory this test runs in is the one the paths were typed in.
    let typed_in = std::env::current_dir().unwrap();

    let config = serve.settings.config(Some(DEPLOYMENT)).unwrap();
    assert_eq!(config.package_root, typed_in.join("relative/packages"));
    assert_eq!(
        config.store_roots[0].path,
        typed_in.join("relative/modules")
    );
    assert_eq!(config.upstream, Some(typed_in.join("relative/leader.sock")));
    assert_eq!(config.read_only_stores, [typed_in.join("relative/shipped")]);
}

/// A store build names the packages it builds: a build of nothing is refused
/// before its store is touched.
#[test]
fn a_store_build_names_its_packages() {
    let temporary = tempfile::tempdir().unwrap();
    let store = temporary.path().join("store");
    assert!(
        Args::try_parse_from(["build-server", "build", "--store", store.to_str().unwrap()])
            .is_err(),
        "a build names a package"
    );
    assert!(!store.exists(), "a refused build touched its store");
}

#[test]
fn install_names_a_package_on_the_server_host_and_list_needs_nothing() {
    let args = Args::try_parse_from([
        "build-server",
        "install",
        "/var/lib/uniserve/upload/arrival",
        "--socket",
        "/run/uniserve/build-server.sock",
    ])
    .unwrap();
    match args.command {
        Command::Install {
            server, package, ..
        } => {
            assert_eq!(
                server.socket().unwrap(),
                PathBuf::from("/run/uniserve/build-server.sock")
            );
            assert_eq!(package, PathBuf::from("/var/lib/uniserve/upload/arrival"));
        }
        other => panic!("an install command, not {other:?}"),
    }

    // An operator's command names the server it reaches: a deployment's on this node, or a
    // socket, and not both.
    let args = Args::try_parse_from(["build-server", "list", "--deployment", DEPLOYMENT]).unwrap();
    let Command::List { server, json } = args.command else {
        panic!("a list command");
    };
    assert!(!json);
    assert_eq!(server.deployment.as_deref(), Some(DEPLOYMENT));
    assert!(Args::try_parse_from(["build-server", "list"]).is_err());
    assert!(
        Args::try_parse_from([
            "build-server",
            "list",
            "--deployment",
            DEPLOYMENT,
            "--socket",
            "/run/uniserve/build-server.sock",
        ])
        .is_err()
    );
}

#[test]
fn a_command_without_a_subcommand_or_a_package_is_refused() {
    assert!(
        Args::try_parse_from(["build-server"]).is_err(),
        "build-server needs a subcommand"
    );
    assert!(
        Args::try_parse_from(["build-server", "install"]).is_err(),
        "an install command names the package it installs"
    );
}
