//! A node other than the leader finds its entry in the package's `hosts`, its nodes' addresses,
//! and joins the leader at the first entry's join port; it starts no model of its own. Two nodes
//! of one machine share its host name: they are told apart by their entries, each the address
//! the other nodes reach it at.

use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};

use daemon::{DEFAULT_NODE_LEASE, Daemon, DaemonOptions, JOIN_TIMEOUT, JOIN_WAIT};
use proto::process::{Engine, Hello, Welcome, hello};

struct Follower(Child);

impl Drop for Follower {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

/// The package `model` in `directory` of a deployment of `hosts`, whose leader accepts the other
/// nodes at port `join`.
fn package(directory: &Path, hosts: &[&str], join: u16) -> PathBuf {
    let package = directory.join("model");
    std::fs::create_dir_all(package.join("src")).unwrap();
    std::fs::write(package.join("src/main.rs"), "fn main() {}\n").unwrap();
    std::fs::write(
        package.join("Cargo.toml"),
        crate::readiness::manifest(&format!(
            "model = \"org/model\"\nmem_fraction_static = 0.7\nhosts = {hosts:?}\n[admin_config]\njoin = {join}\n"
        )),
    )
    .unwrap();
    package
}

/// `hlse serve PACKAGE ARGUMENTS` under the runtime and state directory `directory`.
fn serve(directory: &Path, package: &Path, arguments: &[&str]) -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_hlse"));
    command
        .arg("serve")
        .arg(package)
        .args(arguments)
        // The node creates its instance directory in the user's runtime directory, which a
        // process names by the XDG variable (`service::RuntimeDirectory`).
        .env("XDG_RUNTIME_DIR", directory)
        .env("XDG_STATE_HOME", directory);
    command
}

/// Two nodes of this machine, at 127.0.0.1 and 127.0.0.2: the second, started as its entry,
/// joins the leader at the first entry, and the leader knows it by its entry and reaches it at
/// the address its entry names, not the one its connection to the leader comes from.
#[test]
fn a_node_started_as_its_entry_joins_and_is_reached_at_it() {
    let directory = tempfile::tempdir().unwrap();
    // The leader's join listener is bound first, on a port the kernel picks, and the package
    // names the leader by its address and the port it bound.
    let (join, endpoint) = Daemon::bind_join(&"127.0.0.1:0".parse().unwrap()).unwrap();
    let package = package(
        directory.path(),
        &["127.0.0.1", "127.0.0.2"],
        endpoint.port().unwrap(),
    );
    let _follower = Follower(
        serve(directory.path(), &package, &["--node", "127.0.0.2"])
            .spawn()
            .unwrap(),
    );
    // Startup returns only after the required follower has joined. Neither node starts a model
    // or needs a GPU to establish membership.
    let leader = Daemon::start(
        DaemonOptions {
            // The deployment is named by its package's directory.
            deployment: "model".into(),
            runtime: service::RuntimeDirectory::within(directory.path()).unwrap(),
            gpus: directory.path().join("gpus"),
            devices: daemon::Devices::All,
            nnodes: 2,
            node_rank: 0,
            host: "127.0.0.1".into(),
            address: Some(std::net::Ipv4Addr::LOCALHOST.into()),
            dist_init_addr: Some(endpoint),
            socket: directory.path().join("leader.sock"),
            join_timeout: JOIN_TIMEOUT,
            join_wait: JOIN_WAIT,
            node_lease: DEFAULT_NODE_LEASE,
            storage: Default::default(),
            // The `hlse` executable the follower runs: the leader starts its engines as its
            // `engine` command, as a daemon of it starts them from its own image.
            image: env!("CARGO_BIN_EXE_hlse").into(),
        },
        Some(join),
    )
    .unwrap();

    // A client of the leader's process socket is welcomed with the deployment's nodes.
    let address = leader.address().unwrap();
    let mut client = service::Connection::connect(&address.parse().unwrap()).unwrap();
    client
        .deliver(&Hello {
            oldest: proto::ENGINE_INTERFACE.oldest(),
            newest: proto::ENGINE_INTERFACE.newest(),
            build: proto::BUILD.to_owned(),
            // A client of the socket: no engine number, no interface.
            peer: Some(hello::Peer::Engine(Engine {
                deployment: "model".to_owned(),
                engine: 0,
                interface: 0,
            })),
        })
        .unwrap();
    let welcome: Welcome = client.recv_next().unwrap();
    assert_eq!(welcome.refusal, None);
    let nodes: Vec<(u32, &str, &str)> = welcome
        .nodes
        .iter()
        .map(|node| (node.node_rank, node.host.as_str(), node.address.as_str()))
        .collect();
    assert_eq!(
        nodes,
        [(0, "127.0.0.1", "127.0.0.1"), (1, "127.0.0.2", "127.0.0.2")]
    );
}

/// Both entries name addresses of this machine, so a node started as neither cannot tell which
/// it is: it refuses to serve, naming them and how to state its entry.
#[test]
fn a_node_several_entries_name_refuses_to_serve_until_started_as_one() {
    let directory = tempfile::tempdir().unwrap();
    // No leader listens: the node refuses before it dials one.
    let package = package(directory.path(), &["127.0.0.1", "127.0.0.2"], 1);
    let output = serve(directory.path(), &package, &[])
        .stdin(Stdio::null())
        .output()
        .unwrap();
    assert!(!output.status.success(), "{output:?}");
    let printed = format!(
        "{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(
        printed.contains("several of the deployment's hosts")
            && printed.contains("127.0.0.1, 127.0.0.2")
            && printed.contains("--node"),
        "{printed}"
    );
}
