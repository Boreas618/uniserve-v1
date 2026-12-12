//! Servers bind their listeners when they start, accept port 0, and report what they bound in
//! their readiness record on the descriptor their caller passes (`--ready-fd`).

use std::io::BufRead as _;
use std::os::fd::{AsFd as _, AsRawFd as _, OwnedFd};
use std::path::Path;
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

use rustix::pipe::PipeFlags;
use rustix::process::{Pid, Signal};
use service::{Endpoint, Readiness, ReadyReader, State};

/// How long a server of this test takes to bind and serve: it loads no model and touches no
/// device.
const START: Duration = Duration::from_secs(60);

/// A pipe whose ends are close-on-exec.
fn pipe() -> (OwnedFd, OwnedFd) {
    rustix::pipe::pipe_with(PipeFlags::CLOEXEC).unwrap()
}

/// Sends SIGTERM to this test's own child `child`.
fn terminate(child: &Child) {
    rustix::process::kill_process(Pid::from_child(child), Signal::TERM).unwrap();
}

/// A package in `directory` named `model` whose options are `text` (TOML, as a package states
/// them under `[package.metadata.hlse]`); returns its directory.
fn package(directory: &Path, text: &str) -> std::path::PathBuf {
    let package = directory.join("model");
    std::fs::create_dir_all(package.join("src")).unwrap();
    std::fs::write(package.join("src/main.rs"), "fn main() {}\n").unwrap();
    std::fs::write(package.join("Cargo.toml"), manifest(text)).unwrap();
    package
}

/// The `Cargo.toml` of a package named `model` whose options are `text`: its tables become
/// tables of `[package.metadata.hlse]`.
pub(crate) fn manifest(text: &str) -> String {
    let options: String = text
        .lines()
        .map(|line| match line.strip_prefix('[') {
            Some(table) => format!("[package.metadata.hlse.{table}\n"),
            None => format!("{line}\n"),
        })
        .collect();
    format!(
        "[package]\nname = \"model\"\nversion = \"0.1.0\"\nedition = \"2024\"\npublish = false\n\n\
         [package.metadata.hlse]\n{options}\n[workspace]\n"
    )
}

/// `hlse ARGUMENTS --ready-fd FD`, the readiness pipe's write end inherited at its number
/// `FD`, under the runtime and state directory `runtime`, with no device visible and its output
/// to `stdout`; returns the child and the pipe's read end.
fn spawn_ready(runtime: &Path, arguments: &[&str], stdout: Stdio) -> (Child, ReadyReader) {
    let (reader, writer) = pipe();
    let mut command = Command::new(env!("CARGO_BIN_EXE_hlse"));
    command
        .args(arguments)
        .args(["--ready-fd", &writer.as_raw_fd().to_string()])
        .env("XDG_RUNTIME_DIR", runtime)
        .env("XDG_STATE_HOME", runtime)
        .env("CUDA_VISIBLE_DEVICES", "")
        .stdout(stdout);
    service::inherit(&mut command, [writer.as_fd()]);
    let child = command.spawn().unwrap();
    drop(writer);
    (child, ReadyReader::new(reader))
}

/// A TCP endpoint's port, which a listener bound on port 0 states as the one it took.
fn bound_port(endpoint: Option<&Endpoint>) -> u16 {
    endpoint.and_then(Endpoint::port).expect("a TCP endpoint")
}

/// The options of a deployment that stays coming up for as long as a test reads its daemon, on
/// this host with no device visible and with no network, and the join port its leader binds.
///
/// Its model is the Qwen3-MoE fixture, a checkpoint directory of the repository, so nothing of it
/// is resolved on the Hugging Face Hub. A deployment of this host alone would start its engine at
/// once, which the daemon refuses on a host with no device, ending with that error; this one also
/// names a second host that no node finds itself by, so its leader awaits that host's daemon for
/// as long as the join timeout lasts (`daemon::JOIN_TIMEOUT`) and starts no engine meanwhile. A
/// deployment of several nodes names a fixed join port, which the other nodes dial: one no
/// listener of this host holds now, which the kernel picks.
fn awaiting_options() -> (String, u16) {
    let host = rustix::system::uname()
        .nodename()
        .to_string_lossy()
        .into_owned();
    let join = std::net::TcpListener::bind("0.0.0.0:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port();
    let model = testkit::fixtures::qwen3_moe_bf16();
    let model = model.to_str().expect("a UTF-8 fixture path");

    let options = format!(
        "model = {model:?}\nmem_fraction_static = 0.7\nhosts = [\"{host}\", \"member.invalid\"]\n\
         [admin_config]\nport = 0\njoin = {join}\n"
    );
    (options, join)
}

/// A daemon whose package asks for port 0 binds its client listener and its admin sockets, in
/// an instance directory of its own inside the runtime directory, before its deployment starts,
/// and states them in its readiness record. While the deployment comes up, before any engine serves
/// it, the node answers each request at once with `503 Service Unavailable` and a `Retry-After`
/// (`docs/admin.md`, Nodes): its admin socket a query of its observation store with an error naming
/// the reason, its client listener a client API request with the error code `no_deployment`. Its
/// instance directory goes with it.
#[test]
fn a_daemon_reports_the_listeners_it_bound_on_port_0() {
    let runtime = tempfile::tempdir().unwrap();
    let (options, _) = awaiting_options();
    let package = package(runtime.path(), &options);
    let (mut daemon, mut ready) = spawn_ready(
        runtime.path(),
        &["serve", package.to_str().unwrap()],
        Stdio::inherit(),
    );

    let listening: Readiness = ready.wait(State::Listening, START).unwrap();
    let instance = listening.instance.clone().expect("an instance directory");
    assert_eq!(
        instance.parent(),
        Some(runtime.path().join("hlse").as_path())
    );
    assert_ne!(bound_port(listening.endpoints.client.as_ref()), 0);
    let admin = listening.endpoints.admin.clone().expect("an admin socket");
    assert_eq!(admin, Endpoint::unix(instance.join("admin.sock")));

    // The deployment awaits its second host, so no engine serves while the query is asked. The
    // read is bounded, so a query left unanswered fails within the test's bound rather than when
    // the join timeout ends the deployment's start, and the daemon is stopped before any
    // assertion, so a failure leaves no daemon behind.
    let mut stream = std::os::unix::net::UnixStream::connect(admin.path().unwrap()).unwrap();
    stream.set_read_timeout(Some(START)).unwrap();
    std::io::Write::write_all(
        &mut stream,
        b"GET /admin/query?q=SELECT%201%20AS%20one HTTP/1.1\r\nHost: admin\r\n\
          Connection: close\r\n\r\n",
    )
    .unwrap();
    let mut response = String::new();
    let read = std::io::Read::read_to_string(&mut stream, &mut response);

    // The client listener answers as well, rather than holding the request until an engine
    // serves.
    let client = bound_port(listening.endpoints.client.as_ref());
    let mut stream = std::net::TcpStream::connect(("127.0.0.1", client)).unwrap();
    stream.set_read_timeout(Some(START)).unwrap();
    std::io::Write::write_all(
        &mut stream,
        b"GET /v1/models HTTP/1.1\r\nHost: client\r\nConnection: close\r\n\r\n",
    )
    .unwrap();
    let mut client_response = String::new();
    let client_read = std::io::Read::read_to_string(&mut stream, &mut client_response);

    terminate(&daemon);
    let status = daemon.wait().unwrap();

    // The error names the reason: no engine of the deployment serves. No engine has served yet,
    // so no package has declared a message of its own route to the daemon, and the error is the
    // node's own (`hlse::handler::HostResponses::http_json_default`).
    let admin_error = unavailable("the admin socket", read, &response);
    let message = admin_error["error"]["message"].as_str().unwrap_or_default();
    assert!(
        message.contains("no engine of the deployment serves"),
        "{admin_error}"
    );
    let client_error = unavailable("the client listener", client_read, &client_response);
    assert_eq!(
        client_error["error"]["code"], "no_deployment",
        "{client_error}"
    );
    assert!(status.success(), "{status:?}");
    assert!(!instance.exists());
}

/// The error document of `response`, which the read `read` of `listener` returned, after checking
/// that it is a whole `503 Service Unavailable` with a `Retry-After` of delay-seconds.
fn unavailable(listener: &str, read: std::io::Result<usize>, response: &str) -> serde_json::Value {
    assert!(
        read.is_ok() && response.starts_with("HTTP/1.1 503 Service Unavailable\r\n"),
        "{listener}'s response while the deployment comes up: {read:?}, {response:?}"
    );
    let (head, body) = response
        .split_once("\r\n\r\n")
        .expect("a complete response");

    // A field name is case-insensitive, and `Retry-After` states delay-seconds (RFC 9110,
    // sections 5.1 and 10.2.3).
    let retry = head.lines().skip(1).find_map(|field| {
        let (name, value) = field.split_once(':')?;
        name.eq_ignore_ascii_case("retry-after")
            .then(|| value.trim().parse::<u64>())
    });
    assert!(matches!(retry, Some(Ok(_))), "{listener}: {head}");
    serde_json::from_str(body).unwrap()
}

/// A package that names no model is refused before the daemon binds anything, naming what it
/// lacks.
#[test]
fn a_package_without_a_model_is_refused() {
    let directory = tempfile::tempdir().unwrap();
    let package = package(directory.path(), "[admin_config]\nport = 0\n");
    let refused = Command::new(env!("CARGO_BIN_EXE_hlse"))
        .arg("serve")
        .arg(&package)
        .env("XDG_STATE_HOME", directory.path())
        .output()
        .unwrap();
    assert!(!refused.status.success());
    let message =
        String::from_utf8_lossy(&refused.stderr) + String::from_utf8_lossy(&refused.stdout);
    assert!(message.contains("names no model"), "{message}");
}

/// How long a daemon that serves no deployment yet takes to end once it was sent SIGTERM: far
/// less than the join timeout (`daemon::JOIN_TIMEOUT`) a leader awaits its other nodes for.
const STOP: Duration = Duration::from_secs(30);

/// A leader of a deployment over two hosts that is sent SIGTERM while it awaits the other host's
/// daemon ends at once, and cleanly, rather than waiting out the join timeout: no other node
/// joins, and no deployment starts.
#[test]
fn a_leader_stopped_while_it_awaits_its_other_nodes_ends() {
    let runtime = tempfile::tempdir().unwrap();
    let (options, join) = awaiting_options();
    let package = package(runtime.path(), &options);
    let (mut daemon, mut ready) = spawn_ready(
        runtime.path(),
        &["serve", package.to_str().unwrap()],
        Stdio::piped(),
    );
    let listening: Readiness = ready.wait(State::Listening, START).unwrap();
    assert_eq!(bound_port(listening.endpoints.join.as_ref()), join);

    // The daemon's log states when the leader awaits its other nodes; the reader goes on
    // draining the log to its end, so the daemon never blocks on it.
    let (lines, logged) = std::sync::mpsc::channel();
    let output = daemon.stdout.take().unwrap();
    std::thread::spawn(move || {
        for line in std::io::BufReader::new(output).lines() {
            let Ok(line) = line else { break };
            let _ = lines.send(line);
        }
    });
    let deadline = Instant::now() + START;
    loop {
        let line = logged
            .recv_timeout(deadline.saturating_duration_since(Instant::now()))
            .expect("the leader awaits its other nodes");
        if line.contains("awaiting the deployment's other nodes") {
            break;
        }
    }

    terminate(&daemon);
    let stopped = Instant::now();
    let status = loop {
        if let Some(status) = daemon.try_wait().unwrap() {
            break status;
        }
        if stopped.elapsed() > STOP {
            daemon.kill().unwrap();
            daemon.wait().unwrap();
            panic!("the leader did not end within {STOP:?} of SIGTERM");
        }
        std::thread::sleep(Duration::from_millis(100));
    };
    assert!(status.success(), "{status:?}");
    let logged: Vec<String> = logged.try_iter().collect();
    assert!(
        !logged
            .iter()
            .any(|line| line.contains("the node serves the deployment")),
        "{logged:#?}"
    );
}
