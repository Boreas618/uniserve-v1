//! The protocol and its client (design section 6.3): framed Protobuf
//! messages, the descriptors that ride on a frame, and the client's calls.

use std::io::{Read as _, Seek as _, SeekFrom, Write as _};
use std::os::fd::{AsFd, OwnedFd};
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use build_server::Error;
use build_server::manifest::SINGLE_KEY;
use build_server::protocol::{Client, PackageRequest, Selector, wire};
use build_server::target::Target;
use proto::module::{PROGRAM, PackageRevision};
use service::Connection;

/// A package revision of the `arrival` program.
fn revision() -> PackageRevision {
    PackageRevision {
        backend: "arrival".into(),
        revision: 2,
        arguments: toml::Table::new(),
    }
}

/// The test server's end of a connection, as the Build Server reads and writes it: one frame and
/// the descriptors it carries at a time, each written whole before the next.
trait Frames {
    fn post(
        &mut self,
        message: &impl service::Message,
        descriptors: &[OwnedFd],
    ) -> std::io::Result<()>;

    fn receive<M: service::Message>(&mut self) -> std::io::Result<(M, Vec<OwnedFd>)>;
}

impl Frames for Connection {
    fn post(
        &mut self,
        message: &impl service::Message,
        descriptors: &[OwnedFd],
    ) -> std::io::Result<()> {
        let borrowed: Vec<_> = descriptors.iter().map(AsFd::as_fd).collect();
        self.send_with(message, &borrowed)?;
        self.flush()
    }

    fn receive<M: service::Message>(&mut self) -> std::io::Result<(M, Vec<OwnedFd>)> {
        // The blocking receive the client itself uses: no deadline, so a
        // frame that never arrives fails the test by hanging it, not by a
        // timeout that a slow host could reach.
        self.recv_with(std::time::Duration::MAX)?
            .ok_or_else(|| std::io::Error::from(std::io::ErrorKind::UnexpectedEof))
    }
}

/// Runs `serve` on one end of a socket pair and returns the client of the
/// other.
fn server_on(serve: impl FnOnce(&mut Connection) + Send + 'static) -> Client {
    let (client, server) = UnixStream::pair().unwrap();
    std::thread::spawn(move || {
        let mut connection = Connection::new(server).unwrap();
        serve(&mut connection);
    });
    Client::new(Connection::new(client).unwrap())
}

/// A stand-in for a deployment's Build Server, listening at a socket: it answers every `list`
/// with one package at its own `revision`, which tells apart the servers a test starts one after
/// another at one socket. Each connection it accepts is answered on a thread of
/// its own until the client closes it.
struct StandIn {
    socket: PathBuf,
    stopping: Arc<AtomicBool>,
    /// The server's end of every connection it accepted, which its stop closes.
    accepted: Arc<Mutex<Vec<UnixStream>>>,
    listening: std::thread::JoinHandle<()>,
}

impl StandIn {
    /// Listens at `socket`, answering `list` at `revision`.
    fn start(socket: &Path, revision: u32) -> Self {
        let listener = UnixListener::bind(socket).unwrap();
        let stopping = Arc::new(AtomicBool::new(false));
        let accepted = Arc::new(Mutex::new(Vec::new()));
        let listening = {
            let (stopping, accepted) = (Arc::clone(&stopping), Arc::clone(&accepted));
            std::thread::spawn(move || {
                for stream in listener.incoming() {
                    let stream = stream.unwrap();
                    // The stop wakes the accept with a connection of its own.
                    if stopping.load(Ordering::SeqCst) {
                        return;
                    }
                    accepted.lock().unwrap().push(stream.try_clone().unwrap());
                    std::thread::spawn(move || answer_list(stream, revision));
                }
            })
        };
        Self {
            socket: socket.to_owned(),
            stopping,
            accepted,
            listening,
        }
    }

    /// Stops as a Build Server's process ends: the listener and every accepted connection are
    /// closed, and the socket is gone, so a client's next send on its connection fails.
    fn stop(self) {
        self.stopping.store(true, Ordering::SeqCst);
        drop(UnixStream::connect(&self.socket).unwrap());
        self.listening.join().unwrap();
        for stream in self.accepted.lock().unwrap().drain(..) {
            stream.shutdown(std::net::Shutdown::Both).unwrap();
        }
        std::fs::remove_file(&self.socket).unwrap();
    }
}

/// Answers each `list` the client sends on `stream` with one `arrival` program at `revision`,
/// until the connection closes.
fn answer_list(stream: UnixStream, revision: u32) {
    let mut connection = Connection::new(stream).unwrap();
    while let Ok((request, _)) = connection.receive::<wire::Request>() {
        let Some(wire::request::Request::List(_)) = request.request else {
            panic!("the stand-in answers list alone");
        };
        let listing = wire::ListResponse {
            packages: vec![wire::PackageEntry {
                op: PROGRAM.into(),
                backend: "arrival".into(),
                revision,
                ..wire::PackageEntry::default()
            }],
        };
        let answered = connection.post(
            &wire::ServerMessage {
                message: Some(wire::server_message::Message::Listing(listing)),
            },
            &[],
        );
        if answered.is_err() {
            return;
        }
    }
}

/// The revision of the package `client`'s listing names.
fn listed_revision(client: &mut Client) -> u32 {
    client.list().unwrap()[0].package.revision
}

/// A client opened at a socket follows the Build Server that listens there, as a main process's
/// one client does across its epoch's generations: once the server it reached stopped and
/// another started at the socket, as a deployment's Build Server is replaced between two
/// generations, its next request is answered by the new server. A request while nothing listens
/// fails, and the request after it reaches the server started since.
#[test]
fn a_client_reaches_the_build_server_started_again_at_its_socket() {
    let directory = tempfile::tempdir().unwrap();
    let socket = directory.path().join("build-server.sock");
    let first = StandIn::start(&socket, 1);
    let mut client = Client::connect(&socket).unwrap();
    assert_eq!(listed_revision(&mut client), 1);

    first.stop();
    let replacement = StandIn::start(&socket, 2);
    assert_eq!(
        listed_revision(&mut client),
        2,
        "the request after the replacement reaches the new server"
    );

    replacement.stop();
    assert!(
        matches!(client.list(), Err(Error::Io(_))),
        "nothing listens at the socket"
    );
    let restarted = StandIn::start(&socket, 3);
    assert_eq!(listed_revision(&mut client), 3);
    restarted.stop();
}

#[test]
fn a_request_crosses_the_connection_with_the_descriptor_of_its_frame() {
    let (left, right) = UnixStream::pair().unwrap();
    let mut sender = Connection::new(left).unwrap();
    let mut receiver = Connection::new(right).unwrap();

    let mut file = tempfile::tempfile().unwrap();
    file.write_all(b"a module").unwrap();
    let descriptor = OwnedFd::from(file);
    sender
        .post(
            &wire::Request {
                request: Some(wire::request::Request::Install(wire::Install {
                    package: "/packages/arrival".into(),
                })),
            },
            std::slice::from_ref(&descriptor),
        )
        .unwrap();

    let (request, descriptors) = receiver.receive::<wire::Request>().unwrap();
    match request.request {
        Some(wire::request::Request::Install(install)) => {
            assert_eq!(install.package, "/packages/arrival");
        }
        other => panic!("unexpected request {other:?}"),
    }
    assert_eq!(descriptors.len(), 1);
    let mut file = std::fs::File::from(descriptors.into_iter().next().unwrap());
    file.seek(SeekFrom::Start(0)).unwrap();
    let mut contents = Vec::new();
    file.read_to_end(&mut contents).unwrap();
    assert_eq!(contents, b"a module");
}

#[test]
fn install_returns_the_revision_the_upstream_gave_the_package() {
    let mut client = server_on(|connection| {
        let _ = connection.receive::<wire::Request>().unwrap();
        connection
            .post(
                &wire::ServerMessage {
                    message: Some(wire::server_message::Message::Installed(
                        wire::InstallResponse {
                            package: Some(wire::Package {
                                op: PROGRAM.into(),
                                backend: "arrival".into(),
                                revision: 4,
                            }),
                        },
                    )),
                },
                &[],
            )
            .unwrap();
    });

    let installed = client
        .install(std::path::Path::new("/packages/arrival"))
        .unwrap();
    assert_eq!(installed.revision, 4);
}

#[test]
fn an_install_another_server_refuses_names_the_upstream() {
    let mut client = server_on(|connection| {
        let _ = connection.receive::<wire::Request>().unwrap();
        connection
            .post(
                &wire::ServerMessage {
                    message: Some(wire::server_message::Message::Refused(wire::Refusal {
                        reason: "only the upstream Build Server installs packages".into(),
                        upstream: "unix:/run/uniserve/leader-build-server.sock".into(),
                    })),
                },
                &[],
            )
            .unwrap();
    });

    let refused = client.install(std::path::Path::new("/packages/arrival"));
    match refused {
        Err(Error::Refused { upstream, .. }) => assert_eq!(
            upstream.as_deref(),
            Some("unix:/run/uniserve/leader-build-server.sock")
        ),
        other => panic!("unexpected response {other:?}"),
    }
}

#[test]
fn prepare_returns_the_selected_packages() {
    let mut client = server_on(|connection| {
        let (request, _) = connection.receive::<wire::Request>().unwrap();
        let Some(wire::request::Request::Prepare(prepare)) = request.request else {
            panic!("a prepare");
        };
        connection
            .post(
                &wire::ServerMessage {
                    message: Some(wire::server_message::Message::Prepared(
                        wire::PrepareResponse {
                            packages: prepare
                                .packages
                                .into_iter()
                                .map(|requested| wire::SlotPackage {
                                    op: requested.op,
                                    package: Some(wire::PackageRevision {
                                        backend: "arrival".into(),
                                        revision: 2,
                                        arguments: "order = \"arrival\"".into(),
                                    }),
                                })
                                .collect(),
                        },
                    )),
                },
                &[],
            )
            .unwrap();
    });

    let request = PackageRequest {
        op: PROGRAM.into(),
        selector: Selector::Latest {
            backend: "arrival".into(),
            arguments: toml::Table::new(),
        },
    };
    let prepared = client.prepare(&[request]).unwrap();

    assert_eq!(prepared.len(), 1);
    assert_eq!(prepared[0].0, PROGRAM);
    assert_eq!(prepared[0].1.revision, 2);
    assert_eq!(
        prepared[0].1.arguments.get("order"),
        Some(&toml::Value::String("arrival".into()))
    );
}

#[test]
fn a_module_comes_back_with_its_files_over_their_descriptors() {
    let mut client = server_on(|connection| {
        let _ = connection.receive::<wire::Request>().unwrap();
        let mut file = tempfile::tempfile().unwrap();
        file.write_all(b"the wasm bytes").unwrap();
        connection
            .post(
                &wire::ServerMessage {
                    message: Some(wire::server_message::Message::Resolved(
                        wire::ResolveResponse {
                            files: vec![wire::ModuleFile {
                                name: "module.wasm".into(),
                                size: "the wasm bytes".len() as u64,
                                path: "/store/module.wasm".into(),
                            }],
                            interface_version: 1,
                            interface_oldest: 0,
                            commit: Some("4c36250e65".into()),
                            clean: true,
                        },
                    )),
                },
                &[OwnedFd::from(file)],
            )
            .unwrap();
    });

    let module = client
        .resolve(
            PROGRAM,
            &revision(),
            &Target::wasm(),
            SINGLE_KEY,
            &mut |_| {},
        )
        .unwrap();

    assert_eq!(module.files.len(), 1);
    assert_eq!(module.files[0].name, "module.wasm");
    assert_eq!(module.files[0].size, "the wasm bytes".len() as u64);
    assert_eq!(module.interface, service::Versions::one(1));
    assert_eq!(module.origin.commit.as_deref(), Some("4c36250e65"));
    assert!(module.origin.clean);
    let mut bytes = Vec::new();
    let mut file = &module.files[0].file;
    file.seek(SeekFrom::Start(0)).unwrap();
    file.read_to_end(&mut bytes).unwrap();
    assert_eq!(bytes, b"the wasm bytes");
}

#[test]
fn a_listing_names_the_packages_revisions_and_modules() {
    let mut client = server_on(|connection| {
        let _ = connection.receive::<wire::Request>().unwrap();
        connection
            .post(
                &wire::ServerMessage {
                    message: Some(wire::server_message::Message::Listing(wire::ListResponse {
                        packages: vec![wire::PackageEntry {
                            op: PROGRAM.into(),
                            backend: "arrival".into(),
                            revision: 2,
                            commit: Some("4c36250e65".into()),
                            clean: false,
                            modules: vec![wire::ModuleEntry {
                                target: Target::wasm().to_string(),
                                descriptor: SINGLE_KEY.into(),
                                interface_version: 1,
                                interface_oldest: 0,
                            }],
                        }],
                    })),
                },
                &[],
            )
            .unwrap();
    });

    let listing = client.list().unwrap();
    assert_eq!(listing.len(), 1);
    let entry = &listing[0];
    let (package, origin, modules) = (&entry.package, &entry.origin, &entry.modules);
    assert_eq!(package.revision, 2);
    assert_eq!(origin.commit.as_deref(), Some("4c36250e65"));
    assert!(!origin.clean);
    assert_eq!(modules.len(), 1);
    assert_eq!(modules[0].target, Target::wasm());
    assert_eq!(modules[0].descriptor, SINGLE_KEY);
}

#[test]
fn a_package_revisions_arguments_keep_their_types() {
    // Arguments travel as a TOML table, so a package revision's types survive the connection.
    let mut arguments = toml::Table::new();
    arguments.insert("chunked_prefill_size".into(), toml::Value::Integer(4096));
    let message = wire::PackageRevision::from(&PackageRevision {
        backend: "fcfs".into(),
        revision: 7,
        arguments,
    });
    let read = PackageRevision::try_from(message).unwrap();
    assert_eq!(read.revision, 7);
    assert_eq!(
        read.arguments.get("chunked_prefill_size"),
        Some(&toml::Value::Integer(4096))
    );
}
