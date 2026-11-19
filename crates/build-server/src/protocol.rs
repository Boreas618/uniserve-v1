//! The Build Server's protocol and its client (design section 6.3).
//!
//! A connection to the Build Server is the workspace's one connection
//! (`service::Connection`) carrying Protobuf messages, one frame each:
//! the client sends one [`wire::Request`], the server responds with
//! [`wire::ServerMessage`] frames until the one that responds to the request.
//! A `resolve` that builds its module reports the build as [`Progress`]
//! frames. A `resolve` response's module files travel as descriptors with
//! `SCM_RIGHTS`, attached to the frame that names them, in the order it lists
//! them.
//!
//! The schema lives in `proto/build_server.proto` and is one release's: the
//! Build Server and its clients of one release speak it.
//!
//! [`Client`] is the half the daemon and the main process use: the daemon
//! calls [`Client::prepare`] before a deployment starts and before an update,
//! and the main process calls [`Client::resolve`] when it starts and when a
//! package revision changes.

use std::io;
use std::os::fd::OwnedFd;
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::time::Duration;

use prost::Message;
use service::Connection;

use crate::builder::BuildState;
pub use crate::inputs::Origin;
use crate::store::ModulePath;
use crate::target::Target;
use crate::{Error, Result};
use proto::module::PackageRevision;

/// The messages of the protocol, as the build script compiled them.
pub mod wire {
    include!(concat!(env!("OUT_DIR"), "/uniserve.build_server.rs"));
}

/// The interface versions a module's record states on the wire: `oldest` to `newest`, where an
/// unset `oldest` is `newest` alone.
///
/// # Errors
///
/// [`Error::Protocol`] for versions no module implements: a newest of 0, or an oldest above it.
fn recorded_interface(oldest: u32, newest: u32) -> Result<service::Versions> {
    let oldest = if oldest == 0 { newest } else { oldest };
    service::Versions::stated(oldest, newest).ok_or_else(|| {
        Error::Protocol(format!(
            "a module states interface versions {oldest} to {newest}, which no module implements"
        ))
    })
}

/// An installed package.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Package {
    pub op: String,
    pub backend: String,
    pub revision: u32,
}

/// How a `prepare` names the package revision that fills an interface.
#[derive(Clone, Debug, PartialEq)]
pub enum Selector {
    /// The backend's latest installed revision.
    Latest {
        backend: String,
        arguments: toml::Table,
    },
    /// Exactly this package revision, revision and all.
    Fixed(PackageRevision),
}

/// One interface of an epoch and the package revision that fills it.
#[derive(Clone, Debug, PartialEq)]
pub struct PackageRequest {
    /// The interface, [`proto::module::PROGRAM`] for every program.
    pub op: String,
    pub selector: Selector,
}

/// One module's build, as it progresses.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Progress {
    pub path: ModulePath,
    pub state: BuildState,
    /// On a failure, the build's log.
    pub detail: String,
}

/// One file of a module, over the descriptor it arrived on.
#[derive(Debug)]
pub struct ModuleFile {
    /// The file's name inside the module's directory.
    pub name: String,
    pub size: u64,
    pub file: std::fs::File,
    /// The file in the server's store. A module is never replaced, so the
    /// path names these bytes for as long as the store holds them.
    pub path: std::path::PathBuf,
}

/// A module the Build Server resolved: its files, the interface versions it
/// implements and where its package came from (design section 5.3).
#[derive(Debug)]
pub struct Module {
    /// The module's files: a program's wasm32 binary,
    /// [`MODULE_WASM`](crate::source::MODULE_WASM).
    pub files: Vec<ModuleFile>,
    /// The versions of the interface the module's package implements, as the
    /// store recorded them when the module was built. Its loader compares them
    /// with the versions it speaks and refuses a module that shares none.
    pub interface: service::Versions,
    /// Where the module's package revision came from: the commit of the tree
    /// it was installed from and whether that tree was clean.
    pub origin: Origin,
}

/// One installed package revision, as `list` names it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PackageEntry {
    pub package: Package,
    /// Where the revision's sources came from: the commit of the tree it was installed from and
    /// whether that tree was clean.
    pub origin: Origin,
    /// The revision's committed modules.
    pub modules: Vec<ModuleEntry>,
}

/// One module of an installed package, as `list` names it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModuleEntry {
    pub target: Target,
    pub descriptor: String,
    /// The interface versions the module was built for.
    pub interface: service::Versions,
}

impl From<&PackageRevision> for wire::PackageRevision {
    fn from(revision: &PackageRevision) -> Self {
        wire::PackageRevision {
            backend: revision.backend.clone(),
            revision: revision.revision,
            arguments: toml::to_string(&revision.arguments).unwrap_or_default(),
        }
    }
}

impl TryFrom<wire::PackageRevision> for PackageRevision {
    type Error = Error;

    fn try_from(revision: wire::PackageRevision) -> Result<Self> {
        Ok(PackageRevision {
            backend: revision.backend,
            revision: revision.revision,
            arguments: arguments(&revision.arguments)?,
        })
    }
}

/// Parses a package revision's arguments, which travel as a TOML table.
fn arguments(text: &str) -> Result<toml::Table> {
    if text.is_empty() {
        return Ok(toml::Table::new());
    }
    toml::from_str(text)
        .map_err(|error| Error::Protocol(format!("a package's arguments are not TOML: {error}")))
}

impl From<&BuildState> for wire::BuildState {
    fn from(state: &BuildState) -> Self {
        match state {
            BuildState::Queued => wire::BuildState::Queued,
            BuildState::Building => wire::BuildState::Building,
            BuildState::Committed => wire::BuildState::Committed,
            BuildState::Failed(_) => wire::BuildState::Failed,
        }
    }
}

impl From<wire::BuildState> for BuildState {
    fn from(state: wire::BuildState) -> Self {
        match state {
            wire::BuildState::Queued => BuildState::Queued,
            wire::BuildState::Building => BuildState::Building,
            wire::BuildState::Committed => BuildState::Committed,
            wire::BuildState::Failed => BuildState::Failed(String::new()),
            wire::BuildState::Unspecified => BuildState::Queued,
        }
    }
}

impl From<wire::Progress> for Progress {
    fn from(progress: wire::Progress) -> Self {
        let state = progress.state().into();
        Progress {
            path: ModulePath {
                op: progress.op,
                backend: progress.backend,
                revision: progress.revision,
                inputs: progress.inputs,
                target: progress.target,
                descriptor: progress.descriptor,
            },
            state,
            detail: progress.detail,
        }
    }
}

/// The request a `prepare` of `requests` sends, as the wire message.
fn prepare_message(requests: &[PackageRequest]) -> Result<wire::Prepare> {
    let mut packages = Vec::with_capacity(requests.len());
    for entry in requests {
        let selector = match &entry.selector {
            Selector::Latest { backend, arguments } => {
                wire::package_request::Selector::Backend(wire::Backend {
                    backend: backend.clone(),
                    arguments: toml::to_string(arguments).map_err(|error| {
                        Error::Protocol(format!("a package's arguments are not TOML: {error}"))
                    })?,
                })
            }
            Selector::Fixed(revision) => {
                wire::package_request::Selector::Package((revision).into())
            }
        };
        packages.push(wire::PackageRequest {
            op: entry.op.clone(),
            selector: Some(selector),
        });
    }
    Ok(wire::Prepare { packages })
}

/// Reads one response frame on `connection`, with the descriptors that rode on it: a `resolve`
/// response's files, which the client pairs with the names the response lists.
fn response_on(
    connection: &mut Connection,
) -> Result<(wire::server_message::Message, Vec<OwnedFd>)> {
    let (message, descriptors) = connection
        .recv_with::<wire::ServerMessage>(Duration::MAX)?
        .ok_or_else(|| unexpected(None))?;
    let response = message.message.ok_or_else(|| unexpected(None))?;
    Ok((response, descriptors))
}

/// Connects to the Build Server listening at `socket`.
///
/// # Errors
///
/// Fails when nothing listens there.
pub fn connect(socket: &Path) -> Result<Connection> {
    Ok(Connection::new(UnixStream::connect(socket)?)?)
}

/// The messages of the protocol on the workspace's one connection: each a frame
/// (`service::frame`) whose payload is the message's Protobuf encoding, with the descriptors the
/// message names riding on it, so a receiver that reads a frame never gets another frame's
/// descriptors.
macro_rules! messages {
    ($($message:ty),* $(,)?) => {
        $(
            impl service::Message for $message {

                fn encode(&self) -> io::Result<Vec<u8>> {
                    Ok(Message::encode_to_vec(self))
                }

                fn decode(payload: &[u8]) -> io::Result<Self> {
                    <Self as Message>::decode(payload).map_err(|error| {
                        io::Error::new(
                            io::ErrorKind::InvalidData,
                            format!("undecodable frame: {error}"),
                        )
                    })
                }
            }
        )*
    };
}

messages!(wire::Request, wire::ServerMessage);

/// A connection to a Build Server, as its clients speak it: the daemon
/// prepares package revisions with it, and the main process resolves them.
///
/// A client opened at a socket ([`Client::connect`]) follows the Build Server
/// that listens there: a request that finds its connection closed, because the
/// server it reached stopped or the deployment replaced it with a server of
/// other settings, is sent on a new connection to the same socket
/// ([`Client::send`]). A main process holds one client for its epoch's whole
/// life, every generation's selection included, so its next request reaches
/// whichever server serves the deployment then. A Build Server that stops while
/// a request is in flight ends the request with the connection's error: the
/// Build Server is not on the serving path, the daemon starts the host's Build
/// Server again when it next prepares an epoch, and the client's next request
/// connects to it.
pub struct Client {
    connection: Connection,
    /// Where the Build Server listens, at which a request whose connection closed is sent
    /// again; `None` for a client of a connection it was handed ([`Client::new`]), which has
    /// nowhere to connect again.
    socket: Option<PathBuf>,
}

impl Client {
    /// Opens a connection to the Build Server at `socket`, the socket every later request
    /// connects to again once the server closed the connection.
    pub fn connect(socket: &Path) -> Result<Client> {
        Ok(Client {
            connection: connect(socket)?,
            socket: Some(socket.to_owned()),
        })
    }

    /// Wraps an open connection, whose close ends the client: it knows no socket to connect to
    /// again.
    pub fn new(connection: Connection) -> Client {
        Client {
            connection,
            socket: None,
        }
    }

    /// Sends `request` and returns the connection its response arrives on.
    ///
    /// The connection fails the send when the Build Server closed it (a stopped server's peer
    /// close, which the connection reports as `UnexpectedEof`, `EPIPE` included), and then no
    /// whole request reached any server, so a client opened at a socket sends the request once
    /// more on a new connection to it, where the deployment's Build Server listens now. The
    /// protocol keeps no state per connection, no greeting and no session, every request
    /// stating all it asks, so the new connection carries the request alone. A connection
    /// that fails after the request left is no case for this: the server may have acted on the
    /// request, so its response's read fails the call, and the next request connects again.
    ///
    /// # Errors
    ///
    /// The send's failure for a client of a handed connection or a failure other than the
    /// peer's close, the connect's failure when nothing listens at the socket (the connection
    /// that closed is kept, so the next request tries again), and the new connection's failure.
    fn send(&mut self, request: &wire::Request) -> Result<&mut Connection> {
        match self.connection.deliver(request) {
            Ok(()) => {}
            Err(error) if error.kind() == io::ErrorKind::UnexpectedEof => {
                let Some(socket) = &self.socket else {
                    return Err(error.into());
                };
                tracing::info!(
                    socket = %socket.display(),
                    %error,
                    "the Build Server closed this client's connection: connecting to its socket again"
                );
                self.connection = connect(socket)?;
                self.connection.deliver(request)?;
            }
            Err(error) => return Err(error.into()),
        }
        Ok(&mut self.connection)
    }

    /// Installs a package and returns its revision.
    ///
    /// Only the upstream Build Server installs; another one refuses and
    /// names the upstream, which the error carries.
    pub fn install(&mut self, package: &Path) -> Result<Package> {
        let package = package
            .to_str()
            .ok_or_else(|| {
                Error::Protocol(format!(
                    "the package path {} is not UTF-8",
                    package.display()
                ))
            })?
            .to_owned();
        self.send(&wire::Request {
            request: Some(wire::request::Request::Install(wire::Install { package })),
        })?;
        match self.response()? {
            wire::server_message::Message::Installed(installed) => installed
                .package
                .map(|package| Package {
                    op: package.op,
                    backend: package.backend,
                    revision: package.revision,
                })
                .ok_or_else(|| Error::Protocol("installed without a package".into())),
            wire::server_message::Message::Refused(refused) => Err(refused_error(refused)),
            other => Err(unexpected(Some(other))),
        }
    }

    /// Installs a policy package's program crate `programs/<directory>`, whose
    /// files are `files` (each by its path below that directory), and returns
    /// its revision: the latest one when it holds the same build inputs
    /// (`crate::BuildServer::install_program`).
    ///
    /// Only the upstream Build Server installs; another one refuses and names
    /// the upstream, which the error carries.
    pub fn install_program(
        &mut self,
        directory: &str,
        files: &std::collections::BTreeMap<std::path::PathBuf, Vec<u8>>,
    ) -> Result<Package> {
        let files = files
            .iter()
            .map(|(path, contents)| {
                let path = path.to_str().ok_or_else(|| {
                    Error::Protocol(format!(
                        "the program file path {} is not UTF-8",
                        path.display()
                    ))
                })?;
                Ok(wire::ProgramFile {
                    path: path.to_owned(),
                    contents: contents.clone(),
                })
            })
            .collect::<Result<Vec<_>>>()?;
        self.send(&wire::Request {
            request: Some(wire::request::Request::InstallProgram(
                wire::InstallProgram {
                    directory: directory.to_owned(),
                    files,
                },
            )),
        })?;
        match self.response()? {
            wire::server_message::Message::Installed(installed) => installed
                .package
                .map(|package| Package {
                    op: package.op,
                    backend: package.backend,
                    revision: package.revision,
                })
                .ok_or_else(|| Error::Protocol("installed without a package".into())),
            wire::server_message::Message::Refused(refused) => Err(refused_error(refused)),
            other => Err(unexpected(Some(other))),
        }
    }

    /// Selects the package revisions `requests` name (design section 6.3)
    /// and returns each requested interface with the package revision selected
    /// for it, its manifest's parameter defaults filled in under the
    /// arguments the request gives. Nothing is built.
    pub fn prepare(
        &mut self,
        requests: &[PackageRequest],
    ) -> Result<Vec<(String, PackageRevision)>> {
        self.send(&wire::Request {
            request: Some(wire::request::Request::Prepare(prepare_message(requests)?)),
        })?;
        match self.response()? {
            wire::server_message::Message::Prepared(prepared) => {
                let mut chosen = Vec::with_capacity(prepared.packages.len());
                for selected in prepared.packages {
                    let revision = selected.package.ok_or_else(|| {
                        Error::Protocol("a chosen package carries no package".into())
                    })?;
                    chosen.push((selected.op, revision.try_into()?));
                }
                Ok(chosen)
            }
            wire::server_message::Message::Refused(refused) => Err(refused_error(refused)),
            other => Err(unexpected(Some(other))),
        }
    }

    /// Resolves one module, building it first when the store misses it
    /// (design section 6.3).
    pub fn resolve(
        &mut self,
        op: &str,
        revision: &PackageRevision,
        target: &Target,
        descriptor: &str,
        progress: &mut dyn FnMut(Progress),
    ) -> Result<Module> {
        let connection = self.send(&wire::Request {
            request: Some(wire::request::Request::Resolve(wire::Resolve {
                op: op.to_owned(),
                package: Some(revision.into()),
                target: target.to_string(),
                descriptor: descriptor.to_owned(),
            })),
        })?;
        loop {
            let (response, descriptors) = response_on(connection)?;
            match response {
                wire::server_message::Message::Progress(step) => progress(step.into()),
                wire::server_message::Message::Resolved(resolved) => {
                    if descriptors.len() != resolved.files.len() {
                        return Err(Error::Protocol(format!(
                            "a module names {} files and came with {}",
                            resolved.files.len(),
                            descriptors.len()
                        )));
                    }
                    let files = resolved
                        .files
                        .into_iter()
                        .zip(descriptors)
                        .map(|(file, descriptor)| {
                            Ok(ModuleFile {
                                name: file.name,
                                size: file.size,
                                file: std::fs::File::from(descriptor),
                                path: file.path.into(),
                            })
                        })
                        .collect::<Result<Vec<_>>>()?;
                    return Ok(Module {
                        files,
                        interface: recorded_interface(
                            resolved.interface_oldest,
                            resolved.interface_version,
                        )?,
                        origin: Origin {
                            commit: resolved.commit,
                            clean: resolved.clean,
                        },
                    });
                }
                wire::server_message::Message::Refused(refused) => {
                    return Err(refused_error(refused));
                }
                other => return Err(unexpected(Some(other))),
            }
        }
    }

    /// Lists every installed package revision with its origin and its modules.
    pub fn list(&mut self) -> Result<Vec<PackageEntry>> {
        self.send(&wire::Request {
            request: Some(wire::request::Request::List(wire::List {})),
        })?;
        match self.response()? {
            wire::server_message::Message::Listing(listing) => {
                let mut packages = Vec::with_capacity(listing.packages.len());
                for package in listing.packages {
                    let mut modules = Vec::with_capacity(package.modules.len());
                    for module in package.modules {
                        modules.push(ModuleEntry {
                            target: Target::new(module.target),
                            descriptor: module.descriptor,
                            interface: recorded_interface(
                                module.interface_oldest,
                                module.interface_version,
                            )?,
                        });
                    }
                    packages.push(PackageEntry {
                        package: Package {
                            op: package.op,
                            backend: package.backend,
                            revision: package.revision,
                        },
                        origin: Origin {
                            commit: package.commit,
                            clean: package.clean,
                        },
                        modules,
                    });
                }
                Ok(packages)
            }
            wire::server_message::Message::Refused(refused) => Err(refused_error(refused)),
            other => Err(unexpected(Some(other))),
        }
    }

    /// The next frame of the response to the request this client sent.
    fn response(&mut self) -> Result<wire::server_message::Message> {
        response_on(&mut self.connection).map(|(response, _)| response)
    }
}

fn refused_error(refused: wire::Refusal) -> Error {
    Error::Refused {
        reason: refused.reason,
        upstream: (!refused.upstream.is_empty()).then_some(refused.upstream),
    }
}

fn unexpected(message: Option<wire::server_message::Message>) -> Error {
    Error::Protocol(format!("unexpected response {message:?}"))
}
