//! Connection handshake, roles, scopes, and wire error kinds.

use serde::{Deserialize, Serialize};

/// The owner of a tensor's lifetime: one worker of one worker group of one
/// deployment.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct Scope {
    /// The served model name the deployment's head serves under.
    pub deployment: String,
    /// The worker group.
    pub group: String,
    /// The worker's rank within its group.
    pub rank: u32,
}

impl std::fmt::Display for Scope {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            formatter,
            "{}/{}/{}",
            self.deployment, self.group, self.rank
        )
    }
}

/// The token a deployment's claim carries: the server issues one when a head
/// first claims the deployment and keeps it for every later claim of that
/// head, of whatever epoch, and the head passes it to its workers, which
/// state it in their [`Role`]. A worker that states another token belongs to
/// a previous head of the deployment.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Claim(pub [u8; 16]);

/// Who makes a claim of an epoch ([`Request::Claim`]): the server retains an
/// epoch's storage of each scope that some claimant of the epoch names, so a
/// claimant's claim ends no other claimant's retention, and a claimant ends
/// its own by claiming again without the scope (or the epoch's retirement
/// ends every claimant's).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Claimant {
    /// The head itself, on behalf of the epoch as a whole: an update's claims,
    /// which name the scopes of every engine the epoch keeps on the host.
    Head,
    /// One engine process of the epoch, by the number its head started it
    /// under: each independent replica, a relaunch of a lost engine and a
    /// standby claim the scopes they place.
    Engine(u64),
}

/// What a client is to the server.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Role {
    /// A head of the deployment: the holder of its claim on this host (the
    /// host's daemon), or an engine of the deployment, which sends the page
    /// requests.
    ///
    /// An engine states its `epoch`: the pages it commits are that epoch's,
    /// and it reads its own epoch's pages and those every epoch shares.
    /// Uncommitted epochs keep pages and tensors private until publication;
    /// retiring such an epoch discards its pages.
    ///
    /// An engine's main process also states its launch `generation`, the
    /// one its workers state ([`Role::Worker`]), which names its session
    /// among the sessions of its epoch; zero for a head that opens none.
    ///
    /// An engine's main process states the `claim` its daemon launched it under, the token its
    /// workers state: the server opens a session ([`Request::Open`]) and takes a session's
    /// grants and remote places only from a head that states its deployment's current claim and
    /// an epoch the claim holds, and binds the session to that head's connection. `None` for the
    /// claim's holder, which receives the token from its claim, and for a head that opens no
    /// session.
    ///
    /// [`Request::Open`]: crate::protocol::Request::Open
    Head {
        deployment: String,
        epoch: u64,
        generation: u64,
        #[serde(default)]
        claim: Option<Claim>,
    },
    /// A worker of `scope` in `epoch`, started by the launch `generation` of
    /// its group, for the head that holds `claim`.
    Worker {
        scope: Scope,
        generation: u64,
        claim: Claim,
        /// The epoch the worker belongs to: the head's identity of the
        /// processes that execute one configuration of the deployment.
        epoch: u64,
    },
    /// The Mooncake connector the server runs.
    Connector,
    /// The Transfer Server the server runs, which copies bytes between the
    /// storage the server holds. Every quota of a GPU it uses reserves its CUDA
    /// context there, at the bytes its host's calibration states
    /// ([`Request::Measured`]), and any staging it reserves ([`Request::Quota`]).
    Transfer,
    /// A process of another host, connected to the server's TCP endpoint:
    /// that host's Transfer Server, which READs storage of this host through
    /// NIXL for the tasks of its own host and asks the server to expose
    /// regions ([`Request::Expose`]), or that host's Storage Server, which
    /// borrows a handoff's lend ([`Request::Borrow`]). A peer states no credential: the
    /// endpoint is unauthenticated and relies on network isolation.
    Peer,
    /// An operator's client, which lists what the server holds, changes the settings it serves
    /// with, and stops or restarts it.
    Operator,
}

/// The first message on a connection: the window of versions the client
/// speaks ([`VERSIONS`]) and its role.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Hello {
    /// The oldest version the client speaks, its one version when it states no
    /// [`Hello::newest`].
    #[serde(rename = "version")]
    pub oldest: u32,
    /// The newest version the client speaks; `None` for a client of one version.
    #[serde(default)]
    pub newest: Option<u32>,
    pub role: Role,
}

impl Hello {
    /// The hello of a client that speaks `versions` as `role`.
    pub fn new(versions: service::Versions, role: Role) -> Self {
        Self {
            oldest: versions.oldest(),
            newest: Some(versions.newest()),
            role,
        }
    }

    /// The version a server of the window `spoken` serves this hello in: the newest both
    /// speak.
    ///
    /// # Errors
    ///
    /// [`Refusal::Version`], naming both windows, when they share no version.
    pub fn agree(&self, spoken: service::Versions) -> Result<u32, Refusal> {
        service::Versions::stated(self.oldest, self.newest.unwrap_or(0))
            .and_then(|offered| offered.agree(spoken))
            .ok_or(Refusal::Version(VersionRefusal {
                offered: self.oldest,
                spoken: spoken.newest(),
                offered_newest: self.newest,
                spoken_oldest: Some(spoken.oldest()),
            }))
    }
}

/// The server's response to [`Hello`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Welcome {
    /// The server serves the client in the oldest version its hello states: the newest both
    /// speak, or the one version of a server of one version.
    Accepted,
    /// The server serves the client in `version`, a later version of its hello's window than
    /// its oldest: the newest both speak.
    Agreed { version: u32 },
    /// The server does not serve this client, for the reason stated.
    Refused { refusal: Refusal },
}

impl Welcome {
    /// The welcome of a client whose hello is `hello`, served in `version`: the one that states
    /// the version in the fewest words, which a client of one version reads too.
    pub fn of_version(hello: &Hello, version: u32) -> Self {
        if version == hello.oldest {
            Self::Accepted
        } else {
            Self::Agreed { version }
        }
    }

    /// The version this welcome serves a client in that offered `offered`; `None` for a refusal.
    ///
    /// # Errors
    ///
    /// When the welcome states a version the offer does not hold: the server broke the
    /// agreement.
    pub fn version(&self, offered: service::Versions) -> Result<Option<u32>, String> {
        match self {
            Self::Accepted => Ok(Some(offered.oldest())),
            Self::Agreed { version } if offered.speaks(*version) => Ok(Some(*version)),
            Self::Agreed { version } => Err(format!(
                "the server serves version {version} of the storage protocol, which a client of \
                 versions {offered} does not speak"
            )),
            Self::Refused { .. } => Ok(None),
        }
    }
}

/// The windows of a version refusal: the client's (`offered` to `offered_newest`) and the
/// server's (`spoken_oldest` to `spoken`), which share no version. A field a peer of one version
/// leaves out is that one version.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VersionRefusal {
    /// The oldest version the client's hello states.
    pub offered: u32,
    /// The newest version the server speaks.
    pub spoken: u32,
    /// The newest version the client's hello states.
    #[serde(default)]
    pub offered_newest: Option<u32>,
    /// The oldest version the server speaks.
    #[serde(default)]
    pub spoken_oldest: Option<u32>,
}

impl VersionRefusal {
    /// The client's window as the refusal states it.
    pub fn offered(&self) -> String {
        stated(self.offered, self.offered_newest.unwrap_or(self.offered))
    }

    /// The server's window as the refusal states it.
    pub fn spoken(&self) -> String {
        stated(self.spoken_oldest.unwrap_or(self.spoken), self.spoken)
    }
}

/// A window of versions from `oldest` to `newest` as text, also one no peer speaks.
fn stated(oldest: u32, newest: u32) -> String {
    service::Versions::stated(oldest, newest).map_or_else(
        || format!("{oldest} to {newest}"),
        |window| window.to_string(),
    )
}

impl std::fmt::Display for VersionRefusal {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            formatter,
            "the client speaks versions {} of the storage protocol and the server {}, which share \
             none",
            self.offered(),
            self.spoken()
        )
    }
}

/// Why a server refuses a client's [`Hello`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, thiserror::Error)]
#[serde(rename_all = "snake_case")]
pub enum Refusal {
    /// The client's window of the protocol's versions shares none with the server's.
    #[error("{0}")]
    Version(VersionRefusal),
    /// The connection said hello before.
    #[error("the connection already said hello")]
    Repeated,
    /// A connection from another host states a role other than a head's or a
    /// peer's.
    #[error("a connection from another host is a head's or a peer's")]
    Remote,
    /// A connection states the role of one of the server's children (its connector's or its
    /// Transfer Server's) on a connection that is not that child's channel, or a child's channel
    /// states another role: the server makes each child's connection itself.
    #[error("only the server's {child} speaks as its {child}, on its own channel")]
    Child { child: Child },
}

/// A child process of the server.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Child {
    /// The Mooncake connector, which keeps the buffer pools' host pages in Mooncake.
    Connector,
    /// The Transfer Server, which copies between the storage the server holds.
    TransferServer,
}

impl std::fmt::Display for Child {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(match self {
            Self::Connector => "Mooncake connector",
            Self::TransferServer => "Transfer Server",
        })
    }
}

/// Why a request failed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ErrorKind {
    /// The request does not fit the caller's role or names what does not
    /// exist.
    Invalid,
    /// The deployment's previous head is still connected.
    Claimed,
    /// A tensor's writer is a live worker of the current head.
    Held,
    /// A previous writer did not leave the GPU after its shoot-down; the GPU
    /// needs a reset.
    ShootDown,
    /// The server failed to hold or pass a descriptor, or its Transfer
    /// Server to register storage with its NIXL agent.
    Resource,
    /// No Transfer Server is connected: it has not started yet, or it
    /// ended and the server starts it again.
    Unavailable,
    /// A reservation or a new device storage would take a GPU's quota past
    /// its quota.
    Quota,
}
