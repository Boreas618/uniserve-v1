//! A deployment of two nodes: a leader and a member daemon in this process,
//! joined over loopback. An engine connects to the leader only, and the
//! leader routes what it asks for the member's node to the member. A test of
//! what a node claims at its host's storage server runs each daemon in a
//! process of its own, whose runtime directory is its host's ([`Hosts`]).

use daemon::engine::control::EngineControl;
use daemon::{Daemon, DaemonOptions};
use proto::process::{Claim, Exit, NodesQuery, Scope, ThrottleTransfers, reply, request};

use crate::support::{Engine, launch, model, runtime, sleeper};

/// How long the leader of [`Deployment`] holds a request for a node that has not joined.
const JOIN_WAIT: std::time::Duration = std::time::Duration::from_secs(1);

/// A leader on host `leader` and a member on host `member`, each host with its runtime directory.
struct Deployment {
    // The member is dropped first: dropping the leader first ends the
    // member's service, which is what `the_members_processes_end_with_the_leader`
    // observes on its own.
    member: Option<Daemon>,
    leader: Option<Daemon>,
    address: String,
    _directory: tempfile::TempDir,
}

impl Deployment {
    fn start() -> Self {
        Self::under_lease(daemon::DEFAULT_NODE_LEASE)
    }

    /// The deployment whose member runs its processes under a lease of term `lease`.
    fn under_lease(lease: std::time::Duration) -> Self {
        let directory = tempfile::tempdir().unwrap();
        // The leader's join listener, bound on a port the kernel picks; the member joins at the
        // endpoint it bound.
        let (join, endpoint) = Daemon::bind_join(&"127.0.0.1:0".parse().unwrap()).unwrap();
        // Each node's address, as its deployment states it: the member's is another address of
        // this machine than the one it joins the leader at.
        let options = |node_rank: u32, host: &str, address: [u8; 4]| DaemonOptions {
            deployment: crate::support::DEPLOYMENT.to_owned(),
            runtime: runtime(&directory.path().join(host)),
            gpus: directory.path().join(format!("{host}.gpus")),
            devices: daemon::Devices::All,
            nnodes: 2,
            node_rank,
            host: host.to_owned(),
            address: Some(address.into()),
            dist_init_addr: Some(endpoint.clone()),
            socket: directory.path().join(format!("{host}.sock")),
            join_timeout: daemon::JOIN_TIMEOUT,
            // A request for a node that never joins is refused after this wait.
            join_wait: JOIN_WAIT,
            node_lease: lease,
            storage: storage::Settings::default(),
            image: env!("CARGO_BIN_EXE_stand-in-engine").into(),
        };

        // The leader's start returns once every member joined, and a
        // member's once it joined, so they start together.
        let leader_daemon = std::thread::spawn({
            let options = options(0, "leader", [127, 0, 0, 1]);
            move || crate::start(options, Some(join)).unwrap()
        });
        let member_daemon = crate::start(options(1, "member", [127, 0, 0, 2]), None).unwrap();
        let leader_daemon = leader_daemon.join().unwrap();
        assert_eq!(
            member_daemon.address(),
            None,
            "only the leader serves engines"
        );
        Self {
            address: leader_daemon.address().unwrap().to_owned(),
            member: Some(member_daemon),
            leader: Some(leader_daemon),
            _directory: directory,
        }
    }
}

#[test]
fn the_leader_routes_each_node_s_requests_to_its_daemon() {
    let deployment = Deployment::start();
    let (mut engine, welcome) = Engine::hello(&deployment.address, proto::ENGINE_INTERFACE);
    assert_eq!(welcome.refusal, None);
    let nodes: Vec<(u32, &str)> = welcome
        .nodes
        .iter()
        .map(|node| (node.node_rank, node.host.as_str()))
        .collect();
    assert_eq!(nodes, [(0, "leader"), (1, "member")]);

    // The member's exit comes back through the leader, naming the node and the error the
    // process stated as it ended.
    engine.spawn(launch("member", "group", 1, 2, model::FAILS));
    assert_eq!(
        engine.exit(),
        Exit {
            host: "member".into(),
            group: "group".into(),
            rank: 1,
            generation: 2,
            status: "exit status: 1".into(),
            reason: model::FAILURE.into(),
            retire_reason: proto::process::RetireReason::ProcessExited as i32,
        }
    );

    // A socket other nodes connect to is named by the address the deployment states for the
    // member, not the one its connection to the leader comes from.
    let reserved = engine.reserve("member", "group", true);
    assert!(
        reserved.address.starts_with("127.0.0.2:"),
        "{reserved:?} names the member's address"
    );

    // A spawn on a host no node joined as waits for its join, and is refused once the wait
    // ended, naming the host.
    let asked = std::time::Instant::now();
    let refused = engine.request(request::Kind::Spawn(sleeper("elsewhere", "group", 0, 0)));
    assert!(
        refused.error.contains("node elsewhere did not join"),
        "the refusal names the host no daemon runs on: {refused:?}"
    );
    assert!(
        asked.elapsed() >= JOIN_WAIT,
        "the spawn was refused before its wait ended"
    );
    // A query of such a host is answered at once.
    let throttled = engine.request(request::Kind::ThrottleTransfers(ThrottleTransfers {
        host: "elsewhere".into(),
        deployment: "model".into(),
        halve: true,
    }));
    assert!(throttled.error.contains("elsewhere"), "{throttled:?}");
}

#[test]
fn a_stop_and_an_engine_s_close_reach_every_node() {
    let deployment = Deployment::start();
    let mut engine = Engine::connect(&deployment.address);
    let on_leader = engine.start(sleeper("leader", "stopped", 0, 0));
    let on_member = engine.start(sleeper("member", "stopped", 1, 0));

    // The stop is responded to once both nodes stopped the group (each killed and reaped its
    // processes), and the engine's next request is responded to in turn.
    engine.stop("stopped");
    assert!(!on_leader.runs() && !on_member.runs());
    let kept = engine.start(sleeper("member", "kept", 1, 0));

    drop(engine);
    kept.wait();
}

#[test]
fn the_members_processes_end_with_the_leader() {
    let mut deployment = Deployment::start();
    let mut engine = Engine::connect(&deployment.address);
    let process = engine.start(sleeper("member", "group", 1, 0));

    drop(deployment.leader.take());
    // The member's service ends when the leader's connection closes.
    deployment.member.take().unwrap().wait().unwrap();
    assert!(!process.runs(), "a member's process outlived the leader");
}

/// A node whose daemon the leader lost ends its processes under its lease: its daemon may run on
/// (a partition) or may have ended them, which the leader cannot tell, until the lease the node
/// held expired, a whole term past the leader's last hearing of it. A stop of a launch that ran
/// there is replied to only then, naming the launch as ended. A launch on the leader's own node
/// stops with its proof meanwhile.
#[test]
fn a_stop_of_a_launch_on_a_lost_node_proves_its_end_once_the_node_s_lease_expired() {
    let lease = std::time::Duration::from_secs(3);
    let mut deployment = Deployment::under_lease(lease);
    let mut engine = Engine::connect(&deployment.address);
    let on_member = engine.start(sleeper("member", "group", 1, 3));
    let on_leader = engine.start(sleeper("leader", "other", 0, 4));

    // The member's daemon goes, ending its processes; the leader learns of it as its connection
    // fails, and fails what it would forward there from then on.
    let lost = std::time::Instant::now();
    drop(deployment.member.take());
    assert!(!on_member.runs());
    let refused = engine.request(request::Kind::Spawn(sleeper("member", "group", 1, 5)));
    assert!(
        !refused.error.is_empty(),
        "a spawn on the lost node started: {refused:?}"
    );
    engine.stop("other");
    assert!(!on_leader.runs());

    // The leader last heard the member within a heartbeat (a tenth of the term) before it went.
    let stopped = engine.request(request::Kind::Stop(proto::process::Stop {
        group: "group".into(),
        generation: Some(3),
    }));
    let waited = lost.elapsed();
    assert_eq!(stopped.error, "", "{stopped:?}");
    assert!(
        matches!(&stopped.kind, Some(reply::Kind::Stopped(ended)) if ended.exited.contains(&3)),
        "the stop does not name the lost node's launch as ended: {stopped:?}"
    );
    assert!(
        waited >= lease - lease / 10 - lease / 20,
        "the stop was replied to {waited:?} after the node was lost, before its lease expired"
    );
}

/// A member daemon this test leads over a raw connection, as a leader would: it joined, was
/// welcomed under a lease of `LED_LEASE`, and was forwarded one spawn of a sleeping process.
struct Led {
    connection: service::Connection,
    member: Daemon,
    _directory: tempfile::TempDir,
}

/// The lease the member of [`Led`] runs under.
const LED_LEASE: std::time::Duration = std::time::Duration::from_millis(1_500);

impl Led {
    fn start() -> Self {
        use proto::process::{Head, Owner, ToMember, owner, to_member};

        let directory = tempfile::tempdir().unwrap();
        let leader = service::Listener::bind(&"127.0.0.1:0".parse().unwrap()).unwrap();
        let endpoint = leader.endpoint().clone();
        let member = std::thread::spawn({
            let options = DaemonOptions {
                deployment: crate::support::DEPLOYMENT.to_owned(),
                runtime: runtime(&directory.path().join("member")),
                gpus: directory.path().join("member.gpus"),
                devices: daemon::Devices::All,
                nnodes: 2,
                node_rank: 1,
                host: "member".to_owned(),
                address: Some(std::net::Ipv4Addr::LOCALHOST.into()),
                dist_init_addr: Some(endpoint),
                socket: directory.path().join("member.sock"),
                join_timeout: daemon::JOIN_TIMEOUT,
                join_wait: daemon::JOIN_WAIT,
                node_lease: daemon::DEFAULT_NODE_LEASE,
                storage: storage::Settings::default(),
                image: env!("CARGO_BIN_EXE_stand-in-engine").into(),
            };
            move || crate::start(options, None).unwrap()
        });
        let mut connection = loop {
            if let Some(connection) = leader.try_accept().unwrap() {
                break connection;
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
        };
        let hello: proto::process::Hello = connection.recv_next().unwrap();
        let version = proto::agree(hello.oldest, hello.newest, proto::ENGINE_INTERFACE).unwrap();
        assert!(version >= proto::EPOCH_SLOTS);
        connection
            .deliver(&proto::process::Welcome {
                build: proto::BUILD.to_owned(),
                version,
                lease_ms: u64::try_from(LED_LEASE.as_millis()).unwrap(),
                ..proto::process::Welcome::default()
            })
            .unwrap();
        let member = member.join().unwrap();
        connection
            .deliver(&ToMember {
                kind: Some(to_member::Kind::Forwarded(proto::process::Forwarded {
                    connection: None,
                    request: Some(proto::process::Request {
                        id: 1,
                        kind: Some(request::Kind::Spawn(sleeper("member", "group", 1, 0))),
                    }),
                    owner: Some(Owner {
                        owner: Some(owner::Owner::Head(Head {})),
                    }),
                })),
            })
            .unwrap();
        Self {
            connection,
            member,
            _directory: directory,
        }
    }

    /// Takes what the member sends for `period`, or until it closes its connection as it stops:
    /// renews each heartbeat when `renew` says so, and notes the process it started. Returns
    /// whether the member still serves, and when this test last renewed a heartbeat.
    fn lead(
        &mut self,
        period: std::time::Duration,
        renew: bool,
        process: &mut Option<crate::support::Process>,
        last_renewed: &mut Option<std::time::Instant>,
    ) -> bool {
        use proto::process::{FromMember, Renewal, ToMember, from_member, to_member};

        let until = std::time::Instant::now() + period;
        loop {
            let left = until.saturating_duration_since(std::time::Instant::now());
            if left.is_zero() {
                return true;
            }
            let message = match self.connection.recv::<FromMember>(left) {
                Ok(Some(message)) => message,
                Ok(None) => continue,
                Err(_) => return false,
            };
            match message.kind {
                Some(from_member::Kind::Replied(replied)) => {
                    if let Some(proto::process::Reply {
                        kind: Some(reply::Kind::Spawned(spawned)),
                        ..
                    }) = replied.reply
                    {
                        *process = Some(crate::support::Process::of(spawned.pid));
                    }
                }
                Some(from_member::Kind::Heartbeat(heartbeat)) if renew => {
                    self.connection
                        .deliver(&ToMember {
                            kind: Some(to_member::Kind::Renewal(Renewal {
                                sequence: heartbeat.sequence,
                            })),
                        })
                        .unwrap();
                    *last_renewed = Some(std::time::Instant::now());
                }
                _ => {}
            }
        }
    }

    /// States to the member that the leader executes its next image within `deadline`.
    fn state_exec(&mut self, deadline: std::time::Duration) {
        use proto::process::{LeaderExec, ToMember, to_member};

        self.connection
            .deliver(&ToMember {
                kind: Some(to_member::Kind::LeaderExec(LeaderExec {
                    deadline_ms: u64::try_from(deadline.as_millis()).unwrap(),
                })),
            })
            .unwrap();
    }
}

/// A member whose leader renews none of its heartbeats ends every process it runs once a third
/// of its lease passed since it sent the last heartbeat the leader renewed, and serves no more:
/// a leader that cannot reach it (a partition) takes its launches as ended once the whole lease
/// passed since it last heard it.
#[test]
fn a_member_whose_heartbeats_go_unrenewed_ends_its_processes() {
    use proto::process::{FromMember, Renewal, ToMember, from_member, to_member};

    let mut led = Led::start();
    let lease = LED_LEASE;

    // Renew every heartbeat for twice the lease, then none: the member is to end its process
    // and stop no earlier than a third of the lease past the last renewed heartbeat's sending.
    let renewing = std::time::Instant::now();
    let mut process = None;
    let mut last_renewed = None;
    let mut beats = 0;
    // The member closes its connection as it stops.
    while let Ok(message) = led.connection.recv_next::<FromMember>() {
        match message.kind {
            Some(from_member::Kind::Replied(replied)) => {
                if let Some(proto::process::Reply {
                    kind: Some(reply::Kind::Spawned(spawned)),
                    ..
                }) = replied.reply
                {
                    process = Some(crate::support::Process::of(spawned.pid));
                }
            }
            Some(from_member::Kind::Heartbeat(heartbeat)) => {
                beats += 1;
                if renewing.elapsed() < 2 * lease {
                    led.connection
                        .deliver(&ToMember {
                            kind: Some(to_member::Kind::Renewal(Renewal {
                                sequence: heartbeat.sequence,
                            })),
                        })
                        .unwrap();
                    last_renewed = Some(std::time::Instant::now());
                }
            }
            _ => {}
        }
    }
    let fenced = last_renewed.expect("a heartbeat was renewed").elapsed();
    led.member.wait().unwrap();
    let process = process.expect("the member started the process");
    assert!(!process.runs(), "the member's process outlived its lease");
    assert!(
        beats >= 15,
        "the member beat {beats} times in twice its lease and more"
    );
    assert!(
        fenced >= lease / 3 - lease / 10 && fenced < lease,
        "the member stopped {fenced:?} after its last renewal, outside a third of its lease"
    );
}

/// A member whose leader states its exec holds its lease through the exec's deadline, which
/// renews none of its heartbeats: its process runs on well past a third of its lease, and once
/// the deadline passed with no renewal (the next image never served) the member ends its
/// process and stops, still before the leader's floor of the whole lease and the deadline.
#[test]
fn a_member_holds_its_lease_through_a_stated_leader_exec_until_the_deadline() {
    let mut led = Led::start();
    let lease = LED_LEASE;
    let deadline = std::time::Duration::from_secs(2);
    let mut process = None;
    let mut last_renewed = None;

    assert!(led.lead(lease, true, &mut process, &mut last_renewed));
    led.state_exec(deadline);
    let stated = std::time::Instant::now();
    assert!(
        led.lead(lease, false, &mut process, &mut last_renewed),
        "the member stopped within a lease of the exec's statement"
    );
    let process = process.expect("the member started the process");
    assert!(
        process.runs(),
        "the member ended its process during the exec"
    );

    // The exec never ends: the member stops by itself, which closes its connection.
    let ended = !led.lead(2 * (lease + deadline), false, &mut None, &mut None);
    assert!(ended, "the member held its lease past the exec's deadline");
    let fenced = last_renewed.expect("a heartbeat was renewed").elapsed();
    let since_stated = stated.elapsed();
    led.member.wait().unwrap();
    assert!(
        !process.runs(),
        "the member's process outlived its held lease"
    );
    assert!(
        fenced >= lease / 3 + deadline - lease / 10 && since_stated < lease + deadline,
        "the member stopped {fenced:?} after its last renewal, outside its held lease"
    );
}

/// A member whose leader's next image serves within the exec's deadline goes on as before: the
/// image renews the heartbeats the member sent meanwhile, and the member's process runs on past
/// the deadline.
#[test]
fn a_member_runs_on_once_the_leader_s_next_image_renews_its_lease() {
    let mut led = Led::start();
    let lease = LED_LEASE;
    let deadline = std::time::Duration::from_secs(2);
    let mut process = None;
    let mut last_renewed = None;

    assert!(led.lead(lease, true, &mut process, &mut last_renewed));
    led.state_exec(deadline);
    // The exec takes the whole lease, three times the part an unheld lease would last.
    assert!(led.lead(lease, false, &mut process, &mut last_renewed));
    // The next image serves: it renews every heartbeat, past the exec's deadline.
    assert!(
        led.lead(lease + deadline, true, &mut process, &mut last_renewed),
        "the member stopped although the next image renewed its lease"
    );
    let process = process.expect("the member started the process");
    assert!(process.runs(), "the member ended its process");

    // The leader is gone: the member ends its process.
    drop(led.connection);
    led.member.wait().unwrap();
    assert!(!process.runs());
}

#[test]
fn a_node_joins_a_running_deployment_and_the_next_engine_runs_processes_there() {
    let directory = tempfile::tempdir().unwrap();
    let node = runtime(directory.path());
    let (join, endpoint) = Daemon::bind_join(&"127.0.0.1:0".parse().unwrap()).unwrap();
    let options = |nnodes: u32, node_rank: u32, host: &str| DaemonOptions {
        deployment: crate::support::DEPLOYMENT.to_owned(),
        runtime: node.clone(),
        gpus: directory.path().join(format!("{host}.gpus")),
        devices: daemon::Devices::All,
        nnodes,
        node_rank,
        host: host.to_owned(),
        address: Some(std::net::Ipv4Addr::LOCALHOST.into()),
        dist_init_addr: Some(endpoint.clone()),
        socket: directory.path().join(format!("{host}.sock")),
        join_timeout: daemon::JOIN_TIMEOUT,
        join_wait: daemon::JOIN_WAIT,
        node_lease: daemon::DEFAULT_NODE_LEASE,
        storage: storage::Settings::default(),
        image: env!("CARGO_BIN_EXE_stand-in-engine").into(),
    };

    // A leader of one node that names its address serves at once.
    let leader = crate::start(options(1, 0, "leader"), Some(join)).unwrap();
    let address = leader.address().unwrap().to_owned();
    let (mut serving, welcome) = Engine::hello(&address, proto::ENGINE_INTERFACE);
    assert_eq!(welcome.nodes.len(), 1);

    // A node joins while an engine is served; a second node of the same
    // rank is refused.
    let member = crate::start(options(2, 1, "member"), None).unwrap();
    let error = crate::start(options(2, 1, "again"), None).err().unwrap();
    assert!(
        format!("{error:#}").contains("node rank 1 is taken"),
        "{error:#}"
    );

    // The engine served before learns the node by asking the leader, and
    // throttles its transfers there, which a node that holds no claim of
    // the deployment takes as nothing to do.
    let known = serving.request(request::Kind::Nodes(NodesQuery {}));
    let Some(reply::Kind::Nodes(known)) = known.kind else {
        panic!("{known:?}");
    };
    let hosts: Vec<&str> = known.nodes.iter().map(|node| node.host.as_str()).collect();
    assert_eq!(hosts, ["leader", "member"]);
    let throttled = serving.request(request::Kind::ThrottleTransfers(ThrottleTransfers {
        host: "member".into(),
        deployment: "model".into(),
        halve: true,
    }));
    assert_eq!(throttled.error, "");

    // The next engine learns the node and runs a process there, whose exit
    // comes back through the leader.
    let (mut engine, welcome) = Engine::hello(&address, proto::ENGINE_INTERFACE);
    let nodes: Vec<(u32, &str)> = welcome
        .nodes
        .iter()
        .map(|node| (node.node_rank, node.host.as_str()))
        .collect();
    assert_eq!(nodes, [(0, "leader"), (1, "member")]);
    engine.spawn(launch("member", "group", 1, 0, model::FAILS));
    assert_eq!(engine.exit().host, "member");

    drop(engine);
    drop(serving);
    drop(member);
    drop(leader);
}

/// A deployment of two hosts, `leader` and `member`, each node's daemon in a process of its own
/// (the `daemon-host` binary) whose runtime directory is its host's, where the daemon serves the
/// host's storage: a claim and a publication at a node reach
/// that host's storage server alone, as on two machines.
struct Hosts {
    /// The address engines reach the leader at.
    address: String,
    /// The node processes, the member's last.
    processes: Vec<std::process::Child>,
    directory: tempfile::TempDir,
}

impl Hosts {
    fn start() -> Self {
        let directory = tempfile::tempdir().unwrap();
        let runtime = |host: &str| {
            let runtime = directory.path().join(host);
            std::fs::create_dir_all(&runtime).unwrap();
            runtime
        };

        // Each line a node process writes, as it writes it.
        let node = |node_rank: u32, host: &str, join: &str| {
            let mut process = std::process::Command::new(env!("CARGO_BIN_EXE_daemon-host"))
                .arg("--socket")
                .arg(directory.path().join(format!("{host}.sock")))
                .args(["--host", host, "--nnodes", "2"])
                .args(["--node-rank", &node_rank.to_string(), "--join", join])
                .env("XDG_RUNTIME_DIR", runtime(host))
                .stdout(std::process::Stdio::piped())
                .spawn()
                .unwrap();
            let lines =
                std::io::BufRead::lines(std::io::BufReader::new(process.stdout.take().unwrap()));
            (process, lines)
        };
        let (leader_process, mut leader_lines) = node(0, "leader", "127.0.0.1:0");
        let mut next = move |expected: &str| {
            let line = leader_lines.next().unwrap().unwrap();
            line.strip_prefix(expected)
                .unwrap_or_else(|| panic!("the leader wrote {line:?}, not {expected:?}"))
                .to_owned()
        };
        let join = next("joining ");
        let (member_process, mut member_lines) = node(1, "member", &join);
        assert_eq!(next("serving"), "", "the leader did not start");
        let address = next("address ");
        assert_eq!(
            member_lines.next().unwrap().unwrap(),
            "serving",
            "the member did not start"
        );

        Self {
            address,
            processes: vec![leader_process, member_process],
            directory,
        }
    }

    /// The engine control of the leader's daemon, for the deployment the engines claim.
    fn control(&self) -> EngineControl {
        EngineControl::new(
            &self.directory.path().join("requests.sock"),
            self.address.clone(),
            "leader".into(),
            "deployment".into(),
        )
        .unwrap()
    }
}

impl Drop for Hosts {
    fn drop(&mut self) {
        // The member first: its service ends when the leader's connection closes, which
        // `the_members_processes_end_with_the_leader` observes on its own.
        for process in self.processes.iter_mut().rev() {
            let _ = process.kill();
            let _ = process.wait();
        }
    }
}

/// Claims epoch `epoch` of the deployment at `host`'s storage server for the deployment's rank
/// `rank`, as the epoch's engine there does before it maps storage.
fn claim(engine: &mut Engine, host: &str, epoch: u64, rank: u32) {
    let claimed = engine.request(request::Kind::Claim(Claim {
        host: host.into(),
        deployment: "deployment".into(),
        scopes: vec![Scope {
            group: "model".into(),
            rank,
        }],
        storage: None,
        epoch,
        retire: Vec::new(),
        release: Vec::new(),
        peer_secret: Vec::new(),
    }));
    assert!(
        matches!(claimed.kind, Some(reply::Kind::Claimed(_))),
        "{host} did not claim epoch {epoch}: {claimed:?}"
    );
}

/// An epoch is published at the nodes that claimed it, and only there. The deployment's first
/// epoch places every rank on the leader, so the member, which holds no rank, never claimed and
/// refuses to publish it, naming itself; a later epoch that places ranks on the member is claimed
/// there too and published at both, each at the storage server its node's daemon serves.
#[test]
fn an_epoch_is_published_at_the_nodes_that_claimed_it() {
    let hosts = Hosts::start();
    let mut engine = Engine::connect(&hosts.address);
    let control = hosts.control();

    claim(&mut engine, "leader", 1, 0);
    control
        .node_op(daemon::engine::control::NodeOp::PublishEpochs {
            epochs: &[1],
            hosts: &["leader".into()],
        })
        .unwrap();

    let refused = control
        .node_op(daemon::engine::control::NodeOp::PublishEpochs {
            epochs: &[1],
            hosts: &["member".into()],
        })
        .unwrap_err();
    assert!(
        format!("{refused:#}").contains("publishing epochs at member: this node holds no claim"),
        "{refused:#}"
    );

    claim(&mut engine, "leader", 2, 0);
    claim(&mut engine, "member", 2, 1);
    control
        .node_op(daemon::engine::control::NodeOp::PublishEpochs {
            epochs: &[2],
            hosts: &["leader".into(), "member".into()],
        })
        .unwrap();
}
