use std::time::{Duration, Instant};

use super::*;
use ::service::pidfd_open;

/// The body of this test binary's supervisor shell (`service::shell::testing`).
#[test]
fn supervisor_shell() {
    ::service::shell::testing::entry();
}

/// This test process's supervisor shell, which starts every process a supervisor supervises.
pub(crate) fn shell() -> &'static shell::Shell {
    ::service::shell::testing::install("supervision::supervisor::tests::supervisor_shell")
}

/// Whether process `pid` is gone as the shell's child: reaped, or never its child.
fn reaped(pid: u32) -> bool {
    // The parent's id is the field after the state, which follows the parenthesized name.
    let Ok(stat) = std::fs::read_to_string(format!("/proc/{pid}/stat")) else {
        return true;
    };
    let parent = stat
        .rsplit_once(") ")
        .and_then(|(_, fields)| fields.split(' ').nth(1))
        .and_then(|parent| parent.parse::<u32>().ok());
    parent != Some(shell().pid())
}

/// The executable at `path`, opened for the shell to start.
fn image(path: &str) -> std::fs::File {
    std::fs::File::open(path).unwrap()
}

/// A process an image of the serving process before its exec had the shell start is reaped by
/// the image that supervises it after the exec, which reads its exit status: the shell, its
/// parent, keeps it unreaped until asked, and one left unreaped would stay a zombie of the
/// shell for as long as the node serves.
#[test]
fn a_process_spawned_before_the_exec_is_reaped_with_its_status() {
    // A child that exits with status 3 once its standard input, whose write end the test
    // holds, ends.
    let (input, holder) = std::io::pipe().unwrap();
    let mut command = Command::new("sh");
    command
        .args(["-c", "cat >/dev/null; exit 3"])
        .stdin(OwnedFd::from(input));
    let (pid, spawned) = shell().spawn(image("/bin/sh").as_fd(), command).unwrap();
    // The handoff carries the process as its pid and a pidfd; the pidfd the spawn returned is
    // gone.
    let records = Records {
        reason: None,
        shared: None,
    };
    let mut child = Child::adopt(pid, pidfd_open(pid).unwrap(), records);
    drop(spawned);
    assert!(!child.has_exited().unwrap());

    drop(holder);
    let deadline = Instant::now() + Duration::from_secs(30);
    while !child.has_exited().unwrap() {
        assert!(Instant::now() < deadline, "the process did not exit");
        std::thread::sleep(Duration::from_millis(10));
    }
    let status = child.reap().unwrap();
    assert_eq!(status.code(), Some(3));
    let deadline = Instant::now() + Duration::from_secs(30);
    while !reaped(pid) {
        assert!(
            Instant::now() < deadline,
            "the process stayed a zombie of the shell after it exited"
        );
        std::thread::sleep(Duration::from_millis(10));
    }
}

/// A supervisor of host `n0` over a GPU registration file in `dir`.
fn supervisor(dir: &std::path::Path) -> Supervisor {
    let gpus = crate::supervision::gpus::Gpus::open(&dir.join("gpus"), "deployment").unwrap();
    Supervisor::new("n0".to_owned(), gpus, PathBuf::from("/bin/true"))
}

/// Supervises a process of the executable at `program` with `args`, which the shell starts in a
/// session of its own as an engine is, as the engine of launch `generation` the daemon's engine
/// control asked for over connection `connection`; returns its process id.
fn supervise(
    supervisor: &mut Supervisor,
    program: &str,
    args: &[&str],
    connection: u64,
    generation: u64,
) -> u32 {
    let mut command = Command::new(program);
    command.args(args).session();
    let shared = ::service::shm::create().unwrap();
    ::service::shm::inherit(&mut command, &shared);
    let records = Records {
        reason: Some(::service::exit_reason::create().unwrap()),
        shared: Some(shared),
    };
    let child = Child::spawn(shell(), image(program).as_fd(), command, records).unwrap();
    let pid = child.id();
    let host_id = supervisor.next_host;
    supervisor.next_host += 1;
    let mut slots = HashMap::new();
    slots.insert(
        Key {
            owner: Owner::Head,
            asker: Asker::Connection(connection),
            group: "engine".to_owned(),
            rank: 0,
            generation,
        },
        HostedSlot {
            gpus: BTreeSet::new(),
        },
    );
    supervisor.hosts.insert(
        host_id,
        HostProcess {
            id: host_id,
            build: String::new(),
            child,
            channel: None,
            phase: HostPhase::Standalone,
            slots,
            ending_slots: Vec::new(),
            spawning_slots: HashMap::new(),
        },
    );
    pid
}

/// The exits `supervisor` reports within `within`, polled as the service polls it.
fn exits_within(supervisor: &mut Supervisor, within: Duration) -> Vec<(Asker, Exit)> {
    let deadline = Instant::now() + within;
    loop {
        let exits: Vec<(Asker, Exit)> = supervisor
            .exits()
            .into_iter()
            .map(|(asker, reaped)| (asker, reaped.into_exit()))
            .collect();
        if !exits.is_empty() || Instant::now() >= deadline {
            return exits;
        }
        std::thread::sleep(ENDING_POLL);
    }
}

/// Waits until process `pid` exited (its pidfd turns readable), without reaping it.
fn await_exit(pid: u32) {
    let pidfd = pidfd_open(pid).unwrap();
    let mut ready = [libc::pollfd {
        fd: pidfd.as_raw_fd(),
        events: libc::POLLIN,
        revents: 0,
    }];
    // SAFETY: polls one live descriptor for at most 30 s.
    let polled = unsafe { libc::poll(ready.as_mut_ptr(), 1, 30_000) };
    assert_eq!(polled, 1, "the process did not exit");
}

/// Whether process `pid` still runs (exists and is no zombie).
fn runs(pid: libc::pid_t) -> bool {
    std::fs::read_to_string(format!("/proc/{pid}/stat"))
        .ok()
        .and_then(|stat| {
            stat.rsplit_once(") ")
                .and_then(|(_, fields)| fields.chars().next())
        })
        .is_some_and(|state| state != 'Z')
}

/// The process id `marker` holds once a process wrote it there.
fn written_pid(marker: &std::path::Path) -> libc::pid_t {
    let deadline = Instant::now() + Duration::from_secs(30);
    loop {
        if let Ok(text) = std::fs::read_to_string(marker)
            && let Ok(pid) = text.trim().parse()
        {
            return pid;
        }
        assert!(Instant::now() < deadline, "no process id was written");
        std::thread::sleep(Duration::from_millis(10));
    }
}

/// The claim of epoch `epoch` that names `scopes` of worker group `engine` and retires
/// `retire`, as a node's daemon receives it.
fn storage_claim(epoch: u64, scopes: &[u32], retire: &[u64]) -> proto::process::Claim {
    proto::process::Claim {
        epoch,
        scopes: scopes
            .iter()
            .map(|&rank| proto::process::Scope {
                group: "engine".to_owned(),
                rank,
            })
            .collect(),
        retire: retire.to_vec(),
        ..proto::process::Claim::default()
    }
}

/// A GPU of the deployment is released once the last process on it was reaped and no epoch
/// keeps storage on it, whichever ends last: an epoch retired while its process runs keeps
/// the process's GPU until it was reaped, and a process reaped while its epoch's storage is
/// retained keeps its GPU until a claim retires the epoch. Another deployment then claims it.
#[test]
fn a_gpu_is_released_once_its_processes_were_reaped_and_its_epoch_retired() {
    let dir = tempfile::tempdir().unwrap();
    let mut supervisor = supervisor(dir.path());
    let mut other =
        crate::supervision::gpus::Gpus::open(&dir.path().join("gpus"), "other").unwrap();
    // Epoch 1's engine runs on GPU 0, epoch 2's on GPU 1, each rank 0 of its epoch.
    for (epoch, gpu) in [(1, 0), (2, 1)] {
        supervisor.gpus.claim(&[gpu]).unwrap();
        let scope = crate::supervision::gpus::Scope {
            group: "engine".to_owned(),
            rank: 0,
        };
        supervisor.gpus.place(epoch, [(scope, gpu)]);
        supervisor.storage_claimed(
            storage::Claimant::Engine(epoch),
            &storage_claim(epoch, &[0], &[]),
        );
        supervise(&mut supervisor, "/bin/sleep", &["60"], 7, epoch);
        for host in supervisor.hosts.values_mut() {
            for (key, slot) in &mut host.slots {
                if key.generation == epoch {
                    slot.gpus = BTreeSet::from([gpu]);
                }
            }
        }
    }

    // Epoch 1 is retired while its process runs: its GPU stays the deployment's until the
    // process was reaped.
    supervisor.storage_claimed(storage::Claimant::Head, &storage_claim(2, &[0], &[1]));
    assert!(matches!(
        other.claim(&[0]),
        Err(crate::supervision::gpus::Refusal::Held(_))
    ));
    supervisor.stop(Owner::Head, Asker::Updater, ("engine", Some(1)), 11);
    assert_eq!(
        exits_within(&mut supervisor, Duration::from_secs(30)).len(),
        1
    );
    other.claim(&[0]).unwrap();

    // Epoch 2's process ends while its storage is retained: its GPU stays the deployment's
    // until a claim retires the epoch.
    supervisor.stop(Owner::Head, Asker::Updater, ("engine", Some(2)), 12);
    assert_eq!(
        exits_within(&mut supervisor, Duration::from_secs(30)).len(),
        1
    );
    assert!(matches!(
        other.claim(&[1]),
        Err(crate::supervision::gpus::Refusal::Held(_))
    ));
    supervisor.storage_claimed(storage::Claimant::Head, &storage_claim(3, &[], &[2]));
    other.claim(&[1]).unwrap();
    assert!(supervisor.gpus.held().is_empty());
}

/// A process ended because the connection that asked for its launch closed is reported, to
/// that asker, with how it ended: the updater reads every exit the node reports.
#[test]
fn a_process_its_connection_left_is_reported() {
    let dir = tempfile::tempdir().unwrap();
    let mut supervisor = supervisor(dir.path());
    let pid = supervise(&mut supervisor, "/bin/sleep", &["60"], 7, 5);

    supervisor.release(7, None);
    let exits = exits_within(&mut supervisor, Duration::from_secs(30));
    assert_eq!(exits.len(), 1, "{exits:?}");
    let (asker, exit) = &exits[0];
    assert_eq!(*asker, Asker::Connection(7));
    assert_eq!(exit.generation, 5);
    assert_eq!(exit.status, "signal: 15 (SIGTERM)");
    assert!(reaped(pid), "the reported process was reaped");
}

/// A process that exits by itself in the round its connection closes is reported with its own
/// status: the close does not reap it out of the report.
#[test]
fn an_exit_in_the_round_its_connection_closes_is_reported() {
    let dir = tempfile::tempdir().unwrap();
    let mut supervisor = supervisor(dir.path());
    let pid = supervise(&mut supervisor, "/bin/sh", &["-c", "exit 3"], 7, 5);
    await_exit(pid);

    supervisor.release(7, None);
    let exits = exits_within(&mut supervisor, Duration::from_secs(30));
    assert_eq!(exits.len(), 1, "{exits:?}");
    assert_eq!(exits[0].1.status, "exit status: 3");
}

/// A stop never blocks its caller, the service thread: it returns at once, and its reply
/// waits until the process it ended was reaped, past the grace a process that ignores
/// `SIGTERM` is given, with the process named as exited.
#[test]
fn a_stop_returns_at_once_and_is_replied_to_once_its_process_ended() {
    let dir = tempfile::tempdir().unwrap();
    let mut supervisor = supervisor(dir.path());
    let marker = dir.path().join("trapped");
    let command = format!(
        "trap '' TERM; echo $$ > {}; exec sleep 60",
        marker.display()
    );
    supervise(&mut supervisor, "/bin/sh", &["-c", &command], 7, 5);
    // The shell ignores SIGTERM once it wrote its id.
    written_pid(&marker);

    let began = Instant::now();
    supervisor.stop(Owner::Head, Asker::Updater, ("engine", Some(5)), 11);
    assert!(began.elapsed() < Duration::from_secs(1), "the stop blocked");
    assert!(supervisor.exits().is_empty());
    assert!(
        supervisor.stopped().is_empty(),
        "no reply while the process runs"
    );
    assert_eq!(supervisor.next_look(), Some(ENDING_POLL));

    let exits = exits_within(&mut supervisor, TERMINATE_GRACE + Duration::from_secs(20));
    assert!(
        began.elapsed() >= TERMINATE_GRACE,
        "SIGKILL waited for the grace"
    );
    assert_eq!(exits.len(), 1, "{exits:?}");
    assert_eq!(
        exits[0].0,
        Asker::Updater,
        "the exit goes to the stop's asker"
    );
    let replies = supervisor.stopped();
    assert_eq!(replies.len(), 1);
    let (asker, reply) = &replies[0];
    assert_eq!(
        (*asker, reply.id, reply.error.as_str()),
        (Asker::Updater, 11, "")
    );
    assert_eq!(
        reply.kind,
        Some(proto::process::reply::Kind::Stopped(
            proto::process::Stopped { exited: vec![5] }
        ))
    );
}

/// A process killed before it destroyed its communicators leaves the NCCL files it stated,
/// and the daemon removes them once it reaped the process and reported its exit: nothing
/// else on the host would. The stand-in states one file it created as an engine states the
/// proxy pools it maps.
#[test]
fn a_killed_process_leaves_none_of_the_nccl_files_it_stated() {
    let dir = tempfile::tempdir().unwrap();
    let mut supervisor = supervisor(dir.path());
    let marker = dir.path().join("stated");
    let segment = PathBuf::from(format!(
        "/dev/shm/nccl-hlse-supervisor-{}",
        std::process::id()
    ));
    let command = format!(
        "printf 'x' > {segment}; echo {segment} > /proc/self/fd/${variable}; \
         echo $$ > {marker}; exec sleep 60",
        segment = segment.display(),
        variable = ::service::shm::VARIABLE,
        marker = marker.display(),
    );
    supervise(&mut supervisor, "/bin/sh", &["-c", &command], 7, 5);
    let pid = written_pid(&marker);
    assert!(segment.exists());

    // SAFETY: kills the stand-in this test started, by the id it wrote.
    unsafe { libc::kill(pid, libc::SIGKILL) };
    let exits = exits_within(&mut supervisor, Duration::from_secs(30));
    let left = segment.exists();
    let _ = std::fs::remove_file(&segment);
    assert_eq!(exits.len(), 1, "{exits:?}");
    assert_eq!(exits[0].1.status, "signal: 9 (SIGKILL)");
    assert!(
        !left,
        "the daemon left the killed process's {}",
        segment.display()
    );
}

/// A process whose session holds a member that exited and that its own parent, outside the
/// session, never reaps (a profiler's launcher that adopted the session's orphans) is reaped
/// and reported once it ended, and the NCCL files it stated are removed: the zombie, which
/// runs nothing, does not keep the session from ending.
#[test]
fn a_session_held_only_by_a_zombie_of_another_parent_ends_with_its_process() {
    let dir = tempfile::tempdir().unwrap();
    let mut supervisor = supervisor(dir.path());
    let outsider = dir.path().join("outsider");
    let segment = PathBuf::from(format!("/dev/shm/nccl-hlse-zombie-{}", std::process::id()));
    // The process states a file, and starts a shell that forks a member which exits half a
    // second later, and meanwhile leaves the session (`setsid`, the shell leading no group)
    // as a program that never waits: the member, which the shell could not reap before it
    // ended, stays a zombie of the session whose parent lives outside it.
    let command = format!(
        "printf 'x' > {segment}; echo {segment} > /proc/self/fd/${variable}; \
         sh -c 'sleep 0.5 & echo $$ > {outsider}; exec setsid sleep 60' & exec sleep 60",
        segment = segment.display(),
        variable = ::service::shm::VARIABLE,
        outsider = outsider.display(),
    );
    let engine = supervise(&mut supervisor, "/bin/sh", &["-c", &command], 7, 5);
    let parent = written_pid(&outsider);

    // The zombie: a member of the process's session, exited, whose parent is the outsider.
    let deadline = Instant::now() + Duration::from_secs(30);
    let zombie = loop {
        let found = std::fs::read_dir("/proc").unwrap().find_map(|entry| {
            let stat = std::fs::read_to_string(entry.ok()?.path().join("stat")).ok()?;
            let fields: Vec<&str> = stat.rsplit_once(") ")?.1.split(' ').collect();
            let held = fields.first() == Some(&"Z")
                && fields.get(1) == Some(&parent.to_string().as_str())
                && fields.get(3) == Some(&engine.to_string().as_str());
            held.then_some(())
        });
        if found.is_some() {
            break true;
        }
        if Instant::now() >= deadline {
            break false;
        }
        std::thread::sleep(Duration::from_millis(10));
    };

    supervisor.stop(Owner::Head, Asker::Updater, ("engine", Some(5)), 1);
    let exits = exits_within(&mut supervisor, Duration::from_secs(30));
    let left = segment.exists();
    // SAFETY: ends the outsider this test's process started, by the id it wrote; its zombie
    // child is reaped by whoever adopts it.
    unsafe { libc::kill(parent, libc::SIGKILL) };
    let _ = std::fs::remove_file(&segment);
    assert!(
        zombie,
        "no zombie of another parent held the process's session"
    );
    assert_eq!(exits.len(), 1, "the process was not reported: {exits:?}");
    assert!(!left, "the daemon left the process's {}", segment.display());
}

/// A stop of a launch this node does not supervise is replied to at once, naming no process
/// as exited.
#[test]
fn a_stop_of_no_process_here_names_none_exited() {
    let dir = tempfile::tempdir().unwrap();
    let mut supervisor = supervisor(dir.path());
    supervisor.stop(Owner::Head, Asker::Updater, ("engine", Some(9)), 3);
    let replies = supervisor.stopped();
    assert_eq!(replies.len(), 1);
    assert_eq!(
        replies[0].1.kind,
        Some(proto::process::reply::Kind::Stopped(
            proto::process::Stopped { exited: Vec::new() }
        ))
    );
}

/// A stop ends the engine's whole session: a process the engine started in a process group
/// of its own ends with it, and the engine is reported only once it did.
#[test]
fn a_stop_ends_every_process_of_the_engines_session() {
    let dir = tempfile::tempdir().unwrap();
    let mut supervisor = supervisor(dir.path());
    let marker = dir.path().join("job");
    // With job control on, the shell puts its background job in a process group of its own.
    let command = format!("set -m; sleep 120 & echo $! > {}; wait", marker.display());
    supervise(&mut supervisor, "/bin/sh", &["-c", &command], 7, 5);
    let job = written_pid(&marker);

    supervisor.stop(Owner::Head, Asker::Updater, ("engine", Some(5)), 1);
    let exits = exits_within(&mut supervisor, Duration::from_secs(30));
    assert_eq!(exits.len(), 1, "{exits:?}");
    let ran = runs(job);
    // SAFETY: ends what the test left by its process id, if anything.
    unsafe { libc::kill(job, libc::SIGKILL) };
    assert!(
        !ran,
        "the engine's job outlived the stop that reported the engine ended"
    );
}

/// Writes an executable shell script at `path` that records `tag` and `HLSE_SYSROOT` to `marker`
/// and exits cleanly.
fn marker_script(path: &std::path::Path, tag: &str, marker: &std::path::Path) {
    use std::os::unix::fs::PermissionsExt as _;

    let body = format!(
        "#!/bin/sh\nprintf '%s:%s' '{}' \"${{{}:-<unset>}}\" > '{}'\n",
        tag,
        builder::sysroot::VARIABLE,
        marker.display()
    );
    std::fs::write(path, body).unwrap();
    std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o755)).unwrap();
}

/// Builds a CPU-only `Spawn` whose `engine_config.executable` requests `build`.
fn build_spawn(generation: u64, build: &str) -> Spawn {
    let mut config = crate::config::engine_config(&crate::config::Config::default()).unwrap();
    config.executable = build.to_owned();
    config.parallel.engine_host = "n0".to_owned();
    config.parallel.worker_groups = vec![proto::config::WorkerGroupConfig {
        id: proto::config::WorkerGroupId("engine".to_owned()),
        role: proto::config::WorkerGroupRole::Model,
        copies: 1,
        ranks: vec![proto::config::WorkerRank {
            host: "n0".to_owned(),
            device: proto::config::RankDevice {
                kind: proto::config::DeviceKind::Cpu,
                index: None,
            },
        }],
        blocks: proto::config::WorkerGroupConfig::single_block(proto::config::DEFAULT_BLOCK, 1),
        queue_depth: 1,
        mem_fraction_static: None,
    }];
    let mut launch = proto::config::EngineArgs::new(config);
    launch.host = "n0".to_owned();
    launch.deployment = "deployment".to_owned();
    launch.engine = generation;
    launch.epoch = 1;
    Spawn {
        host: "n0".to_owned(),
        group: "engine".to_owned(),
        rank: 0,
        generation,
        inherit: Vec::new(),
        launch: serde_json::to_vec(&launch).unwrap(),
    }
}

/// After a cross-build daemon exec, restarting an adopted old-epoch replica whose launch names the
/// previous build must execute the retained previous image with its sysroot rather than the new
/// daemon's own executable, while a launch for this build runs this image and a launch for an
/// unheld build (or after commit clears the previous image) is refused cleanly.
#[test]
fn spawning_selects_the_matching_daemon_image_and_refuses_mismatched_builds() {
    let _ = shell();
    let dir = tempfile::tempdir().unwrap();
    let current_marker = dir.path().join("current.out");
    let previous_marker = dir.path().join("previous.out");
    let current_bin = dir.path().join("hlse-new");
    let previous_bin = dir.path().join("hlse-old");
    marker_script(&current_bin, "new", &current_marker);
    marker_script(&previous_bin, "old", &previous_marker);

    let gpus =
        crate::supervision::gpus::Gpus::open(&dir.path().join("gpus"), "deployment").unwrap();
    let supervisor = Supervisor::new("n0".to_owned(), gpus, current_bin.clone());
    let current_build = supervisor.build.clone();
    let old_build = "2.0.0+oldbuild00000000";
    let unknown_build = "2.0.0+otherbuild000000";

    // Checkpoint and restore with the previous executable and sysroot retained.
    let mut fds = ::service::FdTable::new();
    let snap = ::service::Checkpointable::checkpoint(supervisor, &mut fds).unwrap();
    let previous = PreviousImage {
        build: Some(old_build.to_owned()),
        image: OwnedFd::from(image(previous_bin.to_str().unwrap())),
        sysroot: Some(builder::sysroot::Named::Path(PathBuf::from(
            "/srv/old-sysroot",
        ))),
    };
    let mut supervisor =
        <Supervisor as ::service::Checkpointable>::restore(snap, &mut fds, &"n0".to_owned())
            .unwrap()
            .with_previous(Some(previous));
    supervisor.image = current_bin.clone();

    // 1. Old-epoch launch runs the previous image with the previous sysroot.
    assert!(matches!(
        supervisor.spawn_or_defer(Owner::Head, Asker::Updater, 10, &build_spawn(10, old_build)),
        Ok(SpawnOutcome::Spawned(_))
    ));
    assert_eq!(
        exits_within(&mut supervisor, Duration::from_secs(30)).len(),
        1
    );
    assert_eq!(
        std::fs::read_to_string(&previous_marker).unwrap(),
        "old:/srv/old-sysroot"
    );
    assert!(
        !current_marker.exists(),
        "old-build launch must not execute the new daemon image"
    );

    // 2. Current-build launch runs the new daemon image.
    assert!(matches!(
        supervisor.spawn_or_defer(
            Owner::Head,
            Asker::Updater,
            11,
            &build_spawn(11, &current_build),
        ),
        Ok(SpawnOutcome::Spawned(_))
    ));
    assert_eq!(
        exits_within(&mut supervisor, Duration::from_secs(30)).len(),
        1
    );
    assert!(
        std::fs::read_to_string(&current_marker)
            .unwrap()
            .starts_with("new:")
    );

    // 3. Unknown build is refused rather than executing either image.
    let refused = supervisor
        .spawn_or_defer(
            Owner::Head,
            Asker::Updater,
            12,
            &build_spawn(12, unknown_build),
        )
        .expect_err("unknown build must be refused");
    assert!(refused.contains(unknown_build), "{refused}");

    // 4. Once commit clears the previous image, old-build launches are refused too.
    supervisor.clear_previous();
    let after_clear = supervisor
        .spawn_or_defer(Owner::Head, Asker::Updater, 13, &build_spawn(13, old_build))
        .expect_err("old build must be refused once previous image is cleared");
    assert!(after_clear.contains(old_build), "{after_clear}");

    // 5. A pre-fix handoff without a build tag still routes non-current launches to the retained
    //    previous image and honors Named::Unset.
    let _ = std::fs::remove_file(&previous_marker);
    supervisor.previous = Some(PreviousImage {
        build: None,
        image: OwnedFd::from(image(previous_bin.to_str().unwrap())),
        sysroot: Some(builder::sysroot::Named::Unset),
    });
    assert!(matches!(
        supervisor.spawn_or_defer(Owner::Head, Asker::Updater, 14, &build_spawn(14, old_build)),
        Ok(SpawnOutcome::Spawned(_))
    ));
    assert_eq!(
        exits_within(&mut supervisor, Duration::from_secs(30)).len(),
        1
    );
    assert_eq!(
        std::fs::read_to_string(&previous_marker).unwrap(),
        "old:<unset>"
    );
}

/// Inserts a live `/bin/sleep 60` process as a resident host with an attached in-process
/// `--host-control` `UnixStream` peer end so unit tests can drive `FromHost`/`ToHost` frames
/// deterministically without timing dependence.
fn supervise_resident_host(
    supervisor: &mut Supervisor,
    phase: HostPhase,
    generation: u64,
    gpus: BTreeSet<u32>,
) -> (u32, ::service::Connection) {
    let mut command = Command::new("/bin/sleep");
    command.args(["60"]).session();
    let shared = ::service::shm::create().unwrap();
    ::service::shm::inherit(&mut command, &shared);
    let records = Records {
        reason: Some(::service::exit_reason::create().unwrap()),
        shared: Some(shared),
    };
    let child = Child::spawn(shell(), image("/bin/sleep").as_fd(), command, records).unwrap();
    let pid = child.id();
    let (daemon_end, host_end) = UnixStream::pair().unwrap();
    let daemon_conn = ::service::Connection::new(daemon_end).unwrap();
    let host_conn = ::service::Connection::new(host_end).unwrap();
    let host_id = supervisor.next_host;
    supervisor.next_host += 1;
    let mut slots = HashMap::new();
    slots.insert(
        Key {
            owner: Owner::Head,
            asker: Asker::Updater,
            group: "engine".to_owned(),
            rank: 0,
            generation,
        },
        HostedSlot { gpus },
    );
    supervisor.hosts.insert(
        host_id,
        HostProcess {
            id: host_id,
            build: supervisor.build.clone(),
            child,
            channel: Some(daemon_conn),
            phase,
            slots,
            ending_slots: Vec::new(),
            spawning_slots: HashMap::new(),
        },
    );
    (pid, host_conn)
}

/// Checkpointing and restoring a `Supervisor` with a `HostPhase::Ready` resident host preserves
/// its `--host-control` channel in `FdTable`, reports every hosted slot's PID in the snapshot, and
/// continues multiplexing subsequent same-build spawns into the adopted OS process after restore.
#[test]
fn resident_host_checkpoint_and_restore_preserves_channel_and_continues_multiplexing() {
    use std::io::Read as _;

    let _ = shell();
    let dir = tempfile::tempdir().unwrap();
    let mut supervisor = supervisor(dir.path());
    let build = supervisor.build.clone();
    let (pid, mut host_peer) =
        supervise_resident_host(&mut supervisor, HostPhase::Ready, 1, BTreeSet::new());
    assert!(supervisor.can_checkpoint());

    let mut fds = ::service::FdTable::new();
    let snap = ::service::Checkpointable::checkpoint(supervisor, &mut fds).unwrap();
    assert_eq!(snap.pid("engine", 0, 1), Some(pid));

    let mut restored =
        <Supervisor as ::service::Checkpointable>::restore(snap, &mut fds, &"n0".to_owned())
            .unwrap();
    assert_eq!(restored.pid_of("engine", 0, 1), Some(pid));

    // A same-build spawn after restore multiplexes onto the adopted resident host over the
    // preserved `--host-control` socketpair.
    let outcome = restored
        .spawn_or_defer(Owner::Head, Asker::Updater, 42, &build_spawn(2, &build))
        .unwrap();
    assert_eq!(outcome, SpawnOutcome::Pending);
    assert!(
        !restored.can_checkpoint(),
        "checkpointing must wait while SpawnEpoch is in flight"
    );

    let (frame, mut received_fds) = host_peer.recv_next_with::<ToHost>().unwrap();
    let Some(to_host::Kind::SpawnEpoch(req)) = frame.kind else {
        panic!("expected SpawnEpoch over restored --host-control channel, got {frame:?}");
    };
    assert_eq!(req.engine, 2);
    assert_eq!(received_fds.len(), 1);
    let mut json = String::new();
    std::fs::File::from(received_fds.remove(0))
        .read_to_string(&mut json)
        .unwrap();
    let decoded: proto::config::EngineArgs = serde_json::from_str(&json).unwrap();
    assert_eq!(decoded.engine, 2);

    host_peer
        .deliver(&FromHost {
            kind: Some(from_host::Kind::EpochSpawned(process::EpochSpawned {
                request_id: req.request_id,
                engine: 2,
                error: String::new(),
            })),
        })
        .unwrap();

    assert!(restored.exits().is_empty());
    let replies = restored.spawned();
    assert_eq!(replies.len(), 1);
    assert_eq!(replies[0].0, Asker::Updater);
    assert_eq!(replies[0].1.id, 42);
    assert_eq!(
        replies[0].1.kind,
        Some(reply::Kind::Spawned(Spawned { pid }))
    );
    assert_eq!(restored.pid_of("engine", 0, 2), Some(pid));
    assert!(restored.can_checkpoint());
}

/// Stopping a queued `DeferredSpawn` while a newly started same-build host is still in
/// `HostPhase::Starting` cancels it immediately with an error reply and prevents it from ever
/// dispatching `SpawnEpoch` once `HostHello` arrives.
#[test]
fn stopping_a_deferred_spawn_cancels_it_without_starting_a_process() {
    let _ = shell();
    let dir = tempfile::tempdir().unwrap();
    let mut supervisor = supervisor(dir.path());
    let build = supervisor.build.clone();
    let (_pid, mut host_peer) = supervise_resident_host(
        &mut supervisor,
        HostPhase::Starting {
            started_at: Instant::now(),
        },
        1,
        BTreeSet::new(),
    );

    let outcome = supervisor
        .spawn_or_defer(Owner::Head, Asker::Updater, 77, &build_spawn(2, &build))
        .unwrap();
    assert_eq!(outcome, SpawnOutcome::Pending);
    assert!(!supervisor.can_checkpoint());

    supervisor.stop(Owner::Head, Asker::Updater, ("engine", Some(2)), 78);
    let replies = supervisor.spawned();
    assert_eq!(replies.len(), 1);
    assert_eq!(replies[0].1.id, 77);
    assert!(
        replies[0].1.error.contains("cancelled by stop"),
        "{:?}",
        replies[0].1
    );
    let stopped = supervisor.stopped();
    assert_eq!(stopped.len(), 1);
    assert_eq!(stopped[0].1.id, 78);

    // HostHello now arrives: no SpawnEpoch may be dispatched for the cancelled slot 2.
    host_peer
        .deliver(&FromHost {
            kind: Some(from_host::Kind::Hello(process::HostHello {
                oldest: proto::ENGINE_INTERFACE.oldest(),
                newest: proto::ENGINE_INTERFACE.newest(),
                build,
                initial_engine: 1,
            })),
        })
        .unwrap();
    assert!(supervisor.exits().is_empty());
    assert!(host_peer.try_recv::<ToHost>().unwrap().is_none());
    assert!(supervisor.can_checkpoint());
}

/// While a current-build `HostPhase::Ready` resident host is running, a launch naming the
/// retained previous build must still execute the previous image as a separate standalone OS
/// process and never multiplex into the current-build resident host.
#[test]
fn cross_build_launch_runs_standalone_while_same_build_resident_host_is_ready() {
    let _ = shell();
    let dir = tempfile::tempdir().unwrap();
    let previous_marker = dir.path().join("previous.out");
    let previous_bin = dir.path().join("hlse-old");
    marker_script(&previous_bin, "old", &previous_marker);

    let mut supervisor = supervisor(dir.path());
    let old_build = "2.0.0+oldbuild00000000";
    supervisor.previous = Some(PreviousImage {
        build: Some(old_build.to_owned()),
        image: OwnedFd::from(image(previous_bin.to_str().unwrap())),
        sysroot: Some(builder::sysroot::Named::Path(PathBuf::from(
            "/srv/old-sysroot",
        ))),
    });
    let (resident_pid, mut host_peer) =
        supervise_resident_host(&mut supervisor, HostPhase::Ready, 1, BTreeSet::new());

    let outcome = supervisor
        .spawn_or_defer(Owner::Head, Asker::Updater, 91, &build_spawn(2, old_build))
        .unwrap();
    let SpawnOutcome::Spawned(old_pid) = outcome else {
        panic!("expected cross-build launch to spawn standalone immediately, got {outcome:?}");
    };
    assert_ne!(old_pid, resident_pid);
    assert!(
        host_peer.try_recv::<ToHost>().unwrap().is_none(),
        "cross-build launch must not send SpawnEpoch to the current-build resident host"
    );

    let exits = exits_within(&mut supervisor, Duration::from_secs(30));
    assert_eq!(exits.len(), 1);
    assert_eq!(exits[0].1.generation, 2);
    assert_eq!(
        std::fs::read_to_string(&previous_marker).unwrap(),
        "old:/srv/old-sysroot"
    );
}

/// When a shared resident host hosting multiple GPU slots reports `EpochExited { sticky_fault:
/// true }` and exits, `Supervisor` fans out `Exit` reports for every hosted slot carrying the
/// sticky fault reason and releases every GPU held by that dead host only once the OS process is
/// reaped.
#[test]
fn shared_host_sticky_fault_fans_out_exits_and_releases_all_gpus() {
    let _ = shell();
    let dir = tempfile::tempdir().unwrap();
    let mut supervisor = supervisor(dir.path());
    let mut other =
        crate::supervision::gpus::Gpus::open(&dir.path().join("gpus"), "other").unwrap();
    supervisor.gpus.claim(&[0, 1]).unwrap();

    let (pid, mut host_peer) =
        supervise_resident_host(&mut supervisor, HostPhase::Ready, 1, BTreeSet::from([0]));
    // Attach a second active slot (generation 2, GPU 1) inside the same resident host.
    let host_id = *supervisor.hosts.keys().next().unwrap();
    supervisor.hosts.get_mut(&host_id).unwrap().slots.insert(
        Key {
            owner: Owner::Head,
            asker: Asker::Connection(9),
            group: "replica-b".to_owned(),
            rank: 0,
            generation: 2,
        },
        HostedSlot {
            gpus: BTreeSet::from([1]),
        },
    );
    assert!(matches!(
        other.claim(&[0]),
        Err(crate::supervision::gpus::Refusal::Held(_))
    ));
    assert!(matches!(
        other.claim(&[1]),
        Err(crate::supervision::gpus::Refusal::Held(_))
    ));

    // Slot 1 reports a sticky CUDA fault; GPUs stay held until the OS process actually dies.
    host_peer
        .deliver(&FromHost {
            kind: Some(from_host::Kind::EpochExited(process::EpochExited {
                engine: 1,
                code: 1,
                reason: "CUDA_ERROR_ILLEGAL_ADDRESS on device 0".to_owned(),
                sticky_fault: true,
            })),
        })
        .unwrap();
    assert!(
        supervisor.exits().is_empty(),
        "exits must not settle before the sticky-faulted OS host process exits and releases GPUs"
    );
    assert!(matches!(
        other.claim(&[0]),
        Err(crate::supervision::gpus::Refusal::Held(_))
    ));

    // The host aborts immediately as `EngineHost` does after sending `sticky_fault: true`.
    // SAFETY: terminates the `/bin/sleep` child this test started.
    unsafe { libc::kill(pid.cast_signed(), libc::SIGKILL) };

    let mut collected = Vec::new();
    let deadline = Instant::now() + Duration::from_secs(30);
    while collected.len() < 2 && Instant::now() < deadline {
        collected.extend(exits_within(&mut supervisor, Duration::from_secs(5)));
    }
    assert_eq!(collected.len(), 2, "{collected:?}");
    let mut gens: Vec<u64> = collected.iter().map(|(_, exit)| exit.generation).collect();
    gens.sort_unstable();
    assert_eq!(gens, vec![1, 2]);
    for (_, exit) in &collected {
        assert!(
            crate::leader::wal::is_hard_gpu_fault(&exit.reason),
            "every slot on the sticky-faulted host must surface the hard GPU fault reason: {exit:?}"
        );
    }

    // Both GPUs are now free for a fresh deployment or relaunch.
    other.claim(&[0, 1]).unwrap();
    assert!(supervisor.gpus.held().is_empty());
    assert!(reaped(pid));
}

/// A real multi-GPU `hlse engine` opens `CudaRuntime` (retaining primary contexts and enabling
/// P2P across GPUs) for several seconds before delivering `HostHello`. `Supervisor` must keep the
/// `--host-control` channel open across that startup window and transition cleanly to
/// `HostPhase::Ready` once `HostHello` arrives.
#[test]
fn host_hello_arriving_after_cuda_init_delay_transitions_to_ready() {
    let _ = shell();
    let dir = tempfile::tempdir().unwrap();
    let mut supervisor = supervisor(dir.path());
    let build = supervisor.build.clone();
    let started_at = Instant::now()
        .checked_sub(Duration::from_secs(5))
        .unwrap_or_else(Instant::now);
    let (pid, mut host_peer) = supervise_resident_host(
        &mut supervisor,
        HostPhase::Starting { started_at },
        1,
        BTreeSet::new(),
    );

    // Polling after 5 seconds of startup must NOT expire `HOST_HELLO_GRACE` or close the channel.
    assert!(supervisor.exits().is_empty());
    let host_id = *supervisor.hosts.keys().next().unwrap();
    assert!(matches!(
        supervisor.hosts[&host_id].phase,
        HostPhase::Starting { .. }
    ));
    assert!(supervisor.hosts[&host_id].channel.is_some());

    // Delivering `HostHello` after that startup delay transitions the host to `HostPhase::Ready`
    // and multiplexes the next same-build spawn into the same OS PID.
    host_peer
        .deliver(&FromHost {
            kind: Some(from_host::Kind::Hello(process::HostHello {
                oldest: proto::ENGINE_INTERFACE.oldest(),
                newest: proto::ENGINE_INTERFACE.newest(),
                build: build.clone(),
                initial_engine: 1,
            })),
        })
        .unwrap();
    assert!(supervisor.exits().is_empty());
    assert_eq!(supervisor.hosts[&host_id].phase, HostPhase::Ready);

    let outcome = supervisor
        .spawn_or_defer(Owner::Head, Asker::Updater, 55, &build_spawn(2, &build))
        .unwrap();
    assert_eq!(outcome, SpawnOutcome::Pending);
    let (frame, _) = host_peer.recv_next_with::<ToHost>().unwrap();
    let Some(to_host::Kind::SpawnEpoch(req)) = frame.kind else {
        panic!("expected SpawnEpoch on ready host, got {frame:?}");
    };
    host_peer
        .deliver(&FromHost {
            kind: Some(from_host::Kind::EpochSpawned(process::EpochSpawned {
                request_id: req.request_id,
                engine: 2,
                error: String::new(),
            })),
        })
        .unwrap();
    assert!(supervisor.exits().is_empty());
    assert_eq!(supervisor.pid_of("engine", 0, 2), Some(pid));
}
