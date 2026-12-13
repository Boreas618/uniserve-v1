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
    let spawned = shell().spawn(image("/bin/sh").as_fd(), command).unwrap();
    let pid = spawned.id();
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
    let gpus = crate::supervision::gpus::Gpus::open(
        &dir.join("gpus"),
        "deployment",
        crate::supervision::gpus::Devices::All,
    )
    .unwrap();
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
    let process_id = supervisor.next_process;
    supervisor.next_process += 1;
    supervisor.processes.insert(
        process_id,
        Process {
            id: process_id,
            build: String::new(),
            shared: false,
            counters: Some(true),
            child,
            control: None,
            ready: false,
            draining: None,
            epochs: vec![Epoch {
                key: Key {
                    owner: storage::Claimant::Head,
                    asker: Requester::Connection(connection),
                    group: "engine".to_owned(),
                    rank: 0,
                    generation,
                },
                epoch: generation,
                gpus: BTreeSet::new(),
                state: EpochState::Running,
            }],
        },
    );
    pid
}

/// The exits `supervisor` reports within `within`, driven by `poll_fds()` + `next_look()`.
fn exits_within(supervisor: &mut Supervisor, within: Duration) -> Vec<(ExitTargets, Exit)> {
    let deadline = Instant::now() + within;
    loop {
        let exits: Vec<(ExitTargets, Exit)> = supervisor
            .exits()
            .into_iter()
            .map(|(targets, reaped)| (targets, reaped.into_exit()))
            .collect();
        if !exits.is_empty() || Instant::now() >= deadline {
            return exits;
        }
        let remaining = deadline.saturating_duration_since(Instant::now());
        let wait = supervisor
            .next_look()
            .map_or(remaining, |next| next.min(remaining));
        let mut fds = supervisor.poll_fds();
        let _ = ::service::wait_ready(&mut fds, Some(wait));
    }
}

/// Waits until process `pid` exited (its pidfd turns readable), without reaping it.
fn await_exit(pid: u32) {
    let pidfd = pidfd_open(pid).unwrap();
    let ready = ::service::poll_readable(pidfd.as_fd(), Some(Duration::from_secs(30))).unwrap();
    assert!(ready, "the process did not exit");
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
    let mut other = crate::supervision::gpus::Gpus::open(
        &dir.path().join("gpus"),
        "other",
        crate::supervision::gpus::Devices::All,
    )
    .unwrap();
    // Epoch 1's engine runs on GPU 0, epoch 2's on GPU 1, each rank 0 of its epoch.
    for (epoch, gpu) in [(1, 0), (2, 1)] {
        supervisor.gpus.claim(&[gpu]).unwrap();
        let scope = hlse_core::updater::WorkerId {
            group: "engine".to_owned(),
            rank: 0,
        };
        supervisor.gpus.place(epoch, [(scope, gpu)]);
        supervisor.storage_claimed(
            storage::Claimant::Engine(epoch),
            &storage_claim(epoch, &[0], &[]),
        );
        supervise(&mut supervisor, "/bin/sleep", &["60"], 7, epoch);
        for process in supervisor.processes.values_mut() {
            for hosted in &mut process.epochs {
                if hosted.key.generation == epoch {
                    hosted.gpus = BTreeSet::from([gpu]);
                }
            }
        }
    }

    // Epoch 1 is retired while its process runs: its GPU stays the deployment's until the
    // process was reaped.
    supervisor.storage_claimed(storage::Claimant::Head, &storage_claim(2, &[0], &[1]));
    assert!(matches!(
        other.claim(&[0]),
        Err(crate::supervision::gpus::ClaimError::Held(_))
    ));
    supervisor.stop(
        storage::Claimant::Head,
        Requester::Updater,
        ("engine", Some(1)),
        11,
    );
    assert_eq!(
        exits_within(&mut supervisor, Duration::from_secs(30)).len(),
        1
    );
    other.claim(&[0]).unwrap();

    // Epoch 2's process ends while its storage is retained: its GPU stays the deployment's
    // until a claim retires the epoch.
    supervisor.stop(
        storage::Claimant::Head,
        Requester::Updater,
        ("engine", Some(2)),
        12,
    );
    assert_eq!(
        exits_within(&mut supervisor, Duration::from_secs(30)).len(),
        1
    );
    assert!(matches!(
        other.claim(&[1]),
        Err(crate::supervision::gpus::ClaimError::Held(_))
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
    let (targets, exit) = &exits[0];
    assert_eq!(*targets, ExitTargets::for_launch(Requester::Connection(7)));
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
    supervisor.stop(
        storage::Claimant::Head,
        Requester::Updater,
        ("engine", Some(5)),
        11,
    );
    assert!(began.elapsed() < Duration::from_secs(1), "the stop blocked");
    assert!(supervisor.exits().is_empty());
    assert!(
        supervisor.stopped().is_empty(),
        "no reply while the process runs"
    );
    let next_look = supervisor
        .next_look()
        .expect("stop sets exact grace/stop deadline");
    assert!(
        next_look <= TERMINATE_GRACE && next_look > Duration::from_secs(1),
        "next_look should return exact remaining TERMINATE_GRACE, not a 50ms poll: {next_look:?}"
    );

    let exits = exits_within(&mut supervisor, TERMINATE_GRACE + Duration::from_secs(20));
    assert!(
        began.elapsed() >= TERMINATE_GRACE,
        "SIGKILL waited for the grace"
    );
    assert_eq!(exits.len(), 1, "{exits:?}");
    assert_eq!(
        exits[0].0,
        ExitTargets::for_stop(Requester::Connection(7), Requester::Updater),
        "the exit notifies both the launch's requester and the stop's requester"
    );
    assert_eq!(
        exits[0].1.retire_reason(),
        RetireReason::Stopped,
        "an explicit stop of a non-shared process retires as Stopped, not ControlChannelBroken"
    );
    let replies = supervisor.stopped();
    assert_eq!(replies.len(), 1);
    let (asker, reply) = &replies[0];
    assert_eq!(
        (*asker, reply.id, reply.error.as_str()),
        (Requester::Updater, 11, "")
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

    let _ = ::service::signal_process(u32::try_from(pid).unwrap(), libc::SIGKILL);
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

    supervisor.stop(
        storage::Claimant::Head,
        Requester::Updater,
        ("engine", Some(5)),
        1,
    );
    let exits = exits_within(&mut supervisor, Duration::from_secs(30));
    let left = segment.exists();
    let _ = ::service::signal_process(u32::try_from(parent).unwrap(), libc::SIGKILL);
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
    supervisor.stop(
        storage::Claimant::Head,
        Requester::Updater,
        ("engine", Some(9)),
        3,
    );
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

    supervisor.stop(
        storage::Claimant::Head,
        Requester::Updater,
        ("engine", Some(5)),
        1,
    );
    let exits = exits_within(&mut supervisor, Duration::from_secs(30));
    assert_eq!(exits.len(), 1, "{exits:?}");
    let ran = runs(job);
    let _ = ::service::signal_process(u32::try_from(job).unwrap(), libc::SIGKILL);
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
    let mut config = crate::config::engine_config(&crate::test_support::default_config()).unwrap();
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

    let gpus = crate::supervision::gpus::Gpus::open(
        &dir.path().join("gpus"),
        "deployment",
        crate::supervision::gpus::Devices::All,
    )
    .unwrap();
    let supervisor = Supervisor::new("n0".to_owned(), gpus, current_bin.clone());
    let current_build = supervisor.build.clone();
    let old_build = "2.0.0+oldbuild00000000";
    let unknown_build = "2.0.0+otherbuild000000";

    // Checkpoint and restore with the previous executable and sysroot retained.
    let mut fds = ::service::FdTable::new();
    let snap = ::service::Checkpointable::checkpoint(supervisor, &mut fds).unwrap();
    let previous = PreviousImage {
        build: old_build.to_owned(),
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
        supervisor.spawn_or_defer(
            storage::Claimant::Head,
            Requester::Updater,
            10,
            &build_spawn(10, old_build),
        ),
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
            storage::Claimant::Head,
            Requester::Updater,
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
            storage::Claimant::Head,
            Requester::Updater,
            12,
            &build_spawn(12, unknown_build),
        )
        .expect_err("unknown build must be refused");
    assert!(refused.contains(unknown_build), "{refused}");

    // 4. Once commit clears the previous image, old-build launches are refused too.
    supervisor.clear_previous();
    let after_clear = supervisor
        .spawn_or_defer(
            storage::Claimant::Head,
            Requester::Updater,
            13,
            &build_spawn(13, old_build),
        )
        .expect_err("old build must be refused once previous image is cleared");
    assert!(after_clear.contains(old_build), "{after_clear}");

    // 5. Retained previous image with `Named::Unset` clears sysroot while still matching build.
    let _ = std::fs::remove_file(&previous_marker);
    supervisor.previous = Some(PreviousImage {
        build: old_build.to_owned(),
        image: OwnedFd::from(image(previous_bin.to_str().unwrap())),
        sysroot: Some(builder::sysroot::Named::Unset),
    });
    assert!(matches!(
        supervisor.spawn_or_defer(
            storage::Claimant::Head,
            Requester::Updater,
            14,
            &build_spawn(14, old_build),
        ),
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

/// Inserts a live process as a shared process with an attached in-process `--host-control`
/// `UnixStream` peer end so unit tests can drive `FromHost`/`ToHost` frames deterministically
/// without timing dependence.
fn supervise_shared_process_with(
    supervisor: &mut Supervisor,
    program: &str,
    arguments: &[&str],
    ready: bool,
    generation: u64,
    gpus: BTreeSet<u32>,
) -> (u32, ::service::Connection) {
    let mut command = Command::new(program);
    command.args(arguments).session();
    let shared = ::service::shm::create().unwrap();
    ::service::shm::inherit(&mut command, &shared);
    let records = Records {
        reason: Some(::service::exit_reason::create().unwrap()),
        shared: Some(shared),
    };
    let child = Child::spawn(shell(), image(program).as_fd(), command, records).unwrap();
    let pid = child.id();
    let (daemon_end, host_end) = UnixStream::pair().unwrap();
    let daemon_conn = ::service::Connection::new(daemon_end).unwrap();
    let host_conn = ::service::Connection::new(host_end).unwrap();
    let process_id = supervisor.next_process;
    supervisor.next_process += 1;
    supervisor.processes.insert(
        process_id,
        Process {
            id: process_id,
            build: supervisor.build.clone(),
            shared: true,
            counters: Some(true),
            child,
            control: Some(daemon_conn),
            ready,
            draining: None,
            epochs: vec![Epoch {
                key: Key {
                    owner: storage::Claimant::Head,
                    asker: Requester::Updater,
                    group: "engine".to_owned(),
                    rank: 0,
                    generation,
                },
                epoch: generation,
                gpus,
                state: EpochState::Running,
            }],
        },
    );
    (pid, host_conn)
}

/// Inserts a live `/bin/sleep 60` process as a shared process with an attached `--host-control`
/// peer end.
fn supervise_shared_process(
    supervisor: &mut Supervisor,
    ready: bool,
    generation: u64,
    gpus: BTreeSet<u32>,
) -> (u32, ::service::Connection) {
    supervise_shared_process_with(supervisor, "/bin/sleep", &["60"], ready, generation, gpus)
}

/// Inserts a shared process that ignores `SIGTERM` (and waits until its `trap` is active) so
/// tests checking live-process invariants across `SIGTERM` never race kernel signal delivery.
fn supervise_shared_process_ignoring_sigterm(
    supervisor: &mut Supervisor,
    dir: &std::path::Path,
    ready: bool,
    generation: u64,
    gpus: BTreeSet<u32>,
) -> (u32, ::service::Connection) {
    let marker = dir.join(format!("trapped-{generation}"));
    let script = format!(
        "trap '' TERM; echo $$ > {}; exec sleep 60",
        marker.display()
    );
    let (pid, host_conn) = supervise_shared_process_with(
        supervisor,
        "/bin/sh",
        &["-c", &script],
        ready,
        generation,
        gpus,
    );
    written_pid(&marker);
    (pid, host_conn)
}

/// Checkpointing and restoring a `Supervisor` with a ready shared process preserves its
/// `--host-control` channel in `FdTable`, reports every hosted epoch's PID in the snapshot, and
/// continues multiplexing subsequent same-build spawns into the adopted OS process after restore.
#[test]
fn shared_process_checkpoint_and_restore_preserves_channel_and_continues_multiplexing() {
    use std::io::Read as _;

    let _ = shell();
    let dir = tempfile::tempdir().unwrap();
    let mut supervisor = supervisor(dir.path());
    let build = supervisor.build.clone();
    let (pid, mut host_peer) = supervise_shared_process(&mut supervisor, true, 1, BTreeSet::new());
    assert!(supervisor.can_checkpoint());
    assert_eq!(supervisor.next_look(), None);

    let mut fds = ::service::FdTable::new();
    let snap = ::service::Checkpointable::checkpoint(supervisor, &mut fds).unwrap();
    assert_eq!(snap.pid("engine", 0, 1), Some(pid));

    let mut restored =
        <Supervisor as ::service::Checkpointable>::restore(snap, &mut fds, &"n0".to_owned())
            .unwrap();
    assert_eq!(restored.pid_of("engine", 0, 1), Some(pid));

    // A same-build spawn after restore multiplexes onto the adopted shared process over the
    // preserved `--host-control` socketpair.
    let outcome = restored
        .spawn_or_defer(
            storage::Claimant::Head,
            Requester::Updater,
            42,
            &build_spawn(2, &build),
        )
        .unwrap();
    assert_eq!(outcome, SpawnOutcome::Pending);
    assert!(
        !restored.can_checkpoint(),
        "checkpointing must wait while SpawnEpoch is in flight"
    );
    assert_eq!(
        restored.next_look(),
        None,
        "event-driven SpawnEpoch must not wake on a fixed poll timer"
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
            kind: Some(from_host::Kind::EpochSpawned(
                proto::process::EpochSpawned {
                    request_id: req.request_id,
                    engine: 2,
                    error: String::new(),
                },
            )),
        })
        .unwrap();

    assert!(restored.exits().is_empty());
    let replies = restored.spawned();
    assert_eq!(replies.len(), 1);
    assert_eq!(replies[0].0, Requester::Updater);
    assert_eq!(replies[0].1.id, 42);
    assert_eq!(
        replies[0].1.kind,
        Some(reply::Kind::Spawned(Spawned { pid }))
    );
    assert_eq!(restored.pid_of("engine", 0, 2), Some(pid));
    assert!(restored.can_checkpoint());
}

/// Stopping a queued spawn while a newly started same-build shared process is still awaiting
/// `HostHello` cancels it immediately with an error reply and prevents it from ever dispatching
/// `SpawnEpoch` once `HostHello` arrives.
#[test]
fn stopping_a_queued_spawn_cancels_it_without_starting_a_process() {
    let _ = shell();
    let dir = tempfile::tempdir().unwrap();
    let mut supervisor = supervisor(dir.path());
    let build = supervisor.build.clone();
    let (_pid, mut host_peer) =
        supervise_shared_process(&mut supervisor, false, 1, BTreeSet::new());

    let outcome = supervisor
        .spawn_or_defer(
            storage::Claimant::Head,
            Requester::Updater,
            77,
            &build_spawn(2, &build),
        )
        .unwrap();
    assert_eq!(outcome, SpawnOutcome::Pending);
    assert!(!supervisor.can_checkpoint());
    assert_eq!(supervisor.next_look(), None);

    supervisor.stop(
        storage::Claimant::Head,
        Requester::Updater,
        ("engine", Some(2)),
        78,
    );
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

    // HostHello now arrives: no SpawnEpoch may be dispatched for the cancelled epoch 2.
    host_peer
        .deliver(&FromHost {
            kind: Some(from_host::Kind::Hello(proto::process::HostHello {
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

/// While a current-build ready shared process is running, a launch naming the retained previous
/// build must still execute the previous image as a separate isolated OS process (`shared = false`)
/// and never multiplex into the current-build shared process.
#[test]
fn cross_build_launch_runs_isolated_while_same_build_shared_process_is_ready() {
    let _ = shell();
    let dir = tempfile::tempdir().unwrap();
    let previous_marker = dir.path().join("previous.out");
    let previous_bin = dir.path().join("hlse-old");
    marker_script(&previous_bin, "old", &previous_marker);

    let mut supervisor = supervisor(dir.path());
    let old_build = "2.0.0+oldbuild00000000";
    supervisor.previous = Some(PreviousImage {
        build: old_build.to_owned(),
        image: OwnedFd::from(image(previous_bin.to_str().unwrap())),
        sysroot: Some(builder::sysroot::Named::Path(PathBuf::from(
            "/srv/old-sysroot",
        ))),
    });
    let (resident_pid, mut host_peer) =
        supervise_shared_process(&mut supervisor, true, 1, BTreeSet::new());

    let outcome = supervisor
        .spawn_or_defer(
            storage::Claimant::Head,
            Requester::Updater,
            91,
            &build_spawn(2, old_build),
        )
        .unwrap();
    let SpawnOutcome::Spawned(old_pid) = outcome else {
        panic!("expected cross-build launch to spawn isolated immediately, got {outcome:?}");
    };
    assert_ne!(old_pid, resident_pid);
    assert!(
        host_peer.try_recv::<ToHost>().unwrap().is_none(),
        "cross-build launch must not send SpawnEpoch to the current-build shared process"
    );

    let exits = exits_within(&mut supervisor, Duration::from_secs(30));
    assert_eq!(exits.len(), 1);
    assert_eq!(exits[0].1.generation, 2);
    assert_eq!(
        std::fs::read_to_string(&previous_marker).unwrap(),
        "old:/srv/old-sysroot"
    );
}

/// Standby failover launches (same non-zero epoch as their predecessor) always start in an
/// isolated OS process (`shared = false`) even while a same-build shared process is ready.
#[test]
fn standby_launch_runs_isolated_while_same_build_shared_process_is_ready() {
    let _ = shell();
    let dir = tempfile::tempdir().unwrap();
    let current_marker = dir.path().join("standby.out");
    let current_bin = dir.path().join("hlse-standby");
    marker_script(&current_bin, "standby", &current_marker);

    let gpus = crate::supervision::gpus::Gpus::open(
        &dir.path().join("gpus"),
        "deployment",
        crate::supervision::gpus::Devices::All,
    )
    .unwrap();
    let mut supervisor = Supervisor::new("n0".to_owned(), gpus, current_bin);
    let build = supervisor.build.clone();
    let (shared_pid, mut host_peer) =
        supervise_shared_process(&mut supervisor, true, 1, BTreeSet::new());

    let mut standby_spawn = build_spawn(2, &build);
    let mut launch: proto::config::EngineArgs =
        serde_json::from_slice(&standby_spawn.launch).unwrap();
    launch.predecessor = Some(proto::request::wire::Predecessor {
        epoch: launch.epoch,
        ..Default::default()
    });
    standby_spawn.launch = serde_json::to_vec(&launch).unwrap();

    let outcome = supervisor
        .spawn_or_defer(
            storage::Claimant::Head,
            Requester::Updater,
            92,
            &standby_spawn,
        )
        .unwrap();
    let SpawnOutcome::Spawned(standby_pid) = outcome else {
        panic!("standby launch must start in an isolated OS process, got {outcome:?}");
    };
    assert_ne!(standby_pid, shared_pid);
    assert!(
        host_peer.try_recv::<ToHost>().unwrap().is_none(),
        "standby launch must never multiplex onto a shared process"
    );
    let standby_proc = supervisor
        .processes
        .values()
        .find(|p| p.child.id() == standby_pid)
        .unwrap();
    assert!(!standby_proc.shared);
    assert!(standby_proc.control.is_none());

    let exits = exits_within(&mut supervisor, Duration::from_secs(30));
    assert_eq!(exits.len(), 1);
    assert_eq!(exits[0].1.generation, 2);
}

/// CUPTI is subscribed or kept unloaded once per OS process as its first epoch starts, so a
/// same-build launch whose `profiling_config.counters` differs from a ready shared process's
/// starts a shared OS process of its own instead of multiplexing into the one that cannot give
/// it its counters.
#[test]
fn launch_of_other_counters_starts_its_own_shared_process() {
    let _ = shell();
    let dir = tempfile::tempdir().unwrap();
    let current_marker = dir.path().join("counters.out");
    let current_bin = dir.path().join("hlse-counters");
    marker_script(&current_bin, "counters", &current_marker);

    let gpus = crate::supervision::gpus::Gpus::open(
        &dir.path().join("gpus"),
        "deployment",
        crate::supervision::gpus::Devices::All,
    )
    .unwrap();
    let mut supervisor = Supervisor::new("n0".to_owned(), gpus, current_bin);
    let build = supervisor.build.clone();
    // The resident process started with the counters on.
    let (shared_pid, mut host_peer) =
        supervise_shared_process(&mut supervisor, true, 1, BTreeSet::new());

    let mut spawn = build_spawn(2, &build);
    let mut launch: proto::config::EngineArgs = serde_json::from_slice(&spawn.launch).unwrap();
    launch.engine_config.profiling.counters = false;
    spawn.launch = serde_json::to_vec(&launch).unwrap();

    let outcome = supervisor
        .spawn_or_defer(storage::Claimant::Head, Requester::Updater, 93, &spawn)
        .unwrap();
    let SpawnOutcome::Spawned(pid) = outcome else {
        panic!("a launch of other counters must start its own process, got {outcome:?}");
    };
    assert_ne!(pid, shared_pid);
    assert!(
        host_peer.try_recv::<ToHost>().unwrap().is_none(),
        "a launch of other counters must not multiplex into the resident process"
    );
    let started = supervisor
        .processes
        .values()
        .find(|process| process.child.id() == pid)
        .unwrap();
    assert!(
        started.shared,
        "the new process takes later epochs of its setting"
    );
    assert_eq!(started.counters, Some(false));

    let exits = exits_within(&mut supervisor, Duration::from_secs(30));
    assert_eq!(exits.len(), 1);
    assert_eq!(exits[0].1.generation, 2);
}

/// Logical `EpochExited` inside a still-running shared process is reported with
/// `ExitKind::EpochExited`, while an OS process exit is reported with `ExitKind::ProcessReaped`.
#[test]
fn epoch_exited_distinguished_from_process_reaped() {
    let _ = shell();
    let dir = tempfile::tempdir().unwrap();
    let mut supervisor = supervisor(dir.path());
    let (pid, mut host_peer) = supervise_shared_process(&mut supervisor, true, 1, BTreeSet::new());
    let process_id = *supervisor.processes.keys().next().unwrap();
    supervisor
        .processes
        .get_mut(&process_id)
        .unwrap()
        .epochs
        .push(Epoch {
            key: Key {
                owner: storage::Claimant::Head,
                asker: Requester::Updater,
                group: "engine".to_owned(),
                rank: 0,
                generation: 2,
            },
            epoch: 2,
            gpus: BTreeSet::new(),
            state: EpochState::Running,
        });

    host_peer
        .deliver(&FromHost {
            kind: Some(from_host::Kind::EpochExited(proto::process::EpochExited {
                engine: 1,
                code: 0,
                reason: String::new(),
                sticky_fault: false,
            })),
        })
        .unwrap();
    let exits = supervisor.exits();
    assert_eq!(exits.len(), 1);
    assert_eq!(exits[0].1.exit().generation, 1);
    assert_eq!(exits[0].1.kind(), ExitKind::EpochExited);
    assert_eq!(exits[0].1.retire_reason(), RetireReason::EpochExited);
    assert_eq!(supervisor.pid_of("engine", 0, 2), Some(pid));

    let _ = ::service::signal_process(pid, libc::SIGKILL);
    let deadline = Instant::now() + Duration::from_secs(30);
    let reaped = loop {
        let batch = supervisor.exits();
        if !batch.is_empty() {
            break batch;
        }
        assert!(Instant::now() < deadline, "OS process did not reap");
        let mut fds = supervisor.poll_fds();
        let _ = ::service::wait_ready(&mut fds, Some(Duration::from_millis(50)));
    };
    assert_eq!(reaped.len(), 1);
    assert_eq!(reaped[0].1.exit().generation, 2);
    assert_eq!(reaped[0].1.kind(), ExitKind::ProcessReaped);
    assert_eq!(reaped[0].1.retire_reason(), RetireReason::ProcessExited);
}

/// If `--host-control` closes unexpectedly while `SpawnEpoch` is in flight and the OS process is
/// still alive, `Supervisor` fails the spawn explicitly (`lost: true`) instead of launching a
/// duplicate split-brain OS process.
#[test]
fn control_eof_while_spawn_in_flight_refuses_split_brain_duplicate() {
    let _ = shell();
    let dir = tempfile::tempdir().unwrap();
    let mut supervisor = supervisor(dir.path());
    let build = supervisor.build.clone();
    let (pid, host_peer) = supervise_shared_process_ignoring_sigterm(
        &mut supervisor,
        dir.path(),
        true,
        1,
        BTreeSet::new(),
    );

    let outcome = supervisor
        .spawn_or_defer(
            storage::Claimant::Head,
            Requester::Updater,
            88,
            &build_spawn(2, &build),
        )
        .unwrap();
    assert_eq!(outcome, SpawnOutcome::Pending);
    assert_eq!(supervisor.processes.len(), 1);

    // Peer drops `--host-control` while the OS process remains alive (ignoring `SIGTERM`).
    drop(host_peer);
    assert!(supervisor.exits().is_empty());
    let replies = supervisor.spawned();
    assert_eq!(replies.len(), 1);
    assert_eq!(replies[0].1.id, 88);
    assert!(replies[0].1.lost);
    assert!(
        replies[0].1.error.contains("OS process still alive"),
        "{:?}",
        replies[0].1
    );
    assert_eq!(
        supervisor.processes.len(),
        1,
        "must not fork a duplicate OS process while the original process is still alive"
    );

    let _ = ::service::signal_process(pid, libc::SIGKILL);
    let _ = exits_within(&mut supervisor, Duration::from_secs(5));
}

/// When a shared process hosting multiple GPU epochs reports `EpochExited { sticky_fault: true }`
/// and exits, `Supervisor` fans out `Exit` reports for every hosted epoch carrying the sticky
/// fault reason and releases every GPU held by that dead process only once the OS process is
/// reaped.
#[test]
fn shared_process_sticky_fault_fans_out_exits_and_releases_all_gpus() {
    let _ = shell();
    let dir = tempfile::tempdir().unwrap();
    let mut supervisor = supervisor(dir.path());
    let mut other = crate::supervision::gpus::Gpus::open(
        &dir.path().join("gpus"),
        "other",
        crate::supervision::gpus::Devices::All,
    )
    .unwrap();
    supervisor.gpus.claim(&[0, 1]).unwrap();

    let (pid, mut host_peer) =
        supervise_shared_process(&mut supervisor, true, 1, BTreeSet::from([0]));
    // Attach a second active epoch (generation 2, GPU 1) inside the same shared process.
    let process_id = *supervisor.processes.keys().next().unwrap();
    supervisor
        .processes
        .get_mut(&process_id)
        .unwrap()
        .epochs
        .push(Epoch {
            key: Key {
                owner: storage::Claimant::Head,
                asker: Requester::Connection(9),
                group: "replica-b".to_owned(),
                rank: 0,
                generation: 2,
            },
            epoch: 2,
            gpus: BTreeSet::from([1]),
            state: EpochState::Running,
        });
    assert!(matches!(
        other.claim(&[0]),
        Err(crate::supervision::gpus::ClaimError::Held(_))
    ));
    assert!(matches!(
        other.claim(&[1]),
        Err(crate::supervision::gpus::ClaimError::Held(_))
    ));

    // Epoch 1 reports a sticky CUDA fault; GPUs stay held until the OS process actually dies.
    host_peer
        .deliver(&FromHost {
            kind: Some(from_host::Kind::EpochExited(proto::process::EpochExited {
                engine: 1,
                code: 1,
                reason: "CUDA_ERROR_ILLEGAL_ADDRESS on device 0".to_owned(),
                sticky_fault: true,
            })),
        })
        .unwrap();
    assert!(
        supervisor.exits().is_empty(),
        "exits must not settle before the sticky-faulted OS process exits and releases GPUs"
    );
    assert!(matches!(
        other.claim(&[0]),
        Err(crate::supervision::gpus::ClaimError::Held(_))
    ));

    let _ = ::service::signal_process(pid, libc::SIGKILL);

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
        assert_eq!(
            exit.retire_reason(),
            RetireReason::StickyGpuFault,
            "every epoch on the sticky-faulted process must carry typed StickyGpuFault: {exit:?}"
        );
        assert!(
            exit.reason.contains("CUDA_ERROR_ILLEGAL_ADDRESS"),
            "every epoch on the sticky-faulted process must surface the sticky CUDA fault reason: {exit:?}"
        );
    }

    // Both GPUs are now free for a fresh deployment or relaunch.
    other.claim(&[0, 1]).unwrap();
    assert!(supervisor.gpus.held().is_empty());
    assert!(reaped(pid));
}

/// `HostHello` is purely event-driven over `--host-control` + `pidfd` with no artificial grace
/// timer: a real multi-GPU process that spends arbitrary time initializing CUDA still transitions
/// cleanly to `ready = true` once `HostHello` arrives and dispatches any queued spawns.
#[test]
fn host_hello_arriving_after_cuda_init_delay_transitions_to_ready() {
    let _ = shell();
    let dir = tempfile::tempdir().unwrap();
    let mut supervisor = supervisor(dir.path());
    let build = supervisor.build.clone();
    let (pid, mut host_peer) = supervise_shared_process(&mut supervisor, false, 1, BTreeSet::new());

    assert!(supervisor.exits().is_empty());
    let process_id = *supervisor.processes.keys().next().unwrap();
    assert!(!supervisor.processes[&process_id].ready);
    assert!(supervisor.processes[&process_id].control.is_some());
    assert_eq!(supervisor.next_look(), None);

    // Queue a second same-build spawn while awaiting `HostHello`.
    let outcome = supervisor
        .spawn_or_defer(
            storage::Claimant::Head,
            Requester::Updater,
            55,
            &build_spawn(2, &build),
        )
        .unwrap();
    assert_eq!(outcome, SpawnOutcome::Pending);

    // Delivering `HostHello` transitions the process to ready and immediately dispatches `SpawnEpoch`.
    host_peer
        .deliver(&FromHost {
            kind: Some(from_host::Kind::Hello(proto::process::HostHello {
                oldest: proto::ENGINE_INTERFACE.oldest(),
                newest: proto::ENGINE_INTERFACE.newest(),
                build,
                initial_engine: 1,
            })),
        })
        .unwrap();
    assert!(supervisor.exits().is_empty());
    assert!(supervisor.processes[&process_id].ready);

    let (frame, _) = host_peer.recv_next_with::<ToHost>().unwrap();
    let Some(to_host::Kind::SpawnEpoch(req)) = frame.kind else {
        panic!("expected SpawnEpoch on ready process, got {frame:?}");
    };
    host_peer
        .deliver(&FromHost {
            kind: Some(from_host::Kind::EpochSpawned(
                proto::process::EpochSpawned {
                    request_id: req.request_id,
                    engine: 2,
                    error: String::new(),
                },
            )),
        })
        .unwrap();
    assert!(supervisor.exits().is_empty());
    assert_eq!(supervisor.pid_of("engine", 0, 2), Some(pid));
}

/// Regression test: if `--host-control` closes (EOF) while the OS process is still alive and an
/// in-flight `SpawnEpoch` was cancelled by `stop()`, the supervisor must NOT mark that epoch
/// stopped or release its GPU/port ownership prematurely before the OS process exits and is
/// reaped — preventing split-brain duplicate launches. Instead it retains the epoch as
/// `Stopping`, signals `SIGTERM` to terminate the uncontrollable process, and settles only once
/// the OS process is reaped.
#[test]
fn host_control_eof_on_live_process_retains_cancelled_in_flight_spawn_until_os_reap() {
    let _ = shell();
    let dir = tempfile::tempdir().unwrap();
    let mut supervisor = supervisor(dir.path());
    let build = supervisor.build.clone();
    let (pid, mut host_peer) = supervise_shared_process_ignoring_sigterm(
        &mut supervisor,
        dir.path(),
        true,
        1,
        BTreeSet::new(),
    );

    // Dispatch epoch 2 onto the ready shared process, then cancel it with `stop()` while
    // `SpawnEpoch` is still in flight.
    let outcome = supervisor
        .spawn_or_defer(
            storage::Claimant::Head,
            Requester::Updater,
            71,
            &build_spawn(2, &build),
        )
        .unwrap();
    assert_eq!(outcome, SpawnOutcome::Pending);
    let (frame, _) = host_peer.recv_next_with::<ToHost>().unwrap();
    assert!(matches!(frame.kind, Some(to_host::Kind::SpawnEpoch(_))));

    supervisor.stop(
        storage::Claimant::Head,
        Requester::Updater,
        ("engine", Some(2)),
        99,
    );
    assert!(
        supervisor.stopped().is_empty(),
        "stop must wait while SpawnEpoch is in flight on a live OS process"
    );

    // Close `--host-control` while `/bin/sleep 60` is still alive.
    drop(host_peer);
    let _ = supervisor.exits();
    // Epoch 2 must remain tracked (not prematurely marked stopped before OS reap) and the
    // uncontrollable OS process must now be draining (`SIGTERM` sent).
    assert!(
        supervisor.stopped().is_empty(),
        "cancelled in-flight SpawnEpoch must NOT settle stopped while OS process is still alive"
    );
    let process = supervisor
        .processes
        .values()
        .next()
        .expect("live OS process must remain supervised until reaped");
    assert!(
        process.draining.is_some(),
        "uncontrollable live process with orphaned stopping epoch must enter draining immediately"
    );
    assert!(
        process
            .epochs
            .iter()
            .any(|e| e.key.generation == 2 && e.is_stopping()),
        "orphaned epoch 2 must stay retained in Stopping until OS reap"
    );

    // Once `/bin/sleep 60` exits from SIGTERM (or SIGKILL), it is reaped and the stop settles.
    let exits = exits_within(&mut supervisor, TERMINATE_GRACE + Duration::from_secs(5));
    assert!(
        exits.iter().any(|(_, exit)| exit.generation == 2),
        "reaped process must report epoch 2 exit: {exits:?}"
    );
    let stopped = supervisor.stopped();
    assert!(
        stopped
            .iter()
            .any(|(_, reply)| reply.id == 99 && reply.error.is_empty()),
        "stop request 99 must settle cleanly after OS reap: {stopped:?}"
    );
    assert!(reaped(pid));
}

/// Regression test: when a shared process holds multiple running epochs and its `--host-control`
/// channel is already broken, stopping one epoch cannot send `StopEpoch` selectively; the
/// supervisor must immediately terminate the uncontrollable OS process rather than leaving the
/// stopped epoch wedged in `Stopping` until `STOP_BOUND`.
#[test]
fn stop_on_multi_epoch_shared_process_with_dead_control_terminates_immediately() {
    let _ = shell();
    let dir = tempfile::tempdir().unwrap();
    let mut supervisor = supervisor(dir.path());
    let (pid, host_peer) = supervise_shared_process(&mut supervisor, true, 1, BTreeSet::new());

    // Add a second running epoch on the same shared OS process, then break its control channel.
    let process = supervisor.processes.values_mut().next().unwrap();
    process.epochs.push(Epoch {
        key: Key {
            owner: storage::Claimant::Head,
            asker: Requester::Updater,
            group: "engine".to_owned(),
            rank: 0,
            generation: 2,
        },
        epoch: 2,
        gpus: BTreeSet::new(),
        state: EpochState::Running,
    });
    drop(host_peer);
    let _ = supervisor.exits();
    assert!(
        supervisor
            .processes
            .values()
            .next()
            .unwrap()
            .draining
            .is_none(),
        "process with only running epochs keeps serving until a stop is requested"
    );

    // Stopping epoch 1 alone cannot be delivered over the dead channel, so the supervisor must
    // terminate the OS process immediately with typed `ControlChannelBroken` (never
    // `StickyGpuFault`).
    supervisor.stop(
        storage::Claimant::Head,
        Requester::Updater,
        ("engine", Some(1)),
        101,
    );
    assert_eq!(
        supervisor
            .processes
            .values()
            .next()
            .unwrap()
            .draining
            .as_ref()
            .map(|d| d.reason),
        Some(RetireReason::ControlChannelBroken),
        "unsent StopEpoch on a broken control channel must drain as ControlChannelBroken, not StickyGpuFault"
    );

    let exits = exits_within(&mut supervisor, TERMINATE_GRACE + Duration::from_secs(5));
    assert_eq!(exits.len(), 2, "both epochs end when the OS process exits");
    for (_, exit) in &exits {
        assert_eq!(
            exit.retire_reason(),
            RetireReason::ControlChannelBroken,
            "broken control channel exit must never be misclassified as StickyGpuFault: {exit:?}"
        );
        assert!(
            !exit
                .reason
                .to_ascii_lowercase()
                .contains("sticky gpu fault"),
            "broken control channel exit must never synthesize sticky GPU fault text: {exit:?}"
        );
    }
    let stopped = supervisor.stopped();
    assert!(
        stopped
            .iter()
            .any(|(_, reply)| reply.id == 101 && reply.error.is_empty()),
        "stop request 101 must settle cleanly: {stopped:?}"
    );
    assert!(reaped(pid));
}

/// Regression test: when `dispatch_spawn_epoch` fails to write to a broken `--host-control`
/// socket on a shared process that already carries another in-flight `EpochState::Spawning`, that
/// concurrent spawn must not wedge forever — it must transition to `Stopping`, receive an
/// immediate `lost: true` reply, and drive the uncontrollable OS process into `Draining`.
#[test]
fn dispatch_spawn_epoch_send_failure_settles_concurrent_in_flight_spawn() {
    let _ = shell();
    let dir = tempfile::tempdir().unwrap();
    let mut supervisor = supervisor(dir.path());
    let build = supervisor.build.clone();
    let (pid, host_peer) = supervise_shared_process(&mut supervisor, true, 1, BTreeSet::new());

    // Dispatch epoch 2 onto the shared process (leaves epoch 2 in `EpochState::Spawning` with
    // `host_request = Some(_)`), then drop the peer end so the next send fails immediately.
    let first = supervisor
        .spawn_or_defer(
            storage::Claimant::Head,
            Requester::Updater,
            201,
            &build_spawn(2, &build),
        )
        .unwrap();
    assert_eq!(first, SpawnOutcome::Pending);
    drop(host_peer);

    // Dispatching epoch 3 triggers send failure on `control`: epoch 2 must immediately fail with
    // `lost: true` and drive the old OS process into `Draining`, while epoch 3 launches fresh.
    let second = supervisor
        .spawn_or_defer(
            storage::Claimant::Head,
            Requester::Updater,
            202,
            &build_spawn(3, &build),
        )
        .unwrap();
    let SpawnOutcome::Spawned(fresh_pid) = second else {
        panic!("expected fresh OS process after control send failure, got {second:?}");
    };
    assert_ne!(fresh_pid, pid);

    let replies = supervisor.spawned();
    assert!(
        replies
            .iter()
            .any(|(_, reply)| reply.id == 201 && reply.lost && !reply.error.is_empty()),
        "concurrent in-flight spawn 201 must receive lost reply immediately: {replies:?}"
    );
    let old_proc = supervisor
        .processes
        .values()
        .find(|p| p.child.id() == pid)
        .expect("old process stays supervised until OS reap");
    assert!(old_proc.control.is_none());
    assert!(old_proc.draining.is_some());

    // Stop the fresh process too and wait for both to reap cleanly.
    supervisor.terminate_all();
    let _ = exits_within(&mut supervisor, TERMINATE_GRACE + Duration::from_secs(5));
    assert!(reaped(pid));
    assert!(reaped(fresh_pid));
}

/// Regression test: an exited draining process never makes `next_look()` return `Some(ZERO)` in a
/// tight `/proc` spin when `session_wait` is empty or waiting on deferred reap.
#[test]
fn exited_draining_process_next_look_never_spins_at_zero() {
    let _ = shell();
    let dir = tempfile::tempdir().unwrap();
    let mut supervisor = supervisor(dir.path());
    let (pid, _host_peer) = supervise_shared_process(&mut supervisor, true, 1, BTreeSet::new());

    let process = supervisor.processes.values_mut().next().unwrap();
    let mut draining = Draining::killed(true, RetireReason::Stopped);
    draining.session_retry_at = None;
    process.draining = Some(draining);
    // Purely event-driven (`session_retry_at == None`): `next_look()` returns `None`, not `ZERO`.
    assert_eq!(supervisor.next_look(), None);

    // Deferred retry (`session_retry_at` in the future): `next_look()` returns a positive wait.
    let process = supervisor.processes.values_mut().next().unwrap();
    process.draining.as_mut().unwrap().session_retry_at = Some(Instant::now() + TERMINATE_GRACE);
    let look = supervisor.next_look().expect("scheduled retry deadline");
    assert!(look > Duration::ZERO && look <= TERMINATE_GRACE, "{look:?}");

    // Kill the synthetic child process and clear the synthetic retry delay so it reaps at once.
    let _ = ::service::signal_process(pid, libc::SIGKILL);
    let process = supervisor.processes.values_mut().next().unwrap();
    process.draining.as_mut().unwrap().session_retry_at = None;
    let _ = exits_within(&mut supervisor, Duration::from_secs(5));
    assert!(reaped(pid));
}

/// Regression test: when a shared host process keeps `--host-control` open and still hosts a live
/// sibling epoch (`has_live_work() == true`), a hosted `Stopping` epoch taking longer than
/// `TERMINATE_GRACE` must NEVER kill the shared process or sever its `--host-control` channel.
///
/// Covers both paths:
/// 1. Slow-but-healthy stop past `TERMINATE_GRACE`: the live sibling stays running, `next_look()`
///    never spins at `Duration::ZERO`, a concurrent launch routes to a fresh OS process while the
///    stop is overdue, and a late `EpochExited` settles `Stop` cleanly and restores shared
///    eligibility.
/// 2. Truly wedged stop past `STOP_BOUND`: `Stop` settles with `alive = [1]` without killing the
///    serving sibling; once the live sibling itself stops (`!has_live_work()`), the process
///    drains to OS reap and reports both epochs cleanly.
#[test]
fn slow_or_wedged_stop_on_shared_process_never_kills_live_sibling_epoch() {
    let _ = shell();
    let dir = tempfile::tempdir().unwrap();
    let mut supervisor = supervisor(dir.path());
    let build = supervisor.build.clone();
    let (pid, mut host_peer) = supervise_shared_process(&mut supervisor, true, 1, BTreeSet::new());

    // Add a second live epoch on the same shared OS process (`has_live_work() == true`).
    let process = supervisor.processes.values_mut().next().unwrap();
    process.epochs.push(Epoch {
        key: Key {
            owner: storage::Claimant::Head,
            asker: Requester::Updater,
            group: "engine".to_owned(),
            rank: 0,
            generation: 2,
        },
        epoch: 2,
        gpus: BTreeSet::new(),
        state: EpochState::Running,
    });

    // Stopping epoch 1 sends `StopEpoch` over the open control channel without draining the OS
    // process while sibling epoch 2 is still serving.
    supervisor.stop(
        storage::Claimant::Head,
        Requester::Updater,
        ("engine", Some(1)),
        301,
    );
    let (frame, _) = host_peer.recv_next_with::<ToHost>().unwrap();
    assert!(
        matches!(frame.kind, Some(to_host::Kind::StopEpoch(ref stop)) if stop.engine == 1),
        "expected StopEpoch(1) over healthy control channel, got {frame:?}"
    );
    {
        let process = supervisor.processes.values().next().unwrap();
        assert!(
            process.draining.is_none(),
            "shared process with live sibling must not enter draining when only epoch 1 stops"
        );
    }

    // Deterministically advance epoch 1 past `TERMINATE_GRACE` without sleeping.
    {
        let process = supervisor.processes.values_mut().next().unwrap();
        let epoch1 = process
            .epochs
            .iter_mut()
            .find(|epoch| epoch.key.generation == 1)
            .expect("epoch 1 in Stopping");
        let EpochState::Stopping { started, .. } = &mut epoch1.state else {
            panic!("expected epoch 1 in Stopping");
        };
        *started = Instant::now()
            .checked_sub(TERMINATE_GRACE + Duration::from_secs(1))
            .expect("monotonic clock has room for TERMINATE_GRACE");
    }

    // `exits()` must NOT kill or drain the shared process or close its control channel.
    assert!(
        supervisor.exits().is_empty(),
        "slow stop with live sibling must not kill or report exits"
    );
    {
        let proc = supervisor
            .processes
            .values()
            .find(|p| p.child.id() == pid)
            .expect("shared process must remain alive while sibling serves");
        assert!(
            proc.draining.is_none(),
            "shared process with live sibling must NEVER enter draining past TERMINATE_GRACE"
        );
        assert!(
            proc.control.is_some(),
            "healthy --host-control channel must stay open for the live sibling"
        );
        assert_eq!(supervisor.pid_of("engine", 0, 2), Some(pid));
    }

    // `next_look()` must wait for `STOP_BOUND`, never spin at `Duration::ZERO`.
    let look = supervisor
        .next_look()
        .expect("in-flight stop must schedule its STOP_BOUND deadline");
    assert!(
        look > Duration::ZERO && look <= STOP_BOUND,
        "next_look past TERMINATE_GRACE must wait on STOP_BOUND without zero-delay spin: {look:?}"
    );

    // While epoch 1's stop is overdue, new launches avoid multiplexing onto this process so a
    // wedged stop cannot strand future epochs inside it.
    let next = supervisor
        .spawn_or_defer(
            storage::Claimant::Head,
            Requester::Updater,
            302,
            &build_spawn(3, &build),
        )
        .unwrap();
    let SpawnOutcome::Spawned(fresh_pid) = next else {
        panic!("expected fresh OS process while sibling process has overdue stop, got {next:?}");
    };
    assert_ne!(fresh_pid, pid);

    // Late `EpochExited(1)` arrives after `TERMINATE_GRACE` over the still-open control channel:
    // epoch 1 settles cleanly while live sibling epoch 2 stays undisturbed and process becomes
    // eligible for shared launches again.
    host_peer
        .deliver(&FromHost {
            kind: Some(from_host::Kind::EpochExited(proto::process::EpochExited {
                engine: 1,
                code: 0,
                reason: String::new(),
                sticky_fault: false,
            })),
        })
        .unwrap();
    let exits = supervisor.exits();
    assert!(
        exits.iter().any(|(_, r)| r.exit.generation == 1),
        "late EpochExited(1) must be reported: {exits:?}"
    );
    assert!(
        !exits.iter().any(|(_, r)| r.exit.generation == 2),
        "live sibling epoch 2 must NOT exit: {exits:?}"
    );
    let stopped = supervisor.stopped();
    assert!(
        stopped.iter().any(|(_, reply)| {
            reply.id == 301
                && reply.error.is_empty()
                && matches!(
                    reply.kind,
                    Some(proto::process::reply::Kind::Stopped(ref s)) if s.exited == [1]
                )
        }),
        "late EpochExited(1) must settle Stop 301 cleanly: {stopped:?}"
    );
    assert_eq!(
        supervisor.pid_of("engine", 0, 2),
        Some(pid),
        "live sibling epoch 2 must keep serving undisturbed"
    );
    // Once epoch 1 exited and no overdue stop remains, a new same-build launch multiplexes onto
    // the healthy shared process again (`SpawnOutcome::Pending` + `ToHost::SpawnEpoch`).
    // Ensure fresh_pid (epoch 3) has finished reaping so only `pid` hosts live epochs.
    if !reaped(fresh_pid) {
        supervisor.stop(
            storage::Claimant::Head,
            Requester::Updater,
            ("engine", Some(3)),
            305,
        );
        let _ = exits_within(&mut supervisor, TERMINATE_GRACE + Duration::from_secs(5));
        assert!(reaped(fresh_pid));
    }
    let reused = supervisor
        .spawn_or_defer(
            storage::Claimant::Head,
            Requester::Updater,
            306,
            &build_spawn(5, &build),
        )
        .unwrap();
    assert_eq!(
        reused,
        SpawnOutcome::Pending,
        "shared process must resume multiplexing once its overdue stop completes"
    );
    let (frame, _) = host_peer.recv_next_with::<ToHost>().unwrap();
    let Some(to_host::Kind::SpawnEpoch(req)) = frame.kind else {
        panic!("expected SpawnEpoch(5) on resumed shared process, got {frame:?}");
    };
    assert_eq!(req.engine, 5);
    host_peer
        .deliver(&FromHost {
            kind: Some(from_host::Kind::EpochSpawned(
                proto::process::EpochSpawned {
                    request_id: req.request_id,
                    engine: 5,
                    error: String::new(),
                },
            )),
        })
        .unwrap();
    assert!(supervisor.exits().is_empty());
    assert_eq!(supervisor.pid_of("engine", 0, 5), Some(pid));

    // Now test a truly wedged stop: stop epoch 5, let STOP_BOUND pass without EpochExited(5).
    // Stop 303 settles with alive=[5], sibling epoch 2 stays alive, and once sibling epoch 2
    // finally stops (!has_live_work), the OS process drains and reaps both.
    supervisor.stop(
        storage::Claimant::Head,
        Requester::Updater,
        ("engine", Some(5)),
        303,
    );
    let (frame, _) = host_peer.recv_next_with::<ToHost>().unwrap();
    assert!(matches!(
        frame.kind,
        Some(to_host::Kind::StopEpoch(ref stop)) if stop.engine == 5
    ));
    for stopping in &mut supervisor.stopping {
        if stopping.request == 303 {
            stopping.deadline = Instant::now()
                .checked_sub(Duration::from_secs(1))
                .expect("monotonic clock has room for 1s");
        }
    }
    assert!(supervisor.exits().is_empty());
    let stopped = supervisor.stopped();
    assert!(
        stopped
            .iter()
            .any(|(_, reply)| reply.id == 303 && reply.error.contains("[5]")),
        "wedged stop must settle at STOP_BOUND reporting alive=[5] without killing sibling: {stopped:?}"
    );
    assert_eq!(
        supervisor.pid_of("engine", 0, 2),
        Some(pid),
        "sibling epoch 2 must remain running even after epoch 5 hits STOP_BOUND"
    );

    // Stopping the last live epoch (epoch 2) drops `has_live_work()` to false and immediately
    // drives the OS process into `Draining` so both epoch 2 and wedged epoch 5 are reaped.
    supervisor.stop(
        storage::Claimant::Head,
        Requester::Updater,
        ("engine", Some(2)),
        304,
    );
    {
        let proc = supervisor
            .processes
            .values()
            .find(|p| p.child.id() == pid)
            .unwrap();
        assert_eq!(
            proc.draining.as_ref().map(|d| d.reason),
            Some(RetireReason::Stopped),
            "once no live sibling remains, the process must enter draining as Stopped (not StickyGpuFault)"
        );
    }
    let exits = exits_within(&mut supervisor, TERMINATE_GRACE + Duration::from_secs(5));
    assert!(
        exits
            .iter()
            .any(|(_, exit)| exit.generation == 2 && exit.retire_reason() == RetireReason::Stopped),
        "reaped process must report epoch 2 as Stopped: {exits:?}"
    );
    assert!(
        exits
            .iter()
            .any(|(_, exit)| exit.generation == 5 && exit.retire_reason() == RetireReason::Stopped),
        "reaped process must report wedged epoch 5 as Stopped (never StickyGpuFault): {exits:?}"
    );
    assert!(reaped(pid));
}

/// `Stopping` serializes directly in `SupervisorSnapshot` (without a mirror `StoppingSnapshot`),
/// resetting its `deadline` on deserialize/restore, and `Draining::reason` (`RetireReason`)
/// crosses MessagePack checkpoint/restore intact without collapsing into booleans or text.
#[test]
fn stopping_and_draining_retire_reason_survive_serde_checkpoint_roundtrip() {
    let _ = shell();
    let dir = tempfile::tempdir().unwrap();
    let mut supervisor = supervisor(dir.path());
    let (pid, host_peer) = supervise_shared_process(&mut supervisor, true, 1, BTreeSet::new());

    // Break control and request stop so the process enters `ControlChannelBroken` draining and
    // `supervisor.stopping` holds an active `Stopping` record.
    drop(host_peer);
    let _ = supervisor.exits();
    supervisor.stop(
        storage::Claimant::Head,
        Requester::Updater,
        ("engine", Some(1)),
        501,
    );
    assert_eq!(supervisor.stopping.len(), 1);
    assert_eq!(
        supervisor
            .processes
            .values()
            .next()
            .unwrap()
            .draining
            .as_ref()
            .map(|d| d.reason),
        Some(RetireReason::ControlChannelBroken)
    );

    // Round-trip `SupervisorSnapshot` through MessagePack to verify serde skipping `deadline` and
    // preserving typed `RetireReason`.
    let mut fds = ::service::FdTable::new();
    let snap = ::service::Checkpointable::checkpoint(supervisor, &mut fds).unwrap();
    let encoded = ::service::msgpack::encode(&snap).unwrap();
    let decoded: SupervisorSnapshot = ::service::msgpack::decode(&encoded).unwrap();
    assert_eq!(decoded.stopping.len(), 1);
    assert_eq!(decoded.stopping[0].request, 501);
    assert_eq!(
        decoded.processes[0].draining.map(|d| d.reason),
        Some(RetireReason::ControlChannelBroken)
    );

    let mut restored =
        <Supervisor as ::service::Checkpointable>::restore(decoded, &mut fds, &"n0".to_owned())
            .unwrap();
    let restored_proc = restored.processes.values().next().unwrap();
    assert_eq!(
        restored_proc.draining.as_ref().map(|d| d.reason),
        Some(RetireReason::ControlChannelBroken)
    );
    let exits = exits_within(&mut restored, TERMINATE_GRACE + Duration::from_secs(5));
    assert_eq!(exits.len(), 1);
    assert_eq!(
        exits[0].1.retire_reason(),
        RetireReason::ControlChannelBroken
    );
    let stopped = restored.stopped();
    assert!(
        stopped
            .iter()
            .any(|(_, reply)| reply.id == 501 && reply.error.is_empty()),
        "restored Stopping entry must settle request 501 cleanly: {stopped:?}"
    );
    assert!(reaped(pid));
}

/// Stopping a freshly spawned shared process before `HostHello` arrives must:
/// 1. Drain it with `RetireReason::Stopped` (never `ControlChannelBroken`);
/// 2. Retry any sibling spawn queued on it (`host_request == None`) onto a fresh OS process;
/// 3. Report its exit to BOTH its original launcher (`epoch.key.asker`) AND the stopper so
///    `EngineControl::accept` on the launcher's control connection never deadlocks.
#[test]
fn stopping_shared_process_before_host_hello_notifies_launcher_as_stopped_and_retries_sibling() {
    let _ = shell();
    let dir = tempfile::tempdir().unwrap();
    let mut supervisor = supervisor(dir.path());
    let build = supervisor.build.clone();
    let (pid_322, _host_peer) =
        supervise_shared_process(&mut supervisor, false, 322, BTreeSet::new());
    // Bind engine 322 to a client control connection (as `EngineControl::spawn` does).
    supervisor.processes.values_mut().next().unwrap().epochs[0]
        .key
        .asker = Requester::Connection(41583);

    // Queue sibling engine 323 from a second control connection while process 322 awaits HostHello.
    let outcome = supervisor
        .spawn_or_defer(
            storage::Claimant::Head,
            Requester::Connection(41584),
            2,
            &build_spawn(323, &build),
        )
        .unwrap();
    assert_eq!(outcome, SpawnOutcome::Pending);

    // Updater stops engine 322 before HostHello arrives.
    supervisor.stop(
        storage::Claimant::Head,
        Requester::Updater,
        ("engine", Some(322)),
        901,
    );

    // Process 322 must drain as `Stopped` (not `ControlChannelBroken`).
    let proc_322 = supervisor
        .processes
        .values()
        .find(|p| p.child.id() == pid_322)
        .expect("process 322 remains tracked until reaped");
    assert_eq!(
        proc_322.draining.as_ref().map(|d| d.reason),
        Some(RetireReason::Stopped),
        "stopping a shared process awaiting HostHello must drain as Stopped, not ControlChannelBroken"
    );

    // Queued sibling 323 must have retried onto a fresh OS process and replied to connection 41584.
    let spawned_replies = supervisor.spawned();
    assert_eq!(spawned_replies.len(), 1, "{spawned_replies:?}");
    assert_eq!(spawned_replies[0].0, Requester::Connection(41584));
    assert_eq!(spawned_replies[0].1.id, 2);
    assert!(
        spawned_replies[0].1.error.is_empty(),
        "sibling 323 must spawn cleanly on a fresh process: {:?}",
        spawned_replies[0].1
    );
    let pid_323 = supervisor
        .pid_of("engine", 0, 323)
        .expect("sibling 323 must now run on a fresh process");
    assert_ne!(pid_323, pid_322);

    // Reaping process 322 must notify BOTH launcher connection 41583 AND stopper Updater.
    // (Sibling 323 runs `/bin/true` in this test supervisor and may exit before or alongside 322.)
    let deadline = Instant::now() + TERMINATE_GRACE + Duration::from_secs(5);
    let mut exit_322 = None;
    while exit_322.is_none() {
        let remaining = deadline.saturating_duration_since(Instant::now());
        assert!(!remaining.is_zero(), "process 322 did not exit in time");
        for item in exits_within(&mut supervisor, remaining) {
            if item.1.generation == 322 {
                exit_322 = Some(item);
            }
        }
    }
    let (targets, exit) = exit_322.expect("exit for engine 322");
    assert_eq!(exit.generation, 322);
    assert_eq!(exit.retire_reason(), RetireReason::Stopped);
    assert_eq!(
        targets,
        ExitTargets::for_stop(Requester::Connection(41583), Requester::Updater)
    );
    assert!(targets.contains(Requester::Connection(41583)));
    assert!(targets.contains(Requester::Updater));
    assert_eq!(targets.connections().collect::<Vec<_>>(), vec![41583]);
    assert_eq!(targets.member_wire(), Some(41583));

    // Also verify distinct-connection stop fan-out helpers.
    let two_conns =
        ExitTargets::for_stop(Requester::Connection(41583), Requester::Connection(41599));
    assert_eq!(
        two_conns.connections().collect::<Vec<_>>(),
        vec![41583, 41599]
    );
    assert_eq!(two_conns.member_wire(), Some(41599));

    let stopped = supervisor.stopped();
    assert!(
        stopped.iter().any(|(asker, reply)| {
            *asker == Requester::Updater
                && reply.id == 901
                && reply.error.is_empty()
                && matches!(
                    reply.kind,
                    Some(proto::process::reply::Kind::Stopped(ref s)) if s.exited == vec![322]
                )
        }),
        "stop request 901 must settle cleanly: {stopped:?}"
    );
    assert!(reaped(pid_322));

    // Clean up any remaining sibling process before dropping the tempdir.
    supervisor.terminate_all();
    assert!(reaped(pid_323));
}
