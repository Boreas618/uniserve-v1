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
    let shared = ::service::shared_memory::create().unwrap();
    ::service::shared_memory::inherit(&mut command, &shared);
    let records = Records {
        reason: Some(::service::exit_reason::create().unwrap()),
        shared: Some(shared),
    };
    let child = Child::spawn(shell(), image(program).as_fd(), command, records).unwrap();
    let pid = child.id();
    supervisor.children.insert(
        Key {
            owner: Owner::Head,
            asker: Asker::Connection(connection),
            group: "engine".to_owned(),
            rank: 0,
            generation,
        },
        child,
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
        let key = supervisor
            .children
            .keys()
            .find(|key| key.generation == epoch)
            .cloned()
            .unwrap();
        supervisor.children.get_mut(&key).unwrap().gpus = BTreeSet::from([gpu]);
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
        variable = ::service::shared_memory::VARIABLE,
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
        variable = ::service::shared_memory::VARIABLE,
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
