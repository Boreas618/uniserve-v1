// The revisions of `MC_Revisions` replayed on a state directory on disk that follows the rules of
// `backends/daemon/src/package/revision.rs` and `backends/daemon/src/supervision/service/mod.rs`: each step's
// `cur`, `revs`, `ended`, `serves` and `leader` are checked against the behaviour's state, and the
// C1 invariants on it. `tlc_drive.py` appends it after `replay.rs`.

use std::collections::BTreeSet;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RevStatus {
    Converging,
    Converged,
    RolledBack,
    Abandoned,
}

impl RevStatus {
    fn as_str(self) -> &'static str {
        match self {
            Self::Converging => "converging",
            Self::Converged => "converged",
            Self::RolledBack => "rolled_back",
            Self::Abandoned => "abandoned",
        }
    }
    fn parse(s: &str) -> Self {
        match s {
            "converging" => Self::Converging,
            "converged" => Self::Converged,
            "rolled_back" => Self::RolledBack,
            "abandoned" => Self::Abandoned,
            other => panic!("unknown RevStatus {other:?}"),
        }
    }
}

struct FsRevisions {
    root: PathBuf,
}

impl FsRevisions {
    fn open(root: PathBuf) -> Self {
        fs::create_dir_all(root.join("revisions")).expect("create revisions dir");
        Self { root }
    }

    fn rev_dir(&self, n: u64) -> PathBuf {
        self.root.join("revisions").join(n.to_string())
    }

    fn numbers(&self) -> Vec<u64> {
        let mut out = Vec::new();
        for entry in fs::read_dir(self.root.join("revisions")).expect("read_dir") {
            let entry = entry.expect("dir entry");
            if let Some(n) = entry.file_name().to_str().and_then(|s| s.parse::<u64>().ok()) {
                out.push(n);
            }
        }
        out.sort_unstable();
        out
    }

    fn current(&self) -> Option<u64> {
        let link = self.root.join("current");
        match fs::read_link(&link) {
            Ok(target) => target
                .file_name()
                .and_then(|s| s.to_str())
                .and_then(|s| s.parse::<u64>().ok()),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
            Err(e) => panic!("read_link failed: {e}"),
        }
    }

    fn status(&self, n: u64) -> RevStatus {
        let txt = fs::read_to_string(self.rev_dir(n).join("revision.toml")).expect("read status");
        RevStatus::parse(txt.trim())
    }

    fn write_status(&self, n: u64, st: RevStatus) {
        let dir = self.rev_dir(n);
        assert!(dir.is_dir(), "revision {n} not stored");
        let tmp = dir.join("revision.toml.new");
        fs::write(&tmp, st.as_str()).expect("write tmp");
        fs::rename(&tmp, dir.join("revision.toml")).expect("rename status");
    }

    fn begin(&self, next: u64) {
        let tmp = self.root.join("revisions").join(format!("{next}.new"));
        if tmp.exists() {
            fs::remove_dir_all(&tmp).expect("clean tmp");
        }
        fs::create_dir_all(tmp.join("source")).expect("mkdir source");
        fs::write(tmp.join("revision.toml"), RevStatus::Converging.as_str()).expect("write");
        fs::rename(&tmp, self.rev_dir(next)).expect("rename rev dir");
    }

    fn converged(&self, n: u64, kept: usize) {
        self.write_status(n, RevStatus::Converged);
        let tmp = self.root.join("current.new");
        let _ = fs::remove_file(&tmp);
        std::os::unix::fs::symlink(Path::new("revisions").join(n.to_string()), &tmp)
            .expect("symlink");
        fs::rename(&tmp, self.root.join("current")).expect("rename current");
        self.prune(kept);
    }

    fn ended(&self, n: u64, outcome: RevStatus) {
        self.write_status(n, outcome);
    }

    fn prune(&self, kept: usize) {
        let cur = self.current();
        let nums = self.numbers();
        let old = nums.len().saturating_sub(kept);
        for n in nums.into_iter().take(old) {
            if Some(n) == cur || self.status(n) == RevStatus::Converging {
                continue;
            }
            fs::remove_dir_all(self.rev_dir(n)).expect("remove pruned rev");
        }
    }

    fn discard(&self, n: u64) {
        assert_ne!(self.current(), Some(n), "PruneCurrent violated");
        assert_ne!(self.status(n), RevStatus::Converging, "discarding converging rev");
        fs::remove_dir_all(self.rev_dir(n)).expect("remove discarded rev");
    }

    fn abandon(&self) {
        for n in self.numbers() {
            if self.status(n) == RevStatus::Converging {
                self.write_status(n, RevStatus::Abandoned);
            }
        }
    }
}

struct RevisionsTraceState {
    revs: FsRevisions,
    ended: Vec<(u64, String)>,
    serves: u64,
    leader: bool,
    // The update in flight: its revision and phase (`d.active`, `d.u` of the model).
    flight: Option<(u64, String)>,
}

struct RevisionsReplay<'a> {
    tmp_dir: &'a Path,
}

impl TraceReplay for RevisionsReplay<'_> {
    type State = RevisionsTraceState;

    fn begin_trace(
        &mut self,
        _root: &JsonValue,
        _trace: &JsonValue,
        _steps: &[JsonValue],
        trace_index: usize,
        _init_ctx: &str,
    ) -> Self::State {
        let state_dir = self.tmp_dir.join(format!("revs-trace-{trace_index}"));
        let _ = fs::remove_dir_all(&state_dir);
        RevisionsTraceState {
            revs: FsRevisions::open(state_dir),
            ended: Vec::new(),
            serves: 0,
            leader: true,
            flight: None,
        }
    }

    fn step(&mut self, state: &mut Self::State, step: &TraceStep<'_>) -> StepAction {
        let post_st = step.post_state();
        let act = step.action;
        let args = step.args();
        let ctx = step.context();
        let revs = &state.revs;
        let ended = &mut state.ended;
        let serves = &mut state.serves;
        let leader = &mut state.leader;
        let flight = &mut state.flight;

        match act {
            "Begin" => {
                assert!(*leader, "{ctx}: Begin while leader down");
                let nums = revs.numbers();
                let next = match nums.last() {
                    Some(&last) => last + 1,
                    None => revs.current().unwrap_or(0) + 1,
                };
                revs.begin(next);
            }
            "Moves" => {
                assert!(*leader, "{ctx}: Moves while leader down");
                let phase = args[0].as_str().to_owned();
                let conv = revs
                    .numbers()
                    .into_iter()
                    .find(|&n| revs.status(n) == RevStatus::Converging)
                    .expect("converging rev for Moves");
                if let Some((n, was)) = &*flight {
                    assert!(*n == conv && was != "committed", "{ctx}: a committed update moved");
                }
                *flight = Some((conv, phase));
            }
            "Ends" => {
                assert!(*leader, "{ctx}: Ends while leader down");
                let phase = args[0].as_str().to_owned();
                let conv = match flight.take() {
                    Some((n, was)) => {
                        assert!(was != "committed" || phase == "committed", "{ctx}: a committed update did not commit");
                        n
                    }
                    None => revs
                        .numbers()
                        .into_iter()
                        .find(|&n| revs.status(n) == RevStatus::Converging)
                        .expect("converging rev for Ends"),
                };
                ended.push((conv, phase));
            }
            "Converge" => {
                assert!(*leader, "{ctx}: Converge while leader down");
                let conv = revs
                    .numbers()
                    .into_iter()
                    .find(|&n| revs.status(n) == RevStatus::Converging)
                    .expect("converging rev for Converge");
                let failed = ended
                    .iter()
                    .any(|(n, ph)| *n == conv && (ph == "rolled_back" || ph == "abandoned"));
                assert!(!failed, "{ctx}: UncheckedConverge guard breached");
                // A revision converges with its update in flight only once it committed.
                if let Some((n, phase)) = &*flight {
                    assert!(*n != conv || phase == "committed", "{ctx}: ConvergeInFlight guard breached");
                }
                revs.converged(conv, 64);
                *serves = conv;
            }
            "End" => {
                assert!(*leader, "{ctx}: End while leader down");
                let conv = revs
                    .numbers()
                    .into_iter()
                    .find(|&n| revs.status(n) == RevStatus::Converging)
                    .expect("converging rev for End");
                revs.ended(conv, RevStatus::RolledBack);
            }
            "Discard" => {
                let n = args[0].as_u64();
                revs.discard(n);
            }
            "Recover" => {
                // An update no revision names ends among the revisions' updates.
                assert!(*leader, "{ctx}: Recover while leader down");
                ended.push((0, "committed".to_owned()));
            }
            "Crash" => {
                assert!(*leader);
                *leader = false;
            }
            "Restart" => {
                // The update in flight went with the leader.
                *flight = None;
                assert!(!*leader);
                *leader = true;
                revs.abandon();
                *serves = match revs.current() {
                    None => 0,
                    Some(cur) => {
                        assert!(revs.numbers().contains(&cur), "{ctx}: current missing on Restart");
                        cur
                    }
                };
            }
            other => panic!("{ctx}: unhandled Revisions action {other:?}"),
        }

        // Assert full post-state agreement with TLC + C1 invariants.
        let td = post_st.get("d");
        let cur = revs.current().unwrap_or(0);
        assert_eq!(cur, td.get("cur").as_u64(), "{ctx}: cur mismatch");
        assert_eq!(*serves, post_st.get("serves").as_u64(), "{ctx}: serves mismatch");
        assert_eq!(*leader, post_st.get("leader").as_bool(), "{ctx}: leader mismatch");
        assert_eq!(flight.is_some(), td.get("active").as_bool(), "{ctx}: update in flight mismatch");

        let mut rust_revs: BTreeMap<u64, String> = BTreeMap::new();
        for n in revs.numbers() {
            rust_revs.insert(n, revs.status(n).as_str().to_owned());
        }
        let mut tla_revs: BTreeMap<u64, String> = BTreeMap::new();
        for (k, v) in td.get("revs").as_tla_int_fn() {
            tla_revs.insert(k, v.get("result").as_str().to_owned());
        }
        assert_eq!(rust_revs, tla_revs, "{ctx}: revs mismatch");

        let tla_ended: Vec<(u64, String)> = td
            .get("ended")
            .as_arr()
            .iter()
            .map(|p| {
                let a = p.as_arr();
                (a[0].as_u64(), a[1].as_str().to_owned())
            })
            .collect();
        assert_eq!(*ended, tla_ended, "{ctx}: ended mismatch");

        // C1 invariants
        if cur != 0 {
            assert_eq!(
                rust_revs.get(&cur).map(String::as_str),
                Some("converged"),
                "{ctx}: CurrentConverged violated"
            );
            assert!(
                !ended
                    .iter()
                    .any(|(n, ph)| *n == cur && (ph == "rolled_back" || ph == "abandoned")),
                "{ctx}: CurrentCommitted violated"
            );
        }
        if *leader {
            assert_eq!(*serves, cur, "{ctx}: ServesCurrent violated");
        }
        StepAction::Continue
    }
}

fn run_revisions_replay(root: &JsonValue, tmp_dir: &Path) {
    let report = ReplayDriver::new(RevisionsReplay { tmp_dir }).run(root);
    println!(
        "ok    tlc->rust convergence {}: {} traces, {} steps, actions=({}), 0 mismatches",
        report.config,
        report.traces,
        report.steps,
        report.action_names(),
    );
}
