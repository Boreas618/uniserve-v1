//! The deployments' KV policies on this server (`specs/kv-cache.md` §5): one instance of each
//! deployment's policy module, hosted by the unified package registry (`registry`) through the
//! `uniserve::kv::KvPolicy` interface at its two hooks.
//!
//! - **Handoff**, on the decode side's server, for every prefill-to-decode handoff
//!   ([`Request::Handoff`](::storage::protocol::Request::Handoff)): the policy chooses how the
//!   full pages reach the decode replica. The response is local, a call into the instance on the
//!   server's own thread, so the handoff's critical path takes no network hop.
//! - **Tiering**, every period on the leader node's server
//!   ([`KvProgram::tiering`]): the policy reads the cluster directory, which that server holds
//!   (`crate::directory`: every node's device and host pages, and Mooncake Store's), and gives
//!   the moves to make. The server carries out what it can itself: a copy of a host page of its
//!   own node into Mooncake Store, through its connector. A page on a device moves through the
//!   engine that maps it, a page read into host memory takes a block only a scheduler's prefetch
//!   allocates, and a page of another node is that node's server's to move, so every other move
//!   is skipped with its reason.
//!
//! The server checks every output and takes the default rule on one it cannot use: a handoff
//! pushes over the first transport both sides have. A policy that fails (a panic, past its fuel
//! or memory, a trap) ends its instance and the default rules take over until its head sets a
//! policy again; what it decided before stays. What the policy logs, its end and every output
//! the server refused or skipped are kept as records its head drains
//! ([`Request::ProgramRecords`](::storage::protocol::Request::ProgramRecords)) into the
//! deployment's `events` table.
//!
//! The policy's state is saved with its arguments as `<name>.state` in the directory its head
//! names (`{"args": ..., "state": ...}`) after every period, before a new instance replaces it,
//! and when the server ends or hands over to a successor. A new instance is restored from it when
//! it was saved under the same arguments and decodes as the policy's state type; otherwise it is
//! configured anew from its arguments.

#[cfg(feature = "kv-programs")]
mod host {
    use std::collections::{HashMap, VecDeque};
    use std::io;
    use std::os::fd::{AsFd, BorrowedFd};
    use std::path::{Path as FilePath, PathBuf};
    use std::sync::{Arc, Mutex};
    use std::time::{Duration, SystemTime};

    use ::storage::protocol::{KvProgram, ProgramEvent, ProgramRecord, ProgramStart};
    use registry::{Access, Budget, Error, Instance, Level, Module, Objects};
    use uniserve::kv::{Directory, Handoff, Key, Location, Move, Path, Medium, Tiering, Transport};
    use uniserve::objects::LogObject;
    use uniserve::time::Instant;

    use crate::timer::Timer;

/// The interface and key under which KV policies register (`uniserve::register::kv`).
const KV_POLICY: &str = "KvPolicy";
const KV_KEY: &str = "kv";

/// Method dispatch indices of `uniserve::kv::KvPolicy` in declaration order.
const CONFIGURE: u32 = 0;
const HANDOFF: u32 = 1;
const TIERING: u32 = 2;
const SAVE: u32 = 3;
const RESTORE: u32 = 4;

/// What each call into a KV policy runs within. A tiering step decodes the directory, a
/// thousand pages of keys in a few hundred kilobytes, well within 200M instructions and 256 MiB.
const BUDGET: Budget = Budget {
    fuel: 200_000_000,
    memory: 256 << 20,
    deadline_ms: 5_000,
};

/// The most records a deployment's policy keeps for its head; past it the oldest go.
const RECORDS: usize = 4096;

/// Native `Log` base object for a KV policy: captures structured log records for its head.
#[derive(Clone)]
pub(crate) struct Logs {
    program: String,
    records: Arc<Mutex<Vec<ProgramRecord>>>,
}

impl Logs {
    fn new(program: String) -> Self {
        Self {
            program,
            records: Arc::new(Mutex::new(Vec::new())),
        }
    }

    fn drain(&self) -> Vec<ProgramRecord> {
        let mut records = self
            .records
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        std::mem::take(&mut *records)
    }
}

impl LogObject for Logs {
    fn log(&mut self, level: u32, text: &str) {
        let Some(level) = Level::from_wire(level) else {
            return;
        };
        let event = ProgramEvent::Log {
            level,
            text: text.to_owned(),
        };
        let mut records = self
            .records
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        records.push(record(&self.program, event));
    }
}

/// A record of `program` now.
fn record(program: &str, event: ProgramEvent) -> ProgramRecord {
    ProgramRecord {
        time: now(),
        program: program.to_owned(),
        event,
    }
}

/// Nanoseconds since the Unix epoch: the deployment's clock.
fn now() -> u64 {
    SystemTime::now()
        .duration_since(SystemTime::UNIX_EPOCH)
        .map_or(0, |since| {
            u64::try_from(since.as_nanos()).unwrap_or(u64::MAX)
        })
}

/// One deployment's KV policy on this server.
struct Running {
    /// What its head set.
    setup: KvProgram,
    /// The instance; `None` once it ended, until the head sets a policy again.
    instance: Option<Instance>,
    /// Shared log sink attached as `LogObject` to `instance`.
    logs: Logs,
    /// Fires every period: the tiering step, and the save of the state.
    timer: Timer,
    /// What the head has not drained yet, oldest first.
    records: VecDeque<ProgramRecord>,
}

impl Running {
    /// Keeps `records`, the oldest going past [`RECORDS`].
    fn keep(&mut self, records: impl IntoIterator<Item = ProgramRecord>) {
        self.records.extend(records);
        let excess = self.records.len().saturating_sub(RECORDS);
        self.records.drain(..excess);
    }

    /// Moves what the instance logged into the records.
    fn collect(&mut self) {
        let logged = self.logs.drain();
        self.keep(logged);
    }

    /// Records `event` of the policy.
    fn note(&mut self, event: ProgramEvent) {
        let noted = record(&self.setup.name, event);
        self.keep([noted]);
    }

    /// Ends the instance after `error`, recording why.
    fn end(&mut self, error: &Error) {
        self.collect();
        self.instance = None;
        let reason = error.to_string();
        tracing::warn!(program = %self.setup.name, %reason, "the KV program ended");
        self.note(ProgramEvent::Ended { reason });
    }

    /// Calls method `method` on the registered `KvPolicy`; `None` when none runs or it ended.
    fn call<A: serde::Serialize, O: serde::de::DeserializeOwned>(
        &mut self,
        method: u32,
        arguments: &A,
    ) -> Option<O> {
        let stepped = self
            .instance
            .as_mut()?
            .call::<A, O>(KV_POLICY, KV_KEY, method, arguments);
        match stepped {
            Ok(output) => {
                self.collect();
                Some(output)
            }
            Err(error) => {
                self.end(&error);
                None
            }
        }
    }

    /// Saves the instance's state under the policy's name, atomically: a crash leaves the
    /// previous state or this one. An instance that fails to save ends.
    fn save(&mut self) {
        let Some(instance) = self.instance.as_mut() else {
            return;
        };
        let state = match instance.call::<(), Result<Vec<u8>, String>>(KV_POLICY, KV_KEY, SAVE, &())
        {
            Ok(Ok(state)) => state,
            Ok(Err(reason)) => {
                self.end(&Error::Call(reason));
                return;
            }
            Err(error) => {
                self.end(&error);
                return;
            }
        };
        let written = write_state(
            &self.setup.state,
            &self.setup.name,
            &self.setup.args,
            &state,
        );
        if let Err(error) = written {
            tracing::warn!(program = %self.setup.name, %error, "the KV program's state was not saved");
        }
    }
}

/// The file the state of the policy `name` is saved in.
fn state_file(directory: &FilePath, name: &str) -> PathBuf {
    directory.join(format!("{name}.state"))
}

/// A policy's state as its file holds it: the arguments it ran with, and the JSON of its state.
#[derive(serde::Serialize, serde::Deserialize)]
struct Snapshot {
    args: serde_json::Value,
    state: serde_json::Value,
}

/// Writes `state`, the reply of `KvPolicy::save`, as the saved state of `name`, created from
/// `args`, in `directory`: a temporary file renamed over it once synced.
fn write_state(
    directory: &FilePath,
    name: &str,
    args: &serde_json::Value,
    state: &[u8],
) -> io::Result<()> {
    let snapshot = Snapshot {
        args: args.clone(),
        state: serde_json::from_slice(state)?,
    };
    std::fs::create_dir_all(directory)?;
    let temporary = directory.join(format!(".{name}.state.new"));
    std::fs::write(&temporary, serde_json::to_vec(&snapshot)?)?;
    std::fs::File::open(&temporary)?.sync_all()?;
    std::fs::rename(&temporary, state_file(directory, name))
}

/// The state of `setup`'s policy saved under the arguments it now has, as `KvPolicy::restore`
/// takes it; `None` when none was saved, or it was saved under other arguments.
///
/// # Errors
///
/// The file cannot be read, or holds no saved state.
fn read_state(setup: &KvProgram) -> Result<Option<Vec<u8>>, String> {
    let file = state_file(&setup.state, &setup.name);
    let text = match std::fs::read(&file) {
        Ok(text) => text,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(format!("reading {}: {error}", file.display())),
    };
    let snapshot: Snapshot = serde_json::from_slice(&text)
        .map_err(|error| format!("{} holds no saved state: {error}", file.display()))?;
    if snapshot.args != setup.args {
        return Ok(None);
    }
    serde_json::to_vec(&snapshot.state)
        .map(Some)
        .map_err(|error| error.to_string())
}

/// The deployments' KV policies.
#[derive(Default)]
pub(crate) struct Programs {
    running: HashMap<String, Running>,
    /// The holder number the pool knows the last move by: each move holds its copies under a
    /// number of its own.
    next_holder: u64,
    /// Each move under way: its deployment, the connector tasks still running and the keys
    /// whose pages did not all arrive.
    moves: HashMap<u64, (String, usize, Vec<Key>)>,
}

/// A move of the tiering hook that this server carries out: copies of host pages into
/// Mooncake Store.
pub(crate) struct Upload {
    pub(crate) keys: Vec<::storage::protocol::Key>,
}

impl Programs {
    /// Runs `setup` as `deployment`'s KV policy, or none (see
    /// [`Request::Program`](::storage::protocol::Request::Program)).
    ///
    /// # Errors
    ///
    /// The reason the module does not load, registers no `KvPolicy`, or refuses the arguments;
    /// nothing changed then.
    pub(crate) fn set(
        &mut self,
        deployment: &str,
        setup: Option<KvProgram>,
    ) -> Result<Option<ProgramStart>, String> {
        let Some(setup) = setup else {
            if let Some(mut running) = self.running.remove(deployment) {
                running.save();
            }
            return Ok(None);
        };
        let period = Duration::from_millis(setup.period_ms.max(1));

        // The same module, name and arguments: the instance goes on with the new period and
        // hooks. An instance that ended is started again.
        if let Some(running) = self.running.get_mut(deployment)
            && running.instance.is_some()
            && running.setup.module == setup.module
            && running.setup.name == setup.name
            && running.setup.args == setup.args
        {
            running.setup = setup;
            running
                .timer
                .arm(period)
                .map_err(|error| error.to_string())?;
            return Ok(Some(ProgramStart::Kept));
        }

        // Compile and instantiate before saving or replacing the existing policy so an invalid
        // module leaves the running policy untouched.
        let module = Module::new(&setup.module).map_err(|error| error.to_string())?;
        let logs = Logs::new(setup.name.clone());
        let mut objects = Objects::new();
        objects.register_service::<dyn LogObject>(Box::new(logs.clone()), Access::Write);
        let mut instance =
            Instance::new(&module, objects, BUDGET).map_err(|error| error.to_string())?;
        if instance.table().resolve(KV_POLICY, KV_KEY).is_none() {
            return Err("the module registers no KvPolicy at `kv`".to_owned());
        }

        // The instance this one replaces leaves its state for it.
        if let Some(running) = self.running.get_mut(deployment) {
            running.save();
        }
        let start = initialize(&mut instance, &setup)?;
        let timer = Timer::new().map_err(|error| error.to_string())?;
        timer.arm(period).map_err(|error| error.to_string())?;

        let records = self
            .running
            .remove(deployment)
            .map(|running| running.records)
            .unwrap_or_default();
        tracing::info!(deployment, program = %setup.name, ?start, "the KV program runs");
        self.running.insert(
            deployment.to_owned(),
            Running {
                setup,
                instance: Some(instance),
                logs,
                timer,
                records,
            },
        );
        Ok(Some(start))
    }

    /// How the full pages of `handoff` reach the decode replica: `deployment`'s policy's path
    /// when the handoff can take it, and otherwise a push over the first transport both sides
    /// have.
    ///
    /// # Errors
    ///
    /// The sides have no transport in common: the tail is pushed or read whatever the full
    /// pages do.
    pub(crate) fn handoff(&mut self, deployment: &str, handoff: &Handoff) -> Result<Path, String> {
        let Some(&transport) = handoff.transports.first() else {
            return Err("the two sides of the handoff have no transport in common".to_owned());
        };
        let default = Path::Push(transport);
        let Some(running) = self.running.get_mut(deployment) else {
            return Ok(default);
        };
        let Some(path) = running.call::<_, Path>(HANDOFF, &(handoff,)) else {
            return Ok(default);
        };

        match refusal(handoff, path) {
            None => Ok(path),
            Some(reason) => {
                running.note(ProgramEvent::Refused {
                    hook: "handoff".to_owned(),
                    reason,
                });
                Ok(default)
            }
        }
    }

    /// What every policy logged and how its outputs fared, of `deployment`, since the last call.
    pub(crate) fn drain(&mut self, deployment: &str) -> Vec<ProgramRecord> {
        self.running
            .get_mut(deployment)
            .map(|running| running.records.drain(..).collect())
            .unwrap_or_default()
    }

    /// The timers of the policies, which the server's loop waits on.
    pub(crate) fn timers(&self) -> impl Iterator<Item = BorrowedFd<'_>> {
        self.running.values().map(|running| running.timer.as_fd())
    }

    /// The deployments whose period came, each armed for its next: each policy's state is saved,
    /// and the deployments returned step their tiering hook.
    pub(crate) fn due(&mut self) -> Vec<String> {
        let mut tiering = Vec::new();
        for (deployment, running) in &mut self.running {
            if !running.timer.fired() {
                continue;
            }
            let period = Duration::from_millis(running.setup.period_ms.max(1));
            if let Err(error) = running.timer.arm(period) {
                tracing::warn!(deployment, %error, "the KV program's period is not armed again");
            }
            if running.setup.tiering && running.instance.is_some() {
                tiering.push(deployment.clone());
            } else {
                running.save();
            }
        }
        tiering
    }

    /// One tiering step of `deployment`'s policy over `directory`, the cluster directory with
    /// this node first, and its state saved after it: the moves this server carries out. Every
    /// other move is recorded, refused when the directory has no such place, skipped when it is
    /// one this server cannot move between.
    pub(crate) fn tiering(&mut self, deployment: &str, directory: Directory) -> Upload {
        let mut upload = Upload { keys: Vec::new() };
        let Some(running) = self.running.get_mut(deployment) else {
            return upload;
        };
        let tiering = Tiering {
            time: Instant::from_nanos(now()),
            directory,
        };
        let moves = running.call::<_, Vec<Move>>(TIERING, &(&tiering,));
        running.save();

        for found in moves.unwrap_or_default() {
            match carry(&tiering.directory, found) {
                Ok(key) => upload.keys.push(::storage::protocol::Key(key.0)),
                Err(event) => running.note(event),
            }
        }
        upload
    }

    /// Records, of `deployment`'s policy, that the move of `key` was skipped, and why.
    pub(crate) fn skipped(
        &mut self,
        deployment: &str,
        key: &::storage::protocol::Key,
        reason: &str,
    ) {
        if let Some(running) = self.running.get_mut(deployment) {
            let reason = format!("{}: {reason}", key.hex());
            running.note(ProgramEvent::Skipped { reason });
        }
    }

    /// A holder number for a move of `deployment`'s, whose pool holds the copies it writes.
    pub(crate) fn holder(&mut self) -> u64 {
        self.next_holder += 1;
        self.next_holder
    }

    /// A move holding its copies under `holder` started `tasks` connector tasks.
    pub(crate) fn moving(&mut self, deployment: &str, holder: u64, tasks: usize) {
        self.moves
            .insert(holder, (deployment.to_owned(), tasks, Vec::new()));
    }

    /// A connector task of the move under `holder` ended, each page of `keys` moved as
    /// `results` states. Returns the deployment whose pool holds the move's copies once its last
    /// task ended, when the holds end.
    pub(crate) fn moved(
        &mut self,
        holder: u64,
        keys: &[::storage::protocol::Key],
        results: &[bool],
    ) -> Option<String> {
        let (_, tasks, failed) = self.moves.get_mut(&holder)?;
        *tasks = tasks.saturating_sub(1);
        let missed = keys
            .iter()
            .zip(results.iter().chain(std::iter::repeat(&false)))
            .filter(|(_, moved)| !**moved)
            .map(|(key, _)| Key(key.0));
        failed.extend(missed);
        if *tasks > 0 {
            return None;
        }

        let (deployment, _, failed) = self.moves.remove(&holder)?;
        if !failed.is_empty() {
            let reason = format!(
                "{} page(s) of the move did not reach Mooncake Store",
                failed.len()
            );
            if let Some(running) = self.running.get_mut(&deployment) {
                running.note(ProgramEvent::Skipped { reason });
            }
        }
        Some(deployment)
    }

    /// Saves every policy's state: the server ends or hands over.
    pub(crate) fn save_all(&mut self) {
        for running in self.running.values_mut() {
            running.save();
        }
    }

    /// Every deployment's policy as its head set it, which a successor runs again.
    pub(crate) fn setups(&self) -> Vec<(String, KvProgram)> {
        self.running
            .iter()
            .map(|(deployment, running)| (deployment.clone(), running.setup.clone()))
            .collect()
    }

    /// The policies a predecessor ran, each restored from the state it saved before it passed
    /// over; one that no longer loads is left out, logged.
    pub(crate) fn resume(setups: Vec<(String, KvProgram)>) -> Self {
        let mut programs = Self::default();
        for (deployment, setup) in setups {
            if let Err(error) = programs.set(&deployment, Some(setup)) {
                tracing::warn!(deployment, %error, "the predecessor's KV program does not run again");
            }
        }
        programs
    }
}

/// Initializes `instance` for `setup`: restores from state saved under its arguments when that
/// state decodes as the policy's state type, and configures it from its arguments otherwise.
fn initialize(instance: &mut Instance, setup: &KvProgram) -> Result<ProgramStart, String> {
    if let Some(saved) = read_state(setup)? {
        match instance.call::<(&[u8],), Result<(), String>>(
            KV_POLICY,
            KV_KEY,
            RESTORE,
            &(&saved[..],),
        ) {
            Ok(Ok(())) => return Ok(ProgramStart::Restored),
            // A state of another schema is a previous version's: configure anew.
            Ok(Err(reason)) => {
                tracing::info!(program = %setup.name, %reason, "the saved state is not the program's type");
            }
            Err(error) => return Err(error.to_string()),
        }
    }
    let args = serde_json::to_vec(&setup.args).map_err(|error| error.to_string())?;
    match instance.call::<(&[u8],), Result<(), String>>(KV_POLICY, KV_KEY, CONFIGURE, &(&args[..],))
    {
        Ok(Ok(())) => Ok(ProgramStart::Created),
        Ok(Err(reason)) => Err(reason),
        Err(error) => Err(error.to_string()),
    }
}

/// Why `handoff` cannot take `path`; `None` when it can.
fn refusal(handoff: &Handoff, path: Path) -> Option<String> {
    match path {
        Path::Push(transport) | Path::Read(transport)
            if !handoff.transports.contains(&transport) =>
        {
            Some(format!(
                "{} is not a transport both sides have",
                transport_name(transport)
            ))
        }
        Path::Push(_) | Path::Read(_) => None,
        Path::Pull(Medium::Device) => {
            Some("a pull reads the node's host memory or Mooncake Store, never a device".to_owned())
        }
        Path::Pull(tier) => {
            let held = handoff
                .found
                .iter()
                .filter(|found| found.tier == tier)
                .map(|found| found.pages)
                .max()
                .unwrap_or(0);
            (held < handoff.pages).then(|| {
                format!(
                    "the {tier:?} tier holds {held} of the {} full pages",
                    handoff.pages
                )
            })
        }
    }
}

fn transport_name(transport: Transport) -> &'static str {
    match transport {
        Transport::Nixl => "NIXL",
        Transport::Mooncake => "Mooncake Transfer Engine",
    }
}

/// What the server does with `found`, a move of the tiering hook over `directory`: the key of a
/// host page of this node it copies into Mooncake Store, or the event the policy is told instead:
/// `Refused` for a move between places the directory does not have, `Skipped` for a move this
/// server cannot make.
fn carry(directory: &Directory, found: Move) -> Result<Key, ProgramEvent> {
    let refused = |reason| ProgramEvent::Refused {
        hook: "tiering".to_owned(),
        reason,
    };
    let skipped = |reason| ProgramEvent::Skipped { reason };
    let Move {
        key,
        from,
        to,
        copy,
    } = found;
    let named = |location: Location| directory.nodes.get(location.node).map(|node| &node.name);
    let (Some(_), Some(_)) = (named(from), named(to)) else {
        return Err(refused(format!(
            "the move of {key:?} names a node the directory of {} node(s) does not",
            directory.nodes.len()
        )));
    };
    if from == to {
        return Err(refused(format!("the move of {key:?} goes nowhere")));
    }
    let local = |location: Location| location.node == 0;
    match (from.tier, to.tier) {
        (Medium::Host, Medium::Store) if local(from) => {
            if !copy {
                tracing::debug!(
                    ?key,
                    "the host copy stays until the pool evicts it: a move to Mooncake Store copies"
                );
            }
            Ok(key)
        }
        (Medium::Device, _) | (_, Medium::Device) => Err(skipped(format!(
            "the move of {key:?} touches device memory, which only its engine moves"
        ))),
        (_, Medium::Host) => Err(skipped(format!(
            "the move of {key:?} reads into host memory, whose blocks only a scheduler's prefetch \
             allocates"
        ))),
        (Medium::Host, Medium::Store) => Err(skipped(format!(
            "the move of {key:?} copies a host page of node {}, whose own server holds it",
            from.node
        ))),
        _ => Err(skipped(format!(
            "the move of {key:?} goes between nodes or out of Mooncake Store, which no server \
             carries out"
        ))),
    }
}

impl Drop for Programs {
    /// The server ends: every policy leaves its state for the next instance.
    fn drop(&mut self) {
        self.save_all();
    }
}
}

#[cfg(feature = "kv-programs")]
pub(crate) use host::{Programs, Upload};

/// Default no-wasm KV policy stub (`specs/core.md` C6): Storage Server holds OS/memory state
/// only and executes zero wasm package code.
#[cfg(not(feature = "kv-programs"))]
mod host {
    use std::os::fd::BorrowedFd;

    use ::storage::protocol::{KvProgram, ProgramRecord, ProgramStart};
    use uniserve::kv::{Directory, Handoff, Path};

    /// A move of the tiering hook (always empty when wasm KV programs are hosted outside
    /// Storage Server).
    pub(crate) struct Upload {
        pub(crate) keys: Vec<::storage::protocol::Key>,
    }

    /// Stateless default KV policy rules (no wasm execution inside Storage Server).
    #[derive(Default)]
    pub(crate) struct Programs {
        next_holder: u64,
    }

    impl Programs {
        pub(crate) fn set(
            &mut self,
            _deployment: &str,
            setup: Option<KvProgram>,
        ) -> Result<Option<ProgramStart>, String> {
            match setup {
                None => Ok(None),
                Some(_) => Err(
                    "in-process KV wasm programs are disabled in Storage Server; enable feature \
                     `kv-programs` or host policies in engine packages"
                        .to_owned(),
                ),
            }
        }

        pub(crate) fn handoff(
            &mut self,
            _deployment: &str,
            handoff: &Handoff,
        ) -> Result<Path, String> {
            let Some(&transport) = handoff.transports.first() else {
                return Err("the two sides of the handoff have no transport in common".to_owned());
            };
            Ok(Path::Push(transport))
        }

        pub(crate) fn drain(&mut self, _deployment: &str) -> Vec<ProgramRecord> {
            Vec::new()
        }

        pub(crate) fn timers(&self) -> impl Iterator<Item = BorrowedFd<'_>> {
            std::iter::empty()
        }

        pub(crate) fn due(&mut self) -> Vec<String> {
            Vec::new()
        }

        pub(crate) fn tiering(&mut self, _deployment: &str, _directory: Directory) -> Upload {
            Upload { keys: Vec::new() }
        }

        pub(crate) fn skipped(
            &mut self,
            _deployment: &str,
            _key: &::storage::protocol::Key,
            _reason: &str,
        ) {
        }

        pub(crate) fn holder(&mut self) -> u64 {
            self.next_holder += 1;
            self.next_holder
        }

        pub(crate) fn moving(&mut self, _deployment: &str, _holder: u64, _tasks: usize) {}

        pub(crate) fn moved(
            &mut self,
            _holder: u64,
            _keys: &[::storage::protocol::Key],
            _results: &[bool],
        ) -> Option<String> {
            None
        }

        pub(crate) fn save_all(&mut self) {}

        pub(crate) fn setups(&self) -> Vec<(String, KvProgram)> {
            Vec::new()
        }

        pub(crate) fn resume(_setups: Vec<(String, KvProgram)>) -> Self {
            Self::default()
        }
    }
}

#[cfg(not(feature = "kv-programs"))]
pub(crate) use host::Programs;
