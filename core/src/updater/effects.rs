//! The effects' reading accessors, the responses made by consuming them, and the identities
//! their ends carry.

use super::types::*;

impl Done {
    fn of(ticket: Ticket, effect: Effect, outcome: Outcome, now_ns: u64) -> Input {
        Input::Done {
            done: Self {
                ticket,
                effect,
                outcome,
            },
            now_ns,
        }
    }

    /// The effect this reports the end of.
    pub fn effect(&self) -> &Effect {
        &self.effect
    }

    /// How the effect ended.
    pub fn outcome(&self) -> &Outcome {
        &self.outcome
    }

    /// A response rebuilt from a recorded trace, which only verification builds replay.
    #[cfg(any(test, feature = "verification"))]
    pub fn replayed(ticket: Ticket, effect: Effect, outcome: Outcome) -> Self {
        Self {
            ticket,
            effect,
            outcome,
        }
    }
}

/// Effects rebuilt from a recorded trace, which only verification builds replay against the
/// backend that carries them out.
#[cfg(any(test, feature = "verification"))]
pub mod replayed {
    use super::{Claim, Command, EngineCommand, Scope, Spawn, Stop, Ticket};

    pub fn spawn(
        ticket: Ticket,
        index: usize,
        host: &str,
        group: &str,
        rank: u32,
        launch: u64,
    ) -> Spawn {
        Spawn {
            ticket,
            index,
            host: host.to_owned(),
            group: group.to_owned(),
            rank,
            launch,
        }
    }

    pub fn command(host: &str, launch: u64, command: EngineCommand) -> Command {
        Command {
            host: host.to_owned(),
            launch,
            command,
        }
    }

    pub fn stop(ticket: Ticket, group: &str, launch: u64) -> Stop {
        Stop {
            ticket,
            group: group.to_owned(),
            launch,
        }
    }

    pub fn claim(
        ticket: Ticket,
        host: &str,
        epoch: u64,
        scopes: Vec<Scope>,
        retire: Vec<u64>,
        release: Vec<Scope>,
    ) -> Claim {
        Claim {
            ticket,
            host: host.to_owned(),
            epoch,
            scopes,
            retire,
            release,
        }
    }
}

impl CopySource {
    pub fn host(&self) -> &str {
        &self.host
    }

    /// The node holds the source, as of `now_ns`.
    pub fn copied(self, now_ns: u64) -> Input {
        Done::of(
            self.ticket,
            Effect::CopySource { host: self.host },
            Outcome::Done,
            now_ns,
        )
    }

    /// The node holds no copy, for `reason`.
    pub fn failed(self, reason: String, now_ns: u64) -> Input {
        let outcome = Outcome::Failed(reason);
        Done::of(
            self.ticket,
            Effect::CopySource { host: self.host },
            outcome,
            now_ns,
        )
    }
}

impl Spawn {
    /// The index of the target launch in the update's plan.
    pub fn index(&self) -> usize {
        self.index
    }

    pub fn host(&self) -> &str {
        &self.host
    }

    pub fn group(&self) -> &str {
        &self.group
    }

    pub fn rank(&self) -> u32 {
        self.rank
    }

    pub fn launch(&self) -> u64 {
        self.launch
    }

    fn done(self, outcome: Outcome, now_ns: u64) -> Input {
        let effect = Effect::Spawn {
            index: self.index,
            host: self.host,
            launch: self.launch,
        };
        Done::of(self.ticket, effect, outcome, now_ns)
    }

    /// The node started the engine.
    pub fn started(self, now_ns: u64) -> Input {
        self.done(Outcome::Done, now_ns)
    }

    /// The node refused the spawn for `reason` and started nothing.
    pub fn refused(self, reason: String, now_ns: u64) -> Input {
        self.done(Outcome::Failed(reason), now_ns)
    }

    /// Whether the node started the engine is unknown, for `reason`.
    pub fn lost(self, reason: String, now_ns: u64) -> Input {
        self.done(Outcome::Unknown(reason), now_ns)
    }
}

impl Command {
    pub fn host(&self) -> &str {
        &self.host
    }

    pub fn launch(&self) -> u64 {
        self.launch
    }

    pub fn command(&self) -> &EngineCommand {
        &self.command
    }

    /// The command did not reach the engine, for `reason`.
    pub fn undelivered(self, reason: String, now_ns: u64) -> Input {
        // A generation command names its update, which its end names in turn: the updater takes
        // the loss of an earlier update's command, which ended, as nothing to the update in
        // flight.
        let update = match self.command {
            EngineCommand::Prepare { update, .. }
            | EngineCommand::Switch { update, .. }
            | EngineCommand::Commit { update }
            | EngineCommand::Rollback { update, .. } => Some(update),
            EngineCommand::Promote { .. }
            | EngineCommand::Drain { .. }
            | EngineCommand::Grow { .. } => None,
        };
        let effect = Effect::Command {
            host: self.host,
            launch: self.launch,
            update,
        };
        // A command's delivery is not awaited, so it carries no ticket the updater tracks: the
        // updater checks it against the engines of its update instead.
        Done::of(0, effect, Outcome::Failed(reason), now_ns)
    }
}

impl Stop {
    pub fn group(&self) -> &str {
        &self.group
    }

    pub fn launch(&self) -> u64 {
        self.launch
    }

    /// The process's node reaped it: nothing of it runs.
    pub fn exited(self, now_ns: u64) -> Input {
        Done::of(
            self.ticket,
            Effect::Stop {
                launch: self.launch,
            },
            Outcome::Done,
            now_ns,
        )
    }

    /// The process was not proven ended, for `reason`: no node reaped it in time, or its node
    /// was lost.
    pub fn unknown(self, reason: String, now_ns: u64) -> Input {
        let outcome = Outcome::Unknown(reason);
        Done::of(
            self.ticket,
            Effect::Stop {
                launch: self.launch,
            },
            outcome,
            now_ns,
        )
    }
}

impl Claim {
    pub fn host(&self) -> &str {
        &self.host
    }

    pub fn epoch(&self) -> u64 {
        self.epoch
    }

    pub fn scopes(&self) -> &[Scope] {
        &self.scopes
    }

    pub fn retire(&self) -> &[u64] {
        &self.retire
    }

    pub fn release(&self) -> &[Scope] {
        &self.release
    }

    fn done(self, outcome: Outcome, now_ns: u64) -> Input {
        let effect = Effect::Claim {
            host: self.host,
            epoch: self.epoch,
        };
        Done::of(self.ticket, effect, outcome, now_ns)
    }

    /// The node holds the claim.
    pub fn claimed(self, now_ns: u64) -> Input {
        self.done(Outcome::Done, now_ns)
    }

    /// The node refused the claim for `reason`, or whether it holds it is unknown.
    pub fn refused(self, reason: String, now_ns: u64) -> Input {
        self.done(Outcome::Failed(reason), now_ns)
    }
}

impl Publish {
    pub fn host(&self) -> &str {
        &self.host
    }

    pub fn epoch(&self) -> u64 {
        self.epoch
    }

    fn done(self, outcome: Outcome, now_ns: u64) -> Input {
        let effect = Effect::Publish {
            host: self.host,
            epoch: self.epoch,
        };
        Done::of(self.ticket, effect, outcome, now_ns)
    }

    /// The node published the epoch.
    pub fn published(self, now_ns: u64) -> Input {
        self.done(Outcome::Done, now_ns)
    }

    /// The node did not publish it, for `reason`.
    pub fn failed(self, reason: String, now_ns: u64) -> Input {
        self.done(Outcome::Failed(reason), now_ns)
    }
}

impl KeepWeights {
    pub fn host(&self) -> &str {
        &self.host
    }

    pub fn epoch(&self) -> u64 {
        self.epoch
    }

    pub fn to_host(&self) -> bool {
        self.to_host
    }

    fn done(self, outcome: Outcome, now_ns: u64) -> Input {
        let effect = Effect::KeepWeights {
            host: self.host,
            epoch: self.epoch,
        };
        Done::of(self.ticket, effect, outcome, now_ns)
    }

    /// The node kept the weights, moving `moved_bytes` to host storage; `refused` says why it
    /// kept them on the GPUs instead, when it did.
    pub fn kept(self, moved_bytes: u64, refused: String, now_ns: u64) -> Input {
        self.done(
            Outcome::Kept {
                moved_bytes,
                refused,
            },
            now_ns,
        )
    }

    /// The node did not keep them, for `reason`.
    pub fn failed(self, reason: String, now_ns: u64) -> Input {
        self.done(Outcome::Failed(reason), now_ns)
    }
}

impl Relaunch {
    pub fn host(&self) -> &str {
        &self.host
    }

    /// The launch of the previous epoch's engine to start again.
    pub fn launch(&self) -> u64 {
        self.launch
    }

    /// The launch of the scheduler node of the engine's world.
    pub fn head(&self) -> u64 {
        self.head
    }

    /// The engine started again at launch `launch`. Every start is a new process of a new launch
    /// generation, so a start stated at the launch this relaunch replaces is no start: it ends
    /// the relaunch as failed, and the replica serves nothing.
    pub fn started(self, launch: u64, now_ns: u64) -> Input {
        let effect = Effect::Relaunch {
            launch: self.launch,
        };
        let outcome = if launch == self.launch {
            Outcome::Failed(fmt_restated_launch(launch))
        } else {
            Outcome::Started(launch)
        };
        Done::of(self.ticket, effect, outcome, now_ns)
    }

    /// The engine did not start again, for `reason`: its replica serves nothing.
    pub fn failed(self, reason: String, now_ns: u64) -> Input {
        let effect = Effect::Relaunch {
            launch: self.launch,
        };
        Done::of(self.ticket, effect, Outcome::Failed(reason), now_ns)
    }

    /// The engine did not start again, for `reason`, while the target engines of launches
    /// `targets` still serve its replica. Unless the update failed on a wrong value a target
    /// computed ([`FailureKind::Incorrect`]), they keep serving the replica on the target epoch
    /// ([`Output::TargetServes`]); otherwise the replica serves nothing, as after
    /// [`Self::failed`].
    pub fn failed_beside(self, reason: String, targets: Vec<u64>, now_ns: u64) -> Input {
        let effect = Effect::Relaunch {
            launch: self.launch,
        };
        Done::of(
            self.ticket,
            effect,
            Outcome::FailedBeside { reason, targets },
            now_ns,
        )
    }
}

impl Revoke {
    /// The launch of the target engine to revoke.
    pub fn launch(&self) -> u64 {
        self.launch
    }

    /// The target epoch the engine serves.
    pub fn epoch(&self) -> u64 {
        self.epoch
    }

    /// The ticket identifying this revocation effect.
    pub fn ticket(&self) -> Ticket {
        self.ticket
    }

    /// The engine was revoked: no replica routes to its epoch, its requests ended and its
    /// storage's leases were revoked.
    pub fn revoked(self, now_ns: u64) -> Input {
        let effect = Effect::Revoke {
            launch: self.launch,
        };
        Done::of(self.ticket, effect, Outcome::Done, now_ns)
    }

    /// The engine was not revoked, for `reason`: its target epoch's storage stays held and the
    /// rollback continues without reclaiming it.
    pub fn failed(self, reason: String, now_ns: u64) -> Input {
        let effect = Effect::Revoke {
            launch: self.launch,
        };
        Done::of(self.ticket, effect, Outcome::Failed(reason), now_ns)
    }
}

impl Restart {
    /// The ordinal of the replica whose engine starts again.
    pub fn replica(&self) -> u64 {
        self.replica
    }

    /// The host of the engine holding the replica's first rank.
    pub fn host(&self) -> &str {
        &self.host
    }

    /// The epoch the engine starts at.
    pub fn epoch(&self) -> u64 {
        self.epoch
    }

    /// The replica's engine started at launch `launch` and serves the epoch.
    pub fn started(self, launch: u64, now_ns: u64) -> Input {
        let effect = Effect::Restart {
            replica: self.replica,
        };
        Done::of(self.ticket, effect, Outcome::Started(launch), now_ns)
    }

    /// The replica's engine did not start, for `reason`: the replica serves nothing.
    pub fn failed(self, reason: String, now_ns: u64) -> Input {
        let effect = Effect::Restart {
            replica: self.replica,
        };
        Done::of(self.ticket, effect, Outcome::Failed(reason), now_ns)
    }
}

impl Program {
    pub fn host(&self) -> &str {
        &self.host
    }

    /// The launch of the engine holding the replica's first rank.
    pub fn launch(&self) -> u64 {
        self.launch
    }

    /// Whether the engine builds the target's modules, which every other replica then installs.
    pub fn builds(&self) -> bool {
        self.build
    }

    /// Whether the engine executes the serving program again.
    pub fn restores(&self) -> bool {
        self.restore
    }

    fn done(self, outcome: Outcome, now_ns: u64) -> Input {
        let effect = Effect::Program {
            launch: self.launch,
            restore: self.restore,
        };
        Done::of(self.ticket, effect, outcome, now_ns)
    }

    /// The engine executes the program from its next step.
    pub fn swapped(self, now_ns: u64) -> Input {
        self.done(Outcome::Done, now_ns)
    }

    /// The engine found the program's modules computing otherwise on the devices than the ones
    /// it executes: a generation's change, which it did not take.
    pub fn declined(self, now_ns: u64) -> Input {
        self.done(Outcome::Declined, now_ns)
    }

    /// The engine did not take the program, or whether it did is unknown, for `reason`.
    pub fn failed(self, reason: String, now_ns: u64) -> Input {
        self.done(Outcome::Failed(reason), now_ns)
    }
}

impl HoldSanitizer {
    pub fn host(&self) -> &str {
        &self.host
    }

    /// The launch of the serving world's scheduler engine whose sanitizer is held or released.
    pub fn launch(&self) -> u64 {
        self.launch
    }

    /// Whether the updater asks to hold (`true`) or release (`false`) the sanitizer.
    pub fn held(&self) -> bool {
        self.held
    }

    fn finish(self, outcome: Outcome, now_ns: u64) -> Input {
        let effect = Effect::HoldSanitizer {
            launch: self.launch,
            held: self.held,
        };
        Done::of(self.ticket, effect, outcome, now_ns)
    }

    /// The serving engine completed the hold or release of its sanitizer.
    pub fn done(self, now_ns: u64) -> Input {
        self.finish(Outcome::Done, now_ns)
    }

    /// The serving engine did not hold or release its sanitizer, for `reason`.
    pub fn failed(self, reason: String, now_ns: u64) -> Input {
        self.finish(Outcome::Failed(reason), now_ns)
    }
}
/// Why a relaunch stated started at the launch it replaces is no start.
fn fmt_restated_launch(launch: u64) -> String {
    format!(
        "the start was stated at launch generation {launch}, the one it replaces: no engine started"
    )
}

// =============================================================================
// Public projection helpers & daemon adapter types (outside `verus!`)
// =============================================================================

impl Failure {
    /// Creates a new failure value carrying a caller-supplied sub-kind `tag`.
    pub fn with_tag(kind: FailureKind, reason: String, tag: impl Into<String>) -> Self {
        Self {
            kind,
            reason,
            tag: Some(tag.into()),
        }
    }
}

// The identities effects and their ends carry, read by the backends that record them (the
// convergence trace states each effect and each end by its ticket).

impl Done {
    /// The identity of the effect this reports the end of: 0 for a command's undelivery, which
    /// carries none.
    pub fn ticket(&self) -> Ticket {
        self.ticket
    }
}

impl CopySource {
    pub fn ticket(&self) -> Ticket {
        self.ticket
    }
}

impl Spawn {
    pub fn ticket(&self) -> Ticket {
        self.ticket
    }
}

impl Stop {
    pub fn ticket(&self) -> Ticket {
        self.ticket
    }
}

impl Claim {
    pub fn ticket(&self) -> Ticket {
        self.ticket
    }
}

impl Publish {
    pub fn ticket(&self) -> Ticket {
        self.ticket
    }
}

impl KeepWeights {
    pub fn ticket(&self) -> Ticket {
        self.ticket
    }
}

impl Relaunch {
    pub fn ticket(&self) -> Ticket {
        self.ticket
    }
}

impl Restart {
    pub fn ticket(&self) -> Ticket {
        self.ticket
    }
}

impl Program {
    pub fn ticket(&self) -> Ticket {
        self.ticket
    }
}

impl HoldSanitizer {
    pub fn ticket(&self) -> Ticket {
        self.ticket
    }
}
