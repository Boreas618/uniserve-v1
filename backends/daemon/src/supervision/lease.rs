//! The lease under which a member daemon runs the deployment's processes (Gray and Cheriton,
//! "Leases: An Efficient Fault-Tolerant Mechanism for Distributed File Cache Consistency", SOSP
//! 1989), so that the leader can take a lost member's launches as ended by time alone.
//!
//! The leader states the lease's term `L` in the welcome of a member that agreed on
//! `proto::LEASES` (`admin_config.node_lease`). The member sends a heartbeat every `L / 10`; the
//! leader renews each one it receives and notes the instant it received it as the last it heard
//! of the member. The member's lease runs until `L / 3` past the instant it sent the last
//! heartbeat the leader renewed; once that passes it ends every process it runs and serves no
//! more (it fences itself). The leader takes a lost member's launches as ended once `L` has
//! passed since it last heard the member.
//!
//! The leader's exec stops its renewals: from the moment it passes its connections on until the
//! next image's service goes on, no thread of the leader reads a heartbeat. Before it passes them
//! on, the leader states the exec to every member that agreed on `proto::LEADER_EXEC`
//! (`process::LeaderExec`) with the exec's deadline `D` ([`EXEC_DEADLINE`]), and from then on
//! takes such a member as lost no earlier than `L + D` past the instant it stated it
//! ([`expiry`]). The member holds its lease through the exec: it runs until `L / 3 + D` past the
//! sending of its last renewed heartbeat ([`Lease::hold`]), and ends its processes at that
//! instant if the next image renewed no heartbeat by then, as it would on any lapse. The hold
//! ends with the exec: once the next image renews a heartbeat the member sent after it took the
//! statement, the lease runs a third of the term past that heartbeat again.
//!
//! Why the hold keeps the margin: every renewal the member received before the statement renews
//! a heartbeat the member sent before the leader stated the exec, since the connection delivers
//! in order; so the held lease ends at most `L / 3 + D` after an instant that precedes the
//! statement, and the leader waits `L + D` from the statement. A later statement holds from the
//! last renewed heartbeat again rather than from the lease's end, so holds never add up beyond
//! the leader's latest floor.
//!
//! Why that is safe: the member sent the heartbeat its lease rests on no later than the leader
//! received it, so the member starts ending its processes at most `L / 3` after an instant that
//! precedes the leader's last hearing, and its supervisor sends `SIGKILL` at most
//! `TERMINATE_GRACE` later. The leader waits `L` from its last hearing. A term of at least
//! `3 * TERMINATE_GRACE` (`MIN_NODE_LEASE`) therefore leaves `L / 3` or more for the kernel to
//! reap the killed processes and for the two hosts' clocks to drift apart, which run at rates the
//! kernel keeps within a few hundred parts per million of each other. The assumptions are those of
//! every lease: clocks whose rates are bounded, and processes that end once killed.
//!
//! Every instant is the host's `CLOCK_MONOTONIC` in nanoseconds ([`monotonic_ns`]), which a
//! daemon's exec keeps, so the state crosses an exec as it stands.

use std::collections::VecDeque;
use std::time::Duration;

pub use crate::config::{DEFAULT_NODE_LEASE, MIN_NODE_LEASE};

/// [`DEFAULT_NODE_LEASE`], as a handoff from an image that stated no lease takes it.
pub(crate) fn default_node_lease() -> Duration {
    DEFAULT_NODE_LEASE
}

/// The host's `CLOCK_MONOTONIC` now, in nanoseconds since an instant the host fixes at boot.
pub(crate) fn monotonic_ns() -> u64 {
    let now = rustix::time::clock_gettime(rustix::time::ClockId::Monotonic);
    u64::try_from(now.tv_sec)
        .unwrap_or(0)
        .saturating_mul(1_000_000_000)
        .saturating_add(u64::try_from(now.tv_nsec).unwrap_or(0))
}

/// `duration` in nanoseconds, saturating.
pub(crate) fn nanos(duration: Duration) -> u64 {
    u64::try_from(duration.as_nanos()).unwrap_or(u64::MAX)
}

/// A member's side of its lease: when it sends its next heartbeat, the heartbeats it sent that the
/// leader has not renewed yet, and the instant its lease runs out unless one of them is renewed.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub(crate) struct Lease {
    /// The lease's term `L`, in nanoseconds.
    term: u64,
    /// The sequence number of the next heartbeat.
    next: u64,
    /// When the next heartbeat is due.
    beat_at: u64,
    /// Each heartbeat sent and not yet renewed: its sequence number and the instant it was sent.
    sent: VecDeque<(u64, u64)>,
    /// The instant the lease runs out: a third of the term past the sending of the last renewed
    /// heartbeat, or past that by an exec's deadline the leader stated ([`Lease::hold`]).
    until: u64,
    /// When the member sent the last heartbeat the leader renewed, or asked to join before any:
    /// the instant a hold runs from. A handoff from an image that kept none holds from its next
    /// renewal.
    #[serde(default)]
    renewed_at: u64,
    /// When the member took the statement of the leader's exec it holds its lease through, until
    /// a heartbeat sent from then on is renewed: the leader's next image serves.
    #[serde(default)]
    held_since: Option<u64>,
}

impl Lease {
    /// The lease of term `term` a member holds from `granted`, the instant it asked to join: the
    /// leader's welcome grants the lease as a renewal of that ask.
    pub(crate) fn new(term: Duration, granted: u64) -> Self {
        let term = nanos(term);
        Self {
            term,
            next: 1,
            beat_at: granted,
            sent: VecDeque::new(),
            until: granted.saturating_add(term / 3),
            renewed_at: granted,
            held_since: None,
        }
    }

    /// The heartbeat to send at `now`, when one is due: its sequence number, which the leader's
    /// renewal names.
    pub(crate) fn beat(&mut self, now: u64) -> Option<u64> {
        if now < self.beat_at {
            return None;
        }
        let sequence = self.next;
        self.next += 1;
        self.sent.push_back((sequence, now));
        self.beat_at = now.saturating_add(self.term / 10);
        Some(sequence)
    }

    /// Takes the leader's renewal of heartbeat `sequence`: the lease runs until a third of the
    /// term past the instant that heartbeat was sent, and the earlier heartbeats are renewed with
    /// it. A renewal of a heartbeat not awaited changes nothing. A heartbeat sent since the
    /// member took a statement of the leader's exec ends the hold ([`Lease::hold`]): the leader's
    /// next image serves, and the lease runs a third of the term past that heartbeat alone.
    pub(crate) fn renewed(&mut self, sequence: u64) {
        let Some(&(_, sent)) = self.sent.iter().find(|(sent, _)| *sent == sequence) else {
            return;
        };
        self.sent.retain(|(sent, _)| *sent > sequence);
        self.renewed_at = self.renewed_at.max(sent);
        let renewed_until = sent.saturating_add(self.term / 3);
        if self.held_since.is_some_and(|since| sent >= since) {
            self.held_since = None;
            self.until = renewed_until;
        } else {
            self.until = self.until.max(renewed_until);
        }
    }

    /// Takes, at `now`, the leader's statement that it executes its next image within `deadline`
    /// (`process::LeaderExec`): the lease runs until a third of the term and `deadline` past the
    /// sending of the last renewed heartbeat, through an exec that renews nothing, and ends then
    /// unless the next image renewed a heartbeat sent from `now` on. A lease already held further
    /// changes nothing.
    pub(crate) fn hold(&mut self, now: u64, deadline: Duration) {
        let held = self
            .renewed_at
            .saturating_add(self.term / 3)
            .saturating_add(nanos(deadline));
        self.until = self.until.max(held);
        self.held_since = Some(now);
    }

    /// Whether the lease ran out at `now`: the member is to end every process it runs.
    pub(crate) fn expired(&self, now: u64) -> bool {
        now >= self.until
    }

    /// How long from `now` until the lease next needs the member: its next heartbeat or its end.
    pub(crate) fn wait(&self, now: u64) -> Duration {
        Duration::from_nanos(self.beat_at.min(self.until).saturating_sub(now))
    }
}

/// How long a leader's exec may take, from its statement to the members until the next image's
/// service renews their heartbeats again: confirming that the next image reads the handoff, which
/// is bounded by `CONFIRM_TIMEOUT` (60 s), executing it or, when that fails, this image again,
/// and the image's start up to its service, which reads nothing of the file system it was
/// installed on: the image runs from a copy resident in the host's memory
/// (`service::image::resident`). A member holds its lease for that long past its usual end
/// ([`Lease::hold`]).
pub(crate) const EXEC_DEADLINE: Duration = Duration::from_secs(120);

/// The leader's floor for a member it stated an exec to at `stated`, a leader's instant: the
/// term `term` and [`EXEC_DEADLINE`] past it, which [`expiry`] takes the member's lost launches
/// as ended no earlier than.
pub(crate) fn exec_floor(stated: u64, term: Duration) -> u64 {
    stated
        .saturating_add(nanos(term))
        .saturating_add(nanos(EXEC_DEADLINE))
}

/// The instant a lost member's launches are taken as ended at the leader: the term `term` past
/// `heard`, the instant the leader last heard the member, and no earlier than `held`, the floor
/// of the last exec the leader stated to it ([`exec_floor`], 0 for none).
pub(crate) fn expiry(heard: u64, term: Duration, held: u64) -> u64 {
    heard.saturating_add(nanos(term)).max(held)
}

#[cfg(test)]
mod tests {
    use super::*;

    const TERM: Duration = Duration::from_secs(30);
    const SECOND: u64 = 1_000_000_000;

    /// A member beats every tenth of the term, and its lease runs a third of the term past the
    /// sending of the last heartbeat the leader renewed, however late the renewal arrives; a
    /// member whose heartbeats go unrenewed runs out a third of the term after the last renewed.
    #[test]
    fn a_lease_runs_a_third_of_its_term_past_its_last_renewed_heartbeat() {
        let mut lease = Lease::new(TERM, 100 * SECOND);
        assert_eq!(lease.beat(100 * SECOND), Some(1));
        assert_eq!(
            lease.beat(101 * SECOND),
            None,
            "the next beat is due at 103 s"
        );
        assert_eq!(lease.beat(103 * SECOND), Some(2));

        // The renewal of the second heartbeat arrives at 112 s: the lease runs to 113 s.
        lease.renewed(2);
        assert!(!lease.expired(112 * SECOND));
        assert!(lease.expired(113 * SECOND));

        // A stale renewal of the first heartbeat, already renewed with the second, changes
        // nothing; nor does one of a heartbeat never sent.
        lease.renewed(1);
        lease.renewed(9);
        assert!(lease.expired(113 * SECOND));

        // Without a renewal since, the lease's end is what the member waits for next once its
        // heartbeats are sent.
        assert_eq!(lease.beat(106 * SECOND), Some(3));
        assert_eq!(lease.wait(106 * SECOND), Duration::from_secs(3));
        assert_eq!(lease.beat(109 * SECOND), Some(4));
        assert_eq!(lease.wait(112 * SECOND), Duration::from_secs(0));
    }

    /// The leader's expiry of a lost member is the whole term past its last hearing, which comes
    /// no earlier than the sending of the heartbeat the member's lease rests on: the member's
    /// lease runs out two thirds of the term before the leader takes its launches as ended.
    #[test]
    fn the_leaders_expiry_follows_the_members_end_by_two_thirds_of_the_term() {
        let mut lease = Lease::new(TERM, 0);
        let sent_at = 5 * SECOND;
        lease.beat(sent_at);
        lease.renewed(1);
        let heard = sent_at + SECOND / 2;
        let end = (0..)
            .map(|second| second * SECOND)
            .find(|now| lease.expired(*now))
            .unwrap();
        assert_eq!(expiry(heard, TERM, 0) - end, 20 * SECOND + SECOND / 2);
    }

    /// A member the leader stated its exec to holds its lease the exec's deadline past a third of
    /// the term from its last renewed heartbeat, and the leader's floor from the statement falls
    /// two thirds of the term after that end. The next image's renewal of a heartbeat sent before
    /// the statement keeps the hold; one sent since ends it. A second statement holds from the
    /// last renewed heartbeat again, not from the first hold's end.
    #[test]
    fn a_held_lease_ends_the_exec_s_deadline_late_and_before_the_leader_s_floor() {
        let third = nanos(TERM) / 3;
        let mut lease = Lease::new(TERM, 0);
        let sent_at = 5 * SECOND;
        assert_eq!(lease.beat(sent_at), Some(1));
        lease.renewed(1);
        // A heartbeat on its way as the leader stops renewing.
        assert_eq!(lease.beat(8 * SECOND), Some(2));

        // The leader states the exec at 9 s, and the member takes the statement at once.
        let stated = 9 * SECOND;
        lease.hold(stated, EXEC_DEADLINE);
        let held_end = sent_at + third + nanos(EXEC_DEADLINE);
        assert!(!lease.expired(held_end - 1));
        assert!(lease.expired(held_end));
        let floor = exec_floor(stated, TERM);
        assert_eq!(expiry(sent_at, TERM, floor), floor);
        assert_eq!(floor - held_end, 2 * third + (stated - sent_at));

        // The exec lasts 30 s. The next image renews the heartbeat sent before the statement,
        // which keeps the hold, then one sent during the exec, which ends it.
        assert_eq!(lease.beat(36 * SECOND), Some(3));
        lease.renewed(2);
        assert!(!lease.expired(held_end - 1));
        lease.renewed(3);
        assert!(!lease.expired(36 * SECOND + third - 1));
        assert!(lease.expired(36 * SECOND + third));

        // A second exec stated at once holds from the heartbeat renewed at 36 s.
        lease.hold(37 * SECOND, EXEC_DEADLINE);
        let second_end = 36 * SECOND + third + nanos(EXEC_DEADLINE);
        assert!(!lease.expired(second_end - 1));
        assert!(lease.expired(second_end));
    }
}
