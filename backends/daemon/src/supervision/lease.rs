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

/// The least lease a deployment of several nodes may state: three times the grace the
/// supervisor gives a process between `SIGTERM` and `SIGKILL` ([`super::supervisor::TERMINATE_GRACE`]),
/// which leaves a third of the lease for the kernel to reap what was killed and for the clocks
/// to drift.
pub const MIN_NODE_LEASE: Duration =
    Duration::from_secs(3 * super::supervisor::TERMINATE_GRACE.as_secs());

/// The lease a deployment states when it states none (`admin_config.node_lease`).
pub const DEFAULT_NODE_LEASE: Duration = MIN_NODE_LEASE;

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
    /// heartbeat.
    until: u64,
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
    /// it. A renewal of a heartbeat not awaited changes nothing.
    pub(crate) fn renewed(&mut self, sequence: u64) {
        let Some(&(_, sent)) = self.sent.iter().find(|(sent, _)| *sent == sequence) else {
            return;
        };
        self.sent.retain(|(sent, _)| *sent > sequence);
        self.until = self.until.max(sent.saturating_add(self.term / 3));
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

/// The instant a lost member's launches are taken as ended at the leader: the term `term` past
/// `heard`, the instant the leader last heard the member.
pub(crate) fn expiry(heard: u64, term: Duration) -> u64 {
    heard.saturating_add(nanos(term))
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
        assert_eq!(expiry(heard, TERM) - end, 20 * SECOND + SECOND / 2);
    }
}
