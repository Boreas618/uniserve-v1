//! A POSIX session (`setsid(2)`) as the unit a supervised process ends as.
//!
//! A supervised process (an engine) leads a session of its own, and every process it starts stays
//! in that session, including one that leads a process group of its own (a compile job): signalling
//! the leader's process group alone leaves those groups running. [`signal`] reaches every process
//! group of the session, and [`members`] names what still runs of it, which is what a supervisor
//! waits on before it counts the session as ended.
//!
//! A session is named by its leader's process id. The id names the session only while the leader
//! is unreaped (a zombie keeps its id): the caller either is the leader's parent and has not
//! reaped it, or holds a pidfd of it and has checked that it is still unreaped. Neither function
//! reaps or waits.

/// One process of a session other than its leader: its process id and its process group.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Member {
    /// The process's id.
    pub pid: libc::pid_t,
    /// The process group it belongs to, which may be one of its own inside the session.
    pub group: libc::pid_t,
}

/// Every process of the session `leader` leads but `leader` itself that has not exited, as
/// `/proc` states them now. Empty when `/proc` cannot be read or the session holds the leader
/// alone.
///
/// A member that exited but is not reaped yet (a zombie) is not one: it runs nothing and holds
/// nothing of the host but its id, and only its parent reaps it, which need not be in the
/// session or be anyone the caller can wait for (a profiler's launcher that adopted the
/// session's orphans as their subreaper and never reaps them). Counting it would keep the
/// session from ending for as long as that parent lives.
#[must_use]
pub fn members(leader: libc::pid_t) -> Vec<Member> {
    let Ok(entries) = std::fs::read_dir("/proc") else {
        return Vec::new();
    };
    entries
        .filter_map(|entry| {
            let pid: libc::pid_t = entry.ok()?.file_name().to_str()?.parse().ok()?;
            if pid == leader {
                return None;
            }
            let stat = std::fs::read_to_string(format!("/proc/{pid}/stat")).ok()?;
            // The fields after the parenthesized command name: state, parent, process group,
            // session (proc(5)); the name may hold spaces and parentheses, so it is cut at the
            // last ") ".
            let mut fields = stat.rsplit_once(") ")?.1.split(' ');
            // `Z` is a zombie, `X` a process being reaped: neither runs again.
            let exited = matches!(fields.next()?, "Z" | "X");
            let group: libc::pid_t = fields.nth(1)?.parse().ok()?;
            let session: libc::pid_t = fields.next()?.parse().ok()?;
            (session == leader && !exited).then_some(Member { pid, group })
        })
        .collect()
}

/// Sends `signal` to every process group of the session `leader` leads: the leader's own group
/// and each group a member leads inside it. A group that is gone is skipped. Returns the members
/// the signal was sent towards, as [`members`] read them.
pub fn signal(leader: libc::pid_t, signal: libc::c_int) -> Vec<Member> {
    let members = members(leader);
    signal_groups(leader, &members, signal);
    members
}

/// Sends `signal` to the process group of `leader` and to every other group among `members`, as
/// [`members`] read them: for a caller that checks between the read and the signal that `leader`
/// is still unreaped, so the groups it read are still the session's.
pub fn signal_groups(leader: libc::pid_t, members: &[Member], signal: libc::c_int) {
    let mut groups = vec![leader];
    for member in members {
        if !groups.contains(&member.group) {
            groups.push(member.group);
        }
    }
    for group in groups {
        // SAFETY: the call takes integers only; a group that no longer exists fails with ESRCH,
        // which leaves nothing to signal.
        let _ = unsafe { libc::kill(-group, signal) };
    }
}
