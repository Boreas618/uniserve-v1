//! Verified pure helpers of the updater: string formatting, clones, comparisons, sorted
//! `Vec` sets and maps, and the layout and scope questions of a plan.

use vstd::prelude::*;

#[cfg(verus_keep_ghost)]
use super::spec::{SpecEpochRecord, spec_holds};
use super::types::*;

verus! {


pub(super) fn stage_eq(a: Stage, b: Stage) -> (res: bool)
    ensures
        res <==> (a == b),
{
    match (a, b) {
        (Stage::Preparing, Stage::Preparing)
        | (Stage::Switching, Stage::Switching)
        | (Stage::Trial, Stage::Trial)
        | (Stage::Committed, Stage::Committed)
        | (Stage::RolledBack, Stage::RolledBack)
        | (Stage::Abandoned, Stage::Abandoned) => true,
        _ => false,
    }
}

pub(super) fn epoch_status_eq(a: EpochRecordState, b: EpochRecordState) -> (res: bool)
    ensures
        res <==> (a == b),
{
    match (a, b) {
        (EpochRecordState::Preparing, EpochRecordState::Preparing)
        | (EpochRecordState::Serving, EpochRecordState::Serving)
        | (EpochRecordState::Trial, EpochRecordState::Trial)
        | (EpochRecordState::Released, EpochRecordState::Released) => true,
        _ => false,
    }
}

pub(super) fn str_eq(a: &str, b: &str) -> (res: bool)
    ensures
        res <==> (a@ == b@),
{
    let ab = a.as_bytes();
    let bb = b.as_bytes();
    proof {
        assert(ab@ == vstd::utf8::encode_utf8(a@));
        assert(bb@ == vstd::utf8::encode_utf8(b@));
    }
    if ab.len() != bb.len() {
        return false;
    }
    let mut i: usize = 0;
    while i < ab.len()
        invariant
            0 <= i <= ab@.len(),
            ab@.len() == bb@.len(),
            ab@ == vstd::utf8::encode_utf8(a@),
            bb@ == vstd::utf8::encode_utf8(b@),
            forall|k: int| 0 <= k < i ==> ab@[k] == bb@[k],
        decreases ab@.len() - i,
    {
        if ab[i] != bb[i] {
            return false;
        }
        i = i + 1;
    }
    proof {
        assert(ab@ =~= bb@);
        vstd::utf8::encode_utf8_valid_utf8(a@);
        vstd::utf8::encode_utf8_valid_utf8(b@);
        vstd::utf8::encode_utf8_decode_utf8(a@);
        vstd::utf8::encode_utf8_decode_utf8(b@);
        assert(vstd::utf8::decode_utf8(ab@) == a@);
        assert(vstd::utf8::decode_utf8(bb@) == b@);
    }
    true
}

/// Lexicographical UTF-8 byte comparison matching `str::cmp` / `BTreeSet<String>` ordering.
pub(super) fn str_lt(a: &str, b: &str) -> bool {
    let ab = a.as_bytes();
    let bb = b.as_bytes();
    let min_len = if ab.len() < bb.len() { ab.len() } else { bb.len() };
    let mut i: usize = 0;
    while i < min_len
        invariant
            0 <= i <= min_len,
            min_len <= ab@.len(),
            min_len <= bb@.len(),
        decreases min_len - i,
    {
        if ab[i] != bb[i] {
            return ab[i] < bb[i];
        }
        i = i + 1;
    }
    ab.len() < bb.len()
}

pub(super) fn push_u64(out: &mut String, n: u64) {
    if n == 0 {
        out.push('0');
        return;
    }
    let mut digits: Vec<char> = Vec::new();
    let mut rem = n;
    while rem > 0
        decreases rem,
    {
        let d = rem % 10;
        let ch = match d {
            0 => '0',
            1 => '1',
            2 => '2',
            3 => '3',
            4 => '4',
            5 => '5',
            6 => '6',
            7 => '7',
            8 => '8',
            _ => '9',
        };
        digits.push(ch);
        rem = rem / 10;
    }
    let mut i = digits.len();
    while i > 0
        invariant
            0 <= i <= digits@.len(),
        decreases i,
    {
        i = i - 1;
        out.push(digits[i]);
    }
}

pub(super) fn drain_failure(reason: String) -> (res: Failure)
    ensures
        res.kind == FailureKind::Fault,
{
    let mut tag = String::new();
    tag.push_str("drain_fault");
    Failure {
        kind: FailureKind::Fault,
        reason,
        tag: Some(tag),
    }
}

pub(super) fn fmt_host_msg(host: &str, msg: &str) -> String {
    let mut out = String::new();
    out.push_str(host);
    out.push_str(": ");
    out.push_str(msg);
    out
}

pub(super) fn fmt_build_mismatch(host: &str, build: &str, expected: &str) -> String {
    let mut out = String::new();
    out.push_str("the engine on ");
    out.push_str(host);
    out.push_str(" runs build ");
    out.push_str(build);
    out.push_str(", the epoch runs ");
    out.push_str(expected);
    out
}

pub(super) fn fmt_stale_modules(host: &str, held: u64, expected: u64) -> String {
    let mut out = String::new();
    out.push_str("the promoted engine on ");
    out.push_str(host);
    out.push_str(" executes generation ");
    push_u64(&mut out, held);
    out.push_str(" and the epoch's is ");
    push_u64(&mut out, expected);
    out.push_str(": requests are not moved onto modules the epoch does not serve");
    out
}

pub(super) fn fmt_process_exit(launch: u64, host: &str, status: &str, reason: &str) -> String {
    let mut out = String::new();
    out.push_str("the engine of launch generation ");
    push_u64(&mut out, launch);
    out.push_str(" on ");
    out.push_str(host);
    out.push_str(" exited (");
    out.push_str(status);
    out.push_str(")");
    if !reason.is_empty() {
        out.push_str(": ");
        out.push_str(reason);
    }
    out
}

pub(super) fn fmt_target_unstarted(launch: u64, reason: &str) -> String {
    let mut out = String::new();
    out.push_str("the target engine of launch generation ");
    push_u64(&mut out, launch);
    out.push_str(", lost on trial, did not start again: ");
    out.push_str(reason);
    out
}

pub(super) fn fmt_storage_kept(epoch: u64) -> String {
    let mut out = String::new();
    out.push_str("epoch ");
    push_u64(&mut out, epoch);
    out.push_str(": its engines were not proven ended, so its storage stays held");
    out
}

pub(super) fn fmt_stop_unproven(launch: u64, reason: &str) -> String {
    let mut out = String::new();
    out.push_str("the stop of the engine of launch generation ");
    push_u64(&mut out, launch);
    out.push_str(" proved no end: ");
    out.push_str(reason);
    out
}

pub(super) fn fmt_undelivered(launch: u64, host: &str, reason: &str) -> String {
    let mut out = String::new();
    out.push_str("a command did not reach the engine of launch generation ");
    push_u64(&mut out, launch);
    out.push_str(" on ");
    out.push_str(host);
    out.push_str(": ");
    out.push_str(reason);
    out
}

/// Why the replica whose previous engine did not start again, for `reason`, serves the target
/// epoch: the targets of launches `targets` go on serving it.
pub(super) fn fmt_kept_on_target(reason: &str, targets: &[u64]) -> String {
    let mut out = String::new();
    out.push_str(reason);
    out.push_str("; the target engines of launch generations ");
    let mut i: usize = 0;
    while i < targets.len()
        invariant
            0 <= i <= targets@.len(),
        decreases targets@.len() - i,
    {
        if i > 0 {
            out.push_str(", ");
        }
        push_u64(&mut out, targets[i]);
        i = i + 1;
    }
    out.push_str(" serve its replica");
    out
}

/// What an effect's end states of why it did not take place, or of what the node refused.
pub(super) fn outcome_reason(outcome: Outcome) -> String {
    match outcome {
        Outcome::Failed(reason) | Outcome::Unknown(reason) => reason,
        Outcome::FailedBeside { reason, .. } => reason,
        Outcome::Kept { refused, .. } => refused,
        Outcome::Declined => {
            let mut out = String::new();
            out.push_str("its modules compute otherwise on the devices");
            out
        }
        Outcome::Done | Outcome::Started(_) => String::new(),
    }
}

/// `parts` joined by `; `.
pub(super) fn join_strings(parts: &[String]) -> String {
    let mut out = String::new();
    let mut i: usize = 0;
    while i < parts.len()
        invariant
            0 <= i <= parts@.len(),
        decreases parts@.len() - i,
    {
        if i > 0 {
            out.push_str("; ");
        }
        out.push_str(parts[i].as_str());
        i = i + 1;
    }
    out
}

/// Why a retention of epochs did not keep their weights: an engine of theirs not proven ended.
pub(super) fn fmt_retention_unproven(unproven: &[String]) -> String {
    let mut out = String::new();
    out.push_str("the weights are not kept, since an engine of the epochs was not proven ended: ");
    let joined = join_strings(unproven);
    out.push_str(joined.as_str());
    out
}

/// Why update program replica `launch` on `host` failed: it did not take the target's program.
pub(super) fn fmt_program_failed(launch: u64, reason: &str) -> String {
    let mut out = String::new();
    out.push_str("the engine of launch generation ");
    push_u64(&mut out, launch);
    out.push_str(" did not take the program: ");
    out.push_str(reason);
    out
}

/// What a failed restore of replica `launch` leaves: it may still execute the target's program.
pub(super) fn fmt_program_kept(launch: u64, reason: &str) -> String {
    let mut out = String::new();
    out.push_str("; the engine of launch generation ");
    push_u64(&mut out, launch);
    out.push_str(" was not shown to execute the serving program again, and may execute the target's: ");
    out.push_str(reason);
    out
}

/// Why replica `replica` of a recovery serves nothing: its engine did not start.
pub(super) fn fmt_restart_failed(replica: u64, reason: &str) -> String {
    let mut out = String::new();
    out.push_str("replica ");
    push_u64(&mut out, replica);
    out.push_str(" did not start: ");
    out.push_str(reason);
    out
}

/// A copy of `src`'s engines, each by its host and launch.
pub(super) fn clone_replicas_of(src: &[(String, u64)]) -> (res: Vec<(String, u64)>)
    ensures
        res@.len() == src@.len(),
{
    let mut out: Vec<(String, u64)> = Vec::new();
    let mut i: usize = 0;
    while i < src.len()
        invariant
            0 <= i <= src@.len(),
            out@.len() == i,
        decreases src@.len() - i,
    {
        out.push((clone_string(&src[i].0), src[i].1));
        i = i + 1;
    }
    out
}

pub(super) fn clone_unserved(src: &[(u64, String)]) -> (res: Vec<(u64, String)>)
    ensures
        res@.len() == src@.len(),
{
    let mut out: Vec<(u64, String)> = Vec::new();
    let mut i: usize = 0;
    while i < src.len()
        invariant
            0 <= i <= src@.len(),
            out@.len() == i,
        decreases src@.len() - i,
    {
        out.push((src[i].0, clone_string(&src[i].1)));
        i = i + 1;
    }
    out
}

/// All `(ticket, id)` pairs in `pending` other than `ticket`, and whether `ticket` was present.
pub(super) fn filter_ticket_pairs(
    pending: &[(EffectId, u64)],
    ticket: EffectId,
) -> (res: (Vec<(EffectId, u64)>, bool))
    ensures
        res.0@.len() <= pending@.len(),
        !res.1 ==> res.0@.len() == pending@.len(),
{
    let mut rest: Vec<(EffectId, u64)> = Vec::new();
    let mut found = false;
    let mut i: usize = 0;
    while i < pending.len()
        invariant
            0 <= i <= pending@.len(),
            rest@.len() <= i,
            !found ==> rest@.len() == i,
        decreases pending@.len() - i,
    {
        if pending[i].0 == ticket {
            found = true;
        } else {
            rest.push(pending[i]);
        }
        i = i + 1;
    }
    (rest, found)
}

/// All `u64` values (tickets or launches) in `items` other than `target`, and whether `target` was present.
pub(super) fn filter_u64(items: &[u64], target: u64) -> (res: (Vec<u64>, bool))
    ensures
        res.0@.len() <= items@.len(),
        !res.1 ==> res.0@.len() == items@.len(),
{
    let mut rest: Vec<u64> = Vec::new();
    let mut found = false;
    let mut i: usize = 0;
    while i < items.len()
        invariant
            0 <= i <= items@.len(),
            rest@.len() <= i,
            !found ==> rest@.len() == i,
        decreases items@.len() - i,
    {
        if items[i] == target {
            found = true;
        } else {
            rest.push(items[i]);
        }
        i = i + 1;
    }
    (rest, found)
}

#[cfg(any(test, feature = "verification", verus_keep_ghost))]
pub(super) fn fmt_ended_active(number: u64) -> String {
    let mut out = String::new();
    out.push_str("ended update ");
    push_u64(&mut out, number);
    out.push_str(" still occupies active slot");
    out
}

pub(super) fn sat_add(a: u64, b: u64) -> (res: u64)
    ensures
        res == (if a <= u64::MAX - b { (a + b) as u64 } else { u64::MAX }),
{
    if a <= u64::MAX - b {
        a + b
    } else {
        u64::MAX
    }
}

pub(super) fn sat_sub(a: u64, b: u64) -> u64 {
    if a >= b {
        a - b
    } else {
        0
    }
}

pub(super) fn clone_string(s: &String) -> (res: String)
    ensures
        res@ == s@,
{
    s.as_str().to_owned()
}

pub(super) fn clone_opt_string(s: &Option<String>) -> (res: Option<String>)
    ensures
        res.is_some() == s.is_some(),
        match (s, res) {
            (Some(a), Some(b)) => a@ == b@,
            _ => true,
        },
{
    match s {
        Some(v) => Some(clone_string(v)),
        None => None,
    }
}

pub(super) fn clone_failure(f: &Failure) -> Failure {
    Failure {
        kind: f.kind,
        reason: clone_string(&f.reason),
        tag: clone_opt_string(&f.tag),
    }
}

pub(super) fn clone_opt_failure(f: &Option<Failure>) -> Option<Failure> {
    match f {
        Some(v) => Some(clone_failure(v)),
        None => None,
    }
}

pub(super) fn clone_scope(s: &WorkerId) -> (res: WorkerId)
    ensures
        res.group@ == s.group@,
        res.rank == s.rank,
{
    WorkerId {
        group: clone_string(&s.group),
        rank: s.rank,
    }
}

pub(super) fn clone_scopes(src: &[WorkerId]) -> Vec<WorkerId> {
    let mut out: Vec<WorkerId> = Vec::new();
    let mut i: usize = 0;
    while i < src.len()
        invariant
            0 <= i <= src@.len(),
        decreases src@.len() - i,
    {
        out.push(clone_scope(&src[i]));
        i = i + 1;
    }
    out
}

pub(super) fn clone_node(n: &Node) -> (res: Node)
    ensures
        res.host@ == n.host@,
        res.rank == n.rank,
        res.launch == n.launch,
        res.head == n.head,
        res.generation == n.generation,
        res.layout@ == n.layout@,
        res.shares == n.shares,
        res.epoch == n.epoch,
{
    Node {
        host: clone_string(&n.host),
        rank: n.rank,
        launch: n.launch,
        head: n.head,
        generation: n.generation,
        scopes: clone_scopes(n.scopes.as_slice()),
        layout: clone_string(&n.layout),
        shares: n.shares,
        epoch: n.epoch,
    }
}

/// Whether an optional update failure treats the trial's outputs as untrusted.
pub(super) fn opt_failure_untrusted(f: &Option<Failure>) -> (res: bool)
    ensures
        res == match f {
            Some(failure) => failure.kind.spec_untrusted(),
            None => false,
        },
{
    match f {
        Some(failure) => failure.kind.is_untrusted(),
        None => false,
    }
}

pub(super) fn clone_nodes(src: &[Node]) -> (res: Vec<Node>)
    ensures
        res@.len() == src@.len(),
{
    let mut out: Vec<Node> = Vec::new();
    let mut i: usize = 0;
    while i < src.len()
        invariant
            0 <= i <= src@.len(),
            out@.len() == i,
        decreases src@.len() - i,
    {
        out.push(clone_node(&src[i]));
        i = i + 1;
    }
    out
}

pub(super) fn clone_string_vec(src: &[String]) -> (res: Vec<String>)
    ensures
        res@.len() == src@.len(),
{
    let mut out: Vec<String> = Vec::new();
    let mut i: usize = 0;
    while i < src.len()
        invariant
            0 <= i <= src@.len(),
            out@.len() == i,
        decreases src@.len() - i,
    {
        out.push(clone_string(&src[i]));
        i = i + 1;
    }
    out
}

pub(super) fn clone_u64_vec(src: &[u64]) -> (res: Vec<u64>)
    ensures
        res@ =~= src@,
{
    let mut out: Vec<u64> = Vec::new();
    let mut i: usize = 0;
    while i < src.len()
        invariant
            0 <= i <= src@.len(),
            out@.len() == i,
            forall|k: int| 0 <= k < i ==> out@[k] == src@[k],
        decreases src@.len() - i,
    {
        out.push(src[i]);
        i = i + 1;
    }
    out
}

pub(super) fn clone_usize_vec(src: &[usize]) -> (res: Vec<usize>)
    ensures
        res@ =~= src@,
{
    let mut out: Vec<usize> = Vec::new();
    let mut i: usize = 0;
    while i < src.len()
        invariant
            0 <= i <= src@.len(),
            out@.len() == i,
            forall|k: int| 0 <= k < i ==> out@[k] == src@[k],
        decreases src@.len() - i,
    {
        out.push(src[i]);
        i = i + 1;
    }
    out
}

/// A copy of the program effects in flight `src`.
pub(super) fn clone_pending(src: &[(EffectId, usize, bool)]) -> (res: Vec<(EffectId, usize, bool)>)
    ensures
        res@ =~= src@,
{
    let mut out: Vec<(EffectId, usize, bool)> = Vec::new();
    let mut i: usize = 0;
    while i < src.len()
        invariant
            0 <= i <= src@.len(),
            out@.len() == i,
            forall|k: int| 0 <= k < i ==> out@[k] == src@[k],
        decreases src@.len() - i,
    {
        out.push(src[i]);
        i = i + 1;
    }
    out
}

pub(super) fn clone_epoch_record(r: &EpochRecord) -> (res: EpochRecord)
    ensures
        res.status == r.status,
        res.modules@ == r.modules@,
        res.generation == r.generation,
        res.previous.is_some() == r.previous.is_some(),
{
    EpochRecord {
        status: r.status,
        modules: clone_string(&r.modules),
        previous: clone_opt_string(&r.previous),
        generation: r.generation,
    }
}

pub(super) fn clone_unavailable_mark(m: &UnavailableMark) -> (res: UnavailableMark)
    ensures
        res.digest@ == m.digest@,
        res.epoch == m.epoch,
        res.reason@ == m.reason@,
        res.at_ns == m.at_ns,
{
    UnavailableMark {
        digest: clone_string(&m.digest),
        epoch: m.epoch,
        reason: clone_string(&m.reason),
        at_ns: m.at_ns,
    }
}

pub(super) fn scope_eq(a: &WorkerId, b: &WorkerId) -> (res: bool)
    ensures
        res <==> (a.group@ == b.group@ && a.rank == b.rank),
{
    a.rank == b.rank && str_eq(a.group.as_str(), b.group.as_str())
}

pub(super) fn scopes_contains(scopes: &[WorkerId], target: &WorkerId) -> bool {
    let mut i: usize = 0;
    while i < scopes.len()
        invariant
            0 <= i <= scopes@.len(),
        decreases scopes@.len() - i,
    {
        if scope_eq(&scopes[i], target) {
            return true;
        }
        i = i + 1;
    }
    false
}

pub(super) fn str_vec_contains(v: &[String], target: &str) -> bool {
    let mut i: usize = 0;
    while i < v.len()
        invariant
            0 <= i <= v@.len(),
        decreases v@.len() - i,
    {
        if str_eq(v[i].as_str(), target) {
            return true;
        }
        i = i + 1;
    }
    false
}

pub(super) fn u64_vec_contains(v: &[u64], target: u64) -> bool {
    let mut i: usize = 0;
    while i < v.len()
        invariant
            0 <= i <= v@.len(),
        decreases v@.len() - i,
    {
        if v[i] == target {
            return true;
        }
        i = i + 1;
    }
    false
}

/// The values of `v` but `x`, in order.
pub(super) fn u64_vec_without(v: &[u64], x: u64) -> Vec<u64> {
    let mut rest: Vec<u64> = Vec::new();
    let mut i: usize = 0;
    while i < v.len()
        invariant
            0 <= i <= v@.len(),
        decreases v@.len() - i,
    {
        if v[i] != x {
            rest.push(v[i]);
        }
        i = i + 1;
    }
    rest
}

pub(super) fn u64_vec_extend(dst: &mut Vec<u64>, src: &[u64]) {
    let mut i: usize = 0;
    while i < src.len()
        invariant
            0 <= i <= src@.len(),
        decreases src@.len() - i,
    {
        dst.push(src[i]);
        i = i + 1;
    }
}

/// Whether `unserved` names the engine of launch `launch`.
pub(super) fn unserved_names(unserved: &[(u64, String)], launch: u64) -> bool {
    let mut i: usize = 0;
    while i < unserved.len()
        invariant
            0 <= i <= unserved@.len(),
        decreases unserved@.len() - i,
    {
        if unserved[i].0 == launch {
            return true;
        }
        i = i + 1;
    }
    false
}

pub(super) fn str_set_insert_sorted(v: &mut Vec<String>, item: String) {
    let mut i: usize = 0;
    while i < v.len()
        invariant
            0 <= i <= v@.len(),
        decreases v@.len() - i,
    {
        if str_eq(v[i].as_str(), item.as_str()) {
            return;
        }
        if str_lt(item.as_str(), v[i].as_str()) {
            v.insert(i, item);
            return;
        }
        i = i + 1;
    }
    v.push(item);
}

pub(super) fn u64_set_insert_sorted(v: &mut Vec<u64>, item: u64) {
    let mut i: usize = 0;
    while i < v.len()
        invariant
            0 <= i <= v@.len(),
        decreases v@.len() - i,
    {
        if v[i] == item {
            return;
        }
        if item < v[i] {
            v.insert(i, item);
            return;
        }
        i = i + 1;
    }
    v.push(item);
}

/// Adds `x` to the set `v` holds, each value once: `v` gains it only when it does not hold it.
pub(super) fn u64_set_add(v: &mut Vec<u64>, x: u64)
    ensures
        final(v)@.to_set() =~= old(v)@.to_set().insert(x),
{
    let mut i: usize = 0;
    while i < v.len()
        invariant
            0 <= i <= v@.len(),
            v@ == old(v)@,
            forall|k: int| 0 <= k < i ==> v@[k] != x,
        decreases v@.len() - i,
    {
        if v[i] == x {
            proof {
                assert(old(v)@[i as int] == x);
                assert(old(v)@.to_set().contains(x));
                assert(final(v)@.to_set() =~= old(v)@.to_set().insert(x));
            }
            return;
        }
        i = i + 1;
    }
    v.push(x);
    proof {
        assert forall|y: u64| v@.to_set().contains(y) <==> old(v)@.to_set().insert(x).contains(y) by {
            if v@.to_set().contains(y) {
                let j = choose|j: int| 0 <= j < v@.len() && v@[j] == y;
                if j < old(v)@.len() {
                    assert(old(v)@[j] == y);
                }
            }
            if old(v)@.to_set().insert(x).contains(y) {
                if y == x {
                    assert(v@[old(v)@.len() as int] == x);
                } else {
                    let j = choose|j: int| 0 <= j < old(v)@.len() && old(v)@[j] == y;
                    assert(v@[j] == y);
                }
            }
        };
    }
}

/// The values of `v` that are not among `drop`, in order.
pub(super) fn u64_vec_without_all(v: &[u64], drop: &[u64]) -> (res: Vec<u64>)
    ensures
        res@.to_set().subset_of(v@.to_set()),
{
    let mut out: Vec<u64> = Vec::new();
    let mut i: usize = 0;
    while i < v.len()
        invariant
            0 <= i <= v@.len(),
            forall|k: int| 0 <= k < out@.len() ==> #[trigger] v@.contains(out@[k]),
        decreases v@.len() - i,
    {
        if !u64_vec_contains(drop, v[i]) {
            proof { assert(v@[i as int] == v[i as int]); }
            out.push(v[i]);
        }
        i = i + 1;
    }
    proof {
        assert forall|x: u64| out@.to_set().contains(x) implies v@.to_set().contains(x) by {
            let k = choose|k: int| 0 <= k < out@.len() && out@[k] == x;
            assert(v@.contains(out@[k]));
        };
    }
    out
}

/// Adds the pair `x` to the set `v` holds, each pair once: `v` gains it only when it does not
/// hold it.
pub(super) fn pair_set_add(v: &mut Vec<(u64, u64)>, x: (u64, u64))
    ensures
        final(v)@.to_set() =~= old(v)@.to_set().insert(x),
{
    let mut i: usize = 0;
    while i < v.len()
        invariant
            0 <= i <= v@.len(),
            v@ == old(v)@,
            forall|k: int| 0 <= k < i ==> v@[k] != x,
        decreases v@.len() - i,
    {
        if v[i].0 == x.0 && v[i].1 == x.1 {
            proof {
                assert(old(v)@[i as int] == x);
                assert(old(v)@.to_set().contains(x));
                assert(final(v)@.to_set() =~= old(v)@.to_set().insert(x));
            }
            return;
        }
        i = i + 1;
    }
    v.push(x);
    proof {
        assert forall|y: (u64, u64)| v@.to_set().contains(y) <==> old(v)@.to_set().insert(x).contains(y) by {
            if v@.to_set().contains(y) {
                let j = choose|j: int| 0 <= j < v@.len() && v@[j] == y;
                if j < old(v)@.len() {
                    assert(old(v)@[j] == y);
                }
            }
            if old(v)@.to_set().insert(x).contains(y) {
                if y == x {
                    assert(v@[old(v)@.len() as int] == x);
                } else {
                    let j = choose|j: int| 0 <= j < old(v)@.len() && old(v)@[j] == y;
                    assert(v@[j] == y);
                }
            }
        };
    }
}

/// Adds to `held` each pair of `pairs` whose epoch is among `epochs`: the storage of that epoch
/// stays held until the engine of the pair's launch is proven ended ([`Retirement::held`]).
pub(super) fn hold_pairs(held: &mut Vec<(u64, u64)>, pairs: &[(u64, u64)], epochs: &[u64]) {
    let mut i: usize = 0;
    while i < pairs.len()
        invariant
            0 <= i <= pairs@.len(),
        decreases pairs@.len() - i,
    {
        if u64_vec_contains(epochs, pairs[i].0) {
            pair_set_add(held, pairs[i]);
        }
        i = i + 1;
    }
}

/// Whether a pair of `v` names `epoch` (`spec_holds`): some engine of the epoch is not proven
/// ended.
pub(super) fn pairs_name_epoch(v: &[(u64, u64)], epoch: u64) -> (res: bool)
    ensures
        res == spec_holds(v@.to_set(), epoch),
{
    let mut i: usize = 0;
    while i < v.len()
        invariant
            0 <= i <= v@.len(),
            forall|k: int| 0 <= k < i ==> v@[k].0 != epoch,
        decreases v@.len() - i,
    {
        if v[i].0 == epoch {
            proof {
                assert(v@[i as int] == (epoch, v@[i as int].1));
                assert(v@.to_set().contains((epoch, v@[i as int].1)));
            }
            return true;
        }
        i = i + 1;
    }
    proof {
        if spec_holds(v@.to_set(), epoch) {
            let launch = choose|launch: u64| #[trigger] v@.to_set().contains((epoch, launch));
            let k = choose|k: int| 0 <= k < v@.len() && v@[k] == (epoch, launch);
            assert(v@[k].0 == epoch);
        }
    }
    false
}

/// Well-formed sorted unique index set bounded by `bound`.
pub open spec fn idx_set_wf(v: Seq<usize>, bound: nat) -> bool {
    &&& forall|i: int| 0 <= i < v.len() ==> (#[trigger] v[i]) < bound
    &&& forall|i: int, j: int| 0 <= i < j < v.len() ==> v[i] < v[j]
}

/// A strictly ascending index set of length `bound` in `0..bound` is the identity `v[i] == i`.
pub(super) proof fn lemma_idx_set_full(v: Seq<usize>, bound: nat)
    requires
        idx_set_wf(v, bound),
        v.len() == bound,
    ensures
        forall|i: int| 0 <= i < bound ==> v[i] == i,
{
    assert forall|i: int| 0 <= i < bound implies v[i] >= i by {
        lemma_idx_set_lower(v, i);
    };
    assert forall|i: int| 0 <= i < bound implies v[i] <= i by {
        lemma_idx_set_upper(v, bound, i);
    };
}

proof fn lemma_idx_set_lower(v: Seq<usize>, i: int)
    requires
        0 <= i < v.len(),
        forall|a: int, b: int| 0 <= a < b < v.len() ==> v[a] < v[b],
    ensures
        v[i] >= i,
    decreases i,
{
    if i > 0 {
        lemma_idx_set_lower(v, i - 1);
    }
}

proof fn lemma_idx_set_upper(v: Seq<usize>, bound: nat, i: int)
    requires
        idx_set_wf(v, bound),
        v.len() == bound,
        0 <= i < bound,
    ensures
        v[i] <= i,
    decreases bound - i,
{
    if i + 1 < bound {
        lemma_idx_set_upper(v, bound, i + 1);
    }
}

pub(super) fn idx_set_contains(v: &Vec<usize>, x: usize) -> (res: bool)
    ensures
        res <==> v@.to_set().contains(x),
{
    let mut i: usize = 0;
    while i < v.len()
        invariant
            0 <= i <= v@.len(),
            forall|k: int| 0 <= k < i ==> v@[k] != x,
        decreases v@.len() - i,
    {
        if v[i] == x {
            proof {
                assert(v@[i as int] == x);
            }
            return true;
        }
        i = i + 1;
    }
    false
}

pub(super) fn idx_set_insert(v: &mut Vec<usize>, x: usize, Ghost(bound): Ghost<nat>) -> (inserted: bool)
    requires
        idx_set_wf(old(v)@, bound),
        x < bound,
    ensures
        idx_set_wf(final(v)@, bound),
        final(v)@.to_set() =~= old(v)@.to_set().insert(x),
        inserted <==> !old(v)@.to_set().contains(x),
{
    let mut i: usize = 0;
    while i < v.len()
        invariant
            0 <= i <= v@.len(),
            idx_set_wf(v@, bound),
            v@ == old(v)@,
            forall|k: int| 0 <= k < i ==> v@[k] < x,
        decreases v@.len() - i,
    {
        if v[i] == x {
            proof {
                assert(old(v)@[i as int] == x);
                assert(old(v)@.to_set().contains(x));
                assert(final(v)@.to_set() =~= old(v)@.to_set().insert(x));
            }
            return false;
        }
        if x < v[i] {
            v.insert(i, x);
            proof {
                assert forall|k: int| 0 <= k < v@.len() implies (#[trigger] v@[k]) < bound by {
                    if k < i {
                        assert(v@[k] == old(v)@[k]);
                    } else if k == i {
                        assert(v@[k] == x);
                    } else {
                        assert(v@[k] == old(v)@[k - 1]);
                    }
                };
                assert forall|a: int, b: int| 0 <= a < b < v@.len() implies v@[a] < v@[b] by {
                    if b < i {
                        assert(v@[a] == old(v)@[a] && v@[b] == old(v)@[b]);
                    } else if b == i {
                        assert(v@[a] == old(v)@[a] && v@[b] == x);
                    } else if a < i {
                        assert(v@[a] == old(v)@[a] && v@[b] == old(v)@[b - 1]);
                    } else if a == i {
                        assert(v@[a] == x && v@[b] == old(v)@[b - 1]);
                        if b - 1 > i {
                            assert(old(v)@[i as int] < old(v)@[b - 1]);
                        }
                    } else {
                        assert(v@[a] == old(v)@[a - 1] && v@[b] == old(v)@[b - 1]);
                    }
                };
                assert(!old(v)@.to_set().contains(x)) by {
                    if old(v)@.to_set().contains(x) {
                        let j = choose|j: int| 0 <= j < old(v)@.len() && old(v)@[j] == x;
                        if j < i {
                            assert(old(v)@[j] < x);
                        } else if j == i {
                            assert(x < old(v)@[i as int]);
                        } else {
                            assert(old(v)@[i as int] < old(v)@[j]);
                        }
                    }
                };
                assert forall|y: usize| v@.to_set().contains(y) <==> old(v)@.to_set().insert(x).contains(y) by {
                    if v@.to_set().contains(y) {
                        let j = choose|j: int| 0 <= j < v@.len() && v@[j] == y;
                        if j < i {
                            assert(old(v)@[j] == y);
                        } else if j == i {
                            assert(y == x);
                        } else {
                            assert(old(v)@[j - 1] == y);
                        }
                    }
                    if old(v)@.to_set().insert(x).contains(y) {
                        if y == x {
                            assert(v@[i as int] == x);
                        } else {
                            let j = choose|j: int| 0 <= j < old(v)@.len() && old(v)@[j] == y;
                            if j < i {
                                assert(v@[j] == y);
                            } else {
                                assert(v@[j + 1] == y);
                            }
                        }
                    }
                };
            }
            return true;
        }
        i = i + 1;
    }
    v.push(x);
    proof {
        assert(!old(v)@.to_set().contains(x)) by {
            if old(v)@.to_set().contains(x) {
                let j = choose|j: int| 0 <= j < old(v)@.len() && old(v)@[j] == x;
                assert(old(v)@[j] < x);
            }
        };
        assert forall|y: usize| v@.to_set().contains(y) <==> old(v)@.to_set().insert(x).contains(y) by {
            if v@.to_set().contains(y) {
                let j = choose|j: int| 0 <= j < v@.len() && v@[j] == y;
                if j < old(v)@.len() {
                    assert(old(v)@[j] == y);
                } else {
                    assert(y == x);
                }
            }
            if old(v)@.to_set().insert(x).contains(y) {
                if y == x {
                    assert(v@[old(v)@.len() as int] == x);
                } else {
                    let j = choose|j: int| 0 <= j < old(v)@.len() && old(v)@[j] == y;
                    assert(v@[j] == y);
                }
            }
        };
    }
    true
}

pub(super) fn idx_set_remove(v: &mut Vec<usize>, x: usize, Ghost(bound): Ghost<nat>) -> (removed: bool)
    requires
        idx_set_wf(old(v)@, bound),
    ensures
        idx_set_wf(final(v)@, bound),
        final(v)@.to_set() =~= old(v)@.to_set().remove(x),
        removed <==> old(v)@.to_set().contains(x),
{
    let mut i: usize = 0;
    while i < v.len()
        invariant
            0 <= i <= v@.len(),
            idx_set_wf(v@, bound),
            v@ == old(v)@,
            forall|k: int| 0 <= k < i ==> v@[k] != x,
        decreases v@.len() - i,
    {
        if v[i] == x {
            let _ = v.remove(i);
            proof {
                assert(old(v)@[i as int] == x);
                assert forall|k: int| 0 <= k < v@.len() implies (#[trigger] v@[k]) < bound by {
                    if k < i {
                        assert(v@[k] == old(v)@[k]);
                    } else {
                        assert(v@[k] == old(v)@[k + 1]);
                    }
                };
                assert forall|a: int, b: int| 0 <= a < b < v@.len() implies v@[a] < v@[b] by {
                    let oa = if a < i { a } else { a + 1 };
                    let ob = if b < i { b } else { b + 1 };
                    assert(v@[a] == old(v)@[oa] && v@[b] == old(v)@[ob] && oa < ob);
                };
                assert forall|y: usize| v@.to_set().contains(y) <==> old(v)@.to_set().remove(x).contains(y) by {
                    if v@.to_set().contains(y) {
                        let j = choose|j: int| 0 <= j < v@.len() && v@[j] == y;
                        let oj = if j < i { j } else { j + 1 };
                        assert(old(v)@[oj] == y && oj != i);
                        if oj < i {
                            assert(old(v)@[oj] < old(v)@[i as int]);
                        } else {
                            assert(old(v)@[i as int] < old(v)@[oj]);
                        }
                    }
                    if old(v)@.to_set().remove(x).contains(y) {
                        let oj = choose|oj: int| 0 <= oj < old(v)@.len() && old(v)@[oj] == y;
                        assert(oj != i);
                        if oj < i {
                            assert(v@[oj] == y);
                        } else {
                            assert(v@[oj - 1] == y);
                        }
                    }
                };
            }
            return true;
        }
        i = i + 1;
    }
    proof {
        assert(!old(v)@.to_set().contains(x));
        assert(final(v)@.to_set() =~= old(v)@.to_set().remove(x));
    }
    false
}

/// Well-formed sorted unique epoch records table.
pub open spec fn records_wf(v: Seq<(u64, EpochRecord)>) -> bool {
    forall|i: int, j: int| 0 <= i < j < v.len() ==> v[i].0 < v[j].0
}

pub open spec fn spec_epoch_record(r: EpochRecord) -> SpecEpochRecord {
    SpecEpochRecord {
        status: r.status,
        modules: r.modules@,
        previous: match r.previous {
            Some(p) => Some(p@),
            None => None,
        },
        generation: r.generation,
    }
}

pub open spec fn records_dom(v: Seq<(u64, EpochRecord)>) -> Set<u64> {
    v.map_values(|p: (u64, EpochRecord)| p.0).to_set()
}

pub(super) proof fn lemma_records_dom_iff(v: Seq<(u64, EpochRecord)>, e: u64)
    ensures
        records_dom(v).contains(e) <==> exists|i: int| 0 <= i < v.len() && (#[trigger] v[i]).0 == e,
{
    let mv = v.map_values(|p: (u64, EpochRecord)| p.0);
    if records_dom(v).contains(e) {
        assert(mv.contains(e));
        let i = choose|i: int| 0 <= i < mv.len() && mv[i] == e;
        assert(v[i].0 == e);
    }
    if exists|i: int| 0 <= i < v.len() && (#[trigger] v[i]).0 == e {
        let i = choose|i: int| 0 <= i < v.len() && (#[trigger] v[i]).0 == e;
        assert(mv[i] == e);
        assert(mv.to_set().contains(e));
    }
}

pub open spec fn records_map(v: Seq<(u64, EpochRecord)>) -> Map<u64, SpecEpochRecord> {
    Map::new(
        records_dom(v),
        |e: u64| {
            let i = choose|i: int| 0 <= i < v.len() && v[i].0 == e;
            spec_epoch_record(v[i].1)
        },
    )
}

pub(super) fn records_find(v: &Vec<(u64, EpochRecord)>, epoch: u64) -> (res: Option<usize>)
    requires
        records_wf(v@),
    ensures
        match res {
            Some(idx) => {
                &&& idx < v@.len()
                &&& v@[idx as int].0 == epoch
                &&& records_dom(v@).contains(epoch)
            },
            None => !records_dom(v@).contains(epoch),
        },
{
    let mut i: usize = 0;
    while i < v.len()
        invariant
            0 <= i <= v@.len(),
            records_wf(v@),
            forall|k: int| 0 <= k < i ==> v@[k].0 != epoch,
        decreases v@.len() - i,
    {
        if v[i].0 == epoch {
            proof {
                lemma_records_dom_iff(v@, epoch);
                assert(v@[i as int].0 == epoch);
                assert(records_dom(v@).contains(epoch));
            }
            return Some(i);
        }
        i = i + 1;
    }
    proof {
        lemma_records_dom_iff(v@, epoch);
    }
    None
}

pub(super) proof fn lemma_records_set_eq(
    old_v: Seq<(u64, EpochRecord)>,
    new_v: Seq<(u64, EpochRecord)>,
    i: int,
    epoch: u64,
    record: EpochRecord,
)
    requires
        records_wf(old_v),
        0 <= i < old_v.len(),
        old_v[i].0 == epoch,
        new_v == old_v.update(i, (epoch, record)),
    ensures
        records_wf(new_v),
        records_dom(new_v) =~= records_dom(old_v).insert(epoch),
        records_map(new_v) =~= records_map(old_v).insert(epoch, spec_epoch_record(record)),
{
    assert forall|e: u64| records_dom(new_v).contains(e) <==> records_dom(old_v).insert(epoch).contains(e) by {
        lemma_records_dom_iff(new_v, e);
        lemma_records_dom_iff(old_v, e);
        if records_dom(new_v).contains(e) {
            let j = choose|j: int| 0 <= j < new_v.len() && (#[trigger] new_v[j]).0 == e;
            assert(old_v[j].0 == e);
        }
        if records_dom(old_v).insert(epoch).contains(e) {
            if e == epoch {
                assert(new_v[i].0 == epoch);
            } else {
                let j = choose|j: int| 0 <= j < old_v.len() && (#[trigger] old_v[j]).0 == e;
                assert(new_v[j].0 == e);
            }
        }
    };
    assert forall|e: u64| records_dom(new_v).contains(e) implies
        records_map(new_v)[e] == records_map(old_v).insert(epoch, spec_epoch_record(record))[e]
    by {
        lemma_records_dom_iff(new_v, e);
        lemma_records_dom_iff(old_v, e);
        let j = choose|j: int| 0 <= j < new_v.len() && new_v[j].0 == e;
        if e == epoch {
            if j < i { assert(new_v[j].0 < new_v[i].0); }
            if j > i { assert(new_v[i].0 < new_v[j].0); }
            assert(j == i);
        } else {
            assert(j != i);
            let oj = choose|oj: int| 0 <= oj < old_v.len() && old_v[oj].0 == e;
            if oj < j { assert(old_v[oj].0 < old_v[j].0); }
            if oj > j { assert(old_v[j].0 < old_v[oj].0); }
            assert(oj == j);
        }
    };
}

pub(super) proof fn lemma_records_insert_at(
    old_v: Seq<(u64, EpochRecord)>,
    new_v: Seq<(u64, EpochRecord)>,
    i: int,
    epoch: u64,
    record: EpochRecord,
)
    requires
        records_wf(old_v),
        0 <= i < old_v.len(),
        forall|k: int| 0 <= k < i ==> old_v[k].0 < epoch,
        epoch < old_v[i].0,
        new_v == old_v.insert(i, (epoch, record)),
    ensures
        records_wf(new_v),
        records_dom(new_v) =~= records_dom(old_v).insert(epoch),
        records_map(new_v) =~= records_map(old_v).insert(epoch, spec_epoch_record(record)),
{
    assert forall|a: int, b: int| 0 <= a < b < new_v.len() implies new_v[a].0 < new_v[b].0 by {
        if b < i {
            assert(new_v[a].0 == old_v[a].0 && new_v[b].0 == old_v[b].0);
        } else if b == i {
            assert(new_v[a].0 == old_v[a].0 && new_v[b].0 == epoch);
        } else if a < i {
            assert(new_v[a].0 == old_v[a].0 && new_v[b].0 == old_v[b - 1].0);
        } else if a == i {
            assert(new_v[a].0 == epoch && new_v[b].0 == old_v[b - 1].0);
            if b - 1 > i { assert(old_v[i].0 < old_v[b - 1].0); }
        } else {
            assert(new_v[a].0 == old_v[a - 1].0 && new_v[b].0 == old_v[b - 1].0);
        }
    };
    assert forall|e: u64| records_dom(new_v).contains(e) <==> records_dom(old_v).insert(epoch).contains(e) by {
        lemma_records_dom_iff(new_v, e);
        lemma_records_dom_iff(old_v, e);
        if records_dom(new_v).contains(e) {
            let j = choose|j: int| 0 <= j < new_v.len() && (#[trigger] new_v[j]).0 == e;
            if j < i { assert(old_v[j].0 == e); }
            else if j == i { assert(e == epoch); }
            else { assert(old_v[j - 1].0 == e); }
        }
        if records_dom(old_v).insert(epoch).contains(e) {
            if e == epoch {
                assert(new_v[i].0 == epoch);
            } else {
                let j = choose|j: int| 0 <= j < old_v.len() && (#[trigger] old_v[j]).0 == e;
                if j < i { assert(new_v[j].0 == e); }
                else { assert(new_v[j + 1].0 == e); }
            }
        }
    };
    assert forall|e: u64| records_dom(new_v).contains(e) implies
        records_map(new_v)[e] == records_map(old_v).insert(epoch, spec_epoch_record(record))[e]
    by {
        lemma_records_dom_iff(new_v, e);
        lemma_records_dom_iff(old_v, e);
        let j = choose|j: int| 0 <= j < new_v.len() && new_v[j].0 == e;
        if e == epoch {
            if j < i { assert(new_v[j].0 < new_v[i].0); }
            if j > i { assert(new_v[i].0 < new_v[j].0); }
            assert(j == i);
        } else {
            assert(j != i);
            let oj = choose|oj: int| 0 <= oj < old_v.len() && old_v[oj].0 == e;
            let expected_oj = if j < i { j } else { j - 1 };
            assert(old_v[expected_oj].0 == e);
            if oj < expected_oj { assert(old_v[oj].0 < old_v[expected_oj].0); }
            if oj > expected_oj { assert(old_v[expected_oj].0 < old_v[oj].0); }
            assert(oj == expected_oj);
        }
    };
}

pub(super) proof fn lemma_records_push(
    old_v: Seq<(u64, EpochRecord)>,
    new_v: Seq<(u64, EpochRecord)>,
    epoch: u64,
    record: EpochRecord,
)
    requires
        records_wf(old_v),
        forall|k: int| 0 <= k < old_v.len() ==> old_v[k].0 < epoch,
        new_v == old_v.push((epoch, record)),
    ensures
        records_wf(new_v),
        records_dom(new_v) =~= records_dom(old_v).insert(epoch),
        records_map(new_v) =~= records_map(old_v).insert(epoch, spec_epoch_record(record)),
{
    let last: int = old_v.len() as int;
    assert forall|e: u64| records_dom(new_v).contains(e) <==> records_dom(old_v).insert(epoch).contains(e) by {
        lemma_records_dom_iff(new_v, e);
        lemma_records_dom_iff(old_v, e);
        if records_dom(new_v).contains(e) {
            let j = choose|j: int| 0 <= j < new_v.len() && (#[trigger] new_v[j]).0 == e;
            if j < last { assert(old_v[j].0 == e); }
            else { assert(e == epoch); }
        }
        if records_dom(old_v).insert(epoch).contains(e) {
            if e == epoch {
                assert(new_v[last].0 == epoch);
            } else {
                let j = choose|j: int| 0 <= j < old_v.len() && (#[trigger] old_v[j]).0 == e;
                assert(new_v[j].0 == e);
            }
        }
    };
    assert forall|e: u64| records_dom(new_v).contains(e) implies
        records_map(new_v)[e] == records_map(old_v).insert(epoch, spec_epoch_record(record))[e]
    by {
        lemma_records_dom_iff(new_v, e);
        lemma_records_dom_iff(old_v, e);
        let j = choose|j: int| 0 <= j < new_v.len() && new_v[j].0 == e;
        if e == epoch {
            if j < last { assert(new_v[j].0 < new_v[last].0); }
            assert(j == last);
        } else {
            assert(j < last);
            let oj = choose|oj: int| 0 <= oj < old_v.len() && old_v[oj].0 == e;
            if oj < j { assert(old_v[oj].0 < old_v[j].0); }
            if oj > j { assert(old_v[j].0 < old_v[oj].0); }
            assert(oj == j);
        }
    };
}

pub(super) fn records_insert(v: &mut Vec<(u64, EpochRecord)>, epoch: u64, record: EpochRecord)
    requires
        records_wf(old(v)@),
    ensures
        records_wf(final(v)@),
        records_dom(final(v)@) =~= records_dom(old(v)@).insert(epoch),
        records_map(final(v)@) =~= records_map(old(v)@).insert(epoch, spec_epoch_record(record)),
{
    let mut i: usize = 0;
    while i < v.len()
        invariant
            0 <= i <= v@.len(),
            records_wf(v@),
            v@ == old(v)@,
            forall|k: int| 0 <= k < i ==> v@[k].0 < epoch,
        decreases v@.len() - i,
    {
        if v[i].0 == epoch {
            v.set(i, (epoch, record));
            proof { lemma_records_set_eq(old(v)@, v@, i as int, epoch, record); }
            return;
        }
        if epoch < v[i].0 {
            v.insert(i, (epoch, record));
            proof { lemma_records_insert_at(old(v)@, v@, i as int, epoch, record); }
            return;
        }
        i = i + 1;
    }
    v.push((epoch, record));
    proof { lemma_records_push(old(v)@, v@, epoch, record); }
}

/// Well-formed unique unavailable marks table.
pub open spec fn unavail_wf(v: Seq<(String, UnavailableMark)>) -> bool {
    &&& forall|i: int| 0 <= i < v.len() ==> (#[trigger] v[i]).0@ == v[i].1.digest@
    &&& forall|i: int, j: int| 0 <= i < j < v.len() ==> v[i].0@ != v[j].0@
}

pub open spec fn unavail_set(v: Seq<(String, UnavailableMark)>) -> Set<Seq<char>> {
    v.map_values(|p: (String, UnavailableMark)| p.0@).to_set()
}

pub(super) proof fn lemma_unavail_set_iff(v: Seq<(String, UnavailableMark)>, d: Seq<char>)
    ensures
        unavail_set(v).contains(d) <==> exists|i: int| 0 <= i < v.len() && (#[trigger] v[i]).0@ == d,
{
    let mv = v.map_values(|p: (String, UnavailableMark)| p.0@);
    if unavail_set(v).contains(d) {
        assert(mv.contains(d));
        let i = choose|i: int| 0 <= i < mv.len() && mv[i] == d;
        assert(v[i].0@ == d);
    }
    if exists|i: int| 0 <= i < v.len() && (#[trigger] v[i]).0@ == d {
        let i = choose|i: int| 0 <= i < v.len() && (#[trigger] v[i]).0@ == d;
        assert(mv[i] == d);
        assert(mv.to_set().contains(d));
    }
}

pub(super) fn unavail_insert(v: &mut Vec<(String, UnavailableMark)>, mark: UnavailableMark)
    requires
        unavail_wf(old(v)@),
    ensures
        unavail_wf(final(v)@),
        unavail_set(final(v)@) =~= unavail_set(old(v)@).insert(mark.digest@),
{
    let key = clone_string(&mark.digest);
    let mut i: usize = 0;
    while i < v.len()
        invariant
            0 <= i <= v@.len(),
            unavail_wf(v@),
            v@ == old(v)@,
            key@ == mark.digest@,
            forall|k: int| 0 <= k < i ==> v@[k].0@ != key@,
        decreases v@.len() - i,
    {
        if str_eq(v[i].0.as_str(), key.as_str()) {
            v.set(i, (key, mark));
            proof {
                assert forall|d: Seq<char>| unavail_set(v@).contains(d) <==> unavail_set(old(v)@).insert(mark.digest@).contains(d) by {
                    lemma_unavail_set_iff(v@, d);
                    lemma_unavail_set_iff(old(v)@, d);
                    if unavail_set(v@).contains(d) {
                        let j = choose|j: int| 0 <= j < v@.len() && (#[trigger] v@[j]).0@ == d;
                        if j == i { assert(d == mark.digest@); }
                        else { assert(old(v)@[j].0@ == d); }
                    }
                    if unavail_set(old(v)@).insert(mark.digest@).contains(d) {
                        if d == mark.digest@ {
                            assert(v@[i as int].0@ == d);
                        } else {
                            let j = choose|j: int| 0 <= j < old(v)@.len() && (#[trigger] old(v)@[j]).0@ == d;
                            assert(j != i);
                            assert(v@[j].0@ == d);
                        }
                    }
                };
            }
            return;
        }
        i = i + 1;
    }
    v.push((key, mark));
    proof {
        let last = old(v)@.len();
        assert forall|d: Seq<char>| unavail_set(v@).contains(d) <==> unavail_set(old(v)@).insert(mark.digest@).contains(d) by {
            lemma_unavail_set_iff(v@, d);
            lemma_unavail_set_iff(old(v)@, d);
            if unavail_set(v@).contains(d) {
                let j = choose|j: int| 0 <= j < v@.len() && (#[trigger] v@[j]).0@ == d;
                if j < last { assert(old(v)@[j].0@ == d); }
                else { assert(d == mark.digest@); }
            }
            if unavail_set(old(v)@).insert(mark.digest@).contains(d) {
                if d == mark.digest@ {
                    assert(v@[last as int].0@ == d);
                } else {
                    let j = choose|j: int| 0 <= j < old(v)@.len() && (#[trigger] old(v)@[j]).0@ == d;
                    assert(v@[j].0@ == d);
                }
            }
        };
    }
}

pub(super) fn unavail_get<'a>(v: &'a Vec<(String, UnavailableMark)>, digest: &str) -> Option<&'a UnavailableMark> {
    let mut i: usize = 0;
    while i < v.len()
        invariant
            0 <= i <= v@.len(),
        decreases v@.len() - i,
    {
        if str_eq(v[i].0.as_str(), digest) {
            return Some(&v[i].1);
        }
        i = i + 1;
    }
    None
}

// =============================================================================
// Layout and scope helpers
// =============================================================================

pub(super) fn stated_sharing(target: &Node, targets: &[Node]) -> Option<bool> {
    if let Some(s) = target.shares {
        return Some(s);
    }
    let mut i: usize = 0;
    while i < targets.len()
        invariant
            0 <= i <= targets@.len(),
        decreases targets@.len() - i,
    {
        if targets[i].launch == target.head {
            return targets[i].shares;
        }
        i = i + 1;
    }
    None
}

pub(super) fn shares_regions(serving: &Node, target: &Node, targets: &[Node]) -> bool {
    if !str_eq(serving.layout.as_str(), target.layout.as_str()) {
        return false;
    }
    match stated_sharing(target, targets) {
        Some(false) => false,
        _ => true,
    }
}

pub(super) fn drains_across(serving: &Node, targets: &[Node], target_layouts: &[String]) -> bool {
    if targets.is_empty() {
        return !str_vec_contains(target_layouts, serving.layout.as_str());
    }
    let mut i: usize = 0;
    while i < targets.len()
        invariant
            0 <= i <= targets@.len(),
        decreases targets@.len() - i,
    {
        if shares_regions(serving, &targets[i], targets) {
            return false;
        }
        i = i + 1;
    }
    true
}

pub(super) fn grows_across(target: &Node, targets: &[Node], serving: &[Node]) -> bool {
    let mut i: usize = 0;
    while i < serving.len()
        invariant
            0 <= i <= serving@.len(),
        decreases serving@.len() - i,
    {
        if shares_regions(&serving[i], target, targets) {
            return false;
        }
        i = i + 1;
    }
    true
}

pub(super) fn scopes_on(nodes: &[Node], host: &str) -> Vec<WorkerId> {
    let mut scopes: Vec<WorkerId> = Vec::new();
    let mut i: usize = 0;
    while i < nodes.len()
        invariant
            0 <= i <= nodes@.len(),
        decreases nodes@.len() - i,
    {
        if str_eq(nodes[i].host.as_str(), host) {
            let mut j: usize = 0;
            while j < nodes[i].scopes.len()
                invariant
                    0 <= i < nodes@.len(),
                    0 <= j <= nodes@[i as int].scopes@.len(),
                decreases nodes@[i as int].scopes@.len() - j,
            {
                let scope = &nodes[i].scopes[j];
                if !scopes_contains(scopes.as_slice(), scope) {
                    scopes.push(clone_scope(scope));
                }
                j = j + 1;
            }
        }
        i = i + 1;
    }
    scopes
}

} // verus!
