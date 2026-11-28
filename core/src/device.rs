//! `DeviceModel`: the device interface between the core and its backends, as a machine.
//!
//! A backend's device work is a sequence of *uses* of named ranges on streams. A stream runs its
//! items (uses, *points* recorded on it, waits on another stream's point) in the order they were
//! issued; the device passes them one by one ([`DeviceInput::Pass`]) and never passes a wait
//! whose point it has not passed. The host knows that a use ended only by *observing* a point
//! that covers it ([`DeviceInput::Observe`]): one recorded after it on its stream, or after a
//! wait of that stream that covers it.
//!
//! The machine takes the interface's operations as inputs and refuses each one whose rule does
//! not hold, leaving its state as it was and stating the rule ([`Rule`]) as its output:
//!
//! - completion: a rank reports batches ended ([`DeviceInput::Report`]) only when every use of
//!   them on that rank was observed;
//! - order: a use of a range that a use on another stream touches, one of the two writing, is
//!   issued only once that use ended, is covered by a wait of the issuing stream, or belongs to a
//!   batch its rank reported ended (the buffer pool's stamps);
//! - lease: a use of a directly addressed range holds a live lease of the range's mapping, a
//!   lease returns only once every use that held it ended, and an owner unmaps a range only
//!   while no lease of it is live;
//! - address: a range is mapped again only once it was unmapped;
//! - truth: nothing but an observed point makes a use ended.
//!
//! Index-addressed ranges (pages reached through device tables) take no lease: the stamps of the
//! buffer pool protect them, which the order rule states.
//!
//! The machine is `Device.tla` (`tools/verification/device/`), one `spec fn` per action, and
//! Verus proves in place that every input keeps the inductive invariant ([`Machine::inv`]),
//! which implies what the device then does: no use the device has not passed names an unmapped
//! or remapped range, every use of a reported batch was passed, and of two conflicting uses on
//! two streams the later passes only after the earlier ([`lemma_inv_implies_device`]).
//!
//! A backend does not drive this machine while it serves: the engine writes a trace of its
//! device operations, and a checker replays it here offline, refusing the first operation whose
//! rule does not hold.

use vstd::prelude::*;

use crate::collections::FifoQueue;
use crate::machine::Machine;

verus! {

/// An item of a stream, by the number of what it names.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Item {
    /// A use, by its number.
    Use(usize),
    /// A point recorded on the stream, by its number.
    Record(usize),
    /// A wait on another stream's point, by the point's number.
    Wait(usize),
}

/// The state of a mapping of a directly addressed range.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mapping {
    /// Not mapped: its address may be mapped again.
    Free,
    /// Mapped and held by its owner, who may lend leases of it.
    Owned,
    /// Given up by its owner and still mapped: it is unmapped once no lease of it is live.
    Retiring,
}

/// One use: an operation on one range on one stream.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UseRecord {
    pub stream: usize,
    /// The rank whose batch the use belongs to; `None` for work no batch numbers.
    pub rank: Option<usize>,
    /// The batch's number (0 for work no batch numbers).
    pub batch: u64,
    pub range: usize,
    pub write: bool,
    /// Whether the use writes every byte of the range (a clear, a whole-page copy); a partial
    /// write, such as a token's slots of a page, fills nothing.
    pub fill: bool,
    /// Whether the use is a page move's copy.
    pub moved: bool,
    /// The lease the use holds, for a directly addressed range.
    pub lease: Option<usize>,
    /// The mapping of the range the use was issued under.
    pub epoch: u64,
    /// The use's position on its stream.
    pub pos: usize,
    /// For a read, the write of the range since its mapping or placement that it reads after;
    /// `None` for a write.
    pub source: Option<usize>,
}

/// One point: a record of a fresh event at position `pos` of `stream`. It covers every item of
/// its stream before it, and on each other stream `t` every position below `cover[t]`, which its
/// stream waited for before it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PointRecord {
    pub stream: usize,
    pub pos: usize,
    pub cover: Vec<usize>,
}

/// One lease of a directly addressed range's mapping.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LeaseRecord {
    pub range: usize,
    pub epoch: u64,
    pub live: bool,
}

/// One named range: directly addressed (leased) or index-addressed (a page).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RangeRecord {
    pub direct: bool,
    pub mapping: Mapping,
    /// The number of the range's current or last mapping or placement.
    pub epoch: u64,
    /// The last write of the range since that mapping or placement, if any.
    pub written: Option<usize>,
}

/// The rule an input broke.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Rule {
    /// It names a stream, rank, range, point or lease the machine does not have.
    Unknown,
    /// A use's batch: a use of no rank has batch 0, a rank's use a batch above the last the rank
    /// reported ended.
    Batch,
    /// A use of a directly addressed range without a live lease of it, or a page with one.
    Lease,
    /// A use unordered against a conflicting use on another stream.
    Order,
    /// A report of batches with a use not observed ended.
    Completion,
    /// A lease returned before every use that held it ended.
    Return,
    /// A grant or release of a range its owner does not hold mapped, or of a page.
    Owner,
    /// An unmap of a range not given up, or with a live lease.
    Leased,
    /// A mapping of a range that is mapped.
    Address,
    /// A wait on a point of the waiting stream.
    Wait,
    /// A pass with nothing to pass, or of a wait whose point was not passed; an observation of a
    /// point not passed.
    Passed,
    /// A pass or a loss of a stream that was lost.
    Lost,
    /// A number past what the machine counts.
    Capacity,
    /// A read of a range no write was issued for since it was mapped or placed.
    Unwritten,
    /// A placement of a range that is no page.
    Page,
    /// A read that states it fills its range.
    Access,
}

/// An operation of the interface.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeviceInput {
    /// A use of `range` on `stream`, for `batch` of `rank`, holding `lease`; `fill` for a write
    /// of every byte of the range.
    Issue {
        stream: usize,
        rank: Option<usize>,
        batch: u64,
        range: usize,
        write: bool,
        fill: bool,
        moved: bool,
        lease: Option<usize>,
    },
    /// A fresh point on `stream`; its number is the count of points before it.
    Record { stream: usize },
    /// `stream` waits `point`.
    Wait { stream: usize, point: usize },
    /// The device passes the next item of `stream`.
    Pass { stream: usize },
    /// The device of `stream` met a sticky error.
    Lose { stream: usize },
    /// The host saw the device pass `point`.
    Observe { point: usize },
    /// `rank` states every batch up to `batch` ended.
    Report { rank: usize, batch: u64 },
    /// The owner of `range` lends a lease of its mapping; its number is the count of leases
    /// before it.
    Grant { range: usize },
    /// `lease` comes back.
    Return { lease: usize },
    /// The owner maps `range`.
    Map { range: usize },
    /// The owner gives `range` up.
    Release { range: usize },
    /// `range` is unmapped.
    Unmap { range: usize },
    /// Page `range` is given to a new holder: its bytes are unwritten for it.
    Place { range: usize },
}

/// What the machine states: an input it refused, with the rule it broke.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeviceOutput {
    Refused { rule: Rule },
}

/// The device interface as a machine (module documentation).
#[derive(Clone, Debug)]
pub struct DeviceModel {
    /// Per stream, its items in the order issued.
    items: Vec<Vec<Item>>,
    /// Per stream, how many of its items the device passed.
    passed: Vec<usize>,
    /// Per stream, whether its device met a sticky error.
    lost: Vec<bool>,
    /// Per stream `s`, per stream `t`: the positions of `t` below it are ordered before the next
    /// item of `s` by the waits of `s`.
    horizon: Vec<Vec<usize>>,
    /// Per stream: the positions below it ended, as the host knows.
    observed: Vec<usize>,
    uses: Vec<UseRecord>,
    points: Vec<PointRecord>,
    /// Per rank: the last batch it reported ended.
    reported: Vec<u64>,
    leases: Vec<LeaseRecord>,
    ranges: Vec<RangeRecord>,
    outputs: FifoQueue<DeviceOutput>,
}

/// The larger of two positions.
pub open spec fn spec_max(a: int, b: int) -> int {
    if a >= b { a } else { b }
}

fn vec_replace<T>(v: &mut Vec<T>, idx: usize, val: T) -> (old_val: T)
    requires
        idx < old(v)@.len(),
    ensures
        old_val == old(v)@[idx as int],
        final(v)@ =~= old(v)@.update(idx as int, val),
{
    let mut slot = val;
    v.set_and_swap(idx, &mut slot);
    slot
}

impl DeviceModel {
    // ------------------------------------------------------------------------------------------
    // Views: the variables of `Device.tla`.
    // ------------------------------------------------------------------------------------------

    /// `items`: per stream, its items.
    pub closed spec fn spec_items(&self) -> Seq<Seq<Item>> {
        self.items@.map_values(|v: Vec<Item>| v@)
    }

    /// `passed`.
    pub closed spec fn spec_passed(&self) -> Seq<usize> {
        self.passed@
    }

    /// `lost`.
    pub closed spec fn spec_lost(&self) -> Seq<bool> {
        self.lost@
    }

    /// `horizon`.
    pub closed spec fn spec_horizon(&self) -> Seq<Seq<usize>> {
        self.horizon@.map_values(|v: Vec<usize>| v@)
    }

    /// `observed`.
    pub closed spec fn spec_observed(&self) -> Seq<usize> {
        self.observed@
    }

    /// `uses`.
    pub closed spec fn spec_uses(&self) -> Seq<UseRecord> {
        self.uses@
    }

    /// `points`: each one's stream, position and cover.
    pub closed spec fn spec_points(&self) -> Seq<(usize, usize, Seq<usize>)> {
        self.points@.map_values(|p: PointRecord| (p.stream, p.pos, p.cover@))
    }

    /// `reported`.
    pub closed spec fn spec_reported(&self) -> Seq<u64> {
        self.reported@
    }

    /// `leases`.
    pub closed spec fn spec_leases(&self) -> Seq<LeaseRecord> {
        self.leases@
    }

    /// `mapping` and `epoch`, with whether each range is directly addressed.
    pub closed spec fn spec_ranges(&self) -> Seq<RangeRecord> {
        self.ranges@
    }

    /// The refusals not yet taken.
    pub closed spec fn spec_outputs(&self) -> Seq<DeviceOutput> {
        self.outputs.view()
    }

    pub open spec fn spec_streams(&self) -> int {
        self.spec_items().len() as int
    }

    // ------------------------------------------------------------------------------------------
    // Derived predicates of `Device.tla`.
    // ------------------------------------------------------------------------------------------

    /// `UsePassed(u)`.
    pub open spec fn spec_use_passed(&self, u: int) -> bool {
        use_passed(self.spec_uses(), self.spec_passed(), u)
    }

    /// `PointPassed(p)`.
    pub open spec fn spec_point_passed(&self, p: int) -> bool {
        point_passed(self.spec_points(), self.spec_passed(), p)
    }

    /// `Ended(u)`.
    pub open spec fn spec_ended(&self, u: int) -> bool {
        ended(self.spec_uses(), self.spec_observed(), u)
    }

    /// `Conflict(a, b)`.
    pub open spec fn spec_conflict(&self, a: int, b: int) -> bool {
        conflict(self.spec_uses(), a, b)
    }

    /// `Known(s, a)`.
    pub open spec fn spec_known(&self, s: int, a: int) -> bool {
        let use_ = self.spec_uses()[a];
        ||| use_.pos < self.spec_horizon()[s][use_.stream as int]
        ||| self.spec_ended(a)
        ||| match use_.rank {
            Some(r) => use_.batch <= self.spec_reported()[r as int],
            None => false,
        }
    }

    /// What stream `s` waited for on stream `t` before its position `i`.
    pub open spec fn spec_horizon_at(&self, s: int, i: int, t: int) -> int {
        horizon_at(self.spec_items(), self.spec_points(), s, i, t)
    }

    // ------------------------------------------------------------------------------------------
    // The rules: why an input is refused, `None` when it is taken (the action's enabling
    // condition in `Device.tla`).
    // ------------------------------------------------------------------------------------------

    pub open spec fn spec_issue_refusal(
        &self,
        s: usize,
        r: Option<usize>,
        b: u64,
        x: usize,
        w: bool,
        f: bool,
        l: Option<usize>,
    ) -> Option<Rule> {
        if s >= self.spec_streams() || x >= self.spec_ranges().len() {
            Some(Rule::Unknown)
        } else if self.spec_items()[s as int].len() >= usize::MAX - 1 || self.spec_uses().len() >= usize::MAX - 1 {
            Some(Rule::Capacity)
        } else if f && !w {
            Some(Rule::Access)
        } else if match r {
            None => b != 0,
            Some(rank) => rank >= self.spec_reported().len() || b == 0 || b <= self.spec_reported()[rank as int],
        } {
            Some(Rule::Batch)
        } else if self.spec_ranges()[x as int].direct && !(match l {
            Some(lease) => lease < self.spec_leases().len()
                && self.spec_leases()[lease as int].live
                && self.spec_leases()[lease as int].range == x,
            None => false,
        }) {
            Some(Rule::Lease)
        } else if !self.spec_ranges()[x as int].direct && l.is_some() {
            Some(Rule::Lease)
        } else if !w && self.spec_ranges()[x as int].written is None {
            Some(Rule::Unwritten)
        } else if !(forall|a: int|
            0 <= a < self.spec_uses().len()
                && self.spec_uses()[a].stream != s
                && self.spec_uses()[a].range == x
                && (self.spec_uses()[a].write || w) ==> self.spec_known(s as int, a)) {
            Some(Rule::Order)
        } else {
            None
        }
    }

    pub open spec fn spec_record_refusal(&self, s: usize) -> Option<Rule> {
        if s >= self.spec_streams() {
            Some(Rule::Unknown)
        } else if self.spec_items()[s as int].len() >= usize::MAX - 1 || self.spec_points().len() >= usize::MAX - 1 {
            Some(Rule::Capacity)
        } else {
            None
        }
    }

    pub open spec fn spec_wait_refusal(&self, s: usize, p: usize) -> Option<Rule> {
        if s >= self.spec_streams() || p >= self.spec_points().len() {
            Some(Rule::Unknown)
        } else if self.spec_items()[s as int].len() >= usize::MAX - 1 {
            Some(Rule::Capacity)
        } else if self.spec_points()[p as int].0 == s {
            Some(Rule::Wait)
        } else {
            None
        }
    }

    pub open spec fn spec_pass_refusal(&self, s: usize) -> Option<Rule> {
        if s >= self.spec_streams() {
            Some(Rule::Unknown)
        } else if self.spec_lost()[s as int] {
            Some(Rule::Lost)
        } else if self.spec_passed()[s as int] >= self.spec_items()[s as int].len() {
            Some(Rule::Passed)
        } else if match self.spec_items()[s as int][self.spec_passed()[s as int] as int] {
            Item::Wait(q) => !self.spec_point_passed(q as int),
            _ => false,
        } {
            Some(Rule::Passed)
        } else {
            None
        }
    }

    pub open spec fn spec_lose_refusal(&self, s: usize) -> Option<Rule> {
        if s >= self.spec_streams() {
            Some(Rule::Unknown)
        } else if self.spec_lost()[s as int] {
            Some(Rule::Lost)
        } else {
            None
        }
    }

    pub open spec fn spec_observe_refusal(&self, p: usize) -> Option<Rule> {
        if p >= self.spec_points().len() {
            Some(Rule::Unknown)
        } else if !self.spec_point_passed(p as int) {
            Some(Rule::Passed)
        } else {
            None
        }
    }

    pub open spec fn spec_report_refusal(&self, r: usize, n: u64) -> Option<Rule> {
        if r >= self.spec_reported().len() {
            Some(Rule::Unknown)
        } else if n <= self.spec_reported()[r as int] {
            Some(Rule::Batch)
        } else if !(forall|u: int|
            0 <= u < self.spec_uses().len()
                && self.spec_uses()[u].rank == Some(r)
                && self.spec_reported()[r as int] < self.spec_uses()[u].batch
                && self.spec_uses()[u].batch <= n ==> self.spec_ended(u)) {
            Some(Rule::Completion)
        } else {
            None
        }
    }

    pub open spec fn spec_grant_refusal(&self, x: usize) -> Option<Rule> {
        if x >= self.spec_ranges().len() {
            Some(Rule::Unknown)
        } else if !self.spec_ranges()[x as int].direct || self.spec_ranges()[x as int].mapping != Mapping::Owned {
            Some(Rule::Owner)
        } else if self.spec_leases().len() >= usize::MAX - 1 {
            Some(Rule::Capacity)
        } else {
            None
        }
    }

    pub open spec fn spec_return_refusal(&self, l: usize) -> Option<Rule> {
        if l >= self.spec_leases().len() || !self.spec_leases()[l as int].live {
            Some(Rule::Unknown)
        } else if !(forall|u: int|
            0 <= u < self.spec_uses().len() && self.spec_uses()[u].lease == Some(l) ==> self.spec_ended(u)) {
            Some(Rule::Return)
        } else {
            None
        }
    }

    pub open spec fn spec_map_refusal(&self, x: usize) -> Option<Rule> {
        if x >= self.spec_ranges().len() {
            Some(Rule::Unknown)
        } else if !self.spec_ranges()[x as int].direct || self.spec_ranges()[x as int].mapping != Mapping::Free {
            Some(Rule::Address)
        } else if self.spec_ranges()[x as int].epoch == u64::MAX {
            Some(Rule::Capacity)
        } else {
            None
        }
    }

    pub open spec fn spec_release_refusal(&self, x: usize) -> Option<Rule> {
        if x >= self.spec_ranges().len() {
            Some(Rule::Unknown)
        } else if !self.spec_ranges()[x as int].direct || self.spec_ranges()[x as int].mapping != Mapping::Owned {
            Some(Rule::Owner)
        } else {
            None
        }
    }

    pub open spec fn spec_unmap_refusal(&self, x: usize) -> Option<Rule> {
        if x >= self.spec_ranges().len() {
            Some(Rule::Unknown)
        } else if !self.spec_ranges()[x as int].direct || self.spec_ranges()[x as int].mapping != Mapping::Retiring {
            Some(Rule::Leased)
        } else if !(forall|l: int|
            0 <= l < self.spec_leases().len() && self.spec_leases()[l].range == x ==> !self.spec_leases()[l].live) {
            Some(Rule::Leased)
        } else {
            None
        }
    }

    pub open spec fn spec_place_refusal(&self, x: usize) -> Option<Rule> {
        if x >= self.spec_ranges().len() {
            Some(Rule::Unknown)
        } else if self.spec_ranges()[x as int].direct {
            Some(Rule::Page)
        } else if self.spec_ranges()[x as int].epoch == u64::MAX {
            Some(Rule::Capacity)
        } else {
            None
        }
    }

    // ------------------------------------------------------------------------------------------
    // The actions of `Device.tla`, each taken when its refusal is `None`.
    // ------------------------------------------------------------------------------------------

    /// Everything but the outputs is as in `pre`.
    pub open spec fn spec_same(pre: DeviceModel, post: DeviceModel) -> bool {
        &&& post.spec_items() == pre.spec_items()
        &&& post.spec_passed() == pre.spec_passed()
        &&& post.spec_lost() == pre.spec_lost()
        &&& post.spec_horizon() == pre.spec_horizon()
        &&& post.spec_observed() == pre.spec_observed()
        &&& post.spec_uses() == pre.spec_uses()
        &&& post.spec_points() == pre.spec_points()
        &&& post.spec_reported() == pre.spec_reported()
        &&& post.spec_leases() == pre.spec_leases()
        &&& post.spec_ranges() == pre.spec_ranges()
    }

    /// A refused input: the state is as it was, and the refusal is the next output.
    pub open spec fn spec_refused(pre: DeviceModel, post: DeviceModel, rule: Rule) -> bool {
        &&& Self::spec_same(pre, post)
        &&& post.spec_outputs() == pre.spec_outputs().push(DeviceOutput::Refused { rule })
    }

    /// `Issue(s, r, b, x, w, m, l)`.
    pub open spec fn spec_issue(
        pre: DeviceModel,
        post: DeviceModel,
        s: usize,
        r: Option<usize>,
        b: u64,
        x: usize,
        w: bool,
        f: bool,
        m: bool,
        l: Option<usize>,
    ) -> bool {
        match pre.spec_issue_refusal(s, r, b, x, w, f, l) {
            Some(rule) => Self::spec_refused(pre, post, rule),
            None => {
                let pos = pre.spec_items()[s as int].len() as usize;
                let use_ = UseRecord {
                    stream: s,
                    rank: r,
                    batch: b,
                    range: x,
                    write: w,
                    fill: f,
                    moved: m,
                    lease: l,
                    epoch: pre.spec_ranges()[x as int].epoch,
                    pos,
                    source: if w { None } else { pre.spec_ranges()[x as int].written },
                };
                let range = pre.spec_ranges()[x as int];
                &&& post.spec_uses() == pre.spec_uses().push(use_)
                &&& post.spec_items() == pre.spec_items().update(
                    s as int,
                    pre.spec_items()[s as int].push(Item::Use(pre.spec_uses().len() as usize)),
                )
                &&& post.spec_passed() == pre.spec_passed()
                &&& post.spec_lost() == pre.spec_lost()
                &&& post.spec_horizon() == pre.spec_horizon()
                &&& post.spec_observed() == pre.spec_observed()
                &&& post.spec_points() == pre.spec_points()
                &&& post.spec_reported() == pre.spec_reported()
                &&& post.spec_leases() == pre.spec_leases()
                &&& post.spec_ranges() == if w && f {
                    pre.spec_ranges().update(
                        x as int,
                        RangeRecord { written: Some(pre.spec_uses().len() as usize), ..range },
                    )
                } else {
                    pre.spec_ranges()
                }
                &&& post.spec_outputs() == pre.spec_outputs()
            },
        }
    }

    /// `Record(s)`.
    pub open spec fn spec_record(pre: DeviceModel, post: DeviceModel, s: usize) -> bool {
        match pre.spec_record_refusal(s) {
            Some(rule) => Self::spec_refused(pre, post, rule),
            None => {
                let pos = pre.spec_items()[s as int].len() as usize;
                let cover = pre.spec_horizon()[s as int].update(s as int, pos);
                &&& post.spec_points() == pre.spec_points().push((s, pos, cover))
                &&& post.spec_items() == pre.spec_items().update(
                    s as int,
                    pre.spec_items()[s as int].push(Item::Record(pre.spec_points().len() as usize)),
                )
                &&& post.spec_passed() == pre.spec_passed()
                &&& post.spec_lost() == pre.spec_lost()
                &&& post.spec_horizon() == pre.spec_horizon()
                &&& post.spec_observed() == pre.spec_observed()
                &&& post.spec_uses() == pre.spec_uses()
                &&& post.spec_reported() == pre.spec_reported()
                &&& post.spec_leases() == pre.spec_leases()
                &&& post.spec_ranges() == pre.spec_ranges()
                &&& post.spec_outputs() == pre.spec_outputs()
            },
        }
    }

    /// `Wait(s, p)`.
    pub open spec fn spec_wait(pre: DeviceModel, post: DeviceModel, s: usize, p: usize) -> bool {
        match pre.spec_wait_refusal(s, p) {
            Some(rule) => Self::spec_refused(pre, post, rule),
            None => {
                let cover = pre.spec_points()[p as int].2;
                let raised = Seq::new(
                    pre.spec_streams() as nat,
                    |t: int| spec_max(pre.spec_horizon()[s as int][t] as int, cover[t] as int) as usize,
                );
                &&& post.spec_horizon() == pre.spec_horizon().update(s as int, raised)
                &&& post.spec_items() == pre.spec_items().update(
                    s as int,
                    pre.spec_items()[s as int].push(Item::Wait(p)),
                )
                &&& post.spec_passed() == pre.spec_passed()
                &&& post.spec_lost() == pre.spec_lost()
                &&& post.spec_observed() == pre.spec_observed()
                &&& post.spec_uses() == pre.spec_uses()
                &&& post.spec_points() == pre.spec_points()
                &&& post.spec_reported() == pre.spec_reported()
                &&& post.spec_leases() == pre.spec_leases()
                &&& post.spec_ranges() == pre.spec_ranges()
                &&& post.spec_outputs() == pre.spec_outputs()
            },
        }
    }

    /// `Pass(s)`.
    pub open spec fn spec_pass(pre: DeviceModel, post: DeviceModel, s: usize) -> bool {
        match pre.spec_pass_refusal(s) {
            Some(rule) => Self::spec_refused(pre, post, rule),
            None => {
                &&& post.spec_passed() == pre.spec_passed().update(
                    s as int,
                    (pre.spec_passed()[s as int] + 1) as usize,
                )
                &&& post.spec_items() == pre.spec_items()
                &&& post.spec_lost() == pre.spec_lost()
                &&& post.spec_horizon() == pre.spec_horizon()
                &&& post.spec_observed() == pre.spec_observed()
                &&& post.spec_uses() == pre.spec_uses()
                &&& post.spec_points() == pre.spec_points()
                &&& post.spec_reported() == pre.spec_reported()
                &&& post.spec_leases() == pre.spec_leases()
                &&& post.spec_ranges() == pre.spec_ranges()
                &&& post.spec_outputs() == pre.spec_outputs()
            },
        }
    }

    /// `Lose(s)`.
    pub open spec fn spec_lose(pre: DeviceModel, post: DeviceModel, s: usize) -> bool {
        match pre.spec_lose_refusal(s) {
            Some(rule) => Self::spec_refused(pre, post, rule),
            None => {
                &&& post.spec_lost() == pre.spec_lost().update(s as int, true)
                &&& post.spec_items() == pre.spec_items()
                &&& post.spec_passed() == pre.spec_passed()
                &&& post.spec_horizon() == pre.spec_horizon()
                &&& post.spec_observed() == pre.spec_observed()
                &&& post.spec_uses() == pre.spec_uses()
                &&& post.spec_points() == pre.spec_points()
                &&& post.spec_reported() == pre.spec_reported()
                &&& post.spec_leases() == pre.spec_leases()
                &&& post.spec_ranges() == pre.spec_ranges()
                &&& post.spec_outputs() == pre.spec_outputs()
            },
        }
    }

    /// `Observe(p)`.
    pub open spec fn spec_observe(pre: DeviceModel, post: DeviceModel, p: usize) -> bool {
        match pre.spec_observe_refusal(p) {
            Some(rule) => Self::spec_refused(pre, post, rule),
            None => {
                let cover = pre.spec_points()[p as int].2;
                &&& post.spec_observed() == Seq::new(
                    pre.spec_streams() as nat,
                    |t: int| spec_max(pre.spec_observed()[t] as int, cover[t] as int) as usize,
                )
                &&& post.spec_items() == pre.spec_items()
                &&& post.spec_passed() == pre.spec_passed()
                &&& post.spec_lost() == pre.spec_lost()
                &&& post.spec_horizon() == pre.spec_horizon()
                &&& post.spec_uses() == pre.spec_uses()
                &&& post.spec_points() == pre.spec_points()
                &&& post.spec_reported() == pre.spec_reported()
                &&& post.spec_leases() == pre.spec_leases()
                &&& post.spec_ranges() == pre.spec_ranges()
                &&& post.spec_outputs() == pre.spec_outputs()
            },
        }
    }

    /// `Report(r, n)`.
    pub open spec fn spec_report(pre: DeviceModel, post: DeviceModel, r: usize, n: u64) -> bool {
        match pre.spec_report_refusal(r, n) {
            Some(rule) => Self::spec_refused(pre, post, rule),
            None => {
                &&& post.spec_reported() == pre.spec_reported().update(r as int, n)
                &&& post.spec_items() == pre.spec_items()
                &&& post.spec_passed() == pre.spec_passed()
                &&& post.spec_lost() == pre.spec_lost()
                &&& post.spec_horizon() == pre.spec_horizon()
                &&& post.spec_observed() == pre.spec_observed()
                &&& post.spec_uses() == pre.spec_uses()
                &&& post.spec_points() == pre.spec_points()
                &&& post.spec_leases() == pre.spec_leases()
                &&& post.spec_ranges() == pre.spec_ranges()
                &&& post.spec_outputs() == pre.spec_outputs()
            },
        }
    }

    /// `Grant(x)`.
    pub open spec fn spec_grant(pre: DeviceModel, post: DeviceModel, x: usize) -> bool {
        match pre.spec_grant_refusal(x) {
            Some(rule) => Self::spec_refused(pre, post, rule),
            None => {
                &&& post.spec_leases() == pre.spec_leases().push(
                    LeaseRecord { range: x, epoch: pre.spec_ranges()[x as int].epoch, live: true },
                )
                &&& post.spec_items() == pre.spec_items()
                &&& post.spec_passed() == pre.spec_passed()
                &&& post.spec_lost() == pre.spec_lost()
                &&& post.spec_horizon() == pre.spec_horizon()
                &&& post.spec_observed() == pre.spec_observed()
                &&& post.spec_uses() == pre.spec_uses()
                &&& post.spec_points() == pre.spec_points()
                &&& post.spec_reported() == pre.spec_reported()
                &&& post.spec_ranges() == pre.spec_ranges()
                &&& post.spec_outputs() == pre.spec_outputs()
            },
        }
    }

    /// `Return(l)`.
    pub open spec fn spec_return(pre: DeviceModel, post: DeviceModel, l: usize) -> bool {
        match pre.spec_return_refusal(l) {
            Some(rule) => Self::spec_refused(pre, post, rule),
            None => {
                &&& post.spec_leases() == pre.spec_leases().update(
                    l as int,
                    LeaseRecord { live: false, ..pre.spec_leases()[l as int] },
                )
                &&& post.spec_items() == pre.spec_items()
                &&& post.spec_passed() == pre.spec_passed()
                &&& post.spec_lost() == pre.spec_lost()
                &&& post.spec_horizon() == pre.spec_horizon()
                &&& post.spec_observed() == pre.spec_observed()
                &&& post.spec_uses() == pre.spec_uses()
                &&& post.spec_points() == pre.spec_points()
                &&& post.spec_reported() == pre.spec_reported()
                &&& post.spec_ranges() == pre.spec_ranges()
                &&& post.spec_outputs() == pre.spec_outputs()
            },
        }
    }

    /// The ranges after range `x` changed to `mapping` under `epoch`, the rest unchanged.
    pub open spec fn spec_remapped(
        pre: DeviceModel,
        post: DeviceModel,
        x: usize,
        range: RangeRecord,
    ) -> bool {
        &&& post.spec_ranges() == pre.spec_ranges().update(x as int, range)
        &&& post.spec_items() == pre.spec_items()
        &&& post.spec_passed() == pre.spec_passed()
        &&& post.spec_lost() == pre.spec_lost()
        &&& post.spec_horizon() == pre.spec_horizon()
        &&& post.spec_observed() == pre.spec_observed()
        &&& post.spec_uses() == pre.spec_uses()
        &&& post.spec_points() == pre.spec_points()
        &&& post.spec_reported() == pre.spec_reported()
        &&& post.spec_leases() == pre.spec_leases()
        &&& post.spec_outputs() == pre.spec_outputs()
    }

    /// `Map(x)`.
    pub open spec fn spec_map(pre: DeviceModel, post: DeviceModel, x: usize) -> bool {
        match pre.spec_map_refusal(x) {
            Some(rule) => Self::spec_refused(pre, post, rule),
            None => Self::spec_remapped(
                pre,
                post,
                x,
                RangeRecord {
                    direct: true,
                    mapping: Mapping::Owned,
                    epoch: (pre.spec_ranges()[x as int].epoch + 1) as u64,
                    written: None,
                },
            ),
        }
    }

    /// `Release(x)`.
    pub open spec fn spec_release(pre: DeviceModel, post: DeviceModel, x: usize) -> bool {
        match pre.spec_release_refusal(x) {
            Some(rule) => Self::spec_refused(pre, post, rule),
            None => Self::spec_remapped(
                pre,
                post,
                x,
                RangeRecord { mapping: Mapping::Retiring, ..pre.spec_ranges()[x as int] },
            ),
        }
    }

    /// `Unmap(x)`.
    pub open spec fn spec_unmap(pre: DeviceModel, post: DeviceModel, x: usize) -> bool {
        match pre.spec_unmap_refusal(x) {
            Some(rule) => Self::spec_refused(pre, post, rule),
            None => Self::spec_remapped(
                pre,
                post,
                x,
                RangeRecord { mapping: Mapping::Free, ..pre.spec_ranges()[x as int] },
            ),
        }
    }

    /// `Place(x)`.
    pub open spec fn spec_place(pre: DeviceModel, post: DeviceModel, x: usize) -> bool {
        match pre.spec_place_refusal(x) {
            Some(rule) => Self::spec_refused(pre, post, rule),
            None => Self::spec_remapped(
                pre,
                post,
                x,
                RangeRecord {
                    epoch: (pre.spec_ranges()[x as int].epoch + 1) as u64,
                    written: None,
                    ..pre.spec_ranges()[x as int]
                },
            ),
        }
    }

    /// `Next` of `Device.tla`, by input.
    pub open spec fn spec_device_next(pre: DeviceModel, post: DeviceModel, input: DeviceInput) -> bool {
        match input {
            DeviceInput::Issue { stream, rank, batch, range, write, fill, moved, lease } =>
                Self::spec_issue(pre, post, stream, rank, batch, range, write, fill, moved, lease),
            DeviceInput::Record { stream } => Self::spec_record(pre, post, stream),
            DeviceInput::Wait { stream, point } => Self::spec_wait(pre, post, stream, point),
            DeviceInput::Pass { stream } => Self::spec_pass(pre, post, stream),
            DeviceInput::Lose { stream } => Self::spec_lose(pre, post, stream),
            DeviceInput::Observe { point } => Self::spec_observe(pre, post, point),
            DeviceInput::Report { rank, batch } => Self::spec_report(pre, post, rank, batch),
            DeviceInput::Grant { range } => Self::spec_grant(pre, post, range),
            DeviceInput::Return { lease } => Self::spec_return(pre, post, lease),
            DeviceInput::Map { range } => Self::spec_map(pre, post, range),
            DeviceInput::Release { range } => Self::spec_release(pre, post, range),
            DeviceInput::Unmap { range } => Self::spec_unmap(pre, post, range),
            DeviceInput::Place { range } => Self::spec_place(pre, post, range),
        }
    }

    /// `Init` of `Device.tla`: `streams` streams, `ranks` ranks, and one range per entry of
    /// `direct`, directly addressed where it is true.
    pub open spec fn spec_init(m: DeviceModel, streams: nat, ranks: nat, direct: Seq<bool>) -> bool {
        &&& m.spec_items() == Seq::new(streams, |s: int| Seq::<Item>::empty())
        &&& m.spec_passed() == Seq::new(streams, |s: int| 0usize)
        &&& m.spec_lost() == Seq::new(streams, |s: int| false)
        &&& m.spec_horizon() == Seq::new(streams, |s: int| Seq::new(streams, |t: int| 0usize))
        &&& m.spec_observed() == Seq::new(streams, |s: int| 0usize)
        &&& m.spec_uses() == Seq::<UseRecord>::empty()
        &&& m.spec_points() == Seq::<(usize, usize, Seq<usize>)>::empty()
        &&& m.spec_reported() == Seq::new(ranks, |r: int| 0u64)
        &&& m.spec_leases() == Seq::<LeaseRecord>::empty()
        &&& m.spec_ranges() == Seq::new(
            direct.len(),
            |x: int| RangeRecord {
                direct: direct[x],
                mapping: if direct[x] { Mapping::Free } else { Mapping::Owned },
                epoch: 0,
                written: None,
            },
        )
        &&& m.spec_outputs() == Seq::<DeviceOutput>::empty()
    }

    // ------------------------------------------------------------------------------------------
    // What the device does (`DeviceSafety.tla`).
    // ------------------------------------------------------------------------------------------

    /// `NoUnmappedUse`.
    pub open spec fn spec_no_unmapped_use(&self) -> bool {
        forall|u: int| #![trigger self.spec_uses()[u]]
            0 <= u < self.spec_uses().len()
                && self.spec_ranges()[self.spec_uses()[u].range as int].direct
                && !self.spec_use_passed(u) ==> {
                let range = self.spec_ranges()[self.spec_uses()[u].range as int];
                range.mapping != Mapping::Free && range.epoch == self.spec_uses()[u].epoch
            }
    }

    /// `ReportCovers`.
    pub open spec fn spec_report_covers(&self) -> bool {
        forall|u: int|
            0 <= u < self.spec_uses().len() ==> match (#[trigger] self.spec_uses()[u]).rank {
                Some(r) => self.spec_uses()[u].batch <= self.spec_reported()[r as int] ==> self.spec_use_passed(u),
                None => true,
            }
    }

    /// `NoRace`.
    pub open spec fn spec_no_race(&self) -> bool {
        forall|a: int, b: int|
            0 <= a < b < self.spec_uses().len()
                && self.spec_conflict(a, b)
                && self.spec_use_passed(b) ==> self.spec_use_passed(a)
    }

    /// `NoUninitRead`.
    pub open spec fn spec_no_uninit_read(&self) -> bool {
        forall|u: int| #![trigger self.spec_uses()[u]]
            0 <= u < self.spec_uses().len() && !self.spec_uses()[u].write && self.spec_use_passed(u) ==>
                match self.spec_uses()[u].source {
                    Some(w) => w < self.spec_uses().len() && self.spec_uses()[w as int].write
                        && self.spec_uses()[w as int].fill
                        && self.spec_uses()[w as int].range == self.spec_uses()[u].range
                        && self.spec_uses()[w as int].epoch == self.spec_uses()[u].epoch
                        && self.spec_use_passed(w as int),
                    None => false,
                }
    }

    /// The inductive invariant: the parts below, over the machine's variables.
    pub closed spec fn spec_inv(&self) -> bool {
        let (items, passed, lost, horizon, observed) = (
            self.spec_items(),
            self.spec_passed(),
            self.spec_lost(),
            self.spec_horizon(),
            self.spec_observed(),
        );
        let (uses, points, reported, leases, ranges) = (
            self.spec_uses(),
            self.spec_points(),
            self.spec_reported(),
            self.spec_leases(),
            self.spec_ranges(),
        );
        &&& self.outputs.wf()
        &&& shape(items, passed, lost, horizon, observed)
        &&& bounded(items, uses.len(), points.len(), leases.len())
        &&& items_named(items, uses, points)
        &&& uses_placed(uses, items)
        &&& uses_valid(uses, ranges, reported, leases)
        &&& points_placed(points, items)
        &&& leases_valid(leases, ranges)
        &&& ranges_valid(ranges)
        &&& covers_recorded(items, points)
        &&& horizons(items, points, horizon)
        &&& waits_passed(items, passed, points)
        &&& covers_passed(points, passed)
        &&& truth(observed, passed)
        &&& ordered(uses, passed, items, points)
        &&& completion(uses, reported, observed)
        &&& leased(uses, ranges, leases, observed)
        &&& sourced(uses, ranges)
        &&& stream_ordered(uses)
    }
}

// ----------------------------------------------------------------------------------------------
// Predicates over the variables, each a function of the variables it reads, so a step that
// leaves those variables keeps it.
// ----------------------------------------------------------------------------------------------

/// A point's stream, position and cover.
pub type PointView = (usize, usize, Seq<usize>);

/// `UsePassed(u)`.
pub open spec fn use_passed(uses: Seq<UseRecord>, passed: Seq<usize>, u: int) -> bool {
    uses[u].pos < passed[uses[u].stream as int]
}

/// `PointPassed(p)`.
pub open spec fn point_passed(points: Seq<PointView>, passed: Seq<usize>, p: int) -> bool {
    points[p].1 < passed[points[p].0 as int]
}

/// `Ended(u)`.
pub open spec fn ended(uses: Seq<UseRecord>, observed: Seq<usize>, u: int) -> bool {
    uses[u].pos < observed[uses[u].stream as int]
}

/// `Conflict(a, b)`.
pub open spec fn conflict(uses: Seq<UseRecord>, a: int, b: int) -> bool {
    &&& uses[a].stream != uses[b].stream
    &&& uses[a].range == uses[b].range
    &&& uses[a].write || uses[b].write
}

/// What stream `s` waited for on stream `t` before its position `i`: the largest cover on `t` of
/// the points its waits below `i` name (0 for none).
pub open spec fn horizon_at(items: Seq<Seq<Item>>, points: Seq<PointView>, s: int, i: int, t: int) -> int
    decreases i,
{
    if i <= 0 {
        0
    } else {
        let before = horizon_at(items, points, s, i - 1, t);
        match items[s][i - 1] {
            Item::Wait(q) => spec_max(before, points[q as int].2[t] as int),
            _ => before,
        }
    }
}

/// Every per-stream variable has one entry per stream, and a stream passed no more than it holds.
#[verifier::opaque]
spec fn shape(
    items: Seq<Seq<Item>>,
    passed: Seq<usize>,
    lost: Seq<bool>,
    horizon: Seq<Seq<usize>>,
    observed: Seq<usize>,
) -> bool {
    let n = items.len();
    &&& passed.len() == n
    &&& lost.len() == n
    &&& horizon.len() == n
    &&& observed.len() == n
    &&& forall|s: int| 0 <= s < n ==> (#[trigger] horizon[s]).len() == n
    &&& forall|s: int| 0 <= s < n ==> #[trigger] passed[s] <= items[s].len()
}

/// Every count stays below what a position or a number is stored in.
#[verifier::opaque]
spec fn bounded(items: Seq<Seq<Item>>, uses: nat, points: nat, leases: nat) -> bool {
    &&& forall|s: int| 0 <= s < items.len() ==> (#[trigger] items[s]).len() < usize::MAX
    &&& uses < usize::MAX
    &&& points < usize::MAX
    &&& leases < usize::MAX
}

/// Every item names the use or point at its position, or a point of another stream it waits.
#[verifier::opaque]
spec fn items_named(items: Seq<Seq<Item>>, uses: Seq<UseRecord>, points: Seq<PointView>) -> bool {
    forall|s: int, i: int| 0 <= s < items.len() && 0 <= i < items[s].len() ==>
        match (#[trigger] items[s][i]) {
            Item::Use(u) => u < uses.len() && uses[u as int].stream == s && uses[u as int].pos == i,
            Item::Record(p) => p < points.len() && points[p as int].0 == s && points[p as int].1 == i,
            Item::Wait(p) => p < points.len() && points[p as int].0 != s,
        }
}

/// Every use is the item at its position.
#[verifier::opaque]
spec fn uses_placed(uses: Seq<UseRecord>, items: Seq<Seq<Item>>) -> bool {
    forall|u: int| #![trigger uses[u]] 0 <= u < uses.len() ==> {
        &&& uses[u].stream < items.len()
        &&& uses[u].pos < items[uses[u].stream as int].len()
        &&& items[uses[u].stream as int][uses[u].pos as int] == Item::Use(u as usize)
    }
}

/// Every use names a range, a batch of a rank or none, and for a direct range a lease of it under
/// the use's mapping.
#[verifier::opaque]
spec fn uses_valid(
    uses: Seq<UseRecord>,
    ranges: Seq<RangeRecord>,
    reported: Seq<u64>,
    leases: Seq<LeaseRecord>,
) -> bool {
    forall|u: int| #![trigger uses[u]] 0 <= u < uses.len() ==> {
        &&& uses[u].range < ranges.len()
        &&& match uses[u].rank {
            Some(r) => r < reported.len() && uses[u].batch >= 1,
            None => uses[u].batch == 0,
        }
        &&& if ranges[uses[u].range as int].direct {
            match uses[u].lease {
                Some(l) => l < leases.len() && leases[l as int].range == uses[u].range
                    && leases[l as int].epoch == uses[u].epoch,
                None => false,
            }
        } else {
            uses[u].lease is None
        }
    }
}

/// Every point is the item at its position, and covers its own stream up to it.
#[verifier::opaque]
spec fn points_placed(points: Seq<PointView>, items: Seq<Seq<Item>>) -> bool {
    forall|p: int| #![trigger points[p]] 0 <= p < points.len() ==> {
        &&& points[p].0 < items.len()
        &&& points[p].1 < items[points[p].0 as int].len()
        &&& items[points[p].0 as int][points[p].1 as int] == Item::Record(p as usize)
        &&& points[p].2.len() == items.len()
        &&& points[p].2[points[p].0 as int] == points[p].1
    }
}

/// Every lease is of a direct range.
#[verifier::opaque]
spec fn leases_valid(leases: Seq<LeaseRecord>, ranges: Seq<RangeRecord>) -> bool {
    forall|l: int| #![trigger leases[l]] 0 <= l < leases.len() ==>
        leases[l].range < ranges.len() && ranges[leases[l].range as int].direct
}

/// A page is always mapped.
#[verifier::opaque]
spec fn ranges_valid(ranges: Seq<RangeRecord>) -> bool {
    forall|x: int| #![trigger ranges[x]] 0 <= x < ranges.len() && !ranges[x].direct ==>
        ranges[x].mapping == Mapping::Owned
}

/// A point's cover of another stream is what its stream had waited for when it was recorded.
#[verifier::opaque]
spec fn covers_recorded(items: Seq<Seq<Item>>, points: Seq<PointView>) -> bool {
    forall|p: int, t: int| #![trigger points[p].2[t]]
        0 <= p < points.len() && 0 <= t < items.len() && t != points[p].0 ==>
            points[p].2[t] as int == horizon_at(items, points, points[p].0 as int, points[p].1 as int, t)
}

/// A stream's horizon is what it waited for so far.
#[verifier::opaque]
spec fn horizons(items: Seq<Seq<Item>>, points: Seq<PointView>, horizon: Seq<Seq<usize>>) -> bool {
    forall|s: int, t: int| #![trigger horizon[s][t]]
        0 <= s < items.len() && 0 <= t < items.len() ==>
            horizon[s][t] as int == horizon_at(items, points, s, items[s].len() as int, t)
}

/// The device passed a wait only after its point.
#[verifier::opaque]
spec fn waits_passed(items: Seq<Seq<Item>>, passed: Seq<usize>, points: Seq<PointView>) -> bool {
    forall|s: int, i: int| 0 <= s < items.len() && 0 <= i < passed[s] ==>
        match (#[trigger] items[s][i]) {
            Item::Wait(q) => point_passed(points, passed, q as int),
            _ => true,
        }
}

/// The device passed a point only after everything it covers.
#[verifier::opaque]
spec fn covers_passed(points: Seq<PointView>, passed: Seq<usize>) -> bool {
    forall|p: int, t: int| #![trigger points[p].2[t]]
        0 <= p < points.len() && 0 <= t < passed.len() && point_passed(points, passed, p) ==>
            points[p].2[t] <= passed[t]
}

/// `Truth`.
#[verifier::opaque]
spec fn truth(observed: Seq<usize>, passed: Seq<usize>) -> bool {
    forall|t: int| #![trigger observed[t]] 0 <= t < observed.len() ==> observed[t] <= passed[t]
}

/// Of two conflicting uses, the earlier passed, or the later's stream waited for it first.
#[verifier::opaque]
spec fn ordered(uses: Seq<UseRecord>, passed: Seq<usize>, items: Seq<Seq<Item>>, points: Seq<PointView>) -> bool {
    forall|a: int, b: int| #![trigger uses[a], uses[b]]
        0 <= a < b < uses.len() && conflict(uses, a, b) ==>
            use_passed(uses, passed, a) || (uses[a].pos as int) < horizon_at(
                items,
                points,
                uses[b].stream as int,
                uses[b].pos as int,
                uses[a].stream as int,
            )
}

/// `CompletionRule`.
#[verifier::opaque]
spec fn completion(uses: Seq<UseRecord>, reported: Seq<u64>, observed: Seq<usize>) -> bool {
    forall|u: int| #![trigger uses[u]] 0 <= u < uses.len() ==> match uses[u].rank {
        Some(r) => uses[u].batch <= reported[r as int] ==> ended(uses, observed, u),
        None => true,
    }
}

/// `LeaseRule`.
#[verifier::opaque]
spec fn leased(
    uses: Seq<UseRecord>,
    ranges: Seq<RangeRecord>,
    leases: Seq<LeaseRecord>,
    observed: Seq<usize>,
) -> bool {
    &&& forall|u: int| #![trigger uses[u]]
        0 <= u < uses.len() && ranges[uses[u].range as int].direct && !ended(uses, observed, u) ==>
            leases[uses[u].lease.unwrap() as int].live
    &&& forall|l: int| #![trigger leases[l]] 0 <= l < leases.len() && leases[l].live ==>
        ranges[leases[l].range as int].mapping != Mapping::Free
            && ranges[leases[l].range as int].epoch == leases[l].epoch
}

/// Every read names as its source an earlier write of its range under the same mapping or
/// placement, a write names none, and a range's last write is a write of it under its current
/// mapping or placement.
#[verifier::opaque]
spec fn sourced(uses: Seq<UseRecord>, ranges: Seq<RangeRecord>) -> bool {
    &&& forall|u: int| #![trigger uses[u]] 0 <= u < uses.len() ==> if uses[u].write {
        uses[u].source is None
    } else {
        match uses[u].source {
            Some(w) => w < u && uses[w as int].write && uses[w as int].fill
                && uses[w as int].range == uses[u].range && uses[w as int].epoch == uses[u].epoch,
            None => false,
        }
    }
    &&& forall|x: int| #![trigger ranges[x]] 0 <= x < ranges.len() ==> match ranges[x].written {
        Some(w) => w < uses.len() && uses[w as int].write && uses[w as int].fill && uses[w as int].range == x
            && uses[w as int].epoch == ranges[x].epoch,
        None => true,
    }
}

/// Uses of one stream lie on it in the order they were issued.
#[verifier::opaque]
spec fn stream_ordered(uses: Seq<UseRecord>) -> bool {
    forall|a: int, b: int| #![trigger uses[a], uses[b]]
        0 <= a < b < uses.len() && uses[a].stream == uses[b].stream ==> uses[a].pos < uses[b].pos
}

// ----------------------------------------------------------------------------------------------
// Lemmas.
// ----------------------------------------------------------------------------------------------

/// `horizon_at` reads only the first `i` items of `s` and the covers of the points they wait: a
/// state that keeps both keeps it.
proof fn lemma_horizon_extend(
    items: Seq<Seq<Item>>,
    points: Seq<PointView>,
    items2: Seq<Seq<Item>>,
    points2: Seq<PointView>,
    s: int,
    i: int,
    t: int,
)
    requires
        0 <= s < items.len(),
        s < items2.len(),
        0 <= i <= items[s].len(),
        i <= items2[s].len(),
        forall|j: int| 0 <= j < i ==> items2[s][j] == items[s][j],
        forall|j: int| 0 <= j < i ==> match #[trigger] items[s][j] {
            Item::Wait(q) => q < points.len(),
            _ => true,
        },
        points.len() <= points2.len(),
        forall|q: int| 0 <= q < points.len() ==> points2[q] == points[q],
    ensures
        horizon_at(items2, points2, s, i, t) == horizon_at(items, points, s, i, t),
    decreases i,
{
    if i > 0 {
        lemma_horizon_extend(items, points, items2, points2, s, i - 1, t);
        assert(items2[s][i - 1] == items[s][i - 1]);
        match items[s][i - 1] {
            Item::Wait(q) => assert(points2[q as int] == points[q as int]),
            _ => {},
        }
    }
}

/// `horizon_at` of every stream at every position up to its old length is kept when items are
/// appended to one stream and points to the points.
proof fn lemma_horizon_append(
    items: Seq<Seq<Item>>,
    uses: Seq<UseRecord>,
    points: Seq<PointView>,
    items2: Seq<Seq<Item>>,
    points2: Seq<PointView>,
    s: int,
    item: Item,
)
    requires
        items_named(items, uses, points),
        0 <= s < items.len(),
        items2 == items.update(s, items[s].push(item)),
        points.len() <= points2.len(),
        forall|q: int| 0 <= q < points.len() ==> points2[q] == points[q],
    ensures
        forall|k: int, i: int, t: int| 0 <= k < items.len() && 0 <= i <= items[k].len() ==>
            #[trigger] horizon_at(items2, points2, k, i, t) == horizon_at(items, points, k, i, t),
{
    reveal(items_named);
    assert forall|k: int, i: int, t: int| 0 <= k < items.len() && 0 <= i <= items[k].len() implies
        #[trigger] horizon_at(items2, points2, k, i, t) == horizon_at(items, points, k, i, t) by {
        assert forall|j: int| 0 <= j < i implies items2[k][j] == items[k][j] by {
            if k == s {
                assert(items2[s] == items[s].push(item));
            }
        };
        assert forall|j: int| 0 <= j < i implies match #[trigger] items[k][j] {
            Item::Wait(q) => q < points.len(),
            _ => true,
        } by {
            match items[k][j] {
                Item::Wait(q) => {},
                _ => {},
            }
        };
        lemma_horizon_extend(items, points, items2, points2, k, i, t);
    };
}

/// Everything a stream waited for before a position it passed was passed.
proof fn lemma_horizon_passed(
    items: Seq<Seq<Item>>,
    uses: Seq<UseRecord>,
    points: Seq<PointView>,
    passed: Seq<usize>,
    s: int,
    i: int,
    t: int,
)
    requires
        items_named(items, uses, points),
        waits_passed(items, passed, points),
        covers_passed(points, passed),
        passed.len() == items.len(),
        0 <= s < items.len(),
        0 <= t < items.len(),
        0 <= i <= passed[s],
        passed[s] <= items[s].len(),
    ensures
        horizon_at(items, points, s, i, t) <= passed[t],
    decreases i,
{
    if i > 0 {
        lemma_horizon_passed(items, uses, points, passed, s, i - 1, t);
        reveal(items_named);
        reveal(waits_passed);
        reveal(covers_passed);
        match items[s][i - 1] {
            Item::Wait(q) => {
                assert(point_passed(points, passed, q as int));
                assert(points[q as int].2[t] <= passed[t]);
            },
            _ => {},
        }
    }
}

/// The invariant implies what the device does: `NoUnmappedUse`, `ReportCovers` and `NoRace`.
pub proof fn lemma_inv_implies_device(m: DeviceModel)
    requires
        m.inv(),
    ensures
        m.spec_no_unmapped_use(),
        m.spec_report_covers(),
        m.spec_no_race(),
        m.spec_no_uninit_read(),
{
    let (items, passed, observed) = (m.spec_items(), m.spec_passed(), m.spec_observed());
    let (uses, points, ranges, leases) = (m.spec_uses(), m.spec_points(), m.spec_ranges(), m.spec_leases());
    reveal(shape);
    reveal(truth);
    reveal(uses_placed);
    reveal(uses_valid);
    reveal(leased);
    reveal(completion);
    reveal(ordered);
    assert forall|u: int| #![trigger m.spec_uses()[u]]
        0 <= u < uses.len() && ranges[uses[u].range as int].direct && !m.spec_use_passed(u) implies {
            let range = ranges[uses[u].range as int];
            range.mapping != Mapping::Free && range.epoch == uses[u].epoch
        } by {
        assert(observed[uses[u].stream as int] <= passed[uses[u].stream as int]);
        assert(!ended(uses, observed, u));
        let l = uses[u].lease.unwrap() as int;
        assert(leases[l].live);
    };
    assert forall|u: int| 0 <= u < uses.len() implies match (#[trigger] m.spec_uses()[u]).rank {
        Some(r) => m.spec_uses()[u].batch <= m.spec_reported()[r as int] ==> m.spec_use_passed(u),
        None => true,
    } by {
        assert(observed[uses[u].stream as int] <= passed[uses[u].stream as int]);
    };
    assert forall|a: int, b: int|
        0 <= a < b < uses.len() && m.spec_conflict(a, b) && m.spec_use_passed(b) implies m.spec_use_passed(a) by {
        lemma_horizon_passed(items, uses, points, passed, uses[b].stream as int, uses[b].pos as int, uses[a].stream as int);
    };
    reveal(sourced);
    reveal(stream_ordered);
    assert forall|u: int| #![trigger m.spec_uses()[u]]
        0 <= u < uses.len() && !uses[u].write && m.spec_use_passed(u) implies match uses[u].source {
            Some(w) => w < uses.len() && uses[w as int].write && uses[w as int].fill
                && uses[w as int].range == uses[u].range
                && uses[w as int].epoch == uses[u].epoch && m.spec_use_passed(w as int),
            None => false,
        } by {
        let w = uses[u].source.unwrap() as int;
        if uses[w].stream == uses[u].stream {
            assert(uses[w].pos < uses[u].pos);
        } else {
            assert(m.spec_conflict(w, u));
        }
    };
}

/// The facts an executable step reads its indices by.
proof fn lemma_bounds(m: DeviceModel)
    requires
        m.inv(),
    ensures
        m.passed@.len() == m.items@.len(),
        m.lost@.len() == m.items@.len(),
        m.horizon@.len() == m.items@.len(),
        m.observed@.len() == m.items@.len(),
        forall|s: int| 0 <= s < m.items@.len() ==> (#[trigger] m.horizon@[s])@.len() == m.items@.len(),
        forall|s: int| 0 <= s < m.items@.len() ==> #[trigger] m.passed@[s] <= m.items@[s]@.len(),
        forall|u: int| #![trigger m.uses@[u]] 0 <= u < m.uses@.len() ==> {
            &&& m.uses@[u].stream < m.items@.len()
            &&& m.uses@[u].range < m.ranges@.len()
            &&& match m.uses@[u].rank {
                Some(r) => r < m.reported@.len(),
                None => true,
            }
        },
        forall|p: int| #![trigger m.points@[p]] 0 <= p < m.points@.len() ==>
            m.points@[p].stream < m.items@.len() && m.points@[p].cover@.len() == m.items@.len(),
        forall|l: int| #![trigger m.leases@[l]] 0 <= l < m.leases@.len() ==> m.leases@[l].range < m.ranges@.len(),
{
    reveal(shape);
    reveal(uses_placed);
    reveal(uses_valid);
    reveal(points_placed);
    reveal(leases_valid);
    assert forall|s: int| 0 <= s < m.items@.len() implies (#[trigger] m.horizon@[s])@.len() == m.items@.len() by {
        assert(m.spec_horizon()[s] == m.horizon@[s]@);
    };
    assert forall|s: int| 0 <= s < m.items@.len() implies #[trigger] m.passed@[s] <= m.items@[s]@.len() by {
        assert(m.spec_items()[s] == m.items@[s]@);
    };
    assert forall|p: int| #![trigger m.points@[p]] 0 <= p < m.points@.len() implies
        m.points@[p].stream < m.items@.len() && m.points@[p].cover@.len() == m.items@.len() by {
        assert(m.spec_points()[p] == (m.points@[p].stream, m.points@[p].pos, m.points@[p].cover@));
    };
}

/// The invariant after a refusal: the variables are as they were.
proof fn lemma_same(pre: DeviceModel, post: DeviceModel)
    requires
        pre.inv(),
        post.outputs.wf(),
        DeviceModel::spec_same(pre, post),
    ensures
        post.inv(),
{
}

// ----------------------------------------------------------------------------------------------
// The invariant across each action, over the variables the action changes.
// ----------------------------------------------------------------------------------------------

proof fn lemma_issue(
    pre: DeviceModel,
    post: DeviceModel,
    s: usize,
    r: Option<usize>,
    b: u64,
    x: usize,
    w: bool,
    f: bool,
    m: bool,
    l: Option<usize>,
)
    requires
        pre.inv(),
        post.outputs.wf(),
        pre.spec_issue_refusal(s, r, b, x, w, f, l) is None,
        DeviceModel::spec_issue(pre, post, s, r, b, x, w, f, m, l),
    ensures
        post.inv(),
{
    let (items, passed, horizon, observed) = (pre.spec_items(), pre.spec_passed(), pre.spec_horizon(), pre.spec_observed());
    let (uses, points, reported, leases, ranges) = (pre.spec_uses(), pre.spec_points(), pre.spec_reported(), pre.spec_leases(), pre.spec_ranges());
    let (items2, uses2) = (post.spec_items(), post.spec_uses());
    let n = items.len();
    let u = uses.len() as int;
    let len = items[s as int].len() as int;
    reveal(bounded);
    let use_ = uses2[u];
    assert(use_.stream == s && use_.pos == len && use_.range == x && use_.lease == l);
    assert(use_.write == w && use_.fill == f && use_.epoch == ranges[x as int].epoch);
    // A write changes only its range's last write.
    let ranges2 = post.spec_ranges();
    assert(ranges2.len() == ranges.len());
    assert forall|y: int| #![trigger ranges2[y]] 0 <= y < ranges.len() implies {
        &&& ranges2[y].direct == ranges[y].direct
        &&& ranges2[y].mapping == ranges[y].mapping
        &&& ranges2[y].epoch == ranges[y].epoch
        &&& (y != x as int || !(w && f) ==> ranges2[y].written == ranges[y].written)
        &&& (y == x as int && w && f ==> ranges2[y].written == Some(u as usize))
    } by {};

    lemma_horizon_append(items, uses, points, items2, points, s as int, Item::Use(u as usize));
    assert(bounded(items2, uses2.len(), points.len(), leases.len())) by {
        assert forall|k: int| 0 <= k < n implies (#[trigger] items2[k]).len() < usize::MAX by {};
    };

    assert(shape(items2, passed, pre.spec_lost(), horizon, observed)) by {
        reveal(shape);
        assert forall|k: int| 0 <= k < n implies #[trigger] passed[k] <= items2[k].len() by {};
    };
    assert(items_named(items2, uses2, points)) by {
        reveal(items_named);
        assert forall|k: int, i: int| 0 <= k < n && 0 <= i < items2[k].len() implies
            match (#[trigger] items2[k][i]) {
                Item::Use(v) => v < uses2.len() && uses2[v as int].stream == k && uses2[v as int].pos == i,
                Item::Record(p) => p < points.len() && points[p as int].0 == k && points[p as int].1 == i,
                Item::Wait(p) => p < points.len() && points[p as int].0 != k,
            } by {
            if !(k == s && i == len) {
                assert(items2[k][i] == items[k][i]);
                match items[k][i] {
                    Item::Use(v) => assert(uses2[v as int] == uses[v as int]),
                    _ => {},
                }
            }
        };
    };
    assert(uses_placed(uses2, items2)) by {
        reveal(uses_placed);
        assert forall|v: int| #![trigger uses2[v]] 0 <= v < uses2.len() implies {
            &&& uses2[v].stream < items2.len()
            &&& uses2[v].pos < items2[uses2[v].stream as int].len()
            &&& items2[uses2[v].stream as int][uses2[v].pos as int] == Item::Use(v as usize)
        } by {
            if v < u {
                assert(uses2[v] == uses[v]);
                let k = uses[v].stream as int;
                assert(items2[k][uses[v].pos as int] == items[k][uses[v].pos as int]);
            }
        };
    };
    assert(leases_valid(leases, ranges2)) by {
        reveal(leases_valid);
        assert forall|k: int| #![trigger leases[k]] 0 <= k < leases.len() implies
            leases[k].range < ranges2.len() && ranges2[leases[k].range as int].direct by {
            assert(ranges2[leases[k].range as int].direct == ranges[leases[k].range as int].direct);
        };
    };
    assert(ranges_valid(ranges2)) by {
        reveal(ranges_valid);
        assert forall|y: int| #![trigger ranges2[y]] 0 <= y < ranges2.len() && !ranges2[y].direct implies
            ranges2[y].mapping == Mapping::Owned by {};
    };
    assert(sourced(uses2, ranges2)) by {
        reveal(sourced);
        assert forall|v: int| #![trigger uses2[v]] 0 <= v < uses2.len() implies if uses2[v].write {
            uses2[v].source is None
        } else {
            match uses2[v].source {
                Some(k) => k < v && uses2[k as int].write && uses2[k as int].fill
                    && uses2[k as int].range == uses2[v].range
                    && uses2[k as int].epoch == uses2[v].epoch,
                None => false,
            }
        } by {
            if v < u {
                assert(uses2[v] == uses[v]);
                match uses[v].source {
                    Some(k) => assert(uses2[k as int] == uses[k as int]),
                    None => {},
                }
            } else if !w {
                let k = ranges[x as int].written.unwrap() as int;
                assert(uses2[k] == uses[k]);
            }
        };
        assert forall|y: int| #![trigger ranges2[y]] 0 <= y < ranges2.len() implies match ranges2[y].written {
            Some(k) => k < uses2.len() && uses2[k as int].write && uses2[k as int].fill
                && uses2[k as int].range == y
                && uses2[k as int].epoch == ranges2[y].epoch,
            None => true,
        } by {
            match ranges2[y].written {
                Some(k) => {
                    if k < u {
                        assert(uses2[k as int] == uses[k as int]);
                    }
                },
                None => {},
            }
        };
    };
    assert(stream_ordered(uses2)) by {
        reveal(stream_ordered);
        reveal(uses_placed);
        assert forall|a: int, c: int| #![trigger uses2[a], uses2[c]]
            0 <= a < c < uses2.len() && uses2[a].stream == uses2[c].stream implies uses2[a].pos < uses2[c].pos by {
            assert(uses2[a] == uses[a]);
            if c < u {
                assert(uses2[c] == uses[c]);
            }
        };
    };
    assert(uses_valid(uses2, ranges2, reported, leases)) by {
        reveal(uses_valid);
        reveal(leases_valid);
        reveal(leased);
        assert forall|v: int| #![trigger uses2[v]] 0 <= v < uses2.len() implies {
            &&& uses2[v].range < ranges.len()
            &&& match uses2[v].rank {
                Some(q) => q < reported.len() && uses2[v].batch >= 1,
                None => uses2[v].batch == 0,
            }
            &&& if ranges[uses2[v].range as int].direct {
                match uses2[v].lease {
                    Some(k) => k < leases.len() && leases[k as int].range == uses2[v].range
                        && leases[k as int].epoch == uses2[v].epoch,
                    None => false,
                }
            } else {
                uses2[v].lease is None
            }
        } by {
            if v < u {
                assert(uses2[v] == uses[v]);
            } else if ranges[x as int].direct {
                let k = l.unwrap() as int;
                assert(leases[k].live);
                assert(leases_valid(leases, ranges));
            }
        };
    };
    assert(points_placed(points, items2)) by {
        reveal(points_placed);
        assert forall|p: int| #![trigger points[p]] 0 <= p < points.len() implies
            items2[points[p].0 as int][points[p].1 as int] == Item::Record(p as usize) by {
            assert(items2[points[p].0 as int][points[p].1 as int] == items[points[p].0 as int][points[p].1 as int]);
        };
    };
    assert(covers_recorded(items2, points)) by {
        reveal(covers_recorded);
        reveal(points_placed);
        assert forall|p: int, t: int| #![trigger points[p].2[t]]
            0 <= p < points.len() && 0 <= t < n && t != points[p].0 implies
            points[p].2[t] as int == horizon_at(items2, points, points[p].0 as int, points[p].1 as int, t) by {
            assert(horizon_at(items2, points, points[p].0 as int, points[p].1 as int, t)
                == horizon_at(items, points, points[p].0 as int, points[p].1 as int, t));
        };
    };
    assert(horizons(items2, points, horizon)) by {
        reveal(horizons);
        assert forall|k: int, t: int| #![trigger horizon[k][t]] 0 <= k < n && 0 <= t < n implies
            horizon[k][t] as int == horizon_at(items2, points, k, items2[k].len() as int, t) by {
            if k == s as int {
                assert(items2[k][len] == Item::Use(u as usize));
                assert(horizon_at(items2, points, k, len + 1, t) == horizon_at(items2, points, k, len, t));
                assert(horizon_at(items2, points, k, len, t) == horizon_at(items, points, k, len, t));
            } else {
                assert(items2[k] == items[k]);
                assert(horizon_at(items2, points, k, items[k].len() as int, t) == horizon_at(items, points, k, items[k].len() as int, t));
            }
        };
    };
    assert(waits_passed(items2, passed, points)) by {
        reveal(waits_passed);
        reveal(shape);
        assert forall|k: int, i: int| 0 <= k < n && 0 <= i < passed[k] implies
            match (#[trigger] items2[k][i]) {
                Item::Wait(q) => point_passed(points, passed, q as int),
                _ => true,
            } by {
            assert(items2[k][i] == items[k][i]);
            match items[k][i] {
                Item::Wait(q) => {},
                _ => {},
            }
        };
    };
    assert(ordered(uses2, passed, items2, points)) by {
        reveal(ordered);
        reveal(truth);
        reveal(completion);
        reveal(horizons);
        reveal(uses_valid);
        reveal(uses_placed);
        assert forall|a: int, c: int| #![trigger uses2[a], uses2[c]]
            0 <= a < c < uses2.len() && conflict(uses2, a, c) implies
            use_passed(uses2, passed, a) || (uses2[a].pos as int) < horizon_at(
                items2, points, uses2[c].stream as int, uses2[c].pos as int, uses2[a].stream as int) by {
            assert(uses2[a] == uses[a]);
            if c < u {
                assert(uses2[c] == uses[c]);
                assert(conflict(uses, a, c));
                assert(horizon_at(items2, points, uses[c].stream as int, uses[c].pos as int, uses[a].stream as int)
                    == horizon_at(items, points, uses[c].stream as int, uses[c].pos as int, uses[a].stream as int));
            } else {
                // The order rule held when the use was issued.
                let ta = uses[a].stream as int;
                assert(c == u);
                assert(uses2[c] == use_);
                assert(uses[a].stream != s && uses[a].range == x && (uses[a].write || w));
                assert(pre.spec_known(s as int, a));
                assert(0 <= ta < n);
                assert(horizon_at(items2, points, s as int, len, ta) == horizon_at(items, points, s as int, len, ta));
                if (uses[a].pos as int) < horizon[s as int][ta] as int {
                    assert(horizon[s as int][ta] as int == horizon_at(items, points, s as int, len, ta));
                } else if ended(uses, observed, a) {
                    reveal(shape);
                    assert(observed[ta] <= passed[ta]);
                } else {
                    match uses[a].rank {
                        Some(q) => {
                            assert(uses[a].batch <= reported[q as int]);
                            assert(ended(uses, observed, a));
                        },
                        None => {},
                    }
                }
            }
        };
    };
    assert(completion(uses2, reported, observed)) by {
        reveal(completion);
        reveal(uses_valid);
        assert forall|v: int| #![trigger uses2[v]] 0 <= v < uses2.len() implies match uses2[v].rank {
            Some(q) => uses2[v].batch <= reported[q as int] ==> ended(uses2, observed, v),
            None => true,
        } by {
            if v < u {
                assert(uses2[v] == uses[v]);
            }
        };
    };
    assert(leased(uses2, ranges2, leases, observed)) by {
        reveal(leased);
        assert forall|v: int| #![trigger uses2[v]]
            0 <= v < uses2.len() && ranges2[uses2[v].range as int].direct && !ended(uses2, observed, v) implies
            leases[uses2[v].lease.unwrap() as int].live by {
            if v < u {
                assert(uses2[v] == uses[v]);
            }
        };
        assert forall|k: int| #![trigger leases[k]] 0 <= k < leases.len() && leases[k].live implies
            ranges2[leases[k].range as int].mapping != Mapping::Free
                && ranges2[leases[k].range as int].epoch == leases[k].epoch by {
            reveal(leases_valid);
        };
    };
}

proof fn lemma_record(pre: DeviceModel, post: DeviceModel, s: usize)
    requires
        pre.inv(),
        post.outputs.wf(),
        pre.spec_record_refusal(s) is None,
        DeviceModel::spec_record(pre, post, s),
    ensures
        post.inv(),
{
    let (items, passed, horizon) = (pre.spec_items(), pre.spec_passed(), pre.spec_horizon());
    let (uses, points) = (pre.spec_uses(), pre.spec_points());
    let (items2, points2) = (post.spec_items(), post.spec_points());
    let n = items.len();
    let p = points.len() as int;
    let len = items[s as int].len() as int;
    reveal(bounded);

    lemma_horizon_append(items, uses, points, items2, points2, s as int, Item::Record(p as usize));
    assert(bounded(items2, uses.len(), points2.len(), pre.spec_leases().len())) by {
        assert forall|k: int| 0 <= k < n implies (#[trigger] items2[k]).len() < usize::MAX by {};
    };

    assert(shape(items2, passed, pre.spec_lost(), horizon, pre.spec_observed())) by {
        reveal(shape);
        assert forall|k: int| 0 <= k < n implies #[trigger] passed[k] <= items2[k].len() by {};
    };
    assert(items_named(items2, uses, points2)) by {
        reveal(items_named);
        assert forall|k: int, i: int| 0 <= k < n && 0 <= i < items2[k].len() implies
            match (#[trigger] items2[k][i]) {
                Item::Use(v) => v < uses.len() && uses[v as int].stream == k && uses[v as int].pos == i,
                Item::Record(q) => q < points2.len() && points2[q as int].0 == k && points2[q as int].1 == i,
                Item::Wait(q) => q < points2.len() && points2[q as int].0 != k,
            } by {
            if !(k == s && i == len) {
                assert(items2[k][i] == items[k][i]);
                match items[k][i] {
                    Item::Record(q) => assert(points2[q as int] == points[q as int]),
                    Item::Wait(q) => assert(points2[q as int] == points[q as int]),
                    _ => {},
                }
            }
        };
    };
    assert(uses_placed(uses, items2)) by {
        reveal(uses_placed);
        assert forall|v: int| #![trigger uses[v]] 0 <= v < uses.len() implies
            items2[uses[v].stream as int][uses[v].pos as int] == Item::Use(v as usize) by {
            assert(items2[uses[v].stream as int][uses[v].pos as int] == items[uses[v].stream as int][uses[v].pos as int]);
        };
    };
    assert(points_placed(points2, items2)) by {
        reveal(points_placed);
        reveal(shape);
        assert forall|q: int| #![trigger points2[q]] 0 <= q < points2.len() implies {
            &&& points2[q].0 < items2.len()
            &&& points2[q].1 < items2[points2[q].0 as int].len()
            &&& items2[points2[q].0 as int][points2[q].1 as int] == Item::Record(q as usize)
            &&& points2[q].2.len() == items2.len()
            &&& points2[q].2[points2[q].0 as int] == points2[q].1
        } by {
            if q < p {
                assert(points2[q] == points[q]);
                assert(items2[points[q].0 as int][points[q].1 as int] == items[points[q].0 as int][points[q].1 as int]);
            }
        };
    };
    assert(covers_recorded(items2, points2)) by {
        reveal(covers_recorded);
        reveal(points_placed);
        reveal(horizons);
        assert forall|q: int, t: int| #![trigger points2[q].2[t]]
            0 <= q < points2.len() && 0 <= t < n && t != points2[q].0 implies
            points2[q].2[t] as int == horizon_at(items2, points2, points2[q].0 as int, points2[q].1 as int, t) by {
            if q < p {
                assert(points2[q] == points[q]);
                assert(horizon_at(items2, points2, points[q].0 as int, points[q].1 as int, t)
                    == horizon_at(items, points, points[q].0 as int, points[q].1 as int, t));
            } else {
                assert(points2[q].2[t] == horizon[s as int][t]);
                assert(horizon_at(items2, points2, s as int, len, t) == horizon_at(items, points, s as int, len, t));
            }
        };
    };
    assert(horizons(items2, points2, horizon)) by {
        reveal(horizons);
        assert forall|k: int, t: int| #![trigger horizon[k][t]] 0 <= k < n && 0 <= t < n implies
            horizon[k][t] as int == horizon_at(items2, points2, k, items2[k].len() as int, t) by {
            if k == s as int {
                assert(items2[k][len] == Item::Record(p as usize));
                assert(horizon_at(items2, points2, k, len + 1, t) == horizon_at(items2, points2, k, len, t));
                assert(horizon_at(items2, points2, k, len, t) == horizon_at(items, points, k, len, t));
            } else {
                assert(items2[k] == items[k]);
                assert(horizon_at(items2, points2, k, items[k].len() as int, t) == horizon_at(items, points, k, items[k].len() as int, t));
            }
        };
    };
    assert(waits_passed(items2, passed, points2)) by {
        reveal(waits_passed);
        reveal(shape);
        reveal(items_named);
        assert forall|k: int, i: int| 0 <= k < n && 0 <= i < passed[k] implies
            match (#[trigger] items2[k][i]) {
                Item::Wait(q) => point_passed(points2, passed, q as int),
                _ => true,
            } by {
            assert(items2[k][i] == items[k][i]);
            match items[k][i] {
                Item::Wait(q) => assert(points2[q as int] == points[q as int]),
                _ => {},
            }
        };
    };
    assert(covers_passed(points2, passed)) by {
        reveal(covers_passed);
        reveal(covers_recorded);
        reveal(points_placed);
        reveal(shape);
        assert forall|q: int, t: int| #![trigger points2[q].2[t]]
            0 <= q < points2.len() && 0 <= t < passed.len() && point_passed(points2, passed, q) implies
            points2[q].2[t] <= passed[t] by {
            if q < p {
                assert(points2[q] == points[q]);
            } else {
                assert(points2[q].0 == s && points2[q].1 as int == len);
                assert(passed[s as int] <= len);
            }
        };
    };
    assert(ordered(uses, passed, items2, points2)) by {
        reveal(ordered);
        reveal(truth);
        reveal(completion);
        reveal(horizons);
        reveal(uses_valid);
        reveal(uses_placed);
        assert forall|a: int, c: int| #![trigger uses[a], uses[c]]
            0 <= a < c < uses.len() && conflict(uses, a, c) implies
            use_passed(uses, passed, a) || (uses[a].pos as int) < horizon_at(
                items2, points2, uses[c].stream as int, uses[c].pos as int, uses[a].stream as int) by {
            assert(horizon_at(items2, points2, uses[c].stream as int, uses[c].pos as int, uses[a].stream as int)
                == horizon_at(items, points, uses[c].stream as int, uses[c].pos as int, uses[a].stream as int));
        };
    };
}

proof fn lemma_wait(pre: DeviceModel, post: DeviceModel, s: usize, p: usize)
    requires
        pre.inv(),
        post.outputs.wf(),
        pre.spec_wait_refusal(s, p) is None,
        DeviceModel::spec_wait(pre, post, s, p),
    ensures
        post.inv(),
{
    let (items, passed, horizon) = (pre.spec_items(), pre.spec_passed(), pre.spec_horizon());
    let (uses, points) = (pre.spec_uses(), pre.spec_points());
    let (items2, horizon2) = (post.spec_items(), post.spec_horizon());
    let n = items.len();
    let len = items[s as int].len() as int;
    reveal(bounded);

    lemma_horizon_append(items, uses, points, items2, points, s as int, Item::Wait(p));
    assert(bounded(items2, uses.len(), points.len(), pre.spec_leases().len())) by {
        assert forall|k: int| 0 <= k < n implies (#[trigger] items2[k]).len() < usize::MAX by {};
    };

    assert(shape(items2, passed, pre.spec_lost(), horizon2, pre.spec_observed())) by {
        reveal(shape);
        assert forall|k: int| 0 <= k < n implies #[trigger] passed[k] <= items2[k].len() by {};
        assert forall|k: int| 0 <= k < n implies (#[trigger] horizon2[k]).len() == n by {};
    };
    assert(items_named(items2, uses, points)) by {
        reveal(items_named);
        assert forall|k: int, i: int| 0 <= k < n && 0 <= i < items2[k].len() implies
            match (#[trigger] items2[k][i]) {
                Item::Use(v) => v < uses.len() && uses[v as int].stream == k && uses[v as int].pos == i,
                Item::Record(q) => q < points.len() && points[q as int].0 == k && points[q as int].1 == i,
                Item::Wait(q) => q < points.len() && points[q as int].0 != k,
            } by {
            if !(k == s && i == len) {
                assert(items2[k][i] == items[k][i]);
            }
        };
    };
    assert(uses_placed(uses, items2)) by {
        reveal(uses_placed);
        assert forall|v: int| #![trigger uses[v]] 0 <= v < uses.len() implies
            items2[uses[v].stream as int][uses[v].pos as int] == Item::Use(v as usize) by {
            assert(items2[uses[v].stream as int][uses[v].pos as int] == items[uses[v].stream as int][uses[v].pos as int]);
        };
    };
    assert(points_placed(points, items2)) by {
        reveal(points_placed);
        assert forall|q: int| #![trigger points[q]] 0 <= q < points.len() implies
            items2[points[q].0 as int][points[q].1 as int] == Item::Record(q as usize) by {
            assert(items2[points[q].0 as int][points[q].1 as int] == items[points[q].0 as int][points[q].1 as int]);
        };
    };
    assert(covers_recorded(items2, points)) by {
        reveal(covers_recorded);
        reveal(points_placed);
        assert forall|q: int, t: int| #![trigger points[q].2[t]]
            0 <= q < points.len() && 0 <= t < n && t != points[q].0 implies
            points[q].2[t] as int == horizon_at(items2, points, points[q].0 as int, points[q].1 as int, t) by {
            assert(horizon_at(items2, points, points[q].0 as int, points[q].1 as int, t)
                == horizon_at(items, points, points[q].0 as int, points[q].1 as int, t));
        };
    };
    assert(horizons(items2, points, horizon2)) by {
        reveal(horizons);
        assert forall|k: int, t: int| #![trigger horizon2[k][t]] 0 <= k < n && 0 <= t < n implies
            horizon2[k][t] as int == horizon_at(items2, points, k, items2[k].len() as int, t) by {
            if k == s as int {
                assert(items2[k][len] == Item::Wait(p));
                assert(horizon_at(items2, points, k, len, t) == horizon_at(items, points, k, len, t));
                let cover = pre.spec_points()[p as int].2;
                let raised = Seq::new(
                    pre.spec_streams() as nat,
                    |j: int| spec_max(pre.spec_horizon()[s as int][j] as int, cover[j] as int) as usize,
                );
                reveal(shape);
                assert(horizon2 == pre.spec_horizon().update(s as int, raised));
                assert(horizon2[k] == raised);
                assert(raised[t] == spec_max(horizon[k][t] as int, points[p as int].2[t] as int) as usize);
                assert(horizon2[k][t] as int == spec_max(horizon[k][t] as int, points[p as int].2[t] as int));
            } else {
                assert(items2[k] == items[k]);
                assert(horizon2[k] == horizon[k]);
                assert(horizon_at(items2, points, k, items[k].len() as int, t) == horizon_at(items, points, k, items[k].len() as int, t));
            }
        };
    };
    assert(waits_passed(items2, passed, points)) by {
        reveal(waits_passed);
        reveal(shape);
        assert forall|k: int, i: int| 0 <= k < n && 0 <= i < passed[k] implies
            match (#[trigger] items2[k][i]) {
                Item::Wait(q) => point_passed(points, passed, q as int),
                _ => true,
            } by {
            assert(items2[k][i] == items[k][i]);
            match items[k][i] {
                Item::Wait(q) => {},
                _ => {},
            }
        };
    };
    assert(ordered(uses, passed, items2, points)) by {
        reveal(ordered);
        reveal(truth);
        reveal(completion);
        reveal(horizons);
        reveal(uses_valid);
        reveal(uses_placed);
        assert forall|a: int, c: int| #![trigger uses[a], uses[c]]
            0 <= a < c < uses.len() && conflict(uses, a, c) implies
            use_passed(uses, passed, a) || (uses[a].pos as int) < horizon_at(
                items2, points, uses[c].stream as int, uses[c].pos as int, uses[a].stream as int) by {
            assert(horizon_at(items2, points, uses[c].stream as int, uses[c].pos as int, uses[a].stream as int)
                == horizon_at(items, points, uses[c].stream as int, uses[c].pos as int, uses[a].stream as int));
        };
    };
}

proof fn lemma_pass(pre: DeviceModel, post: DeviceModel, s: usize)
    requires
        pre.inv(),
        post.outputs.wf(),
        pre.spec_pass_refusal(s) is None,
        DeviceModel::spec_pass(pre, post, s),
    ensures
        post.inv(),
{
    let (items, passed, observed) = (pre.spec_items(), pre.spec_passed(), pre.spec_observed());
    let (uses, points) = (pre.spec_uses(), pre.spec_points());
    let passed2 = post.spec_passed();
    let n = items.len();
    let at = passed[s as int] as int;
    reveal(bounded);
    reveal(shape);
    assert(at < items[s as int].len() && items[s as int].len() < usize::MAX);
    assert(passed2[s as int] as int == at + 1);
    assert forall|k: int| 0 <= k < n implies #[trigger] passed2[k] >= passed[k] by {};

    assert(shape(items, passed2, pre.spec_lost(), pre.spec_horizon(), observed)) by {
        reveal(shape);
        assert forall|k: int| 0 <= k < n implies #[trigger] passed2[k] <= items[k].len() by {};
    };
    assert(waits_passed(items, passed2, points)) by {
        reveal(waits_passed);
        reveal(shape);
        assert forall|k: int, i: int| 0 <= k < n && 0 <= i < passed2[k] implies
            match (#[trigger] items[k][i]) {
                Item::Wait(q) => point_passed(points, passed2, q as int),
                _ => true,
            } by {
            match items[k][i] {
                Item::Wait(q) => {
                    if !(k == s as int && i == at) {
                        assert(point_passed(points, passed, q as int));
                    }
                },
                _ => {},
            }
        };
    };
    assert(covers_passed(points, passed2)) by {
        reveal(covers_passed);
        reveal(covers_recorded);
        reveal(points_placed);
        assert forall|q: int, t: int| #![trigger points[q].2[t]]
            0 <= q < points.len() && 0 <= t < passed2.len() && point_passed(points, passed2, q) implies
            points[q].2[t] <= passed2[t] by {
            if !point_passed(points, passed, q) {
                // The point passed now: it is the item at `at` of `s`.
                assert(points[q].0 == s && points[q].1 == at);
                if t != s as int {
                    lemma_horizon_passed(items, uses, points, passed, s as int, at, t);
                }
            }
        };
    };
    assert(truth(observed, passed2)) by {
        reveal(truth);
        assert forall|t: int| #![trigger observed[t]] 0 <= t < observed.len() implies observed[t] <= passed2[t] by {};
    };
    assert(ordered(uses, passed2, items, points)) by {
        reveal(ordered);
        reveal(truth);
        reveal(completion);
        reveal(horizons);
        reveal(uses_valid);
        reveal(uses_placed);
        assert forall|a: int, c: int| #![trigger uses[a], uses[c]]
            0 <= a < c < uses.len() && conflict(uses, a, c) implies
            use_passed(uses, passed2, a) || (uses[a].pos as int) < horizon_at(
                items, points, uses[c].stream as int, uses[c].pos as int, uses[a].stream as int) by {};
    };
}

proof fn lemma_observe(pre: DeviceModel, post: DeviceModel, p: usize)
    requires
        pre.inv(),
        post.outputs.wf(),
        pre.spec_observe_refusal(p) is None,
        DeviceModel::spec_observe(pre, post, p),
    ensures
        post.inv(),
{
    let (items, passed, observed) = (pre.spec_items(), pre.spec_passed(), pre.spec_observed());
    let (uses, points, ranges, leases) = (pre.spec_uses(), pre.spec_points(), pre.spec_ranges(), pre.spec_leases());
    let observed2 = post.spec_observed();
    let n = items.len();
    reveal(shape);
    reveal(points_placed);
    reveal(covers_passed);
    reveal(truth);
    reveal(completion);
    reveal(leased);
    assert(observed2.len() == n);
    assert(truth(observed2, passed)) by {
        assert forall|t: int| #![trigger observed2[t]] 0 <= t < observed2.len() implies observed2[t] <= passed[t] by {
            assert(points[p as int].2[t] <= passed[t]);
        };
    };
    assert(completion(uses, pre.spec_reported(), observed2)) by {
        assert forall|v: int| #![trigger uses[v]] 0 <= v < uses.len() implies match uses[v].rank {
            Some(q) => uses[v].batch <= pre.spec_reported()[q as int] ==> ended(uses, observed2, v),
            None => true,
        } by {
            reveal(uses_placed);
            assert(observed2[uses[v].stream as int] >= observed[uses[v].stream as int]);
        };
    };
    assert(leased(uses, ranges, leases, observed2)) by {
        assert forall|v: int| #![trigger uses[v]]
            0 <= v < uses.len() && ranges[uses[v].range as int].direct && !ended(uses, observed2, v) implies
            leases[uses[v].lease.unwrap() as int].live by {
            reveal(uses_placed);
            assert(observed2[uses[v].stream as int] >= observed[uses[v].stream as int]);
        };
    };
}

proof fn lemma_report(pre: DeviceModel, post: DeviceModel, r: usize, n: u64)
    requires
        pre.inv(),
        post.outputs.wf(),
        pre.spec_report_refusal(r, n) is None,
        DeviceModel::spec_report(pre, post, r, n),
    ensures
        post.inv(),
{
    let (uses, observed, reported) = (pre.spec_uses(), pre.spec_observed(), pre.spec_reported());
    let reported2 = post.spec_reported();
    reveal(uses_valid);
    reveal(completion);
    assert(uses_valid(uses, pre.spec_ranges(), reported2, pre.spec_leases()));
    assert(completion(uses, reported2, observed)) by {
        assert forall|v: int| #![trigger uses[v]] 0 <= v < uses.len() implies match uses[v].rank {
            Some(q) => uses[v].batch <= reported2[q as int] ==> ended(uses, observed, v),
            None => true,
        } by {
            match uses[v].rank {
                Some(q) => {
                    if q == r && uses[v].batch <= reported2[q as int] && uses[v].batch > reported[q as int] {
                        assert(pre.spec_ended(v));
                    }
                },
                None => {},
            }
        };
    };
}

proof fn lemma_grant(pre: DeviceModel, post: DeviceModel, x: usize)
    requires
        pre.inv(),
        post.outputs.wf(),
        pre.spec_grant_refusal(x) is None,
        DeviceModel::spec_grant(pre, post, x),
    ensures
        post.inv(),
{
    let (uses, ranges, leases, observed) = (pre.spec_uses(), pre.spec_ranges(), pre.spec_leases(), pre.spec_observed());
    let leases2 = post.spec_leases();
    reveal(uses_valid);
    reveal(leases_valid);
    reveal(leased);
    assert(bounded(pre.spec_items(), uses.len(), pre.spec_points().len(), leases2.len())) by {
        reveal(bounded);
    };
    assert(uses_valid(uses, ranges, pre.spec_reported(), leases2)) by {
        assert forall|v: int| #![trigger uses[v]] 0 <= v < uses.len() && ranges[uses[v].range as int].direct implies
            match uses[v].lease {
                Some(k) => k < leases2.len() && leases2[k as int].range == uses[v].range
                    && leases2[k as int].epoch == uses[v].epoch,
                None => false,
            } by {
            match uses[v].lease {
                Some(k) => assert(leases2[k as int] == leases[k as int]),
                None => {},
            }
        };
    };
    assert(leases_valid(leases2, ranges)) by {
        assert forall|k: int| #![trigger leases2[k]] 0 <= k < leases2.len() implies
            leases2[k].range < ranges.len() && ranges[leases2[k].range as int].direct by {
            if k < leases.len() {
                assert(leases2[k] == leases[k]);
            }
        };
    };
    assert(leased(uses, ranges, leases2, observed)) by {
        assert forall|v: int| #![trigger uses[v]]
            0 <= v < uses.len() && ranges[uses[v].range as int].direct && !ended(uses, observed, v) implies
            leases2[uses[v].lease.unwrap() as int].live by {
            assert(leases2[uses[v].lease.unwrap() as int] == leases[uses[v].lease.unwrap() as int]);
        };
        assert forall|k: int| #![trigger leases2[k]] 0 <= k < leases2.len() && leases2[k].live implies
            ranges[leases2[k].range as int].mapping != Mapping::Free
                && ranges[leases2[k].range as int].epoch == leases2[k].epoch by {
            if k < leases.len() {
                assert(leases2[k] == leases[k]);
            }
        };
    };
}

proof fn lemma_return(pre: DeviceModel, post: DeviceModel, l: usize)
    requires
        pre.inv(),
        post.outputs.wf(),
        pre.spec_return_refusal(l) is None,
        DeviceModel::spec_return(pre, post, l),
    ensures
        post.inv(),
{
    let (uses, ranges, leases, observed) = (pre.spec_uses(), pre.spec_ranges(), pre.spec_leases(), pre.spec_observed());
    let leases2 = post.spec_leases();
    reveal(uses_valid);
    reveal(leases_valid);
    reveal(leased);
    assert(uses_valid(uses, ranges, pre.spec_reported(), leases2)) by {
        assert forall|v: int| #![trigger uses[v]] 0 <= v < uses.len() && ranges[uses[v].range as int].direct implies
            match uses[v].lease {
                Some(k) => k < leases2.len() && leases2[k as int].range == uses[v].range
                    && leases2[k as int].epoch == uses[v].epoch,
                None => false,
            } by {};
    };
    assert(leases_valid(leases2, ranges)) by {
        assert forall|k: int| #![trigger leases2[k]] 0 <= k < leases2.len() implies
            leases2[k].range < ranges.len() && ranges[leases2[k].range as int].direct by {
            assert(leases2[k].range == leases[k].range);
        };
    };
    assert(leased(uses, ranges, leases2, observed)) by {
        assert forall|v: int| #![trigger uses[v]]
            0 <= v < uses.len() && ranges[uses[v].range as int].direct && !ended(uses, observed, v) implies
            leases2[uses[v].lease.unwrap() as int].live by {
            if uses[v].lease == Some(l) {
                assert(pre.spec_ended(v));
            }
        };
        assert forall|k: int| #![trigger leases2[k]] 0 <= k < leases2.len() && leases2[k].live implies
            ranges[leases2[k].range as int].mapping != Mapping::Free
                && ranges[leases2[k].range as int].epoch == leases2[k].epoch by {
            assert(leases[k].live);
        };
    };
}

/// The invariant after range `x` changed to `mapping` under `epoch`: a change that frees the
/// range or changes its mapping leaves no live lease of it.
/// The invariant after range `x` became `range` (`Map`, `Release`, `Unmap`, `Place`): it keeps
/// whether it is directly addressed; a page stays mapped; a change that frees a direct range or
/// changes its mapping leaves no live lease of it; and a range whose mapping or placement changes
/// is unwritten for it.
proof fn lemma_remap(pre: DeviceModel, post: DeviceModel, x: usize, range: RangeRecord)
    requires
        pre.inv(),
        post.outputs.wf(),
        x < pre.spec_ranges().len(),
        range.direct == pre.spec_ranges()[x as int].direct,
        !range.direct ==> range.mapping == Mapping::Owned,
        range.epoch == pre.spec_ranges()[x as int].epoch ==> range.written == pre.spec_ranges()[x as int].written,
        range.epoch != pre.spec_ranges()[x as int].epoch ==> range.written is None,
        range.direct && (range.mapping == Mapping::Free || range.epoch != pre.spec_ranges()[x as int].epoch) ==>
            forall|l: int| 0 <= l < pre.spec_leases().len() && pre.spec_leases()[l].range == x ==>
                !pre.spec_leases()[l].live,
        DeviceModel::spec_remapped(pre, post, x, range),
    ensures
        post.inv(),
{
    let (uses, ranges, leases, observed) = (pre.spec_uses(), pre.spec_ranges(), pre.spec_leases(), pre.spec_observed());
    let ranges2 = post.spec_ranges();
    reveal(uses_valid);
    reveal(leases_valid);
    reveal(ranges_valid);
    reveal(leased);
    reveal(sourced);
    assert forall|y: int| 0 <= y < ranges.len() implies (#[trigger] ranges2[y]).direct == ranges[y].direct by {};
    assert(uses_valid(uses, ranges2, pre.spec_reported(), leases)) by {
        assert forall|v: int| #![trigger uses[v]] 0 <= v < uses.len() implies
            ranges2[uses[v].range as int].direct == ranges[uses[v].range as int].direct by {};
    };
    assert(leases_valid(leases, ranges2)) by {
        assert forall|k: int| #![trigger leases[k]] 0 <= k < leases.len() implies
            ranges2[leases[k].range as int].direct by {};
    };
    assert(ranges_valid(ranges2)) by {
        assert forall|y: int| #![trigger ranges2[y]] 0 <= y < ranges2.len() && !ranges2[y].direct implies
            ranges2[y].mapping == Mapping::Owned by {};
    };
    assert(leased(uses, ranges2, leases, observed)) by {
        assert forall|v: int| #![trigger uses[v]]
            0 <= v < uses.len() && ranges2[uses[v].range as int].direct && !ended(uses, observed, v) implies
            leases[uses[v].lease.unwrap() as int].live by {
            assert(ranges[uses[v].range as int].direct);
        };
        assert forall|k: int| #![trigger leases[k]] 0 <= k < leases.len() && leases[k].live implies
            ranges2[leases[k].range as int].mapping != Mapping::Free
                && ranges2[leases[k].range as int].epoch == leases[k].epoch by {
            assert(ranges[leases[k].range as int].direct);
        };
    };
    assert(sourced(uses, ranges2)) by {
        assert forall|y: int| #![trigger ranges2[y]] 0 <= y < ranges2.len() implies match ranges2[y].written {
            Some(w) => w < uses.len() && uses[w as int].write && uses[w as int].fill
                && uses[w as int].range == y
                && uses[w as int].epoch == ranges2[y].epoch,
            None => true,
        } by {};
    };
}

// ----------------------------------------------------------------------------------------------
// The executable machine.
// ----------------------------------------------------------------------------------------------

impl DeviceModel {
    /// A machine with `streams` streams and `ranks` ranks, nothing issued, and one range per
    /// entry of `direct`: directly addressed and unmapped where it is true, a page otherwise.
    pub fn new(streams: usize, ranks: usize, direct: &Vec<bool>) -> (m: Self)
        ensures
            m.inv(),
            Self::spec_init(m, streams as nat, ranks as nat, direct@),
    {
        let mut items: Vec<Vec<Item>> = Vec::new();
        let mut passed: Vec<usize> = Vec::new();
        let mut lost: Vec<bool> = Vec::new();
        let mut horizon: Vec<Vec<usize>> = Vec::new();
        let mut observed: Vec<usize> = Vec::new();
        let mut s = 0;
        while s < streams
            invariant
                s <= streams,
                items@.len() == s,
                passed@.len() == s,
                lost@.len() == s,
                horizon@.len() == s,
                observed@.len() == s,
                forall|i: int| 0 <= i < s ==> (#[trigger] items@[i])@ == Seq::<Item>::empty(),
                forall|i: int| 0 <= i < s ==> #[trigger] passed@[i] == 0,
                forall|i: int| 0 <= i < s ==> !(#[trigger] lost@[i]),
                forall|i: int| 0 <= i < s ==> #[trigger] observed@[i] == 0,
                forall|i: int| 0 <= i < s ==> (#[trigger] horizon@[i])@ == Seq::new(streams as nat, |t: int| 0usize),
            decreases streams - s,
        {
            let mut row: Vec<usize> = Vec::new();
            let mut t = 0;
            while t < streams
                invariant
                    t <= streams,
                    row@ == Seq::new(t as nat, |k: int| 0usize),
                decreases streams - t,
            {
                row.push(0);
                t += 1;
                proof {
                    assert(row@ =~= Seq::new(t as nat, |k: int| 0usize));
                }
            }
            items.push(Vec::new());
            passed.push(0);
            lost.push(false);
            horizon.push(row);
            observed.push(0);
            s += 1;
        }

        let mut reported: Vec<u64> = Vec::new();
        let mut r = 0;
        while r < ranks
            invariant
                r <= ranks,
                reported@ == Seq::new(r as nat, |k: int| 0u64),
            decreases ranks - r,
        {
            reported.push(0);
            r += 1;
            proof {
                assert(reported@ =~= Seq::new(r as nat, |k: int| 0u64));
            }
        }

        let mut ranges: Vec<RangeRecord> = Vec::new();
        let mut x = 0;
        while x < direct.len()
            invariant
                x <= direct@.len(),
                ranges@ == Seq::new(
                    x as nat,
                    |k: int| RangeRecord {
                        direct: direct@[k],
                        mapping: if direct@[k] { Mapping::Free } else { Mapping::Owned },
                        epoch: 0,
                        written: None,
                    },
                ),
            decreases direct@.len() - x,
        {
            let leased = direct[x];
            ranges.push(RangeRecord {
                direct: leased,
                mapping: if leased { Mapping::Free } else { Mapping::Owned },
                epoch: 0,
                written: None,
            });
            x += 1;
            proof {
                assert(ranges@ =~= Seq::new(
                    x as nat,
                    |k: int| RangeRecord {
                        direct: direct@[k],
                        mapping: if direct@[k] { Mapping::Free } else { Mapping::Owned },
                        epoch: 0,
                        written: None,
                    },
                ));
            }
        }

        let m = DeviceModel {
            items,
            passed,
            lost,
            horizon,
            observed,
            uses: Vec::new(),
            points: Vec::new(),
            reported,
            leases: Vec::new(),
            ranges,
            outputs: FifoQueue::new(),
        };
        proof {
            let n = streams as nat;
            assert(m.spec_items() =~= Seq::new(n, |s: int| Seq::<Item>::empty()));
            assert(m.spec_horizon() =~= Seq::new(n, |s: int| Seq::new(n, |t: int| 0usize)));
            assert(m.spec_passed() =~= Seq::new(n, |s: int| 0usize));
            assert(m.spec_lost() =~= Seq::new(n, |s: int| false));
            assert(m.spec_observed() =~= Seq::new(n, |s: int| 0usize));
            assert(m.spec_points() =~= Seq::<PointView>::empty());
            reveal(shape);
            reveal(bounded);
            reveal(items_named);
            reveal(uses_placed);
            reveal(uses_valid);
            reveal(points_placed);
            reveal(leases_valid);
            reveal(ranges_valid);
            reveal(covers_recorded);
            reveal(horizons);
            reveal(waits_passed);
            reveal(covers_passed);
            reveal(truth);
            reveal(ordered);
            reveal(completion);
            reveal(leased);
            reveal(sourced);
            reveal(stream_ordered);
            assert forall|k: int, t: int| #![trigger m.spec_horizon()[k][t]] 0 <= k < n && 0 <= t < n implies
                m.spec_horizon()[k][t] as int == horizon_at(m.spec_items(), m.spec_points(), k, m.spec_items()[k].len() as int, t) by {
                assert(m.spec_items()[k].len() == 0);
            };
        }
        m
    }

    /// Refuses the input: the state stays, and the refusal is the next output.
    fn refuse(&mut self, rule: Rule)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            Self::spec_refused(*old(self), *final(self), rule),
    {
        let ghost pre = *self;
        self.outputs.push_back(DeviceOutput::Refused { rule });
        proof {
            lemma_same(pre, *self);
        }
    }

    /// Whether use `a` is ordered before the next item of stream `s` (`Known`).
    fn known(&self, s: usize, a: usize) -> (known: bool)
        requires
            self.inv(),
            s < self.items@.len(),
            a < self.uses@.len(),
        ensures
            known == self.spec_known(s as int, a as int),
    {
        proof {
            lemma_bounds(*self);
        }
        let use_ = self.uses[a];
        if use_.pos < self.horizon[s][use_.stream] || use_.pos < self.observed[use_.stream] {
            return true;
        }
        match use_.rank {
            Some(r) => use_.batch <= self.reported[r],
            None => false,
        }
    }

    #[verifier::loop_isolation(false)]
    fn issue(
        &mut self,
        s: usize,
        r: Option<usize>,
        b: u64,
        x: usize,
        w: bool,
        f: bool,
        m: bool,
        l: Option<usize>,
    )
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            Self::spec_issue(*old(self), *final(self), s, r, b, x, w, f, m, l),
    {
        proof {
            lemma_bounds(*self);
        }
        if s >= self.items.len() || x >= self.ranges.len() {
            return self.refuse(Rule::Unknown);
        }
        if self.items[s].len() >= usize::MAX - 1 || self.uses.len() >= usize::MAX - 1 {
            return self.refuse(Rule::Capacity);
        }
        if f && !w {
            return self.refuse(Rule::Access);
        }
        let batched = match r {
            None => b == 0,
            Some(rank) => rank < self.reported.len() && b != 0 && b > self.reported[rank],
        };
        if !batched {
            return self.refuse(Rule::Batch);
        }
        let direct = self.ranges[x].direct;
        if direct {
            let leased = match l {
                Some(lease) => lease < self.leases.len() && self.leases[lease].live
                    && self.leases[lease].range == x,
                None => false,
            };
            if !leased {
                return self.refuse(Rule::Lease);
            }
        } else if l.is_some() {
            return self.refuse(Rule::Lease);
        }
        let last = self.ranges[x].written;
        if !w && last.is_none() {
            return self.refuse(Rule::Unwritten);
        }

        let ghost before = *self;
        let mut a = 0;
        while a < self.uses.len()
            invariant
                *self == before,
                self.inv(),
                s < self.items@.len(),
                x < self.ranges@.len(),
                a <= self.uses@.len(),
                forall|k: int|
                    0 <= k < a && (#[trigger] self.spec_uses()[k]).stream != s && self.spec_uses()[k].range == x
                        && (self.spec_uses()[k].write || w) ==> self.spec_known(s as int, k),
            decreases self.uses@.len() - a,
        {
            let other = self.uses[a];
            if other.stream != s && other.range == x && (other.write || w) && !self.known(s, a) {
                proof {
                    assert(self.spec_uses()[a as int] == other);
                }
                return self.refuse(Rule::Order);
            }
            a += 1;
        }

        let ghost pre = *self;
        let pos = self.items[s].len();
        let number = self.uses.len();
        let epoch = self.ranges[x].epoch;
        let source = if w { None } else { last };
        let use_ = UseRecord {
            stream: s,
            rank: r,
            batch: b,
            range: x,
            write: w,
            fill: f,
            moved: m,
            lease: l,
            epoch,
            pos,
            source,
        };
        self.uses.push(use_);
        if w && f {
            let mut range = self.ranges[x];
            range.written = Some(number);
            self.ranges.set(x, range);
        }
        let mut row = vec_replace(&mut self.items, s, Vec::new());
        row.push(Item::Use(number));
        self.items.set(s, row);
        proof {
            assert(pre.spec_issue_refusal(s, r, b, x, w, f, l) is None);
            assert(self.spec_uses() == pre.spec_uses().push(use_));
            if w && f {
                assert(self.spec_ranges() =~= pre.spec_ranges().update(
                    x as int,
                    RangeRecord { written: Some(pre.spec_uses().len() as usize), ..pre.spec_ranges()[x as int] },
                ));
            }
            assert(self.spec_items() =~= pre.spec_items().update(
                s as int,
                pre.spec_items()[s as int].push(Item::Use(number)),
            ));
            lemma_issue(pre, *self, s, r, b, x, w, f, m, l);
        }
    }

    fn record(&mut self, s: usize)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            Self::spec_record(*old(self), *final(self), s),
    {
        proof {
            lemma_bounds(*self);
        }
        if s >= self.items.len() {
            return self.refuse(Rule::Unknown);
        }
        if self.items[s].len() >= usize::MAX - 1 || self.points.len() >= usize::MAX - 1 {
            return self.refuse(Rule::Capacity);
        }
        let ghost pre = *self;
        let pos = self.items[s].len();
        let number = self.points.len();
        let mut cover = self.horizon[s].clone();
        cover.set(s, pos);
        let point = PointRecord { stream: s, pos, cover };
        self.points.push(point);
        let mut row = vec_replace(&mut self.items, s, Vec::new());
        row.push(Item::Record(number));
        self.items.set(s, row);
        proof {
            assert(point.cover@ =~= pre.spec_horizon()[s as int].update(s as int, pos));
            assert(self.spec_points() =~= pre.spec_points().push((s, pos, pre.spec_horizon()[s as int].update(s as int, pos))));
            assert(self.spec_items() =~= pre.spec_items().update(
                s as int,
                pre.spec_items()[s as int].push(Item::Record(number)),
            ));
            lemma_record(pre, *self, s);
        }
    }

    fn wait(&mut self, s: usize, p: usize)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            Self::spec_wait(*old(self), *final(self), s, p),
    {
        proof {
            lemma_bounds(*self);
        }
        if s >= self.items.len() || p >= self.points.len() {
            return self.refuse(Rule::Unknown);
        }
        if self.items[s].len() >= usize::MAX - 1 {
            return self.refuse(Rule::Capacity);
        }
        if self.points[p].stream == s {
            return self.refuse(Rule::Wait);
        }
        let ghost pre = *self;
        let n = self.items.len();
        let mut raised = vec_replace(&mut self.horizon, s, Vec::new());
        let mut t = 0;
        while t < n
            invariant
                n == pre.items@.len(),
                s < n,
                p < pre.points@.len(),
                self.points == pre.points,
                pre.points@[p as int].cover@.len() == n,
                pre.horizon@[s as int]@.len() == n,
                t <= n,
                raised@.len() == n,
                forall|k: int| 0 <= k < t ==> #[trigger] raised@[k] as int == spec_max(
                    pre.horizon@[s as int]@[k] as int,
                    pre.points@[p as int].cover@[k] as int,
                ),
                forall|k: int| t <= k < n ==> #[trigger] raised@[k] == pre.horizon@[s as int]@[k],
            decreases n - t,
        {
            let covered = self.points[p].cover[t];
            if covered > raised[t] {
                raised.set(t, covered);
            }
            t += 1;
        }
        self.horizon.set(s, raised);
        let mut row = vec_replace(&mut self.items, s, Vec::new());
        row.push(Item::Wait(p));
        self.items.set(s, row);
        proof {
            let raised_view = Seq::new(
                pre.spec_streams() as nat,
                |t: int| spec_max(pre.spec_horizon()[s as int][t] as int, pre.spec_points()[p as int].2[t] as int) as usize,
            );
            assert(raised@ =~= raised_view);
            assert(self.spec_horizon() =~= pre.spec_horizon().update(s as int, raised_view));
            assert(self.spec_items() =~= pre.spec_items().update(
                s as int,
                pre.spec_items()[s as int].push(Item::Wait(p)),
            ));
            assert(self.spec_points() == pre.spec_points());
            lemma_wait(pre, *self, s, p);
        }
    }

    fn pass(&mut self, s: usize)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            Self::spec_pass(*old(self), *final(self), s),
    {
        proof {
            lemma_bounds(*self);
            reveal(items_named);
        }
        if s >= self.items.len() {
            return self.refuse(Rule::Unknown);
        }
        if self.lost[s] {
            return self.refuse(Rule::Lost);
        }
        let at = self.passed[s];
        if at >= self.items[s].len() {
            return self.refuse(Rule::Passed);
        }
        match self.items[s][at] {
            Item::Wait(q) => {
                proof {
                    assert(self.spec_items()[s as int][at as int] == Item::Wait(q));
                }
                let point = &self.points[q];
                if point.pos >= self.passed[point.stream] {
                    return self.refuse(Rule::Passed);
                }
            },
            _ => {},
        }
        let ghost pre = *self;
        self.passed.set(s, at + 1);
        proof {
            assert(self.spec_passed() == pre.spec_passed().update(s as int, (at + 1) as usize));
            lemma_pass(pre, *self, s);
        }
    }

    fn lose(&mut self, s: usize)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            Self::spec_lose(*old(self), *final(self), s),
    {
        proof {
            lemma_bounds(*self);
        }
        if s >= self.items.len() {
            return self.refuse(Rule::Unknown);
        }
        if self.lost[s] {
            return self.refuse(Rule::Lost);
        }
        let ghost pre = *self;
        self.lost.set(s, true);
        proof {
            reveal(shape);
            assert(self.spec_lost() == pre.spec_lost().update(s as int, true));
            assert(shape(self.spec_items(), self.spec_passed(), self.spec_lost(), self.spec_horizon(), self.spec_observed()));
        }
    }

    fn observe(&mut self, p: usize)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            Self::spec_observe(*old(self), *final(self), p),
    {
        proof {
            lemma_bounds(*self);
        }
        if p >= self.points.len() {
            return self.refuse(Rule::Unknown);
        }
        if self.points[p].pos >= self.passed[self.points[p].stream] {
            return self.refuse(Rule::Passed);
        }
        let ghost pre = *self;
        let n = self.observed.len();
        let mut t = 0;
        while t < n
            invariant
                n == pre.items@.len(),
                n == pre.observed@.len(),
                p < pre.points@.len(),
                pre.points@[p as int].cover@.len() == n,
                self.observed@.len() == n,
                self.items == pre.items,
                self.passed == pre.passed,
                self.lost == pre.lost,
                self.horizon == pre.horizon,
                self.uses == pre.uses,
                self.points == pre.points,
                self.reported == pre.reported,
                self.leases == pre.leases,
                self.ranges == pre.ranges,
                self.outputs == pre.outputs,
                t <= n,
                forall|k: int| 0 <= k < t ==> #[trigger] self.observed@[k] as int == spec_max(
                    pre.observed@[k] as int,
                    pre.points@[p as int].cover@[k] as int,
                ),
                forall|k: int| t <= k < n ==> #[trigger] self.observed@[k] == pre.observed@[k],
            decreases n - t,
        {
            let covered = self.points[p].cover[t];
            if covered > self.observed[t] {
                self.observed.set(t, covered);
            }
            t += 1;
        }
        proof {
            assert(self.spec_observed() =~= Seq::new(
                pre.spec_streams() as nat,
                |t: int| spec_max(pre.spec_observed()[t] as int, pre.spec_points()[p as int].2[t] as int) as usize,
            ));
            lemma_observe(pre, *self, p);
        }
    }

    #[verifier::loop_isolation(false)]
    fn report(&mut self, r: usize, n: u64)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            Self::spec_report(*old(self), *final(self), r, n),
    {
        proof {
            lemma_bounds(*self);
        }
        if r >= self.reported.len() {
            return self.refuse(Rule::Unknown);
        }
        let last = self.reported[r];
        if n <= last {
            return self.refuse(Rule::Batch);
        }
        let ghost before = *self;
        let mut u = 0;
        while u < self.uses.len()
            invariant
                *self == before,
                self.inv(),
                r < self.reported@.len(),
                last == self.reported@[r as int],
                u <= self.uses@.len(),
                forall|k: int|
                    0 <= k < u && (#[trigger] self.spec_uses()[k]).rank == Some(r) && last < self.spec_uses()[k].batch
                        && self.spec_uses()[k].batch <= n ==> self.spec_ended(k),
            decreases self.uses@.len() - u,
        {
            proof {
                lemma_bounds(*self);
            }
            let use_ = self.uses[u];
            let ranked = match use_.rank {
                Some(q) => q == r,
                None => false,
            };
            if ranked && last < use_.batch && use_.batch <= n && use_.pos >= self.observed[use_.stream] {
                proof {
                    assert(self.spec_uses()[u as int] == use_);
                    assert(!self.spec_ended(u as int));
                }
                return self.refuse(Rule::Completion);
            }
            u += 1;
        }
        let ghost pre = *self;
        self.reported.set(r, n);
        proof {
            lemma_report(pre, *self, r, n);
        }
    }

    fn grant(&mut self, x: usize)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            Self::spec_grant(*old(self), *final(self), x),
    {
        if x >= self.ranges.len() {
            return self.refuse(Rule::Unknown);
        }
        let range = self.ranges[x];
        if !range.direct || !matches!(range.mapping, Mapping::Owned) {
            return self.refuse(Rule::Owner);
        }
        if self.leases.len() >= usize::MAX - 1 {
            return self.refuse(Rule::Capacity);
        }
        let ghost pre = *self;
        self.leases.push(LeaseRecord { range: x, epoch: range.epoch, live: true });
        proof {
            lemma_grant(pre, *self, x);
        }
    }

    #[verifier::loop_isolation(false)]
    fn give_back(&mut self, l: usize)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            Self::spec_return(*old(self), *final(self), l),
    {
        if l >= self.leases.len() || !self.leases[l].live {
            return self.refuse(Rule::Unknown);
        }
        let ghost before = *self;
        let mut u = 0;
        while u < self.uses.len()
            invariant
                *self == before,
                self.inv(),
                l < self.leases@.len(),
                self.spec_leases()[l as int].live,
                u <= self.uses@.len(),
                forall|k: int| 0 <= k < u && (#[trigger] self.spec_uses()[k]).lease == Some(l) ==> self.spec_ended(k),
            decreases self.uses@.len() - u,
        {
            proof {
                lemma_bounds(*self);
            }
            let use_ = self.uses[u];
            let held = match use_.lease {
                Some(k) => k == l,
                None => false,
            };
            if held && use_.pos >= self.observed[use_.stream] {
                proof {
                    assert(self.spec_uses()[u as int] == use_);
                    assert(!self.spec_ended(u as int));
                }
                return self.refuse(Rule::Return);
            }
            u += 1;
        }
        let ghost pre = *self;
        let mut lease = self.leases[l];
        lease.live = false;
        self.leases.set(l, lease);
        proof {
            assert(self.spec_leases() =~= pre.spec_leases().update(
                l as int,
                LeaseRecord { live: false, ..pre.spec_leases()[l as int] },
            ));
            lemma_return(pre, *self, l);
        }
    }

    /// Changes range `x` to `mapping` under `epoch`; the caller's refusal check passed.
    fn remap(&mut self, x: usize, range: RangeRecord)
        requires
            old(self).inv(),
            x < old(self).spec_ranges().len(),
            range.direct == old(self).spec_ranges()[x as int].direct,
            !range.direct ==> range.mapping == Mapping::Owned,
            range.epoch == old(self).spec_ranges()[x as int].epoch ==>
                range.written == old(self).spec_ranges()[x as int].written,
            range.epoch != old(self).spec_ranges()[x as int].epoch ==> range.written is None,
            range.direct && (range.mapping == Mapping::Free || range.epoch != old(self).spec_ranges()[x as int].epoch) ==>
                forall|l: int| 0 <= l < old(self).spec_leases().len() && old(self).spec_leases()[l].range == x ==>
                    !old(self).spec_leases()[l].live,
        ensures
            final(self).inv(),
            Self::spec_remapped(*old(self), *final(self), x, range),
    {
        let ghost pre = *self;
        self.ranges.set(x, range);
        proof {
            lemma_remap(pre, *self, x, range);
        }
    }

    fn map(&mut self, x: usize)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            Self::spec_map(*old(self), *final(self), x),
    {
        if x >= self.ranges.len() {
            return self.refuse(Rule::Unknown);
        }
        let range = self.ranges[x];
        if !range.direct || !matches!(range.mapping, Mapping::Free) {
            return self.refuse(Rule::Address);
        }
        if range.epoch == u64::MAX {
            return self.refuse(Rule::Capacity);
        }
        proof {
            // A live lease's range is mapped, so a free range has none.
            reveal(leased);
        }
        self.remap(x, RangeRecord { direct: true, mapping: Mapping::Owned, epoch: range.epoch + 1, written: None });
    }

    fn release(&mut self, x: usize)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            Self::spec_release(*old(self), *final(self), x),
    {
        if x >= self.ranges.len() {
            return self.refuse(Rule::Unknown);
        }
        let range = self.ranges[x];
        if !range.direct || !matches!(range.mapping, Mapping::Owned) {
            return self.refuse(Rule::Owner);
        }
        self.remap(x, RangeRecord { mapping: Mapping::Retiring, ..range });
    }

    #[verifier::loop_isolation(false)]
    fn unmap(&mut self, x: usize)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            Self::spec_unmap(*old(self), *final(self), x),
    {
        if x >= self.ranges.len() {
            return self.refuse(Rule::Unknown);
        }
        let range = self.ranges[x];
        if !range.direct || !matches!(range.mapping, Mapping::Retiring) {
            return self.refuse(Rule::Leased);
        }
        let ghost before = *self;
        let mut l = 0;
        while l < self.leases.len()
            invariant
                *self == before,
                self.inv(),
                x < self.ranges@.len(),
                l <= self.leases@.len(),
                forall|k: int| 0 <= k < l && (#[trigger] self.spec_leases()[k]).range == x ==> !self.spec_leases()[k].live,
            decreases self.leases@.len() - l,
        {
            if self.leases[l].range == x && self.leases[l].live {
                proof {
                    assert(self.spec_leases()[l as int] == self.leases@[l as int]);
                }
                return self.refuse(Rule::Leased);
            }
            l += 1;
        }
        self.remap(x, RangeRecord { mapping: Mapping::Free, ..range });
    }

    fn place(&mut self, x: usize)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            Self::spec_place(*old(self), *final(self), x),
    {
        if x >= self.ranges.len() {
            return self.refuse(Rule::Unknown);
        }
        let range = self.ranges[x];
        if range.direct {
            return self.refuse(Rule::Page);
        }
        if range.epoch == u64::MAX {
            return self.refuse(Rule::Capacity);
        }
        proof {
            reveal(ranges_valid);
        }
        self.remap(x, RangeRecord { epoch: range.epoch + 1, written: None, ..range });
    }

    /// The number of streams, points, uses and leases: what the next `Record` and `Grant` are
    /// numbered by, for a replay that names them.
    pub fn counts(&self) -> (counts: (usize, usize, usize, usize))
        ensures
            counts == (
                self.spec_items().len() as usize,
                self.spec_points().len() as usize,
                self.spec_uses().len() as usize,
                self.spec_leases().len() as usize,
            ),
    {
        (self.items.len(), self.points.len(), self.uses.len(), self.leases.len())
    }

    /// The next item stream `s` has not passed, if any.
    pub fn next_item(&self, s: usize) -> Option<Item>
        requires
            self.inv(),
    {
        proof {
            lemma_bounds(*self);
        }
        if s >= self.items.len() || self.passed[s] >= self.items[s].len() {
            return None;
        }
        Some(self.items[s][self.passed[s]])
    }

    /// The stream point `p` is on, and whether the device passed it.
    pub fn point(&self, p: usize) -> Option<(usize, bool)>
        requires
            self.inv(),
    {
        proof {
            lemma_bounds(*self);
        }
        if p >= self.points.len() {
            return None;
        }
        let stream = self.points[p].stream;
        Some((stream, self.points[p].pos < self.passed[stream]))
    }

    /// Whether use `u` ended: the host observed a point that covers it.
    pub fn ended(&self, u: usize) -> (ended: bool)
        requires
            self.inv(),
        ensures
            ended == (u < self.spec_uses().len() && self.spec_ended(u as int)),
    {
        proof {
            lemma_bounds(*self);
        }
        if u >= self.uses.len() {
            return false;
        }
        let use_ = self.uses[u];
        use_.pos < self.observed[use_.stream]
    }

    /// Whether stream `s` was lost.
    pub fn is_lost(&self, s: usize) -> bool
        requires
            self.inv(),
    {
        proof {
            lemma_bounds(*self);
        }
        s < self.lost.len() && self.lost[s]
    }
}

impl Machine for DeviceModel {
    type Input = DeviceInput;
    type Output = DeviceOutput;

    open spec fn inv(&self) -> bool {
        self.spec_inv()
    }

    open spec fn spec_step(pre: Self, post: Self, input: Self::Input) -> bool {
        Self::spec_device_next(pre, post, input)
    }

    fn take(&mut self, input: DeviceInput) {
        match input {
            DeviceInput::Issue { stream, rank, batch, range, write, fill, moved, lease } =>
                self.issue(stream, rank, batch, range, write, fill, moved, lease),
            DeviceInput::Record { stream } => self.record(stream),
            DeviceInput::Wait { stream, point } => self.wait(stream, point),
            DeviceInput::Pass { stream } => self.pass(stream),
            DeviceInput::Lose { stream } => self.lose(stream),
            DeviceInput::Observe { point } => self.observe(point),
            DeviceInput::Report { rank, batch } => self.report(rank, batch),
            DeviceInput::Grant { range } => self.grant(range),
            DeviceInput::Return { lease } => self.give_back(lease),
            DeviceInput::Map { range } => self.map(range),
            DeviceInput::Release { range } => self.release(range),
            DeviceInput::Unmap { range } => self.unmap(range),
            DeviceInput::Place { range } => self.place(range),
        }
    }

    fn next(&mut self) -> Option<DeviceOutput> {
        let ghost pre = *self;
        let out = self.outputs.pop_front();
        proof {
            lemma_same(pre, *self);
        }
        out
    }
}

} // verus!
