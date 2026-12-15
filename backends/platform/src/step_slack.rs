//! Admission of background driver calls into the slack of online steps.
//!
//! A driver call that maps, unmaps, registers or releases memory, or instantiates a graph, holds
//! [`crate::driver_gate`] against every graph launch of the process for as long as it runs. The
//! gate already lets a waiting launch go first, but a call that entered just before a launch
//! arrived delays that launch by the whole of its own duration. This module chooses *when* such
//! a call enters: right after the online steps were launched, while the device computes them and
//! their host threads have nothing to launch.
//!
//! # What is measured
//!
//! - A thread that launches online steps states each step it issued and the instant the device
//!   is expected to end it ([`Launcher::issue`]); the returned [`Step`] is dropped when the
//!   step's end was observed. A launcher launches its next step when its oldest step ends, so
//!   the predicted end of its oldest step in flight is the predicted instant of its next launch.
//! - Every call admitted here is timed while it holds the gate, and the last duration measured
//!   at its call site is the predicted duration of the next call from that site.
//!
//! # The rule
//!
//! A driver call of a thread whose [`crate::Background`] yields to online steps
//! ([`crate::Admission::Slack`]) enters when one of these holds:
//!
//! 1. no other launcher has a step in flight that it is still predicted to be computing;
//! 2. its predicted duration ends before the predicted next launch of every such launcher, and
//!    none of them has observed a step's end without issuing the next step yet (its next launch
//!    is then imminent);
//! 3. every such launcher issued a step since the call arrived. The call then saw each of them
//!    open its slack once and fitted none, so it enters right behind the latest launch, where it
//!    delays the next one least.
//!
//! Otherwise it waits for a launcher's next statement, and no longer than the instant the
//! earliest of those launchers is predicted to have ended all of its steps. A launcher that
//! issued nothing by then protects nothing any more. So a call waits at most until every step
//! that was in flight when it arrived is predicted to have ended, whatever the other threads do:
//! the wait is bounded by time alone and depends on no other thread's progress.
//!
//! A thread whose own launcher has a step in flight never waits here: it would wait for a launch
//! only it can issue. A launch delayed by a call that already entered waits for that call alone,
//! which is `driver_gate`'s own guarantee.

use std::cell::Cell;
use std::collections::{HashMap, VecDeque};
use std::panic::Location;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use crate::lock;

/// The steps one launcher has in flight.
#[derive(Default)]
struct Flights {
    /// The serial, issue instant, and predicted end of each step issued and not yet ended, in
    /// issue order.
    steps: VecDeque<(u64, Instant, Instant)>,
    /// Whether a step ended and none was issued since: the launcher's next launch is imminent.
    refilling: bool,
    /// The steps the launcher issued so far.
    issued: u64,
}

impl Flights {
    /// The instant the launcher is predicted to have ended every step it has in flight.
    fn empties(&self) -> Option<Instant> {
        self.steps.iter().map(|&(_, _, end)| end).max()
    }

    /// The predicted instant of the launcher's next launch at `now`: the end of its oldest step,
    /// or `now` once a step ended and the next was not issued yet.
    fn launches_next(&self, now: Instant) -> Option<Instant> {
        if self.refilling {
            return Some(now);
        }
        self.steps.iter().map(|&(_, _, end)| end).min()
    }
}

/// What a call does at an instant.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Decision {
    Enter,
    /// Wait for a launcher's statement, and no later than this instant.
    Wait(Instant),
}

/// The launchers of the process and the steps each has in flight.
#[derive(Default)]
struct Schedule {
    launchers: HashMap<u64, Flights>,
}

impl Schedule {
    /// The steps each launcher issued so far: what a call records when it arrives.
    fn issued(&self) -> Vec<(u64, u64)> {
        self.launchers
            .iter()
            .map(|(&id, flights)| (id, flights.issued))
            .collect()
    }

    /// Decides the module's rule at `now` for a call predicted to take `cost` (unmeasured for
    /// `None`), which arrived when the launchers had issued `arrival`, on the thread of launcher
    /// `own`, given any unpaid overrun `(debt, deadline)` accrued by previous calls on this
    /// `StepSlack`.
    fn decide(
        &self,
        now: Instant,
        cost: Option<Duration>,
        arrival: &[(u64, u64)],
        own: Option<u64>,
        debt: Option<(Duration, Instant)>,
    ) -> Decision {
        let launching = own
            .and_then(|id| self.launchers.get(&id))
            .is_some_and(|flights| !flights.steps.is_empty());
        if launching {
            return Decision::Enter;
        }

        let mut has_other_launcher = false;
        let mut fits = true;
        let mut each_issued = true;
        let mut until: Option<Instant> = None;

        for (&id, flights) in &self.launchers {
            if Some(id) == own {
                continue;
            }
            has_other_launcher = true;
            // A launcher protects its next launch until its steps are predicted to have ended.
            let Some(empties) = flights.empties().filter(|&empties| empties > now) else {
                continue;
            };

            let before_launch = cost
                .zip(flights.launches_next(now))
                .is_some_and(|(cost, next)| now + cost <= next);
            fits &= before_launch;

            let seen = arrival
                .iter()
                .find(|&&(known, _)| known == id)
                .map(|&(_, issued)| issued);
            each_issued &= seen.is_none_or(|seen| flights.issued > seen);

            until = Some(until.map_or(empties, |earliest| earliest.min(empties)));
        }

        let active_debt_deadline = debt
            .filter(|&(rem, deadline)| !rem.is_zero() && now < deadline)
            .map(|(_, deadline)| deadline);

        // If another online launcher still exists and this duty-budgeted slack still owes
        // serving-time debt from an over-budget call, hold back calls that do not strictly fit in
        // active slack (including across brief inter-step gaps between `Step::drop` and the next
        // `Launcher::issue`) until online steps pay the debt or the bounded wall-clock `deadline`
        // elapses.
        if has_other_launcher && let Some(deadline) = active_debt_deadline {
            match until {
                Some(empties) if !fits => return Decision::Wait(empties.min(deadline)),
                None => return Decision::Wait(deadline),
                Some(_) => {}
            }
        }

        match until {
            Some(until) if !fits && !each_issued => Decision::Wait(until),
            _ => Decision::Enter,
        }
    }

    /// Minimum remaining slack across all active other launchers at `now`, or `None` when no other
    /// launcher currently has a step predicted to still be running.
    fn min_slack(&self, now: Instant, own: Option<u64>) -> Option<Duration> {
        let mut min: Option<Duration> = None;
        for (&id, flights) in &self.launchers {
            if Some(id) == own {
                continue;
            }
            if !flights.empties().is_some_and(|empties| empties > now) {
                continue;
            }
            let slack = flights
                .launches_next(now)
                .map_or(Duration::ZERO, |next| next.saturating_duration_since(now));
            min = Some(min.map_or(slack, |prev| prev.min(slack)));
        }
        min
    }
}

/// A call site of a driver call, by which its measured duration is kept.
pub(crate) type Site = (&'static str, u32, u32);

/// Admission metadata passed from [`admit`] to [`entered`] so [`Admitted::left`] can record the
/// call site's measured duration and, when a duty-budgeted [`StepSlack`] overran live serving
/// slack, accrue proportional serving-time debt.
#[derive(Clone, Copy)]
pub(crate) struct AdmittedSite {
    site: Site,
    slack_id: u64,
    duty_fraction: Option<f64>,
    available_slack: Option<Duration>,
}

/// Unpaid serving-time debt for one duty-budgeted [`StepSlack`].
struct DutyDebt {
    /// Latest wall instant through which completed online steps have paid down `debt`.
    credited_through: Instant,
    /// Remaining serving-time debt owed before over-budget calls may enter again.
    debt: Duration,
    /// Bounded wall-clock deadline (`now + debt`) so an idle launcher never stalls indefinitely.
    deadline: Instant,
}

#[derive(Default)]
struct State {
    schedule: Schedule,
    /// The last duration each call site's admitted call held the gate for.
    costs: HashMap<Site, Duration>,
    /// Unpaid serving-time debt per duty-budgeted `StepSlack` ID; paid down only by the
    /// non-overlapping wall-clock union of completed online step time elapsed strictly after
    /// `credited_through` in [`Step::drop`], and bounded in wall-clock time by `deadline`.
    debts: HashMap<u64, DutyDebt>,
    /// Latest wall instant through which concurrent background calls sharing a `StepSlack` ID
    /// have already been billed for slack overrun in [`Admitted::left`], preventing N parallel
    /// threads overlapping the same driver-lock window from multiplying debt by N.
    overrun_through: HashMap<u64, Instant>,
    /// Latest instant through which in-flight step predictions have already been shifted by a
    /// completed driver call, preventing concurrent calls from double-counting overlap.
    shifted_through: Option<Instant>,
    /// The calls waiting for a launcher's statement.
    waiting: usize,
}

struct Slack {
    state: Mutex<Option<State>>,
    wake: Condvar,
}

static SLACK: Slack = Slack {
    state: Mutex::new(None),
    wake: Condvar::new(),
};

static NEXT_LAUNCHER: AtomicU64 = AtomicU64::new(1);
static NEXT_STEP: AtomicU64 = AtomicU64::new(1);
static NEXT_SLACK: AtomicU64 = AtomicU64::new(1);
static IN_FLIGHT_STEPS: AtomicUsize = AtomicUsize::new(0);

/// Returns whether any online serving launcher currently has a step in flight on a device.
pub fn any_in_flight() -> bool {
    IN_FLIGHT_STEPS.load(Ordering::Acquire) > 0
}

thread_local! {
    /// The launcher whose steps the calling thread issues.
    static OWN: Cell<Option<u64>> = const { Cell::new(None) };
}

/// Runs `change` on the process's state and wakes the waiting calls when `stated` (a launcher's
/// statement changes what they decide).
fn with_state<T>(stated: bool, change: impl FnOnce(&mut State) -> T) -> T {
    let mut guard = lock(&SLACK.state);
    let state = guard.get_or_insert_with(State::default);
    let value = change(state);
    let wake = stated && state.waiting > 0;
    drop(guard);

    if wake {
        SLACK.wake.notify_all();
    }
    value
}

/// A thread's statement of the online steps it launches.
///
/// Dropping it withdraws every step it still has in flight.
#[derive(Debug)]
pub struct Launcher {
    id: u64,
}

impl Launcher {
    /// A launcher with no step in flight.
    pub fn new() -> Self {
        let id = NEXT_LAUNCHER.fetch_add(1, Ordering::Relaxed);
        with_state(false, |state| {
            state.schedule.launchers.insert(id, Flights::default());
        });
        Self { id }
    }

    /// States that the calling thread launched a step the device is predicted to end at `end`;
    /// `None` for a step whose duration was never measured, which protects no launch. The step
    /// is in flight until the returned [`Step`] drops.
    pub fn issue(&self, end: Option<Instant>) -> Step {
        OWN.set(Some(self.id));
        let serial = NEXT_STEP.fetch_add(1, Ordering::Relaxed);
        let now = Instant::now();
        let end = end.map_or(now, |end| end.max(now));
        IN_FLIGHT_STEPS.fetch_add(1, Ordering::Release);

        with_state(true, |state| {
            if let Some(flights) = state.schedule.launchers.get_mut(&self.id) {
                flights.steps.push_back((serial, now, end));
                flights.refilling = false;
                flights.issued += 1;
            }
        });

        Step {
            launcher: self.id,
            serial,
            issued_at: now,
        }
    }
}

impl Default for Launcher {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for Launcher {
    fn drop(&mut self) {
        with_state(true, |state| {
            state.schedule.launchers.remove(&self.id);
        });
    }
}

/// One step in flight on the device; dropping it states that its end was observed.
#[derive(Debug)]
pub struct Step {
    launcher: u64,
    serial: u64,
    issued_at: Instant,
}

impl Step {
    /// Host instant when this step was issued by its [`Launcher`].
    pub fn issued_at(&self) -> Instant {
        self.issued_at
    }
}

impl Drop for Step {
    fn drop(&mut self) {
        IN_FLIGHT_STEPS.fetch_sub(1, Ordering::Release);
        let now = Instant::now();
        with_state(true, |state| {
            let Some(flights) = state.schedule.launchers.get_mut(&self.launcher) else {
                return;
            };
            flights
                .steps
                .retain(|&(serial, _, _)| serial != self.serial);
            // The launcher refills its pipeline now; with nothing left in flight it protects
            // nothing, and the calls enter freely.
            flights.refilling = !flights.steps.is_empty();
            // Advance `credited_through` monotonically so concurrent TP ranks and pipelined steps
            // landing over overlapping wall spans credit only the non-overlapping union of online
            // step time strictly after debt accrual.
            state.debts.retain(|_, entry| {
                if now >= entry.deadline {
                    return false;
                }
                let start = self.issued_at.max(entry.credited_through);
                let credit = now.saturating_duration_since(start);
                if !credit.is_zero() {
                    entry.credited_through = now;
                    entry.debt = entry.debt.saturating_sub(credit);
                }
                !entry.debt.is_zero()
            });
        });
    }
}

/// Whether the driver calls of the threads whose [`crate::Background`] names it yield to online
/// steps ([`crate::Admission::Slack`]).
///
/// The threads of an epoch that prepares beside a serving predecessor share one: once the epoch
/// serves, [`Self::stop`] lets their calls enter as any other thread's.
#[derive(Clone, Debug)]
pub struct StepSlack {
    id: u64,
    yields: Arc<AtomicBool>,
    /// Optional explicit duty-cycle budget fraction `f in (0.0, 1.0)` bounding how much online
    /// step time repeated over-budget background driver calls may consume.
    duty_fraction: Option<f64>,
}

impl StepSlack {
    /// Step slack whose threads' calls yield to online steps.
    pub fn new() -> Self {
        Self {
            id: NEXT_SLACK.fetch_add(1, Ordering::Relaxed),
            yields: Arc::new(AtomicBool::new(true)),
            duty_fraction: None,
        }
    }

    /// Step slack whose threads' calls yield to online steps and pace consecutive over-budget
    /// driver calls by measured overrun debt so background calls consume at most `fraction` of
    /// live serving time (`fraction` in `(0.0, 1.0)`). Values `>= 1.0` behave like [`Self::new`].
    pub fn with_duty_fraction(fraction: f64) -> Self {
        let duty_fraction =
            (fraction.is_finite() && fraction > 0.0 && fraction < 1.0).then_some(fraction);
        Self {
            id: NEXT_SLACK.fetch_add(1, Ordering::Relaxed),
            yields: Arc::new(AtomicBool::new(true)),
            duty_fraction,
        }
    }

    /// The threads launch online steps themselves from now on: their calls no longer wait here.
    pub fn stop(&self) {
        self.yields.store(false, Ordering::Release);
        with_state(true, |state| {
            state.debts.remove(&self.id);
            state.overrun_through.remove(&self.id);
        });
    }

    /// Whether background work holding this slack currently yields to online steps.
    pub fn is_yielding(&self) -> bool {
        self.yields.load(Ordering::Acquire)
    }
}

impl Drop for StepSlack {
    fn drop(&mut self) {
        if Arc::strong_count(&self.yields) == 1 {
            with_state(false, |state| {
                state.debts.remove(&self.id);
                state.overrun_through.remove(&self.id);
            });
        }
    }
}

impl Default for StepSlack {
    fn default() -> Self {
        Self::new()
    }
}

/// A call admitted under a step slack, timed from its entry into the gate.
pub(crate) struct Admitted {
    site: AdmittedSite,
    entered: Instant,
}

impl Admitted {
    /// The call left the gate: its duration is its call site's measured duration from now on, and
    /// any in-flight online step that overlapped this call has its predicted end advanced by the
    /// non-overlapping wall span this call held the gate so back-to-back background calls do not
    /// pile onto a stalled step.
    pub(crate) fn left(self) {
        let now = Instant::now();
        let held = now.saturating_duration_since(self.entered);
        with_state(false, |state| {
            state.costs.insert(self.site.site, held);
            if let (Some(fraction), Some(slack)) =
                (self.site.duty_fraction, self.site.available_slack)
            {
                let overrun_start = self.entered + slack;
                if now > overrun_start {
                    // Bill only the non-overlapping wall-clock union across concurrent threads
                    // sharing `slack_id` (e.g. parallel multi-rank VMM import workers) so N
                    // overlapping calls over one driver-lock window accrue 1× debt, not N×.
                    let prev_through = state.overrun_through.get(&self.site.slack_id).copied();
                    let effective_start =
                        prev_through.map_or(overrun_start, |prev| overrun_start.max(prev));
                    let overrun = now.saturating_duration_since(effective_start);
                    state
                        .overrun_through
                        .insert(self.site.slack_id, prev_through.map_or(now, |p| p.max(now)));
                    if !overrun.is_zero() {
                        let ratio = (1.0 - fraction) / fraction;
                        let added =
                            Duration::from_secs_f64((overrun.as_secs_f64() * ratio).min(3600.0));
                        if !added.is_zero() {
                            let entry = state.debts.entry(self.site.slack_id).or_insert(DutyDebt {
                                credited_through: now,
                                debt: Duration::ZERO,
                                deadline: now,
                            });
                            let remaining = if now < entry.deadline {
                                entry
                                    .debt
                                    .min(entry.deadline.saturating_duration_since(now))
                            } else {
                                Duration::ZERO
                            };
                            let total = remaining.saturating_add(added);
                            entry.credited_through = entry.credited_through.max(now);
                            entry.debt = total;
                            entry.deadline = now + total;
                        }
                    }
                }
            }
            let window_start = state
                .shifted_through
                .map_or(self.entered, |prev| prev.max(self.entered));
            let delta = now.saturating_duration_since(window_start);
            if !delta.is_zero() {
                state.shifted_through = Some(now);
                for flights in state.schedule.launchers.values_mut() {
                    for &mut (_, _, ref mut end) in &mut flights.steps {
                        if *end >= window_start {
                            *end += delta;
                        }
                    }
                }
            }
        });
    }
}

/// Holds a driver call of `caller` back until the module's rule admits it, when `slack` yields.
/// Returns the site metadata to time the call by, or `None` for a call that does not yield, which
/// takes no lock.
pub(crate) fn admit(
    slack: Option<&StepSlack>,
    caller: &'static Location<'static>,
) -> Option<AdmittedSite> {
    let slack = slack.filter(|slack| slack.yields.load(Ordering::Acquire))?;

    let site = (caller.file(), caller.line(), caller.column());
    let own = OWN.get();

    let mut guard = lock(&SLACK.state);
    let (cost, arrival) = {
        let state = guard.get_or_insert_with(State::default);
        (state.costs.get(&site).copied(), state.schedule.issued())
    };

    loop {
        if !slack.yields.load(Ordering::Acquire) {
            return None;
        }
        let now = Instant::now();
        let state = guard.get_or_insert_with(State::default);
        let debt = state
            .debts
            .get(&slack.id)
            .map(|entry| (entry.debt, entry.deadline));
        let Decision::Wait(until) = state.schedule.decide(now, cost, &arrival, own, debt) else {
            let available_slack = state.schedule.min_slack(now, own);
            if available_slack.is_none() {
                state.debts.remove(&slack.id);
                state.overrun_through.remove(&slack.id);
            }
            return Some(AdmittedSite {
                site,
                slack_id: slack.id,
                duty_fraction: slack.duty_fraction,
                available_slack,
            });
        };

        state.waiting += 1;
        let (woken, _) = SLACK
            .wake
            .wait_timeout(guard, until.saturating_duration_since(now))
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard = woken;
        if let Some(state) = guard.as_mut() {
            state.waiting -= 1;
        }
    }
}

/// Starts timing a call admitted for `site`, as it enters the gate.
pub(crate) fn entered(site: AdmittedSite) -> Admitted {
    Admitted {
        site,
        entered: Instant::now(),
    }
}

#[cfg(test)]
mod tests {
    use std::sync::{MutexGuard, PoisonError, mpsc};
    use std::thread;

    use super::*;
    use crate::background::{self, Admission, Background};
    use crate::driver_gate::{GroupHold, GroupMode, enter_driver_op};

    /// What a wait may overrun by on a loaded test host.
    const MARGIN: Duration = Duration::from_millis(250);

    /// The schedule is the process's: tests that put steps in flight run one at a time.
    fn serial() -> MutexGuard<'static, ()> {
        static SERIAL: Mutex<()> = Mutex::new(());
        SERIAL.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Issues a step of `launcher` predicted to end at `end`, from a thread of its own: the
    /// thread that issues a launcher's steps is the one that never waits for them.
    fn issue(launcher: &Launcher, end: Instant) -> Step {
        thread::scope(|threads| {
            threads
                .spawn(|| launcher.issue(Some(end)))
                .join()
                .expect("the issuing thread ends")
        })
    }

    /// Runs `work` on a thread whose capability yields to online steps.
    fn yielding<T: Send>(work: impl FnOnce(&Background) -> T + Send) -> T {
        background::run(Admission::Slack(StepSlack::new()), work)
    }

    /// One driver call of a thread that holds `background`, held for `hold`, from the call site of
    /// its caller; returns the instant it entered the gate.
    #[track_caller]
    fn call(background: &Background, hold: Duration) -> Instant {
        let _gate = enter_driver_op(background, "test_slack_call");
        let entered = Instant::now();
        thread::sleep(hold);
        entered
    }

    #[test]
    fn a_yielding_call_enters_at_once_while_no_step_is_in_flight() {
        let _serial = serial();
        let _launcher = Launcher::new();

        let arrived = Instant::now();
        let entered = yielding(|background| call(background, Duration::ZERO));

        assert!(entered.duration_since(arrived) < MARGIN);
    }

    #[test]
    fn a_call_that_fits_no_slack_enters_right_behind_the_next_launch() {
        let _serial = serial();
        let launcher = Launcher::new();
        let step = issue(&launcher, Instant::now() + Duration::from_secs(2));

        // The call site was never measured, so its call fits no slack: it stays out while the
        // step is computed.
        let (entered_tx, entered_rx) = mpsc::channel();
        let caller = background::spawn(
            thread::Builder::new(),
            Admission::Slack(StepSlack::new()),
            move |background| {
                let _ = entered_tx.send(call(background, Duration::ZERO));
            },
        )
        .expect("the calling thread starts");
        assert!(entered_rx.recv_timeout(Duration::from_millis(300)).is_err());

        // The step ends and the launcher issues the next one: the call saw the launcher open its
        // slack once, and enters behind that launch.
        drop(step);
        let issued = Instant::now();
        let _next = issue(&launcher, issued + Duration::from_secs(2));
        let entered = entered_rx
            .recv_timeout(Duration::from_secs(2))
            .expect("the call enters behind the launch");
        caller.join().expect("the calling thread ends");

        assert!(entered.duration_since(issued) < MARGIN);
    }

    #[test]
    fn a_call_waits_no_longer_than_the_predicted_end_of_the_steps_in_flight() {
        let _serial = serial();
        let launcher = Launcher::new();
        // Two steps in flight, as a pipeline of depth two holds them; the launcher states nothing
        // more, so nothing but the predicted ends can admit the call.
        let last_end = Instant::now() + Duration::from_millis(500);
        let _first = issue(&launcher, Instant::now() + Duration::from_millis(200));
        let _second = issue(&launcher, last_end);

        let entered = yielding(|background| call(background, Duration::ZERO));

        assert!(entered >= last_end);
        assert!(entered.duration_since(last_end) < MARGIN);
    }

    #[test]
    fn a_measured_call_enters_while_it_ends_before_the_next_launch_and_waits_otherwise() {
        let _serial = serial();
        let launcher = Launcher::new();
        let hold = Duration::from_millis(100);

        yielding(|background| {
            // One call site, whose calls take `hold`.
            let measured = || call(background, hold);

            // The call site's duration is measured by a call that nothing holds back.
            measured();

            // A next launch far enough away admits the measured call at once.
            let step = issue(&launcher, Instant::now() + Duration::from_secs(2));
            let arrived = Instant::now();
            let entered = measured();
            assert!(entered.duration_since(arrived) < MARGIN);
            drop(step);

            // A next launch nearer than the call's measured duration keeps it out until the step
            // is predicted to have ended.
            let end = Instant::now() + hold / 2;
            let _step = issue(&launcher, end);
            let entered = measured();
            assert!(entered >= end);
        });
    }

    #[test]
    fn a_launch_waits_for_the_call_that_entered_and_for_no_call_behind_it() {
        let _serial = serial();
        let hold = Duration::from_millis(400);
        let spawn_yielding = |work: fn(&Background) -> Instant| {
            background::spawn(
                thread::Builder::new(),
                Admission::Slack(StepSlack::new()),
                move |background| (work(background), Instant::now()),
            )
            .expect("the calling thread starts")
        };

        let first = spawn_yielding(|background| call(background, Duration::from_millis(400)));
        thread::sleep(Duration::from_millis(100));

        // The launch arrives while the first call holds the gate.
        let launch = thread::spawn(|| {
            let arrived = Instant::now();
            let submit = GroupHold::acquire(GroupMode::GraphSubmit);
            let launched = Instant::now();
            thread::sleep(Duration::from_millis(50));
            drop(submit);
            (arrived, launched)
        });
        thread::sleep(Duration::from_millis(100));

        // A second call arrives behind the waiting launch.
        let second = spawn_yielding(|background| call(background, Duration::ZERO));

        let (_, first_left) = first.join().expect("the first call ends");
        let (arrived, launched) = launch.join().expect("the launch ends");
        let (second_entered, _) = second.join().expect("the second call ends");

        // The launch was delayed by no more than the call that had entered took, and the call
        // that arrived behind it did not delay it further.
        assert!(launched.duration_since(arrived) <= hold);
        assert!(launched.duration_since(first_left) < MARGIN);
        assert!(second_entered >= launched);
    }

    #[test]
    fn a_thread_with_its_own_step_in_flight_never_waits() {
        let _serial = serial();
        let other = Launcher::new();
        let _others = issue(&other, Instant::now() + Duration::from_secs(2));

        // This thread issues a step of its own launcher, and calls the driver while the step is
        // in flight.
        yielding(|background| {
            let launcher = Launcher::new();
            let _own = launcher.issue(Some(Instant::now() + Duration::from_secs(2)));
            let arrived = Instant::now();
            let entered = call(background, Duration::ZERO);

            assert!(entered.duration_since(arrived) < MARGIN);
        });
    }

    #[test]
    fn a_stopped_slack_no_longer_holds_its_threads_calls_back() {
        let _serial = serial();
        let launcher = Launcher::new();
        let _step = issue(&launcher, Instant::now() + Duration::from_secs(2));

        let slack = StepSlack::new();
        slack.stop();
        let arrived = Instant::now();
        background::run(Admission::Slack(slack), |background| {
            let _gate = enter_driver_op(background, "test_stopped_slack");
        });

        assert!(arrived.elapsed() < MARGIN);
    }

    #[test]
    fn an_immediate_call_never_waits_for_steps_in_flight() {
        let _serial = serial();
        let launcher = Launcher::new();
        let _step = issue(&launcher, Instant::now() + Duration::from_secs(2));

        let arrived = Instant::now();
        let entered = background::run(Admission::Immediate, |background| {
            call(background, Duration::ZERO)
        });

        assert!(entered.duration_since(arrived) < MARGIN);
    }

    #[test]
    fn back_to_back_long_calls_do_not_pile_onto_a_stalled_step() {
        let _serial = serial();
        let launcher = Launcher::new();
        // Step predicted to finish in 150ms; first background call holds the gate for 250ms,
        // overlapping and stalling that step past its original 150ms prediction.
        let step = issue(&launcher, Instant::now() + Duration::from_millis(150));
        let hold = Duration::from_millis(250);

        let (second_entered_tx, second_entered_rx) = mpsc::channel();
        let caller = background::spawn(
            thread::Builder::new(),
            Admission::Slack(StepSlack::new()),
            move |background| {
                // First call enters immediately once the step is issued (wait for next issue) or
                // directly from a fresh slack; use Immediate for the first call's overlap or
                // measure a yielding pair by issuing a step right after arrival.
                let _first = call(background, hold);
                let second = call(background, Duration::ZERO);
                let _ = second_entered_tx.send(second);
            },
        )
        .expect("caller starts");

        // Let the first call observe a fresh launch so it enters immediately and holds for 250ms.
        drop(step);
        let step2 = issue(&launcher, Instant::now() + Duration::from_millis(150));

        // After the first call exits (~250ms), `step2` is still in flight and its predicted end
        // was shifted forward by `hold` (~150ms remaining). A second back-to-back call must NOT
        // enter immediately while `step2` is still running!
        assert!(
            second_entered_rx
                .recv_timeout(Duration::from_millis(310))
                .is_err(),
            "second back-to-back call piled onto the stalled step before it finished"
        );

        // Once `step2` finishes and the launcher issues `step3`, the second call enters cleanly.
        drop(step2);
        let _step3 = issue(&launcher, Instant::now() + Duration::from_secs(2));
        second_entered_rx
            .recv_timeout(MARGIN)
            .expect("second call enters once the stalled step completes and next step issues");
        caller.join().expect("caller joins");
    }

    #[test]
    fn duty_budgeted_slack_paces_consecutive_over_budget_calls_and_clears_when_idle() {
        let _serial = serial();
        let launcher = Launcher::new();
        // Duty fraction 0.25 => ratio (1 - 0.25) / 0.25 = 3.0: an overrun of ~80ms requires ~240ms
        // of completed online step time before the next over-budget call enters.
        let slack = StepSlack::with_duty_fraction(0.25);
        let slack_bg = slack.clone();

        // Put an active 200ms step in flight BEFORE spawning `caller` so `_first` parks behind it,
        // then issue a short 40ms `step2` BEFORE dropping `step1` so `_first` enters with
        // `available_slack <= 40ms` and its 120ms hold overruns by ~80ms (~240ms debt at f=0.25).
        let step1 = issue(&launcher, Instant::now() + Duration::from_millis(200));
        let (first_done_tx, first_done_rx) = mpsc::channel();
        let (second_entered_tx, second_entered_rx) = mpsc::channel();
        let caller = background::spawn(
            thread::Builder::new(),
            Admission::Slack(slack_bg),
            move |background| {
                let _first = call(background, Duration::from_millis(120));
                let _ = first_done_tx.send(());
                let second = call(background, Duration::ZERO);
                let _ = second_entered_tx.send(second);
            },
        )
        .expect("caller starts");

        thread::sleep(Duration::from_millis(15));
        let step2 = issue(&launcher, Instant::now() + Duration::from_millis(40));
        drop(step1);
        first_done_rx
            .recv_timeout(Duration::from_secs(2))
            .expect("first call finishes");

        // Start a fresh 40ms step while `step2` ends: `second` (predicted ~120ms > 40ms) does not
        // fit in `step3`'s slack and debt (~240ms) is still unpaid, so the second over-budget call
        // must NOT enter immediately behind `step3` (even across the gap between `drop(step2)` and
        // `issue(step3)`).
        drop(step2);
        let step3 = issue(&launcher, Instant::now() + Duration::from_millis(40));
        assert!(
            second_entered_rx
                .recv_timeout(Duration::from_millis(120))
                .is_err(),
            "second over-budget call must wait while serving-time debt is unpaid"
        );

        // Once the launcher drops (epoch idle/ended), debt clears and the second call enters
        // immediately without waiting out the remainder of the deadline.
        drop(step3);
        drop(launcher);
        second_entered_rx
            .recv_timeout(Duration::from_secs(1))
            .expect("second call enters immediately once launcher exits");
        caller.join().expect("caller ends");
    }

    #[test]
    fn duty_budgeted_slack_credits_non_overlapping_union_across_tp_ranks_and_pipeline() {
        let _serial = serial();
        // Simulate TP4 (4 concurrent launchers), each running a depth-2 pipeline.
        let launchers: Vec<Launcher> = (0..4).map(|_| Launcher::new()).collect();
        let slack = StepSlack::with_duty_fraction(0.25);
        let slack_bg = slack.clone();

        // Put an initial long step on every rank before spawning `caller` so `_first` parks behind
        // them, then open a tight 30ms slack window on all 4 ranks before releasing the initial
        // steps so `_first` enters with `available_slack <= 30ms` and its 110ms hold accrues
        // `>= 240ms` of serving-time debt (`80ms * (1 - 0.25) / 0.25`).
        let mut prev_steps: Vec<Step> = launchers
            .iter()
            .map(|l| issue(l, Instant::now() + Duration::from_millis(200)))
            .collect();

        let (first_done_tx, first_done_rx) = mpsc::channel();
        let (second_entered_tx, second_entered_rx) = mpsc::channel();
        let caller = background::spawn(
            thread::Builder::new(),
            Admission::Slack(slack_bg),
            move |background| {
                let _first = call(background, Duration::from_millis(110));
                let _ = first_done_tx.send(());
                let second = call(background, Duration::ZERO);
                let _ = second_entered_tx.send(second);
            },
        )
        .expect("caller starts");

        thread::sleep(Duration::from_millis(15));
        let mut curr_steps: Vec<Step> = launchers
            .iter()
            .map(|l| issue(l, Instant::now() + Duration::from_millis(30)))
            .collect();
        drop(prev_steps);
        first_done_rx
            .recv_timeout(Duration::from_secs(2))
            .expect("first call finishes");

        // Now run 6 pipelined cycles of 15ms wall time (`~90ms` wall total) across all 4 TP ranks
        // with depth-2 overlap (each step stays in flight for ~30ms across two cycles). Without
        // monotonic `credited_through` union accounting, 4 ranks x 30ms = 120ms per cycle would
        // wipe out >= 240ms debt in just 2 cycles (~30ms). With union accounting, 6 cycles credit
        // only ~90ms total, so `second` MUST still be held back throughout all 6 cycles.
        prev_steps = curr_steps;
        curr_steps = launchers
            .iter()
            .map(|l| issue(l, Instant::now() + Duration::from_millis(30)))
            .collect();
        for _ in 0..6 {
            thread::sleep(Duration::from_millis(15));
            drop(prev_steps);
            prev_steps = curr_steps;
            curr_steps = launchers
                .iter()
                .map(|l| issue(l, Instant::now() + Duration::from_millis(30)))
                .collect();
            assert!(
                second_entered_rx.try_recv().is_err(),
                "multi-rank pipelined Step::drop must not multiply serving credit and break duty budget"
            );
        }

        // Release all launchers so debt clears cleanly and the caller exits.
        drop(prev_steps);
        drop(curr_steps);
        drop(launchers);
        second_entered_rx
            .recv_timeout(Duration::from_secs(1))
            .expect("second call enters once launchers exit");
        caller.join().expect("caller ends");
    }

    #[test]
    fn duty_budgeted_slack_deduplicates_concurrent_thread_overruns_by_wall_union() {
        let _serial = serial();
        let launcher = Launcher::new();
        // Duty fraction 0.25 => ratio = 3.0. Eight concurrent threads sharing one `StepSlack` all
        // hold the gate for ~80ms over the SAME wall-clock span against <= 20ms slack.
        // Without `overrun_through` union deduplication, 8 x 60ms x 3 = 1,440ms debt would hold
        // back the follow-up call for > 1.4s. With union deduplication, total debt is only ~180ms.
        let slack = StepSlack::with_duty_fraction(0.25);

        let step1 = issue(&launcher, Instant::now() + Duration::from_millis(200));
        let (done_tx, done_rx) = mpsc::channel();
        let mut workers = Vec::new();
        for _ in 0..8 {
            let slack_bg = slack.clone();
            let tx = done_tx.clone();
            workers.push(
                background::spawn(
                    thread::Builder::new(),
                    Admission::Slack(slack_bg),
                    move |background| {
                        let _first = call(background, Duration::from_millis(80));
                        let _ = tx.send(());
                    },
                )
                .expect("worker starts"),
            );
        }
        drop(done_tx);

        // Open a tight 20ms slack window and release `step1` so all 8 threads enter concurrently.
        thread::sleep(Duration::from_millis(15));
        let step2 = issue(&launcher, Instant::now() + Duration::from_millis(20));
        drop(step1);
        for _ in 0..8 {
            done_rx
                .recv_timeout(Duration::from_secs(2))
                .expect("concurrent worker finishes");
        }
        for worker in workers {
            worker.join().expect("worker joins");
        }
        drop(step2);

        // Spawn a follow-up call under the same `StepSlack` while the launcher stays active with
        // short 20ms steps: it must wait at least 80ms (debt > 0) yet enter well before 600ms
        // (proving 1× ~180ms wall-union debt, NOT 8× ~1,440ms multiplied debt).
        let follow_slack = slack.clone();
        let (follow_tx, follow_rx) = mpsc::channel();
        let follow_started = Instant::now();
        let follower = background::spawn(
            thread::Builder::new(),
            Admission::Slack(follow_slack),
            move |background| {
                let entered = call(background, Duration::ZERO);
                let _ = follow_tx.send(entered);
            },
        )
        .expect("follower starts");

        let mut active = issue(&launcher, Instant::now() + Duration::from_millis(20));
        assert!(
            follow_rx.recv_timeout(Duration::from_millis(80)).is_err(),
            "follow-up call must still wait for 1× union overrun debt"
        );
        let mut entered = None;
        for _ in 0..30 {
            if let Ok(ts) = follow_rx.recv_timeout(Duration::from_millis(20)) {
                entered = Some(ts);
                break;
            }
            drop(active);
            active = issue(&launcher, Instant::now() + Duration::from_millis(20));
        }
        drop(active);
        drop(launcher);
        follower.join().expect("follower joins");

        let entered = entered.expect(
            "follow-up call must enter within ~180ms wall-union debt rather than 8× multiplied debt",
        );
        let waited = entered.saturating_duration_since(follow_started);
        assert!(
            waited < Duration::from_millis(600),
            "expected ~180ms 1× union debt wait (not 8× ~1440ms), waited {waited:?}"
        );
    }
}
