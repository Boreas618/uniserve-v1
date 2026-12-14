//! The capability of background work: what every call that maps or unmaps device memory, creates,
//! exports, imports or releases a physical allocation, registers host memory, instantiates or
//! captures a graph, measures a device's memory, or waits for a device or for the release thread
//! requires of its caller.
//!
//! Such a call holds the driver's process-wide resource lock, which every graph launch of the
//! process waits behind ([`crate::driver_gate`]), or blocks its thread on device work it did not
//! issue. A thread that launches online steps must make neither kind of call: its next launch
//! would wait for the call. [`Background`] makes that a property of the types. Every such call
//! takes a `&Background`, the type has no public constructor, and a value of it exists only on a
//! thread that [`spawn`] started, which hands it to the thread's work by reference. A function
//! of the serving path that is given none cannot make the call.
//!
//! A thread that serves online steps itself (a worker) is started by [`spawn`] too and lends its
//! capability only to the work between its steps: its step functions take none.
//!
//! Deferred releases running on the process-wide `cuda-reclaim` thread ([`crate::reclaim`]) sit at
//! the bottom of the acyclic wait hierarchy
//! `external caller (&Background) -> lock_device_window -> park lanes -> cuda-reclaim (&Reclaim)`
//! and receive only a [`Reclaim`] capability: it permits driver-syncing teardown calls
//! (`cuMemUnmap`, `cuMemRelease`, `cuGraphDestroy`, `cuLibraryUnload`, `ncclCommAbort`), while
//! excluding `reclaim::flush`, `reclaim::Completion::wait`, `private::flush_releases`,
//! `private::lock_device_window`, `private::MeasuredWindow`, and allocation/init entry points at
//! compile time. [`Background`] dereferences one-way to [`Reclaim`], so external background threads
//! may call any teardown routine directly, while a deferred release can never call back up the wait
//! hierarchy.
//!
//! The capability also states *when* the thread's driver calls enter the gate
//! ([`Admission`]): at once, or in the slack of the online steps another thread of the process has
//! in flight ([`crate::step_slack`]).
//!
//! Code outside this crate cannot make one:
//!
//! ```compile_fail,E0451
//! let background = platform::Background {
//!     reclaim: platform::Reclaim {
//!         admission: platform::Admission::Immediate,
//!         _thread: std::marker::PhantomData,
//!     },
//! };
//! ```
//!
//! nor hand its thread's to another thread:
//!
//! ```compile_fail,E0277
//! platform::background::run(platform::Admission::Immediate, |background| {
//!     std::thread::scope(|scope| {
//!         scope.spawn(move || platform::reclaim::flush(background));
//!     });
//! });
//! ```
//!
//! and a deferred release on `cuda-reclaim` cannot flush the reclaimer or acquire a device window:
//!
//! ```compile_fail,E0308
//! platform::reclaim::defer(|reclaim| {
//!     platform::reclaim::flush(reclaim)
//! });
//! ```
//!
//! ```compile_fail,E0308
//! platform::reclaim::defer(|reclaim| {
//!     let _window = platform::private::lock_device_window(reclaim, platform::DeviceId(0));
//!     Ok(())
//! });
//! ```
//!
//! ```compile_fail,E0308
//! platform::reclaim::defer(|reclaim| {
//!     let _window = platform::private::MeasuredWindow::enter(
//!         reclaim,
//!         platform::DeviceId(0),
//!         platform::private::StorageTag::Process,
//!         0,
//!     )?;
//!     Ok(())
//! });
//! ```

use std::io;
use std::marker::PhantomData;
use std::ops::Deref;
use std::thread::{Builder, JoinHandle, Scope, ScopedJoinHandle};

use crate::step_slack::StepSlack;

/// When the driver calls of a thread that holds a [`Background`] or [`Reclaim`] enter the driver's
/// gate.
#[derive(Clone, Debug)]
pub enum Admission {
    /// At once: the thread runs while no other thread of the process launches online steps, or
    /// it launches them itself.
    Immediate,
    /// In the slack of the online steps the process's other threads have in flight, for as long
    /// as the [`StepSlack`] yields ([`StepSlack::stop`]).
    Slack(StepSlack),
}

/// The capability of deferred release work on `cuda-reclaim` (module documentation).
///
/// Permits driver-syncing teardown calls (`driver_gate`, `GRAPH_DRIVER_LOCK`, `cuMemUnmap`,
/// `cuMemRelease`, `cuGraphDestroy`, deferred communicator abort) without permitting any upward
/// wait or lock acquisition (`reclaim::flush`, `reclaim::Completion::wait`,
/// `private::flush_releases`, `private::lock_device_window`, `private::MeasuredWindow`).
///
/// Cannot be copied, cloned, constructed publicly, or sent to another thread. [`Background`]
/// dereferences one-way to [`Reclaim`].
#[derive(Debug)]
pub struct Reclaim {
    admission: Admission,
    _thread: PhantomData<*const ()>,
}

impl Reclaim {
    /// Creates a release-only capability for the calling thread.
    pub(crate) fn new(admission: Admission) -> Self {
        Self {
            admission,
            _thread: PhantomData,
        }
    }

    /// The step slack this thread's driver calls wait for, when they yield to online steps.
    pub(crate) fn slack(&self) -> Option<&StepSlack> {
        match &self.admission {
            Admission::Immediate => None,
            Admission::Slack(slack) => Some(slack),
        }
    }

    /// Whether this background capability currently yields to live serving steps.
    pub fn yields_to_online(&self) -> bool {
        self.slack().is_some_and(StepSlack::is_yielding)
    }
}

/// The capability of external background work (module documentation).
///
/// Strictly stronger than [`Reclaim`] (dereferences one-way to [`Reclaim`]): external background
/// threads may additionally acquire `private::lock_device_window`, enter `MeasuredWindow`, flush
/// `cuda-reclaim` / `private-accounting`, and spawn scoped background helpers.
///
/// It cannot be copied, cloned or sent to another thread: it belongs to the thread [`spawn`]
/// started and is lent down that thread's calls by reference.
#[derive(Debug)]
pub struct Background {
    reclaim: Reclaim,
}

impl Deref for Background {
    type Target = Reclaim;

    fn deref(&self) -> &Self::Target {
        &self.reclaim
    }
}

impl Background {
    /// The capability of an external background thread started by [`spawn`] or [`run`].
    pub(crate) fn new(admission: Admission) -> Self {
        Self {
            reclaim: Reclaim::new(admission),
        }
    }

    /// Starts a thread of `scope` from `builder` that runs `work` with a capability of its own,
    /// admitted as this one is: background work that splits across threads (one per device, for
    /// example) keeps its capability on each of them.
    ///
    /// # Errors
    ///
    /// When the operating system refuses the thread ([`Builder::spawn_scoped`]).
    pub fn spawn_scoped<'scope, 'env, F, T>(
        &self,
        builder: Builder,
        scope: &'scope Scope<'scope, 'env>,
        work: F,
    ) -> io::Result<ScopedJoinHandle<'scope, T>>
    where
        F: FnOnce(&Background) -> T + Send + 'scope,
        T: Send + 'scope,
    {
        let admission = self.reclaim.admission.clone();
        builder.spawn_scoped(scope, move || work(&Background::new(admission)))
    }

    /// Starts a thread of `scope` that runs `work` with a capability of its own, admitted as this
    /// one is, as [`std::thread::Scope::spawn`] starts one: the thread is unnamed, and a refusal
    /// of the operating system panics. [`Self::spawn_scoped`] takes a [`Builder`] and returns the
    /// refusal.
    pub fn spawn_in<'scope, 'env, F, T>(
        &self,
        scope: &'scope Scope<'scope, 'env>,
        work: F,
    ) -> ScopedJoinHandle<'scope, T>
    where
        F: FnOnce(&Background) -> T + Send + 'scope,
        T: Send + 'scope,
    {
        let admission = self.reclaim.admission.clone();
        scope.spawn(move || work(&Background::new(admission)))
    }

    /// Runs `work` on the calling thread with [`Admission::Slack`] admission (reusing this
    /// capability directly when already slack-admitted, or strictly narrowing an
    /// [`Admission::Immediate`] capability so driver calls yield to concurrent online steps).
    pub fn with_step_slack<F, T>(&self, work: F) -> T
    where
        F: FnOnce(&Background) -> T,
    {
        match &self.reclaim.admission {
            Admission::Slack(_) => work(self),
            Admission::Immediate => {
                let slack = Background::new(Admission::Slack(StepSlack::new()));
                work(&slack)
            }
        }
    }
}

/// Runs `work` on a thread of its own with that thread's [`Background`], whose driver calls enter
/// the gate as `admission` states, and returns what it returns once the thread ended. The calling
/// thread holds no capability for it and waits: a thread that serves steps must not call this, as
/// it must not join any thread.
///
/// # Panics
///
/// When `work` panics (the panic resumes on the calling thread), or if called from `cuda-reclaim`
/// or a per-device park lane (which would launder a full [`Background`] capability and risk
/// deadlocking against `reclaim::flush` or `lock_device_window`).
pub fn run<F, T>(admission: Admission, work: F) -> T
where
    F: FnOnce(&Background) -> T + Send,
    T: Send,
{
    assert!(
        !crate::reclaim::on_reclaimer() && !crate::reclaim::on_park_reclaimer(),
        "platform::background::run cannot be called from cuda-reclaim or a park lane"
    );
    std::thread::scope(|scope| {
        let worker = scope.spawn(move || work(&Background::new(admission)));
        worker
            .join()
            .unwrap_or_else(|panic| std::panic::resume_unwind(panic))
    })
}

/// Starts a thread from `builder` that runs `work` with the thread's own [`Background`], whose
/// driver calls enter the gate as `admission` states.
///
/// # Errors
///
/// When the operating system refuses the thread ([`Builder::spawn`]).
pub fn spawn<F, T>(builder: Builder, admission: Admission, work: F) -> io::Result<JoinHandle<T>>
where
    F: FnOnce(&Background) -> T + Send + 'static,
    T: Send + 'static,
{
    builder.spawn(move || work(&Background::new(admission)))
}

/// [`std::thread::spawn`] for a test thread whose work holds a capability admitted at once.
#[cfg(test)]
pub(crate) fn spawn_immediate<F, T>(work: F) -> JoinHandle<T>
where
    F: FnOnce(&Background) -> T + Send + 'static,
    T: Send + 'static,
{
    spawn(Builder::new(), Admission::Immediate, work).expect("the operating system starts a thread")
}
