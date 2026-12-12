//! Driver calls that make the host wait for the device, observed on marked
//! threads through CUPTI's callback API.
//!
//! [`BlockingWatch::start`] enables, on the process's subscription
//! ([`super::subscriber`]), the callbacks of every driver call that blocks its
//! calling thread until device work completes: stream, event and context
//! synchronization, synchronous copies, `cuMemFree` and `cuMemFreeHost`
//! (which the driver documents as possibly synchronizing implicitly) and
//! `cuMemUnmap`. Runtime API calls, PyTorch's included, reach these driver
//! calls too, so the driver domain covers both.
//!
//! CUPTI invokes the callback on the calling thread as the call is entered.
//! A thread inside a [`Watched`] scope counts the call in its own counters
//! by call, which the scope reads ([`Watched::blocking_calls`],
//! [`Watched::calls`]) and a thread can snapshot at any time
//! ([`Calls::current`]); a thread outside any scope is not counted. The
//! callback only increments thread-local counters.
//!
//! Dropping the watch releases its callbacks; a later
//! [`BlockingWatch::start`] enables them again.

use std::cell::Cell;

use std::marker::PhantomData;

use super::subscriber::{self, API_ENTER, DRIVER_DOMAIN};
use crate::Result;
use crate::sys::cupti as sys;

/// The watched driver calls, by name and generated callback id. Every
/// call here returns only once the device work it waits for completed.
const WATCHED: &[(u32, &str)] = super::driver_calls![
    cuCtxSynchronize,
    cuCtxSynchronize_v2,
    cuEventSynchronize,
    cuStreamSynchronize,
    cuStreamSynchronize_ptsz,
    cuMemFreeHost,
    cuMemFree_v2,
    cuMemUnmap,
    cuMemcpyHtoD,
    cuMemcpyDtoH,
    cuMemcpyDtoD,
    cuMemcpyDtoA,
    cuMemcpyAtoD,
    cuMemcpyHtoA,
    cuMemcpyAtoH,
    cuMemcpyAtoA,
    cuMemcpy2D,
    cuMemcpy2DUnaligned,
    cuMemcpy3D,
    cuMemcpy_v2,
    cuMemcpyHtoD_v2,
    cuMemcpyDtoH_v2,
    cuMemcpyDtoD_v2,
    cuMemcpyAtoH_v2,
    cuMemcpyAtoD_v2,
    cuMemcpyDtoA_v2,
    cuMemcpyAtoA_v2,
    cuMemcpy2D_v2,
    cuMemcpy2DUnaligned_v2,
    cuMemcpy3D_v2,
    cuMemcpyHtoA_v2,
    cuMemcpy,
    cuMemcpyPeer,
    cuMemcpy3DPeer,
    cuMemcpyHtoD_v2_ptds,
    cuMemcpyDtoH_v2_ptds,
    cuMemcpyDtoD_v2_ptds,
    cuMemcpy_ptds,
];

thread_local! {
    /// How many [`Watched`] scopes the thread is inside.
    static DEPTH: Cell<u32> = const { Cell::new(0) };
    /// The watched calls the thread made inside a scope, by entry of
    /// [`WATCHED`].
    static CALLS: [Cell<u64>; WATCHED.len()] = const { [const { Cell::new(0) }; WATCHED.len()] };
}

/// The process's watch of the blocking driver calls; releases its callbacks
/// on drop.
pub struct BlockingWatch {
    _private: (),
}

impl BlockingWatch {
    /// Watch the blocking driver calls on the process's subscription.
    ///
    /// # Errors
    ///
    /// Fails when the process could not subscribe to CUPTI
    /// ([`subscriber::subscribe`]).
    pub fn start() -> Result<Self> {
        subscriber::register_driver_handler(on_driver_call);
        subscriber::subscribe()?;
        for (index, &(cbid, _)) in WATCHED.iter().enumerate() {
            if let Err(error) = subscriber::enable_callback(DRIVER_DOMAIN, cbid) {
                for &(enabled, _) in &WATCHED[..index] {
                    subscriber::disable_callback(DRIVER_DOMAIN, enabled);
                }
                return Err(error);
            }
        }
        Ok(Self { _private: () })
    }
}

impl Drop for BlockingWatch {
    fn drop(&mut self) {
        for &(cbid, _) in WATCHED {
            subscriber::disable_callback(DRIVER_DOMAIN, cbid);
        }
    }
}

/// The dispatch's part: counts a watched call entered on a watched thread.
fn on_driver_call(cbid: u32, site: sys::CUpti_ApiCallbackSite) {
    if DEPTH.get() == 0 || site != API_ENTER {
        return;
    }
    if let Some(index) = WATCHED.iter().position(|&(watched, _)| watched == cbid) {
        CALLS.with(|calls| calls[index].set(calls[index].get() + 1));
    }
}

/// A snapshot of the calling thread's counters of watched calls.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Calls([u64; WATCHED.len()]);

impl Default for Calls {
    fn default() -> Self {
        Self([0; WATCHED.len()])
    }
}

impl Calls {
    /// The calling thread's counters now.
    pub fn current() -> Self {
        Self(CALLS.with(|calls| std::array::from_fn(|index| calls[index].get())))
    }

    /// The calls counted between `earlier` and this snapshot of the same
    /// thread, by call name; calls without any are left out.
    pub fn since(&self, earlier: &Self) -> Vec<(&'static str, u64)> {
        WATCHED
            .iter()
            .zip(self.0.iter().zip(&earlier.0))
            .filter_map(|(&(_, name), (&now, &then))| {
                let count = now.saturating_sub(then);
                (count > 0).then_some((name, count))
            })
            .collect()
    }
}

/// A scope in which the calling thread's watched driver calls are counted.
/// It stays on the thread that entered it.
pub struct Watched {
    /// The thread's counters when the scope was entered.
    entered: Calls,
    _thread: PhantomData<*const ()>,
}

impl Watched {
    /// Count the calling thread's watched calls until the scope ends.
    pub fn enter() -> Self {
        DEPTH.set(DEPTH.get() + 1);
        Self {
            entered: Calls::current(),
            _thread: PhantomData,
        }
    }

    /// Watched calls this thread made since the scope was entered.
    pub fn blocking_calls(&self) -> u64 {
        self.calls().iter().map(|&(_, count)| count).sum()
    }

    /// The watched calls this thread made since the scope was entered, by
    /// call name; calls it did not make are left out.
    pub fn calls(&self) -> Vec<(&'static str, u64)> {
        Calls::current().since(&self.entered)
    }
}

impl Drop for Watched {
    fn drop(&mut self) {
        DEPTH.set(DEPTH.get().saturating_sub(1));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cupti::activity::StreamActivity;
    use crate::memory::copy::memset_d8;
    use crate::{DeviceAllocation, DeviceId, Stream, lock};

    #[test]
    fn on_driver_call_counts_only_watched_enter_sites_inside_scope() {
        let sync_cbid = WATCHED
            .iter()
            .find(|&&(_, name)| name == "cuStreamSynchronize")
            .map(|&(cbid, _)| cbid)
            .expect("cuStreamSynchronize is watched");
        let before = Calls::current();
        on_driver_call(sync_cbid, API_ENTER);
        assert_eq!(Calls::current(), before);

        let scope = Watched::enter();
        on_driver_call(sync_cbid, sys::CUPTI_API_EXIT);
        assert_eq!(scope.blocking_calls(), 0);
        on_driver_call(u32::MAX, API_ENTER);
        assert_eq!(scope.blocking_calls(), 0);
        on_driver_call(sync_cbid, API_ENTER);
        assert_eq!(scope.calls(), vec![("cuStreamSynchronize", 1)]);
        drop(scope);
    }

    #[test]
    #[ignore = "[hw:gpu1] requires a CUDA device"]
    fn only_a_watched_thread_counts_its_waits_on_the_device() -> Result<()> {
        crate::background::run(crate::Admission::Immediate, |background| {
            let _serial = lock(&crate::cupti::tests::SERIAL);
            let watch = BlockingWatch::start()?;
            let stream = Stream::with_least_priority(DeviceId(0))?;

            // Outside a scope a wait is not counted.
            let before = Calls::current();
            stream.synchronize(background)?;
            assert_eq!(Calls::current(), before);

            let scope = Watched::enter();
            stream.synchronize(background)?;
            assert_eq!(scope.blocking_calls(), 1);
            assert_eq!(scope.calls(), vec![("cuStreamSynchronize", 1)]);
            drop(scope);
            drop(watch);
            Ok(())
        })
    }

    #[test]
    #[ignore = "[hw:gpu1] requires a CUDA device"]
    fn a_stopped_watch_counts_nothing_until_a_new_one_starts() -> Result<()> {
        crate::background::run(crate::Admission::Immediate, |background| {
            let _serial = lock(&crate::cupti::tests::SERIAL);
            let stream = Stream::with_least_priority(DeviceId(0))?;
            let scope = Watched::enter();
            let watch = BlockingWatch::start()?;
            drop(StreamActivity::start([("device", &stream)], false)?);
            drop(watch);
            stream.synchronize(background)?;
            assert_eq!(scope.blocking_calls(), 0);

            let watch = BlockingWatch::start()?;
            let recording = StreamActivity::start([("device", &stream)], false)?;
            let bytes = 256 << 20;
            let storage = DeviceAllocation::linear(background, DeviceId(0), bytes)?;
            // SAFETY: the allocation holds `bytes` and outlives the fill, which
            // the synchronization waits for.
            unsafe { memset_d8(storage.address(), 0, bytes, &stream)? };
            stream.synchronize(background)?;
            assert_eq!(scope.calls(), vec![("cuStreamSynchronize", 1)]);
            let taken = crate::cupti::activity::tests::taken("device");
            assert!(taken.busy_us > 0, "{taken:?}");
            drop(recording);
            drop(watch);
            Ok(())
        })
    }
}
