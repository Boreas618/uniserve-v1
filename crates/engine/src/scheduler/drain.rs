//! Leaving the engine and sizing its regions (`specs/scheduler-design.md` §3.8, §2.4 `Resize`):
//!
//! - **Drain.** A drain admits nothing, ends every waiting request as migratable at once, lets the
//!   running ones end by themselves until its deadline and ends the rest as migratable then, a
//!   video request at a step boundary. A drain to an epoch of another layout also gives the device
//!   memory back as requests end, by `Resize`.
//! - **Region bounds and demotion.** An engine's `Resize`, `Bound`, and `Demote` bound what a
//!   region holds from then on, demote cached blocks in the tail to the host tier before giving
//!   units back, and keep asking the buffer pool to shrink toward each bound as units come free.
//!   A drain ends active bounds.

use std::collections::HashSet;
use std::time::Instant;

use crossbeam_channel::Sender;
use proto::request::MigrationCause;
use storage::runtime;

use super::Scheduler;
use super::lifecycle::migratable;

/// Drain lifecycle and shrinking device regions (SD §3.8).
impl Scheduler {
    /// Starts a drain for `cause` (SD §3.8): from here on nothing new is admitted; every queued
    /// request leaves at once as migratable, holding nothing worth keeping, and the daemon
    /// resubmits it; the running requests end by themselves or at `deadline`. A complete drain
    /// (no deadline, before an epoch that processes requests otherwise) ends no request as
    /// migratable: the queued ones are admitted in their turn and every one runs to its end. With
    /// `shrink` (a drain to an epoch of another layout) the device memory is given back as
    /// requests end. `reply` is responded to once no request remains.
    pub(super) fn drain(
        &mut self,
        cause: MigrationCause,
        deadline: Option<Instant>,
        shrink: bool,
        reply: Sender<()>,
    ) {
        self.draining = Some((reply, cause, deadline, shrink));
        self.released.fill(false);
        // A draining epoch no longer sizes its regions: with `shrink` it gives them back, and
        // otherwise the epoch of the same layout serving beside it sizes the regions the two share.
        self.end_bounds();
        self.drain_due(Instant::now());
    }

    /// A drain's work at every pass of the loop: every waiting request leaves as migratable, a
    /// request that arrived since the drain began included; once the deadline has passed every
    /// running request does too, but a video request whose denoising is fully scheduled, which
    /// runs to its end; and with `shrink` the device regions give back what came free.
    pub(super) fn drain_due(&mut self, now: Instant) {
        let Some(&(_, cause, deadline, shrink)) = self.draining.as_ref() else {
            return;
        };
        // A complete drain's requests continue nowhere else: each runs here to its end.
        let Some(deadline) = deadline else {
            if shrink {
                self.shrink_regions();
            }
            return;
        };

        // A queued video request leaves with no stored step, even one its admission restored
        // (SD §7.3 "Preemption").
        let queued: Vec<_> = self.waiting.iter().copied().collect();
        for id in queued {
            if let Some(request) = self.requests.get_mut(&id) {
                request.clear_denoising_progress();
            }
            self.finish(id, migratable(cause));
        }

        if now >= deadline {
            for id in self.running.clone() {
                let Some(request) = self.requests.get(&id) else {
                    continue;
                };
                if !request.runs_to_end(&self.groups) {
                    self.finish(id, migratable(cause));
                }
            }
        }

        if shrink {
            self.shrink_regions();
        }
    }

    /// Gives a drain's device memory back (SD §3.8): for each device region of this queue pair
    /// with no `Resize` held or outstanding, submits `Resize { region, units }` giving back free
    /// or evictable units that no running request may still take before it ends.
    fn shrink_regions(&mut self) {
        let ended = self.requests.is_empty();
        let running = self.running.iter().filter_map(|id| self.requests.get(id));
        let kept = self.kv.units_to_end(running, &self.groups, &self.budget);
        // Counted once a region shows something to give back.
        let mut asked: Option<Vec<u32>> = None;
        for (index, number) in self.kv.device_regions() {
            if self.resizing_region(number) {
                continue;
            }
            let available = self.kv.available(index);
            let kept = kept.get(index).copied().unwrap_or(0);
            let retiring = self.kv.retiring(index);
            let released = self.released.get(index).copied().unwrap_or(false);
            let idle = |free: u32| free == 0 && (retiring == 0 || !ended) && !released;
            let shown = available.saturating_sub(kept);
            if idle(shown) {
                continue;
            }

            let capacity = self.kv.capacity(index);
            let units_asked = asked
                .get_or_insert_with(|| self.kv.units_asked(self.requests.values(), &self.groups));
            let held = units_asked.get(index).copied().unwrap_or(0);
            let free = shown.min(capacity.saturating_sub(held.saturating_add(kept)));
            if idle(free) {
                continue;
            }
            self.submit(runtime::Request::Resize {
                region: number,
                units: capacity.saturating_sub(free),
            });
            if let Some(released) = self.released.get_mut(index) {
                *released = false;
            }
        }
    }
}

/// Region bounds, shrinking to bounds, and tail demotions (SD §2.4 `Resize`, `Bound`, `Demote`).
impl Scheduler {
    /// `Message::Demote`: asks the buffer pool for the cached blocks of region `region` (by
    /// number) past `units` (`Request::Tail`, responded in [`Scheduler::demote_tail`]).
    pub(super) fn demote(&mut self, region: u8, units: u32, reply: Sender<u32>) {
        if self.kv.region_index(region).is_none() {
            let _ = reply.send(0);
            return;
        }
        self.submit(runtime::Request::Tail { region, units });
        self.tails.push((region, reply));
    }

    /// The response to a demotion's `Tail`: offers blocks without a host copy to the host tier
    /// and waits for their stores to end before replying.
    pub(super) fn demote_tail(&mut self, region: u8, keys: &[storage::Key]) {
        let Some(at) = self.tails.iter().position(|(owed, _)| *owed == region) else {
            return;
        };
        let (_, reply) = self.tails.remove(at);
        let pages = self.kv.undemoted(keys);
        let ids: Vec<u64> = pages.iter().map(|(page, _)| page.0).collect();
        self.offload(&ids);

        // The demotion waits for the stores it started, of the keys now stored or storing.
        let storing = self.host_stores();
        let keys: HashSet<_> = pages
            .into_iter()
            .map(|(_, key)| key)
            .filter(|key| storing.contains(key))
            .collect();
        let demoted = u32::try_from(keys.len()).unwrap_or(u32::MAX);
        self.demoting.push((keys, demoted, reply));
        self.respond_to_demotions();
    }

    /// Responds to each `Message::Demote` whose stores all ended.
    pub(super) fn respond_to_demotions(&mut self) {
        if self.demoting.is_empty() {
            return;
        }
        let storing = self.host_stores();
        let (ended, owed): (Vec<_>, Vec<_>) = std::mem::take(&mut self.demoting)
            .into_iter()
            .partition(|(keys, _, _)| keys.is_disjoint(&storing));
        self.demoting = owed;
        // A requester that stopped waiting needs no reply.
        for (_, demoted, reply) in ended {
            let _ = reply.send(demoted);
        }
    }

    /// `Message::Resize`: bounds region `region` to `units` and replies with the units reached.
    pub(super) fn resize(&mut self, region: u8, units: u32, reply: Sender<u32>) {
        self.set_bound(region, units);
        self.resizing.push((region, Some(reply)));
    }

    /// `Message::Bound`: bounds region `region` to `units`, replying once the region holds no
    /// more than `units`.
    pub(super) fn bound(&mut self, region: u8, units: u32, reply: Sender<u32>) {
        self.set_bound(region, units);
        self.resizing.push((region, None));
        self.bounded.push((region, reply));
    }

    /// Bounds region `region` (by number) to `units` from here on, and asks the buffer pool for
    /// that size.
    fn set_bound(&mut self, region: u8, units: u32) {
        if let Some(index) = self.kv.region_index(region) {
            self.kv.bound(index, units);
            if let Some(released) = self.released.get_mut(index) {
                *released = false;
            }
        }
        self.submit(runtime::Request::Resize { region, units });
    }

    /// Responds to each `Message::Bound` of region `region` whose region holds no more than its
    /// bound now.
    pub(super) fn respond_to_bounds(&mut self, region: u8) {
        let Some(index) = self.kv.region_index(region) else {
            return;
        };
        let units = self.kv.capacity(index);
        let reached = self.kv.bound_of(index).is_some_and(|bound| units <= bound);
        if !reached {
            return;
        }

        let (responded, owed): (Vec<_>, Vec<_>) = std::mem::take(&mut self.bounded)
            .into_iter()
            .partition(|(owed, _)| *owed == region);
        self.bounded = owed;
        // A requester that stopped waiting needs no reply.
        for (_, reply) in responded {
            let _ = reply.send(units);
        }
    }

    /// Responds to every `Message::Bound` still owed with the units its region holds now.
    pub(super) fn end_bounds(&mut self) {
        self.kv.end_bounds();
        for (region, reply) in std::mem::take(&mut self.bounded) {
            let units = self
                .kv
                .region_index(region)
                .map_or(0, |index| self.kv.capacity(index));
            let _ = reply.send(units);
        }
    }

    /// Asks each region that holds more units than its bound to shrink to it again, once
    /// something there may leave (`Scheduler::released`).
    pub(super) fn shrink_to_bounds(&mut self) {
        for (number, index, bound) in self.kv.bounded_excess() {
            let released = self.released.get(index).copied().unwrap_or(false);
            if self.resizing_region(number) || !released {
                continue;
            }

            self.submit(runtime::Request::Resize {
                region: number,
                units: bound,
            });
            self.resizing.push((number, None));
            if let Some(released) = self.released.get_mut(index) {
                *released = false;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    //! Drains over the scheduler of `scheduler::tests::bench`, whose four regions, numbered 4 to
    //! 7, are device regions of 64, 64, 64 and 16 units.

    use std::time::{Duration, Instant};

    use crossbeam_channel::Receiver;
    use proto::request::{Event, MigrationCause, RequestId};
    use storage::runtime::{self, Completion};

    use super::super::tests::{A, Bench, OWNER_A, bench};
    use super::super::{Output, RequestStatus};

    fn scheduler() -> (Bench, Receiver<Output>) {
        let mut bench = bench(4096);
        let (output, outputs) = crossbeam_channel::unbounded();
        bench.scheduler.output = output;
        (bench, outputs)
    }

    /// The requests that left as migratable for `Drain`, in order.
    fn migrated(outputs: &Receiver<Output>) -> Vec<RequestId> {
        outputs
            .try_iter()
            .flat_map(|output| match output {
                Output::Events(events) => events,
                _ => Vec::new(),
            })
            .filter_map(|(id, event)| match event {
                Event::Migratable {
                    cause: MigrationCause::Drain,
                    denoised_steps: 0,
                    ..
                } => Some(id),
                _ => None,
            })
            .collect()
    }

    /// The requests the scheduler wrote into the submission queue.
    fn written(bench: &mut Bench) -> Vec<runtime::Request> {
        bench.scheduler.post().unwrap();
        bench
            .take()
            .into_iter()
            .map(|(_, request)| request)
            .collect()
    }

    /// A waiting request leaves at once, one that arrives during the drain at the next pass, and a
    /// running one at the deadline.
    #[test]
    fn a_drain_ends_queued_requests_at_once_and_running_ones_at_its_deadline() {
        let (mut bench, outputs) = scheduler();
        bench.attach(&[(A, OWNER_A, 3)]);
        let scheduler = &mut bench.scheduler;
        let queued = RequestId(1);
        let running = RequestId(2);
        let mut request = scheduler.requests[&queued].clone();
        request.set_id_for_test(running);
        request.set_status_for_test(RequestStatus::Running);
        request.set_queued_for_test(false);
        request.attachments_mut_for_test().clear();
        scheduler.requests.insert(running, request);
        scheduler.waiting.push_back(queued);
        scheduler.running.push(running);

        let now = Instant::now();
        let (reply, _replied) = crossbeam_channel::bounded(1);
        scheduler.drain(
            MigrationCause::Drain,
            Some(now + Duration::from_secs(60)),
            false,
            reply,
        );
        assert_eq!(migrated(&outputs), [queued]);
        assert!(scheduler.requests.contains_key(&running));

        // A request that arrives while the drain runs leaves at the next pass.
        let mut arrived = scheduler.requests[&running].clone();
        arrived.set_id_for_test(RequestId(3));
        arrived.set_status_for_test(RequestStatus::Waiting);
        arrived.set_queued_for_test(true);
        scheduler.requests.insert(arrived.id(), arrived);
        scheduler.waiting.push_back(RequestId(3));
        scheduler.drain_due(now);
        assert_eq!(migrated(&outputs), [RequestId(3)]);

        scheduler.drain_due(now + Duration::from_secs(61));
        assert_eq!(migrated(&outputs), [running]);
        assert!(scheduler.requests.is_empty());
    }

    /// A complete drain, before an epoch that processes requests otherwise, ends no request as
    /// migratable, however long it runs: the queued and the running requests stay to run here
    /// to their ends.
    #[test]
    fn a_complete_drain_keeps_every_request_it_holds() {
        let (mut bench, outputs) = scheduler();
        bench.attach(&[(A, OWNER_A, 3)]);
        let scheduler = &mut bench.scheduler;
        let queued = RequestId(1);
        let running = RequestId(2);
        let mut request = scheduler.requests[&queued].clone();
        request.set_id_for_test(running);
        request.set_status_for_test(RequestStatus::Running);
        request.set_queued_for_test(false);
        request.attachments_mut_for_test().clear();
        scheduler.requests.insert(running, request);
        scheduler.waiting.push_back(queued);
        scheduler.running.push(running);

        let (reply, replied) = crossbeam_channel::bounded(1);
        scheduler.drain(MigrationCause::Drain, None, false, reply);
        scheduler.drain_due(Instant::now() + Duration::from_secs(24 * 3600));
        assert_eq!(migrated(&outputs), Vec::<RequestId>::new());
        assert!(scheduler.requests.contains_key(&queued));
        assert!(scheduler.requests.contains_key(&running));
        assert!(
            replied.try_recv().is_err(),
            "the drain holds requests still"
        );
    }

    /// A drain to another layout gives back what is free in each device region, keeping what the
    /// live requests hold, one `Resize` per region at a time; each `Resized` is reported, and
    /// once nothing more frees no further `Resize` is asked for.
    #[test]
    fn a_shrinking_drain_gives_back_what_came_free_until_nothing_more_does() {
        let (mut bench, outputs) = scheduler();
        let scheduler = &mut bench.scheduler;
        *scheduler.kv.available_mut() = vec![10, 0, 0, 0];
        let (reply, _replied) = crossbeam_channel::bounded(1);
        scheduler.drain(MigrationCause::Drain, Some(Instant::now()), true, reply);
        scheduler.drain_due(Instant::now());

        let resize = runtime::Request::Resize {
            region: 4,
            units: 54,
        };
        let taken = {
            bench.scheduler.post().unwrap();
            bench.take()
        };
        assert_eq!(
            taken
                .iter()
                .map(|(_, request)| request.clone())
                .collect::<Vec<_>>(),
            [resize]
        );

        // Units still retiring once no request remains come free soon: the region is asked again.
        bench.scheduler.kv.retiring_mut()[1] = 3;
        bench.scheduler.drain_due(Instant::now());
        assert_eq!(
            written(&mut bench),
            [runtime::Request::Resize {
                region: 5,
                units: 64,
            }]
        );

        bench.complete(
            taken[0].0,
            &Completion::Resized {
                units: 54,
                evicted: Vec::new(),
            },
        );
        while let Some((id, owner, request, completion)) =
            bench.scheduler.next_completion().unwrap()
        {
            bench.scheduler.responded(id, owner, request, completion);
        }
        assert_eq!(bench.scheduler.kv.capacity(0), 54);
        assert!(
            outputs
                .try_iter()
                .any(|output| matches!(output, Output::Shrunk(4, 54)))
        );

        // Nothing is free or retiring in region 4 any more.
        bench.scheduler.kv.available_mut()[0] = 0;
        bench.scheduler.kv.retiring_mut()[1] = 0;
        bench.scheduler.drain_due(Instant::now());
        assert!(written(&mut bench).is_empty());
    }

    /// The buffer pool writes a `Detach`'s response before the capacity words that show what it
    /// gave back: a shrinking drain whose last request was detached is responded to only once every
    /// device region responded to a `Resize` submitted after that response (SD §3.8).
    #[test]
    fn a_shrinking_drain_responds_after_a_resize_that_follows_the_last_detach() {
        let (mut bench, _outputs) = scheduler();
        bench.attach(&[(A, OWNER_A, 3)]);
        let scheduler = &mut bench.scheduler;
        let request = scheduler.requests.get_mut(&RequestId(1)).unwrap();
        request.set_status_for_test(RequestStatus::Running);
        request.set_queued_for_test(false);
        scheduler.running.push(RequestId(1));
        *scheduler.kv.available_mut() = vec![0; 4];

        // At its deadline the running request leaves, and its owner's `Detach` is passed to
        // group A's workers; nothing is free yet.
        let (reply, replied) = crossbeam_channel::bounded(1);
        scheduler.drain(MigrationCause::Drain, Some(Instant::now()), true, reply);
        assert!(bench.scheduler.requests.is_empty());
        let detach = |after| runtime::Request::Detach {
            owner: OWNER_A,
            after,
        };
        assert_eq!(bench.stamps(), [(A, detach(Vec::new()))]);
        bench.scheduler.stamped(vec![detach(vec![(A, 1)])]);
        bench.scheduler.post().unwrap();
        let taken = bench.take();
        let [(detached, ref request)] = taken[..] else {
            panic!("the `Detach` is written");
        };
        assert_eq!(*request, detach(vec![(A, 1)]));

        // Its response arrives with words that show nothing free: every device region is asked
        // once more, and the drain waits for the responses.
        bench.complete(detached, &Completion::Done);
        assert!(bench.responses().is_empty(), "its owner is forgotten");
        bench.scheduler.drain_due(Instant::now());
        bench.scheduler.reply_at_boundary();
        assert!(replied.try_recv().is_err());
        bench.scheduler.post().unwrap();
        let resizes = bench.take();
        let regions: Vec<u8> = resizes
            .iter()
            .filter_map(|(_, request)| match request {
                runtime::Request::Resize { region, .. } => Some(*region),
                _ => None,
            })
            .collect();
        assert_eq!(regions, [4, 5, 6, 7]);

        for (id, request) in resizes {
            let runtime::Request::Resize { units, .. } = request else {
                continue;
            };
            let resized = Completion::Resized {
                units,
                evicted: Vec::new(),
            };
            bench.complete(id, &resized);
        }
        while let Some((id, owner, request, completion)) =
            bench.scheduler.next_completion().unwrap()
        {
            bench.scheduler.responded(id, owner, request, completion);
        }
        bench.scheduler.drain_due(Instant::now());
        bench.scheduler.reply_at_boundary();
        assert_eq!(replied.try_recv(), Ok(()));
    }

    /// The host store of a block a request committed as it left holds the block's device copy
    /// until it ends: a shrinking drain is responded to only once the store was responded to and every
    /// device region responded to a `Resize` submitted after it, which takes the block (SD §3.8; a
    /// sleep then finds its regions holding no unit).
    #[test]
    fn a_shrinking_drain_responds_after_the_host_stores_of_its_blocks_end() {
        let (mut bench, _outputs) = scheduler();
        *bench.scheduler.kv.available_mut() = vec![0; 4];
        let store = runtime::Request::Store {
            group: A,
            keys: vec![storage::Key([7; 32])],
            tier: runtime::Tier::Host,
        };
        bench.scheduler.submit(store.clone());
        let taken = {
            bench.scheduler.post().unwrap();
            bench.take()
        };
        let [(stored, ref request)] = taken[..] else {
            panic!("the `Store` is written");
        };
        assert_eq!(*request, store);

        // No request remains and nothing is free, but the store is outstanding: no response.
        let (reply, replied) = crossbeam_channel::bounded(1);
        bench
            .scheduler
            .drain(MigrationCause::Drain, Some(Instant::now()), true, reply);
        bench.scheduler.reply_at_boundary();
        assert!(replied.try_recv().is_err());

        // The store ends; the words read with its response may not show the block's units yet, so
        // every device region is asked once more, and the drain waits for the responses.
        bench.complete(stored, &Completion::Stored { keys: Vec::new() });
        while let Some((id, owner, request, completion)) =
            bench.scheduler.next_completion().unwrap()
        {
            bench.scheduler.responded(id, owner, request, completion);
        }
        bench.scheduler.drain_due(Instant::now());
        bench.scheduler.reply_at_boundary();
        assert!(replied.try_recv().is_err());
        bench.scheduler.post().unwrap();
        let resizes = bench.take();
        assert_eq!(resizes.len(), 4, "{resizes:?}");
        for (id, request) in resizes {
            let runtime::Request::Resize { units, .. } = request else {
                panic!("a `Resize` is written: {request:?}");
            };
            let resized = Completion::Resized {
                units,
                evicted: Vec::new(),
            };
            bench.complete(id, &resized);
        }
        while let Some((id, owner, request, completion)) =
            bench.scheduler.next_completion().unwrap()
        {
            bench.scheduler.responded(id, owner, request, completion);
        }
        bench.scheduler.drain_due(Instant::now());
        bench.scheduler.reply_at_boundary();
        assert_eq!(replied.try_recv(), Ok(()));
    }
}
