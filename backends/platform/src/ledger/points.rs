//! Stream interning and live/observed/retiring point tracking for [`super::DeviceLedger`].

use std::collections::VecDeque;

use super::{FastMap, FastSet};

/// Tracks the bidirectional mapping between process stream handles and `DeviceModel` stream ids,
/// together with live traced points, observed point ids, and per-stream queues of overwritten
/// points waiting to be swept by a later observation.
///
/// Invariant: `stream_handles.len() == retiring_by_stream.len()`, with index `0` reserved for
/// [`super::UNTRACKED_STREAM`].
pub(super) struct StreamPoints {
    streams: FastMap<usize, usize>,
    /// Reverse lookup `model_stream_id -> stream_handle` (`[0]` reserved for `UNTRACKED_STREAM`).
    stream_handles: Vec<usize>,
    /// Live process point id -> `(model_point_id, model_stream_id)`.
    points: FastMap<u64, (usize, usize)>,
    /// Process point ids that have already been observed at least once and can be forgotten
    /// immediately if overwritten by a reused event.
    observed_points: FastSet<u64>,
    /// Overwritten-but-unobserved point ids per model stream, ordered by ascending `model_point`.
    /// Swept whenever a later observation on the same stream passes them.
    retiring_by_stream: Vec<VecDeque<(u64, usize)>>,
}

impl StreamPoints {
    pub(super) fn new() -> Self {
        Self {
            streams: FastMap::default(),
            stream_handles: vec![0],
            points: FastMap::default(),
            observed_points: FastSet::default(),
            retiring_by_stream: vec![VecDeque::new()],
        }
    }

    pub(super) fn stream_count(&self) -> usize {
        self.streams.len()
    }

    pub(super) fn get_stream(&self, handle: usize) -> Option<usize> {
        self.streams.get(&handle).copied()
    }

    pub(super) fn insert_stream(&mut self, handle: usize, id: usize) {
        self.streams.insert(handle, id);
        self.stream_handles.push(handle);
        self.retiring_by_stream.push(VecDeque::new());
    }

    pub(super) fn stream_handle(&self, id: usize) -> Option<usize> {
        self.stream_handles.get(id).copied()
    }

    /// Associates process `point` with `(model_point, stream)`, returning any overwritten previous
    /// `model_point` that the caller should forget in `DeviceModel`.
    pub(super) fn record(
        &mut self,
        point: u64,
        model_point: usize,
        stream: usize,
    ) -> Option<usize> {
        let previous = self
            .points
            .insert(point, (model_point, stream))
            .map(|(prev, _)| prev);
        if previous.is_some() {
            self.observed_points.remove(&point);
        }
        previous
    }

    pub(super) fn get_point(&self, point: u64) -> Option<(usize, usize)> {
        self.points.get(&point).copied()
    }

    /// Marks `point` as observed and sweeps any earlier overwritten points on `stream` whose
    /// `model_point <= model_point`, invoking `on_forget` with each swept model point id.
    pub(super) fn mark_observed_and_sweep(
        &mut self,
        point: u64,
        model_point: usize,
        stream: usize,
        mut on_forget: impl FnMut(usize),
    ) {
        self.observed_points.insert(point);

        // Any earlier overwritten point on `stream` has strictly smaller `model_point` (and thus
        // earlier stream position and <= cover across all streams), so this observation covers it.
        if let Some(queue) = self.retiring_by_stream.get_mut(stream) {
            while let Some(&(old_id, old_mp)) = queue.front() {
                if old_mp > model_point {
                    break;
                }
                queue.pop_front();
                if self.points.get(&old_id).copied() == Some((old_mp, stream)) {
                    self.points.remove(&old_id);
                    self.observed_points.remove(&old_id);
                    on_forget(old_mp);
                }
            }
        }
    }

    /// Removes `point` unconditionally, returning its `model_point` id if live.
    pub(super) fn forget(&mut self, point: u64) -> Option<usize> {
        self.observed_points.remove(&point);
        self.points
            .remove(&point)
            .map(|(model_point, _)| model_point)
    }

    /// Retires `point` when a reused event overwrites it: returns `Some(model_point)` immediately
    /// if already observed, or queues it on its stream's retirement queue otherwise.
    pub(super) fn retire(&mut self, point: u64) -> Option<usize> {
        if self.observed_points.remove(&point) {
            return self
                .points
                .remove(&point)
                .map(|(model_point, _)| model_point);
        }
        if let Some(&(model_point, stream)) = self.points.get(&point)
            && let Some(queue) = self.retiring_by_stream.get_mut(stream)
        {
            queue.push_back((point, model_point));
        }
        None
    }

    pub(super) fn find_point_by_model(&self, model_id: usize) -> Option<u64> {
        self.points
            .iter()
            .find(|&(_, &(model, _))| model == model_id)
            .map(|(&point, _)| point)
    }
}
