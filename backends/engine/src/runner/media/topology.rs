//! Multi-rank media partitioning, unit placement, dealt-round scheduling, and inter-rank buffer
//! transfers.

use std::collections::BTreeMap;
use std::sync::Arc;

use platform::Stream;

use super::captures::bytes;
use super::slots::{Held, Progress};
use crate::batch::MediaRow;
use crate::error::{Error, Result};
use crate::package::PackageModel;
use crate::process::topology::ranks::{Partitioning, Placement};
use crate::runner::graphs::Graphs;

/// A buffer's move between two ranks of the group before a call that reads it.
#[derive(Debug, PartialEq, Eq)]
pub(super) enum Move {
    Send { buffer: String, to: usize },
    Receive { buffer: String, from: usize },
}

/// Multi-rank placement, partitioning, and communicator ownership for a [`super::MediaRunner`].
pub(super) struct RankTopology {
    partitionings: BTreeMap<String, Partitioning>,
    /// The communicator of the rank's worker group (`None` for a group of one rank).
    group: Option<Arc<ops::Group>>,
    position: usize,
    placements: BTreeMap<String, Placement>,
    /// Whether a block deals units over more than one rank: a request's plan is read for its
    /// calls' units only then.
    deals: bool,
}

impl RankTopology {
    pub(super) fn new(
        partitionings: BTreeMap<String, Partitioning>,
        group: Option<Arc<ops::Group>>,
        position: usize,
        placements: BTreeMap<String, Placement>,
    ) -> Self {
        let deals = placements.values().any(
            |placement| matches!(placement, Placement::Dealt { ranks, .. } if ranks.len() > 1),
        );
        Self {
            partitionings,
            group,
            position,
            placements,
            deals,
        }
    }

    pub(super) const fn position(&self) -> usize {
        self.position
    }

    pub(super) const fn deals(&self) -> bool {
        self.deals
    }

    pub(super) const fn has_group(&self) -> bool {
        self.group.is_some()
    }

    pub(super) fn has_placement(&self, function: &str) -> bool {
        self.placements.contains_key(function)
    }

    /// Binds `function`'s partition: its block's groups along its axes, and the model host the
    /// axes' order; a function of a block of units runs whole on its rank.
    pub(super) fn partition(
        &self,
        graphs: &Graphs,
        model: &PackageModel,
        function: &str,
    ) -> Result<()> {
        bind_partition(&self.partitionings, graphs, model, function)
    }

    /// The positions of the ranks that compute a call of `function` that states `unit`: every
    /// rank of a model-parallel block, and for a block of units, the rank the call's unit is
    /// dealt to or the block's first rank. None for a function no block of the group computes.
    pub(super) fn computing(&self, function: &str, unit: Option<u32>) -> Vec<usize> {
        self.placements
            .get(function)
            .map(|placement| placement.computing(unit))
            .unwrap_or_default()
    }

    /// Whether `function` executes as a model-parallel `Placement::Every` block including this
    /// rank.
    pub(super) fn is_every_member(&self, function: &str) -> bool {
        matches!(
            self.placements.get(function),
            Some(Placement::Every(ranks)) if ranks.contains(&self.position)
        )
    }

    /// Every `Placement::Every` function including this rank that also satisfies `predicate`.
    pub(super) fn every_functions(&self, predicate: impl Fn(&str) -> bool) -> Vec<String> {
        self.placements
            .iter()
            .filter_map(|(function, placement)| match placement {
                Placement::Every(ranks)
                    if ranks.contains(&self.position) && predicate(function) =>
                {
                    Some(function.clone())
                }
                _ => None,
            })
            .collect()
    }

    /// When `row`'s call of `function` is the first call of a round of a dealt block's units,
    /// returns the `(call_index, function)` pairs of this rank's own unit in plan order so it
    /// can compute them ahead of their turn.
    pub(super) fn round_calls(
        &self,
        function: &str,
        row: &MediaRow,
        progress: &Progress,
    ) -> Vec<(u32, String)> {
        let Some(placement) = self.placements.get(function) else {
            return Vec::new();
        };
        let index = row.call as usize;
        let Some(unit) = progress.units.get(index).copied().flatten() else {
            return Vec::new();
        };
        let Some(own) = placement.ahead(unit, self.position) else {
            return Vec::new();
        };
        // The calls of the block's units in the request's plan, by index and unit.
        let block_calls: Vec<(usize, u32)> = progress
            .units
            .iter()
            .zip(&progress.functions)
            .enumerate()
            .filter_map(|(at, (unit, named))| {
                let same = self
                    .placements
                    .get(named)
                    .is_some_and(|other| other.same_block(placement));
                unit.filter(|_| same).map(|unit| (at, unit))
            })
            .collect();
        // Only the unit's first call begins its round.
        if block_calls
            .iter()
            .any(|&(at, named)| at < index && named == unit)
        {
            return Vec::new();
        }
        block_calls
            .iter()
            .filter(|&&(at, named)| named == own && at >= index)
            .filter_map(|&(at, _)| {
                let call = u32::try_from(at).ok()?;
                Some((call, progress.functions[at].clone()))
            })
            .collect()
    }

    /// Plans inter-rank sends/receives for every buffer `function` reads that another rank wrote
    /// since it was last delivered, updating `progress.delivered`.
    pub(super) fn plan_moves(
        &self,
        function: &str,
        row: &MediaRow,
        progress: &mut Progress,
        computing: &[usize],
    ) -> Result<Vec<Move>> {
        let position = self.position;
        let mut moves = Vec::new();
        for buffer in &progress.buffers {
            if !buffer.readers.iter().any(|reader| reader == function)
                || progress.delivered.contains(&buffer.name)
            {
                continue;
            }
            let Some(writing) = progress.written.get(&buffer.name) else {
                continue;
            };
            let receivers: Vec<usize> = computing
                .iter()
                .copied()
                .filter(|rank| !writing.contains(rank))
                .collect();
            let (Some(&source), false) = (writing.first(), receivers.is_empty()) else {
                continue;
            };
            if position == source {
                moves.extend(receivers.iter().map(|&to| Move::Send {
                    buffer: buffer.name.clone(),
                    to,
                }));
            } else if receivers.contains(&position) {
                // A call computed ahead of its turn read the buffer before it arrives.
                if progress.ahead.contains(&row.call) {
                    return Err(Error::Invariant(format!(
                        "call {} of `{function}` of request {} was computed ahead of its turn, \
                         and it reads buffer `{}`, which another rank wrote since",
                        row.call, row.request.0, buffer.name
                    )));
                }
                moves.push(Move::Receive {
                    buffer: buffer.name.clone(),
                    from: source,
                });
            }
        }
        let moved: Vec<String> = progress
            .buffers
            .iter()
            .filter(|buffer| {
                buffer.readers.iter().any(|reader| reader == function)
                    && progress.written.contains_key(&buffer.name)
            })
            .map(|buffer| buffer.name.clone())
            .collect();
        progress.delivered.extend(moved);
        Ok(moves)
    }

    /// Executes planned inter-rank buffer moves over the group's communicator on `stream`.
    pub(super) fn exchange_buffers(
        &self,
        moves: &[Move],
        held: &Held,
        stream: Option<&Stream>,
    ) -> Result<()> {
        let (Some(group), Some(stream)) = (&self.group, stream) else {
            return Ok(());
        };
        let communicator = group.communicator();
        for planned in moves {
            let (name, peer, sends) = match planned {
                Move::Send { buffer, to } => (buffer, *to, true),
                Move::Receive { buffer, from } => (buffer, *from, false),
            };
            let buffer = held.buffer(name).ok_or_else(|| {
                Error::Invalid(format!(
                    "buffer `{name}` moves to or from a rank that does not hold it"
                ))
            })?;
            let size = bytes(buffer) as usize;
            // The buffer's bytes, as its lease lends them.
            let span = super::super::span(buffer, size as u64)?;
            let peer = i32::try_from(peer)
                .map_err(|_| Error::Invariant(format!("rank {peer} past what NCCL addresses")))?;
            match sends {
                true => communicator.send(stream, &span, size, platform::DataType::Uint8, peer),
                false => communicator.recv(stream, &span, size, platform::DataType::Uint8, peer),
            }
            .map_err(|error| Error::Invalid(format!("moving buffer `{name}`: {error}")))?;
        }
        Ok(())
    }
}

/// Shared axis-binding helper used by both live [`RankTopology`] and load-time [`super::plan`].
pub(super) fn bind_partition(
    partitionings: &BTreeMap<String, Partitioning>,
    graphs: &Graphs,
    model: &PackageModel,
    function: &str,
) -> Result<()> {
    match partitionings.get(function) {
        Some(partitioning) => {
            graphs
                .set_axes(partitioning.members.clone())
                .map_err(|error| Error::Invariant(format!("binding {function}'s axes: {error}")))?;
            model.partition(Some(partitioning.axes.clone()));
        }
        None => model.partition(None),
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

    use hlse::model::Workspace;
    use hlse::tensor::DType;
    use proto::request::RequestId;

    use super::*;

    fn row(call: u32) -> MediaRow {
        MediaRow {
            request: RequestId(42),
            slot: 1,
            conditioning: Vec::new(),
            media: Vec::new(),
            step: 0,
            steps: 1,
            seed: 0,
            width: 0,
            height: 0,
            frames: 0,
            rounds: 0,
            unit: 0,
            rank: None,
            results: Vec::new(),
            reads: 0,
            record: None,
            call,
            calls: 2,
        }
    }

    fn progress_for_buffer(name: &str, writer_ranks: Vec<usize>) -> Progress {
        let mut written = HashMap::new();
        written.insert(name.to_owned(), writer_ranks);
        Progress {
            request: RequestId(42),
            units: Vec::new(),
            functions: Vec::new(),
            buffers: vec![Workspace {
                name: name.to_owned(),
                dtype: DType::F32,
                extents: vec![4],
                decoding: None,
                writers: vec!["denoise".to_owned()],
                readers: vec!["decode".to_owned()],
            }],
            written,
            delivered: HashSet::new(),
            ahead: BTreeSet::new(),
        }
    }

    #[test]
    fn plan_moves_emits_send_recv_and_dedups_delivered_buffers() {
        let sender = RankTopology::new(BTreeMap::new(), None, 0, BTreeMap::new());
        let receiver = RankTopology::new(BTreeMap::new(), None, 2, BTreeMap::new());
        let call = row(1);

        let mut sender_progress = progress_for_buffer("latents", vec![0]);
        let sends = sender
            .plan_moves("decode", &call, &mut sender_progress, &[1, 2])
            .unwrap();
        assert_eq!(
            sends,
            vec![
                Move::Send {
                    buffer: "latents".to_owned(),
                    to: 1,
                },
                Move::Send {
                    buffer: "latents".to_owned(),
                    to: 2,
                },
            ]
        );
        // Once delivered, a subsequent reader does not re-transfer the same write.
        assert!(
            sender
                .plan_moves("decode", &call, &mut sender_progress, &[1, 2])
                .unwrap()
                .is_empty()
        );

        let mut receiver_progress = progress_for_buffer("latents", vec![0]);
        let recvs = receiver
            .plan_moves("decode", &call, &mut receiver_progress, &[1, 2])
            .unwrap();
        assert_eq!(
            recvs,
            vec![Move::Receive {
                buffer: "latents".to_owned(),
                from: 0,
            }]
        );
    }

    #[test]
    fn plan_moves_refuses_ahead_of_turn_call_reading_remote_write() {
        let receiver = RankTopology::new(BTreeMap::new(), None, 2, BTreeMap::new());
        let call = row(1);
        let mut progress = progress_for_buffer("latents", vec![0]);
        progress.ahead.insert(call.call);

        let err = receiver
            .plan_moves("decode", &call, &mut progress, &[2])
            .unwrap_err();
        assert!(matches!(err, Error::Invariant(_)), "{err}");
    }
}
