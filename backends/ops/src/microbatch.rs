//! Microbatches: one step computed as parts, a forward a part, interleaved so that one part's
//! collectives run while another part computes.
//!
//! A forward partitioned across ranks spends part of its step in collectives: an expert layer's
//! dispatch and combine, a tensor split's sums. Cut into parts of its rows, the step can hide a
//! part's collective behind another part's computation. [`interleave`] computes the parts' forwards
//! one after another on the host, and under a capture orders their device work as one graph of
//! two chains:
//!
//! - **computation**: the stretches of each part between the first launches of its collective
//!   units run one at a time, part after part: stretch `i` of part 0, stretch `i` of part 1, …,
//!   then stretch `i + 1` of part 0. Two parts' kernels never run at once, so a library's scratch
//!   that every launch of one shape shares (cuBLASLt's workspace, an attention kernel's arrival
//!   counters) is never written by two of them together.
//! - **collectives**: the parts' collective units run one at a time in the same rotation, unit
//!   `i` of each part before unit `i + 1` of any. A unit is one collective, or an expert dispatch
//!   with everything up to its combine: the dispatch lends the part the transport's regions, which
//!   its experts read and the combine returns, so no other part's exchange may write them until
//!   the combine ran.
//!
//! A part's own launches stay in its order, and the two chains overlap: while one part's
//! collective unit runs, the next stretch of computation in the rotation (another part's) runs
//! beside it. Every rank of a group cuts the step alike and so orders the same collectives alike,
//! which is what lets each collective meet its peers' same collective.
//!
//! The order is built with the capture's own nodes ([`platform::fence`]): each stretch and each
//! unit begins at a gate and ends at a release, and each gate follows the release of the slot
//! before it in its chain. A slot of a later part is captured after a slot of an earlier part that
//! the chain puts after it, so such an edge is added when its earlier end is captured
//! ([`platform::CaptureNode::precede`]). The parts' work begins at one point and the step goes on
//! after the ends of every part ([`platform::resume`]).
//!
//! Outside a capture (a meta or planning context, an eager forward), the parts run one after
//! another as they are issued: a launching stream's order is the host's, and every rank issues the
//! same order. The allocator keeps the parts' blocks apart under every context, so a forward
//! receives the same addresses and reaches the same peak whichever way it is computed
//! ([`crate::Allocator`]).

use std::collections::HashMap;

use platform::{CaptureNode, CaptureStatus, Stream};

use crate::context;
use crate::{Error, Result};

/// What a collective launch is to the order of a cut step's parts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Collective {
    /// A collective unit of its own: a sum, a gather, an exchange of blocks, a broadcast, a
    /// collective kernel.
    Single,
    /// An expert dispatch, which holds the transport's regions for its part until its combine.
    Dispatch,
    /// The combine that ends a dispatch's hold.
    Combine,
}

/// Computes `parts` parts of a step, `part(index)` for each in order, and returns their results
/// in order: interleaved under a capture, one after another otherwise (module documentation).
///
/// Each part computes under the thread's context; its collectives are ordered among the parts'.
/// Every part must issue the same collectives in the same order: the units of a part are paired
/// with the units of the others by their place.
///
/// # Errors
///
/// [`Error::NoContext`]; [`Error::Unsupported`] inside another cut step; [`Error::Collective`]
/// for parts whose collectives differ, a combine with no dispatch before it, a dispatch inside a
/// dispatch's hold or a part that ends inside one; what a part fails with; the driver's refusal
/// of a capture's order.
pub fn interleave<T, E: From<Error>>(
    parts: usize,
    mut part: impl FnMut(usize) -> std::result::Result<T, E>,
) -> std::result::Result<Vec<T>, E> {
    let context = context::current("a cut step")?;
    if parts == 0 {
        return Ok(Vec::new());
    }
    if parts == 1 {
        return Ok(vec![part(0)?]);
    }

    // Only a stream being captured is ordered by the capture's nodes.
    let stream = match context.stream() {
        Some(stream) if stream.capture_status().map_err(Error::from)? == CaptureStatus::Active => {
            Some(stream.clone())
        }
        _ => None,
    };
    {
        let mut order = context.order();
        if order.is_some() {
            return Err(E::from(Error::Unsupported {
                operation: "a cut step",
                reason: "a part of a cut step is cut again".to_owned(),
            }));
        }
        *order = Some(Order::new(parts, stream.as_ref())?);
    }

    struct Cleanup<'a> {
        context: &'a context::Context,
    }
    impl Drop for Cleanup<'_> {
        fn drop(&mut self) {
            self.context.allocator().end_parts();
            *self.context.order() = None;
        }
    }

    let allocator = context.allocator();
    allocator.begin_parts(parts);
    let _cleanup = Cleanup { context: &context };
    let mut outputs = Vec::with_capacity(parts);
    for index in 0..parts {
        allocator.enter_part(index);
        with_order(|order| order.begin(index))?;

        outputs.push(part(index)?);
        with_order(Order::end)?;
    }
    with_order(Order::finish)?;
    Ok(outputs)
}

/// Runs `launch`, a collective, as the `collective` unit of the part being computed when a cut
/// step's parts compute (module documentation), and as it is otherwise.
pub(crate) fn ordered<T>(collective: Collective, launch: impl FnOnce() -> Result<T>) -> Result<T> {
    let active = context::installed().is_some_and(|context| context.order().is_some());
    if !active {
        return launch();
    }

    with_order(|order| order.before(collective))?;
    let launched = launch()?;
    with_order(|order| order.after(collective))?;
    Ok(launched)
}

/// Refuses `collective`, one started beside the stream, inside a cut step's parts: the group's
/// side stream orders its collectives as they are issued, which the parts' rotation does not.
pub(crate) fn refuse_started(collective: &'static str) -> Result<()> {
    let active = context::installed().is_some_and(|context| context.order().is_some());
    if !active {
        return Ok(());
    }

    Err(Error::Collective {
        collective,
        problem: "a collective started beside the stream inside a cut step's part".to_owned(),
    })
}

/// Runs `step` on the order of the context installed on the thread, holding its order lock alone.
fn with_order<T>(step: impl FnOnce(&mut Order) -> Result<T>) -> Result<T> {
    let context = context::current("a cut step")?;
    let mut slot = context.order();
    let order = slot.as_mut().ok_or_else(|| Error::Collective {
        collective: "interleave",
        problem: "no cut step's parts are being computed".to_owned(),
    })?;
    step(order)
}

/// The order of a cut step's parts while they compute (module documentation).
pub(crate) struct Order {
    /// The parts of the step.
    parts: usize,
    /// The part whose forward is being computed.
    current: usize,
    /// The stream the step is being captured on, and the point every part's work follows;
    /// `None` when the step is not being captured.
    capture: Option<(Stream, CaptureNode)>,
    /// Each part's collective units so far, and whether a dispatch of it holds the transport.
    lanes: Vec<Lane>,
    /// The stretches of computation, slot `(stretch, part)` at `stretch * parts + part`.
    computation: Chain,
    /// The collective units, slot `(unit, part)` at `unit * parts + part`.
    collectives: Chain,
    /// The end of each part's work that has ended.
    ends: Vec<CaptureNode>,
}

/// A part's progress through its collectives.
#[derive(Clone, Copy, Debug, Default)]
struct Lane {
    /// The collective units the part began.
    units: usize,
    /// Whether the part's last unit is a dispatch whose combine has not run.
    holding: bool,
}

/// One chain of the order: the gate and the release of each of its slots captured so far, by
/// position.
#[derive(Debug, Default)]
struct Chain {
    gates: HashMap<usize, CaptureNode>,
    releases: HashMap<usize, CaptureNode>,
}

impl Chain {
    /// Begins slot `position` on `stream`: its gate follows what the stream captured and the
    /// release of the slot before it, when that slot was captured.
    fn enter(&mut self, position: usize, stream: &Stream) -> Result<()> {
        let before: Vec<CaptureNode> = position
            .checked_sub(1)
            .and_then(|earlier| self.releases.get(&earlier))
            .copied()
            .into_iter()
            .collect();

        let gate = platform::fence(stream, &before)?;
        self.gates.insert(position, gate);
        Ok(())
    }

    /// Ends slot `position` on `stream`: its release follows what the stream captured, and
    /// precedes the gate of the slot after it when that slot was captured first. Returns the
    /// release.
    fn leave(&mut self, position: usize, stream: &Stream) -> Result<CaptureNode> {
        let release = platform::fence(stream, &[])?;
        if let Some(next) = self.gates.get(&(position + 1)) {
            release.precede(next)?;
        }

        self.releases.insert(position, release);
        Ok(release)
    }
}

impl Order {
    /// The order of `parts` parts of a step captured on `stream`, or of one not captured.
    fn new(parts: usize, stream: Option<&Stream>) -> Result<Self> {
        let capture = match stream {
            Some(stream) => Some((stream.clone(), platform::fence(stream, &[])?)),
            None => None,
        };

        Ok(Self {
            parts,
            current: 0,
            capture,
            lanes: vec![Lane::default(); parts],
            computation: Chain::default(),
            collectives: Chain::default(),
            ends: Vec::new(),
        })
    }

    /// The position of slot `index` of the part being computed in a chain.
    const fn position(&self, index: usize) -> usize {
        index * self.parts + self.current
    }

    /// Begins part `part`: its work follows the step's fork, in its first stretch.
    fn begin(&mut self, part: usize) -> Result<()> {
        self.current = part;
        if let Some((stream, fork)) = &self.capture {
            platform::resume(stream, &[*fork])?;
            self.computation.enter(self.position(0), stream)?;
        }
        Ok(())
    }

    /// Before a launch of `collective` by the part being computed.
    fn before(&mut self, collective: Collective) -> Result<()> {
        let lane = self.lanes[self.current];
        match (lane.holding, collective) {
            (true, Collective::Dispatch) => Err(self.misuse("a dispatch inside a dispatch's hold")),
            (false, Collective::Combine) => {
                Err(self.misuse("a combine with no dispatch before it"))
            }

            // A collective inside a hold runs in the hold's unit, after the dispatch.
            (true, _) => Ok(()),

            // A collective that begins a unit ends the part's stretch, and waits for the unit
            // before it in the rotation.
            (false, _) => match &self.capture {
                Some((stream, _)) => {
                    let position = self.position(lane.units);
                    self.computation.leave(position, stream)?;
                    self.collectives.enter(position, stream)
                }
                None => Ok(()),
            },
        }
    }

    /// After a launch of `collective` by the part being computed.
    fn after(&mut self, collective: Collective) -> Result<()> {
        let lane = self.lanes[self.current];
        let unit = self.position(lane.units);

        match (lane.holding, collective) {
            // The combine ends the hold's unit, whose dispatch began it.
            (true, Collective::Combine) => {
                self.lanes[self.current].holding = false;
                let hold = self.position(lane.units - 1);
                if let Some((stream, _)) = &self.capture {
                    self.collectives.leave(hold, stream)?;
                }
                Ok(())
            }
            (true, _) => Ok(()),

            // A unit's first launch begins the part's next stretch; a collective of its own also
            // ends its unit.
            (false, _) => {
                if let Some((stream, _)) = &self.capture
                    && collective == Collective::Single
                {
                    self.collectives.leave(unit, stream)?;
                }

                let lane = &mut self.lanes[self.current];
                lane.units += 1;
                lane.holding = collective == Collective::Dispatch;
                let units = lane.units;
                let stretch = self.position(units);
                if let Some((stream, _)) = &self.capture {
                    self.computation.enter(stretch, stream)?;
                }
                Ok(())
            }
        }
    }

    /// Ends the part being computed: its last stretch.
    fn end(&mut self) -> Result<()> {
        let lane = self.lanes[self.current];
        if lane.holding {
            return Err(self.misuse("a part ends inside a dispatch's hold"));
        }

        if let Some((stream, _)) = &self.capture {
            let end = self.computation.leave(self.position(lane.units), stream)?;
            self.ends.push(end);
        }
        Ok(())
    }

    /// Ends the parts: refuses parts whose collectives differ, and resumes the step's stream
    /// after the end of every part.
    fn finish(&mut self) -> Result<()> {
        let units = self.lanes[0].units;
        if self.lanes.iter().any(|lane| lane.units != units) {
            let counts: Vec<usize> = self.lanes.iter().map(|lane| lane.units).collect();
            return Err(self.misuse(&format!(
                "the parts of a cut step issue different collectives: {counts:?} units"
            )));
        }

        if let Some((stream, _)) = &self.capture {
            platform::resume(stream, &self.ends)?;
        }
        Ok(())
    }

    /// The refusal of a cut step's collective `problem`.
    fn misuse(&self, problem: &str) -> Error {
        Error::Collective {
            collective: "interleave",
            problem: format!("part {} of {}: {problem}", self.current, self.parts),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::interleave;
    use crate::{Context, Result};

    #[test]
    fn interleave_zero_parts_returns_empty_and_panic_cleans_up_order() {
        let context = Context::meta(None);
        let _guard = context.enter();

        let empty: Vec<usize> = interleave(0, |_| -> Result<usize> {
            panic!("part callback must not run for 0 parts");
        })
        .unwrap();
        assert!(empty.is_empty());

        let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = interleave(2, |idx| -> Result<usize> {
                if idx == 1 {
                    panic!("simulated part failure");
                }
                Ok(idx)
            });
        }));
        assert!(panicked.is_err());

        // Order and allocator parts must be cleaned up on unwind so subsequent interleave works.
        let recovered: Vec<usize> = interleave(2, |idx| -> Result<usize> { Ok(idx + 10) }).unwrap();
        assert_eq!(recovered, [10, 11]);
    }
}
