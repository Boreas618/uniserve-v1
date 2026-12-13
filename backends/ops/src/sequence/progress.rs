//! The requests' progress on the device (`hlse::progress`): the operator a step begins with,
//! which prepares the step's inputs from the progress, and the two the base calls after the step's
//! forward, which advance the progress by what the step's function stated.
//!
//! What a request has computed and what it continues from lives on the device, one row of each
//! table a request slot: its length, and the tokens its next step holds (the token it continues
//! from, then the tokens a function proposed after it) with each one's parent and the first one's
//! rotary position. Every step begins with `prepare_inputs`, which computes from that progress and
//! from what the host stages (each row's slot, tokens and extent, a prompt row's tokens and
//! positions, each row's random stream) the step's token ids, parents, rotary positions, cache
//! slots, draws and lengths. After the forward, `commit` applies the step's commit flags and
//! proposal to the progress, the ids before each slot's next token included for a model whose
//! layers read them, and `compact_entries` moves the cache entries of a tree's standing path that
//! `commit` compacted to a prefix of its row. The progress is the worker's: `ops` names it,
//! allocates nothing and keeps nothing.

use crate::kernel::{Argument, Listed, Written, elements};
use crate::{Extents, Op, Operand, Span};

/// A tensor a call reads, or writes where its field is `#[written]`, when the caller lends one:
/// it crosses as the tensor, or as the integer 0 that names no handle, which the package's
/// declaration of the operator reads back as no tensor (`hlse::kernel::Arg::bound`,
/// `hlse::kernel::Arg::bound_mut`).
#[derive(Clone, Debug, Default)]
pub struct OptionalOperand(pub Option<Operand>);

impl Written for OptionalOperand {
    fn written<'a>(&'a mut self, out: &mut Vec<&'a mut Operand>) {
        self.0.written(out);
    }
}

impl Listed for OptionalOperand {
    fn list<'a>(&'a self, written: bool, into: &mut Vec<Argument<'a>>) {
        into.push(match (&self.0, written) {
            (Some(operand), true) => Argument::Write(operand),
            (Some(operand), false) => Argument::Read(operand),
            (None, _) => Argument::Integer(0),
        });
    }
}

/// Host arguments of `prepare_inputs`, sharing the single authoritative field list and wire order
/// of [`hlse::progress::PrepareFields`].
pub type PrepareArgs = hlse::progress::PrepareFields<Operand, Operand, u64>;

impl crate::Args for PrepareArgs {
    fn written(&mut self) -> Vec<&mut Operand> {
        let mut written = Vec::new();
        self.visit_written_mut(&mut written, |out, operand| operand.written(out));
        written
    }

    fn list(&self) -> Option<Vec<Argument<'_>>> {
        let mut listed = Vec::new();
        self.visit(
            &mut listed,
            |out, operand| operand.list(false, out),
            |out, operand| operand.list(true, out),
            |out, scalar| scalar.list(false, out),
        );
        Some(listed)
    }
}

/// Prepare a step's inputs from the requests' progress.
pub struct PrepareInputs;

impl Op for PrepareInputs {
    const NAME: &'static str = hlse::abi::OP_PREPARE_INPUTS;

    type Args<'a> = PrepareArgs;
}

/// Host arguments of `commit`, sharing the single authoritative field list and wire order of
/// [`hlse::progress::CommitFields`].
pub type CommitArgs =
    hlse::progress::CommitFields<Operand, OptionalOperand, Operand, OptionalOperand, u64>;

impl crate::Args for CommitArgs {
    fn written(&mut self) -> Vec<&mut Operand> {
        let mut written = Vec::new();
        self.visit_written_mut(
            &mut written,
            |out, operand| operand.written(out),
            |out, lent| lent.written(out),
        );
        written
    }

    fn list(&self) -> Option<Vec<Argument<'_>>> {
        let mut listed = Vec::new();
        self.visit(
            &mut listed,
            |out, operand| operand.list(false, out),
            |out, lent| lent.list(false, out),
            |out, operand| operand.list(true, out),
            |out, lent| lent.list(true, out),
            |out, scalar| scalar.list(false, out),
        );
        Some(listed)
    }
}

/// Apply a step's commit flags and proposal to the requests' progress.
pub struct Commit;

impl Op for Commit {
    const NAME: &'static str = hlse::abi::OP_COMMIT;

    type Args<'a> = CommitArgs;
}

/// Host arguments of `compact_entries`, sharing the single authoritative field list and wire
/// order of [`hlse::progress::CompactEntriesFields`].
///
/// A call writes, of each view, at most the entries of the slots its moves write: the entry of
/// slot `slots[v][into[t]]` for each step token `t` whose move writes one ([`Extents`]).
pub type CompactEntriesArgs = hlse::progress::CompactEntriesFields<Operand, Operand>;

impl crate::Args for CompactEntriesArgs {
    fn written(&mut self) -> Vec<&mut Operand> {
        let mut written = Vec::new();
        self.visit_written_mut(&mut written, |out, operand| operand.written(out));
        written
    }

    fn list(&self) -> Option<Vec<Argument<'_>>> {
        let mut listed = Vec::new();
        self.visit(
            &mut listed,
            |out, views| views.list(true, out),
            |out, slots| slots.list(false, out),
            |out, operand| operand.list(false, out),
        );
        Some(listed)
    }

    fn extents(&self) -> Option<&dyn Extents> {
        Some(self)
    }
}

impl Extents for CompactEntriesArgs {
    /// One entry of each view a token of the step: no more than its tokens' entries.
    fn bounds(&self) -> Vec<u64> {
        let tokens = self.into.numel();
        self.views
            .iter()
            .map(|view| match (view.dims(), crate::abi::bytes(view.dtype)) {
                (&[units, page, entry], Some(width)) => {
                    let slots = (units as u64).saturating_mul(page as u64);
                    tokens
                        .min(slots)
                        .saturating_mul(entry as u64)
                        .saturating_mul(width)
                }
                _ => crate::comparison::whole_bytes(view).unwrap_or(0),
            })
            .collect()
    }

    /// The entries of each view the kernel may write: for every step token `t` whose target
    /// `into[t]` names a token of the step, the entry of the slot `slots[v][into[t]]` names, when
    /// it names one inside the view (`hlse::progress::CompactCache`). A token whose row moves
    /// nothing is counted all the same: its entry is compared unchanged on both sides.
    fn spans(
        &self,
        read: &mut dyn FnMut(&Operand) -> crate::Result<Vec<u8>>,
    ) -> crate::Result<Vec<Vec<Span>>> {
        let into: Vec<i32> = elements::<4>(&read(&self.into)?)
            .map(i32::from_ne_bytes)
            .collect();
        let tokens = into.len();
        let targets: Vec<usize> = into
            .into_iter()
            .filter_map(|target| usize::try_from(target).ok())
            .filter(|&target| target < tokens)
            .collect();

        if self.views.len() != self.slots.len() {
            return Err(crate::Error::Shape(format!(
                "compact_entries expects one slots column per view ({} views, {} slots)",
                self.views.len(),
                self.slots.len()
            )));
        }

        let mut spans = Vec::with_capacity(self.views.len());
        for (view, slots) in self.views.iter().zip(&self.slots) {
            let (&[units, page, entry], &[unit_stride, slot_stride, _]) =
                (view.dims(), view.strides())
            else {
                return Err(crate::Error::Shape(format!(
                    "a view compact_entries moves the entries of is [units, page, entry], not {:?}",
                    view.dims()
                )));
            };
            let width = crate::abi::bytes(view.dtype).ok_or_else(|| {
                crate::Error::Shape("a view of no whole-byte elements".to_owned())
            })?;
            let slots: Vec<i64> = elements::<8>(&read(slots)?)
                .map(i64::from_ne_bytes)
                .collect();
            let [units, page, entry, unit_stride, slot_stride] =
                [units, page, entry, unit_stride, slot_stride].map(|extent| extent as u64);
            let mut written = Vec::new();
            for &target in &targets {
                let Some(slot) = slots.get(target).and_then(|&s| u64::try_from(s).ok()) else {
                    continue;
                };
                let Some(unit) = slot.checked_div(page) else {
                    continue;
                };
                if unit >= units {
                    continue;
                }
                let at = unit
                    .checked_mul(unit_stride)
                    .and_then(|u| {
                        (slot % page)
                            .checked_mul(slot_stride)
                            .and_then(|s| u.checked_add(s))
                    })
                    .and_then(|elems| elems.checked_mul(width))
                    .ok_or_else(|| {
                        crate::Error::Shape("compact_entries span offset overflows u64".to_owned())
                    })?;
                let bytes = entry.checked_mul(width).ok_or_else(|| {
                    crate::Error::Shape("compact_entries span bytes overflow u64".to_owned())
                })?;
                written.push(Span { at, bytes });
            }
            spans.push(Span::merged(written));
        }
        Ok(spans)
    }
}

/// Move the cache entries of the paths `commit` compacted in every appended context, each row's
/// moves in order.
pub struct CompactCache;

impl Op for CompactCache {
    const NAME: &'static str = hlse::abi::OP_COMPACT_ENTRIES;

    type Args<'a> = CompactEntriesArgs;
}

/// Host arguments of `commit_entries`, sharing the single authoritative field list and wire order
/// of [`hlse::progress::CommitEntriesFields`].
pub type CommitEntriesArgs = hlse::progress::CommitEntriesFields<Operand, Operand>;

impl crate::Args for CommitEntriesArgs {
    fn written(&mut self) -> Vec<&mut Operand> {
        let mut written = Vec::new();
        self.visit_written_mut(&mut written, |out, operand| operand.written(out));
        written
    }

    fn list(&self) -> Option<Vec<Argument<'_>>> {
        let mut listed = Vec::new();
        self.visit(
            &mut listed,
            |out, views| views.list(true, out),
            |out, entries| entries.list(false, out),
            |out, operand| operand.list(true, out),
            |out, operand| operand.list(false, out),
        );
        Some(listed)
    }
}

/// Write the standing drafts of one appended context's E4M3 fields from the step's entries.
pub struct CommitEntries;

impl Op for CommitEntries {
    const NAME: &'static str = hlse::abi::OP_COMMIT_ENTRIES;

    type Args<'a> = CommitEntriesArgs;
}

#[cfg(test)]
mod tests {
    use tensor::DType;

    use super::*;

    #[test]
    fn a_tensor_the_caller_lends_none_of_crosses_as_no_handle() {
        // A package's declaration reads the integer 0 back as no tensor, a read as the tensor
        // (`hlse::kernel::Arg::bound`) and a write as the tensor it writes
        // (`hlse::kernel::Arg::bound_mut`).
        let (unlent, lent) = (
            OptionalOperand(None),
            OptionalOperand(Some(Operand::meta(0x1000, DType::U32, &[4]))),
        );
        let mut listed = Vec::new();
        unlent.list(false, &mut listed);
        unlent.list(true, &mut listed);
        lent.list(false, &mut listed);
        lent.list(true, &mut listed);

        let [
            Argument::Integer(0),
            Argument::Integer(0),
            Argument::Read(read),
            Argument::Write(written),
        ] = listed[..]
        else {
            panic!("unlent tensors and lent ones crossed as {listed:?}");
        };
        assert_eq!(read.address(), 0x1000);
        assert_eq!(written.address(), 0x1000);
    }

    /// A compaction writes, of each view, the entry of the slot each move's target names in the
    /// view's layer, at the view's own strides; a target that names no token of the step, a slot
    /// that names none and a slot past the view's units write nothing.
    #[test]
    fn a_compaction_writes_the_entries_its_targets_name() {
        let at = |address: u64, dtype, dims: &[u64]| Operand::meta(address, dtype, dims);
        // Four units of two slots, each entry three BF16 elements, a unit 16 elements apart.
        let view = Operand::meta_strided(0x10_000, DType::BF16, &[4, 2, 3], &[16, 3, 1]);
        let arguments = CompactEntriesArgs {
            views: vec![view],
            slots: vec![at(0x1000, DType::I64, &[5])],
            rows: at(0x2000, DType::U32, &[1, 6]),
            into: at(0x3000, DType::I32, &[5]),
            from: at(0x4000, DType::I32, &[5]),
        };
        let slots: [i64; 5] = [7, 3, -1, 8, 0];
        let into: [i32; 5] = [-1, 1, 2, 3, 9];

        let spans = arguments
            .spans(&mut |operand: &Operand| {
                Ok(match operand.address() {
                    0x1000 => slots.iter().flat_map(|slot| slot.to_ne_bytes()).collect(),
                    0x3000 => into.iter().flat_map(|token| token.to_ne_bytes()).collect(),
                    address => panic!("the compaction's spans read the operand at {address:#x}"),
                })
            })
            .unwrap();

        // Token 1 targets slot 3 (unit 1, offset 1); token 2's slot names none; token 3's slot 8
        // lies past the view's four units; token 4's target names no token of the step.
        assert_eq!(
            spans,
            [vec![Span {
                at: (16 + 3) * 2,
                bytes: 3 * 2
            }]]
        );
        assert_eq!(arguments.bounds(), [5 * 3 * 2]);

        // Dual-arena flattened slots exceed `u32::MAX` (e.g. 67,109,376 * 64 = 4,295,000,064).
        let huge_view =
            Operand::meta_strided(0x20_000, DType::U8, &[70_000_000, 64, 256], &[4096, 256, 1]);
        let huge_args = CompactEntriesArgs {
            views: vec![huge_view],
            slots: vec![at(0x1000, DType::I64, &[2])],
            rows: at(0x2000, DType::U32, &[1, 6]),
            into: at(0x3000, DType::I32, &[2]),
            from: at(0x4000, DType::I32, &[2]),
        };
        let high_slot: i64 = 67_109_376_i64 * 64 + 7;
        let huge_slots: [i64; 2] = [high_slot, -1];
        let huge_into: [i32; 2] = [0, 1];
        assert_eq!(
            huge_args
                .spans(&mut |operand: &Operand| {
                    Ok(match operand.address() {
                        0x1000 => huge_slots.iter().flat_map(|s| s.to_ne_bytes()).collect(),
                        0x3000 => huge_into.iter().flat_map(|t| t.to_ne_bytes()).collect(),
                        address => panic!("unexpected operand {address:#x}"),
                    })
                })
                .unwrap(),
            [vec![Span {
                at: 67_109_376 * 4096 + 7 * 256,
                bytes: 256,
            }]]
        );
    }

    #[test]
    fn host_progress_args_match_hlse_wire_order_and_written_sets() {
        use crate::Args as _;

        let op = |addr: u64| Operand::meta(addr, DType::U32, &[1]);

        let mut prepare = PrepareArgs {
            lengths: op(1),
            future: op(2),
            future_parents: op(3),
            logical: op(4),
            sampling: op(5),
            rows: op(6),
            staged: op(7),
            staged_positions: op(8),
            tables: op(9),
            writable: op(10),
            seeds: op(11),
            state_tables: op(12),
            state_aligns: op(13),
            ids: op(14),
            parents: op(15),
            positions: op(16),
            slots: op(17),
            draws: op(18),
            seq_lens: op(19),
            checkpoints: op(20),
            state_pages: op(21),
            checkpoint_pages: op(22),
            refused: op(23),
            page: 16,
            staged_following: op(24),
            following: op(25),
            drawn: op(26),
            draft_rows: op(27),
            bound: op(28),
            state_bytes: op(29),
            spares: op(30),
            rotation: op(31),
            step_pages: op(32),
            align: 4096,
            page_bytes: 12288,
        };
        let listed = prepare.list().unwrap();
        assert_eq!(listed.len(), 35);
        assert!(matches!(listed[23], Argument::Integer(16)));
        assert!(matches!(listed[33], Argument::Integer(4096)));
        assert!(matches!(listed[34], Argument::Integer(12288)));
        let written_addrs: Vec<u64> = prepare.written().iter().map(|o| o.address()).collect();
        assert_eq!(
            written_addrs,
            vec![14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 25, 26, 27, 32]
        );

        let mut commit = CommitArgs {
            rows: op(1),
            sampled: op(2),
            tokens: op(3),
            commit: OptionalOperand(None),
            proposal: OptionalOperand(Some(op(4))),
            proposal_parents: OptionalOperand(None),
            proposal_distributions: OptionalOperand(None),
            positions: op(5),
            drawn: op(6),
            parents: op(7),
            ids: op(8),
            lengths: op(9),
            future: op(10),
            future_parents: op(11),
            distributions: OptionalOperand(None),
            logical: op(12),
            sampling: op(13),
            penalties: op(14),
            history: OptionalOperand(Some(op(15))),
            committed: op(16),
            rotation: op(17),
            cache_from: op(18),
            cache_into: op(19),
            vocabulary: 32000,
            ring: 4,
        };
        let listed = commit.list().unwrap();
        assert_eq!(listed.len(), 25);
        assert!(matches!(listed[3], Argument::Integer(0)));
        assert!(matches!(listed[4], Argument::Read(o) if o.address() == 4));
        assert!(matches!(listed[14], Argument::Integer(0)));
        assert!(matches!(listed[18], Argument::Write(o) if o.address() == 15));
        assert!(matches!(listed[23], Argument::Integer(32000)));
        assert!(matches!(listed[24], Argument::Integer(4)));
        let written_addrs: Vec<u64> = commit.written().iter().map(|o| o.address()).collect();
        assert_eq!(
            written_addrs,
            vec![9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19]
        );
    }
}
