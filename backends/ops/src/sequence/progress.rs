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
pub struct Lent(pub Option<Operand>);

impl Written for Lent {
    fn written<'a>(&'a mut self, out: &mut Vec<&'a mut Operand>) {
        self.0.written(out);
    }
}

impl Listed for Lent {
    fn list<'a>(&'a self, written: bool, into: &mut Vec<Argument<'a>>) {
        into.push(match (&self.0, written) {
            (Some(operand), true) => Argument::Write(operand),
            (Some(operand), false) => Argument::Read(operand),
            (None, _) => Argument::Integer(0),
        });
    }
}

/// The arguments of `prepare_inputs`, in the order of `hlse::progress::PrepareArgs`.
#[derive(Clone, ops::Args)]
#[listed]
pub struct PrepareArgs {
    /// `[slots]` i32: each slot's length.
    pub lengths: Operand,
    /// `[slots, width]` u32: the tokens each slot's next step holds, in tree order.
    pub future: Operand,
    /// `[slots, width]` i32: each future token's parent among the slot's, −1 for column 0.
    pub future_parents: Operand,
    /// `[slots]` i32: the rotary position of each slot's first future token.
    pub logical: Operand,
    /// `[slots]` i32: the draw position of each slot's first future token.
    pub sampling: Operand,
    /// `[rows, 6]` u32: each row's slot, first token, tokens, extent in the step's layout, and a
    /// staged row's first draw and cache positions (`u32::MAX` to continue at the slot's length).
    pub rows: Operand,
    /// `[tokens]` u32: the ids the host stages, `u32::MAX` for a token the device supplies.
    pub staged: Operand,
    /// `[tokens]` i32: the rotary positions of the staged tokens.
    pub staged_positions: Operand,
    /// `[layers, rows, pages]` u32: each row's page table of each layer, the call's own: a page's
    /// index in the device arena at its alignment, `u32::MAX` for none.
    pub tables: Operand,
    /// `[rows, pages]` u32: each block's writable bit, nonzero where a batch may write it.
    pub writable: Operand,
    /// `[rows, 2]` u32: each row's random stream, the low and high words of its key.
    pub seeds: Operand,
    /// `[rows, columns, fields]` u32: each row's state table of each layer field, column 0 the
    /// live page and column `k ≥ 1` the page after position `k · page`, each a page's index at
    /// the field's alignment, `u32::MAX` for none.
    pub state_tables: Operand,
    /// `[fields]` u32: the byte alignment of each layer field's pages.
    pub state_aligns: Operand,
    /// `[tokens]` u32: receives each token's id.
    #[written]
    pub ids: Operand,
    /// `[tokens]` i32: receives each token's parent among its row's tokens.
    #[written]
    pub parents: Operand,
    /// `[tokens]` i32: receives each token's rotary position.
    #[written]
    pub positions: Operand,
    /// `[layers, tokens]` i64: receives each token's cache slot in each layer (−1 for none).
    #[written]
    pub slots: Operand,
    /// `[2 + drafts, tokens]` f32: receives each token's sampling and acceptance draws, then the
    /// draft draws of a deployment whose drafter draws its drafts, one a depth.
    #[written]
    pub draws: Operand,
    /// `[sequences]` u32: receives the keys each of the first `sequences` rows' last token sees.
    #[written]
    pub seq_lens: Operand,
    /// `[rows]` u32: receives the token position each row checkpoints its recurrent state at.
    #[written]
    pub checkpoints: Operand,
    /// `[fields, rows]` i64: receives the byte offset of the ring page that holds each row's state
    /// of each layer field, `u64::MAX` for none.
    #[written]
    pub state_pages: Operand,
    /// `[fields, rows]` i64: receives the byte offset of each row's checkpoint page of each layer
    /// field, `u64::MAX` for none.
    #[written]
    pub checkpoint_pages: Operand,
    /// `[rows]` u32: receives each row's refusals: bit 0 for a row whose device-placed tokens
    /// name an entry it may not write, bit 1 for a row an entry of which names a page past
    /// `bound` or whose spare ring page lies outside the step pages, or of more tokens than its
    /// ring holds pages for; 0 for none.
    #[written]
    pub refused: Operand,
    /// The positions of a page of `tables`, and between two columns of `state_tables`.
    pub page: u64,
    /// `[rows]` u32: for a staged row, the prompt token after its last staged token; `u32::MAX`
    /// when the row ends the prompt or continues from the device.
    pub staged_following: Operand,
    /// `[tokens]` u32: receives the token after each token: the next staged token, for a staged
    /// row's last its `staged_following`; `u32::MAX` for a token whose following token the step
    /// chooses.
    #[written]
    pub following: Operand,
    /// `[tokens]` i32: receives each token's draw position.
    #[written]
    pub drawn: Operand,
    /// `[tokens]` i32: receives each token's row of the slots' draft distributions, `slot ·
    /// (width − 1) + t − 1` for a proposed token `t` of a row on the device, −1 for none.
    #[written]
    pub draft_rows: Operand,
    /// `[3]` i64, read when the operator runs: the bytes of the device arena a table entry may
    /// name, then the first byte and the end of the mapped step pages.
    pub bound: Operand,
    /// `[fields]` i64: the bytes of a page of each layer field.
    pub state_bytes: Operand,
    /// `[fields, slots − 1, ring − 1]` i64: each request slot's spare pages of each layer field,
    /// ring pages `1 .. ring` of the slot's state ring, inside the mapped step pages.
    pub spares: Operand,
    /// `[slots]` u32: the ring page that holds each slot's state, 0 its live block.
    pub rotation: Operand,
    /// `[fields, tokens]` i64 for a step that keeps the state after each token, `[fields, 0]`
    /// otherwise: receives the ring page that keeps each token's state after it, `u64::MAX` for
    /// none.
    #[written]
    pub step_pages: Operand,
    /// The byte alignment of a page of `tables`.
    pub align: u64,
    /// The bytes of a page of `tables`.
    pub page_bytes: u64,
}

/// Prepare a step's inputs from the requests' progress.
pub struct PrepareInputs;

impl Op for PrepareInputs {
    const NAME: &'static str = "prepare_inputs";

    type Args<'a> = PrepareArgs;
}

/// The arguments of `commit`, in the order of `hlse::progress::CommitArgs`.
///
/// `rows` and `slots + 1` count as in [`PrepareArgs`]; `logits` counts the step's logits rows and
/// `width` the tokens a slot's future holds.
#[derive(Clone, ops::Args)]
#[listed]
pub struct CommitArgs {
    /// `[rows, 6]` u32: the step's [`PrepareArgs::rows`]; read for slot (field 0, `u32::MAX` for a
    /// padding row), first token (1), count (2) and staged start (5, `u32::MAX` for a row that
    /// continues from the device).
    pub rows: Operand,
    /// `[rows, 3]` u32: each row's first logits row, its number of logits rows, and its flags
    /// (bit 0: its committed tokens count toward its penalties).
    pub sampled: Operand,
    /// `[logits]` u32: the token the step chose after each logits row's position.
    pub tokens: Operand,
    /// `[logits]` u32: whether each logits row's position stands; unlent, every one stands.
    pub commit: Lent,
    /// `[rows, width - 1]` u32: each row's proposal for its next step; unlent, none.
    pub proposal: Lent,
    /// `[rows, width - 1]` i32: each proposed token's parent among the proposal, −1 for one that
    /// follows the next token; lent with `proposal`.
    pub proposal_parents: Lent,
    /// `[rows, width - 1, vocabulary]` f32: the distribution each proposed token was drawn from;
    /// unlent, none.
    pub proposal_distributions: Lent,
    /// `[tokens]` i32: each token's rotary position ([`PrepareArgs::positions`]).
    pub positions: Operand,
    /// `[tokens]` i32: each token's draw position ([`PrepareArgs::drawn`]).
    pub drawn: Operand,
    /// `[tokens]` i32: each token's parent among its row's ([`PrepareArgs::parents`]).
    pub parents: Operand,
    /// `[tokens]` u32: each token's id ([`PrepareArgs::ids`]): the ids `history` takes of the
    /// positions a row commits.
    pub ids: Operand,
    /// `[slots + 1]` i32: each slot's length.
    #[written]
    pub lengths: Operand,
    /// `[slots + 1, width]` u32: each slot's future tokens.
    #[written]
    pub future: Operand,
    /// `[slots + 1, width]` i32: each future token's parent.
    #[written]
    pub future_parents: Operand,
    /// `[slots + 1, width - 1, vocabulary]` f32: the distribution each slot's proposed future
    /// tokens were drawn from, which a row installs with its proposal; unlent where the slots keep
    /// none.
    #[written]
    pub distributions: Lent,
    /// `[slots + 1]` i32: the rotary position of each slot's first future token.
    #[written]
    pub logical: Operand,
    /// `[slots + 1]` i32: the draw position of each slot's first future token.
    #[written]
    pub sampling: Operand,
    /// `[slots, vocabulary]` i32: each slot's penalty counts.
    #[written]
    pub penalties: Operand,
    /// `[slots + 1, history]` u32: the `history` token ids before each slot's first future token,
    /// the oldest first, for a model whose layers read the ids before each token: the commit
    /// appends the ids of the positions each row commits, in order, and keeps the last `history`.
    /// Unlent for a model that reads no token ids.
    #[written]
    pub history: Lent,
    /// `[rows]` u32: receives the positions each row committed, `u32::MAX` for a row error.
    #[written]
    pub committed: Operand,
    /// `[slots + 1]` u32: the ring page that holds each slot's recurrent state, advanced to the
    /// page after each row's last standing token.
    #[written]
    pub rotation: Operand,
    /// `[tokens]` i32: receives the step token index each compacted entry moves from, −1 for none.
    #[written]
    pub cache_from: Operand,
    /// `[tokens]` i32: receives the step token index each compacted entry moves into, −1 for none.
    #[written]
    pub cache_into: Operand,
    /// The tokens of a row of `penalties`.
    pub vocabulary: u64,
    /// The pages of a slot's state ring, 1 for a runner that keeps no recurrent state or takes
    /// no strided step.
    pub ring: u64,
}

/// Apply a step's commit flags and proposal to the requests' progress.
pub struct Commit;

impl Op for Commit {
    const NAME: &'static str = "commit";

    type Args<'a> = CommitArgs;
}

/// The arguments of `compact_entries`, in the order of `hlse::progress::CompactEntriesArgs`.
///
/// A call writes, of each view, at most the entries of the slots its moves write: the entry of
/// slot `slots[v][into[t]]` for each step token `t` whose move writes one ([`Extents`]).
#[derive(Clone, ops::Args)]
#[listed]
#[extents]
pub struct CompactEntriesArgs {
    /// The fields of every layer of every appended context, each a `[units, page, entry]` view
    /// whose entry of cache slot `unit · page + offset` is unit-strided: moved in place.
    #[written]
    pub views: Vec<Operand>,
    /// `[tokens]` i64 for each view, in its order: the cache slot of each token of the step in
    /// the view's layer, under its context's own table (that layer's row of the context's slots).
    pub slots: Vec<Operand>,
    /// `[rows, 6]` u32: the step's [`PrepareArgs::rows`] (slot, first token, count).
    pub rows: Operand,
    /// `[tokens]` i32: the step token index each move writes ([`CommitArgs::cache_into`]).
    pub into: Operand,
    /// `[tokens]` i32: the step token index each move reads ([`CommitArgs::cache_from`]).
    pub from: Operand,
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
    /// it names one inside the view (`hlse::progress::CompactEntries`). A token whose row moves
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
pub struct CompactEntries;

impl Op for CompactEntries {
    const NAME: &'static str = "compact_entries";

    type Args<'a> = CompactEntriesArgs;
}

/// The arguments of `commit_entries`, in the order of `hlse::progress::CommitEntriesArgs`.
#[derive(Clone, ops::Args)]
#[listed]
pub struct CommitEntriesArgs {
    /// One appended context's E4M3 fields of every layer, layer by layer, each a
    /// `[units, page, entry]` view addressed by cache slot: written in place.
    #[written]
    pub views: Vec<Operand>,
    /// `[units]` f32 of each view: its blocks' scales.
    #[written]
    pub scales: Vec<Operand>,
    /// `[tokens, entry]` f32 of each view: the step's unquantized entries of its field and layer.
    pub entries: Vec<Operand>,
    /// `[units]` u8: the blocks' written flags.
    #[written]
    pub written: Operand,
    /// `[rows, 6]` u32: the step's [`PrepareArgs::rows`] (slot, first token, count).
    pub rows: Operand,
    /// `[layers, tokens]` i64: the context's cache slot of each token of the step in each layer.
    pub slots: Operand,
    /// `[rows]` u32: the tokens each row commits ([`CommitArgs::committed`]).
    pub committed: Operand,
    /// `[tokens]` i32: the step token whose entry each position takes
    /// ([`CommitArgs::cache_from`]), −1 for its own.
    pub from: Operand,
}

/// Write the standing drafts of one appended context's E4M3 fields from the step's entries.
pub struct CommitEntries;

impl Op for CommitEntries {
    const NAME: &'static str = "commit_entries";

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
            Lent(None),
            Lent(Some(Operand::meta(0x1000, DType::U32, &[4]))),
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
}
