//! A request's progress on the device, the operator that prepares a step's inputs from it, and
//! the operators that commit a step's results to it.
//!
//! What a request has computed and what it continues from lives on the device, one row of each
//! table a request slot: its **length** (the cache positions it computed) and its **future**,
//! the tokens its next step holds: the token it continues from, then the tokens a function
//! **proposed** after it, each with its **parent** among them, and the first one's rotary
//! position. Every step reads the progress and the
//! base advances it with what the step's function states ([`Outputs::commit`],
//! [`Outputs::propose`]). The host learns a step's results after the step (`Request::computed`,
//! `Request::in_flight`), so no step waits for the one before it.
//!
//! Every step begins with [`PrepareInputs`]: from the progress of the slot each row continues and
//! from what the host stages for the step (each row's slot and token count, a prompt row's prompt
//! tokens, their rotary positions and the prompt token after them, each row's random stream), it
//! computes the step's token ids, their parents, rotary positions, cache slots, draw positions,
//! random draws and following tokens. Each is a function of a
//! position: a cache slot is a lookup of the slot's page table, a draw is Philox4x32-10 at the
//! request's key and the position of the token it chooses (the base's `philox` addressing), so
//! the host enumerates nothing. A row continues either from its staged prompt tokens or from its
//! progress on the device, whichever its staged ids name:
//!
//! ```text
//! staged row    ids[t]       = staged[t]
//!               parents[t]   = t − 1 within the row (−1 for its first)
//!               positions[t] = staged_positions[t]
//!               slots[t]     = staged_slots[t]
//!               drawn[t]     = draw + t
//!               following[t] = staged[t + 1]                      staged_following[row] for its last
//! device row    ids[t]       = future[slot, t]                    0 past the slot's proposals
//!               parents[t]   = future_parents[slot, t]           −1 for t = 0; a chain, or a tree
//!               positions[t] = logical + depth(t)                 depth(first) = 0
//!               drawn[t]     = sampling + depth(t)
//!               cache[t]     = length + t
//!               slots[t]     = tables[row, cache[t] / page] · page + cache[t] % page
//!                              where writable[row, cache[t] / page] ≠ 0, NO_SLOT elsewhere
//!                              (past the table, no page, or a page no batch may write)
//!               refused[r]   = 1 when a token of the row takes NO_SLOT so, 0 otherwise
//!               following[t] = u32::MAX                           the step chooses it
//! every row     seq_lens[r]  = start + count                      start: staged, or the slot's length
//!               draws[s, t]  = Philox(key, drawn[t], stage s)     s = 0 sampling, 1 acceptance
//! ```
//!
//! `following` is the input a context declared [`after`](crate::context::Context::after) its
//! positions embeds: the prompt's token after each staged token is known on the host, and a
//! token whose successor the step itself chooses (a device row's, a prompt's last) has none yet.
//!
//! Every step ends with [`Commit`], on the step's stream after its forward: it applies what the
//! function stated to the slots' progress, and the base then moves the entries and states the
//! commit names ([`CompactEntries`] for each appended context, `copy_rows_batch` for the
//! overwritten ones), so the next step's [`PrepareInputs`] reads the committed progress without
//! the host taking part.
//!
//! [`Outputs::commit`]: crate::model::Outputs::commit
//! [`Outputs::propose`]: crate::model::Outputs::propose

use crate::Result;
use crate::compute::Arg;
use crate::kernel::{Op, listed};
use crate::tensor::Tensor;

/// The operator the base calls at every step's start: a step's inputs from the requests'
/// progress (module documentation). Its built-in kernel is a package's like any other, so a
/// change to how inputs are laid out is a kernel update.
pub struct PrepareInputs;

/// The arguments of [`PrepareInputs`]. `slots` counts the request slots and the padding row a
/// row on no slot reads, `rows` the step's rows, `tokens` its tokens, `width` the most tokens a
/// slot's next step holds: its future token and the proposals after it.
pub struct PrepareArgs<'a> {
    /// `[slots]` I32: each slot's length, the cache position its next token takes.
    pub lengths: &'a Tensor,
    /// `[slots, width]` U32: the tokens each slot's next step holds, in tree order: column 0
    /// the token the slot continues from, the others the tokens proposed after it.
    pub future: &'a Tensor,
    /// `[slots, width]` I32: each future token's parent among the slot's future tokens, −1 for
    /// column 0; read for the columns a row computes.
    pub future_parents: &'a Tensor,
    /// `[slots]` I32: the rotary position of each slot's first future token.
    pub logical: &'a Tensor,
    /// `[slots]` I32: the draw position of each slot's first future token, the position of the
    /// token its choice is.
    pub sampling: &'a Tensor,
    /// `[rows, 8]` U32: each row's slot (its row of the slot tables), its first token among the
    /// step's, its token count, the tokens it takes in the step's layout (its padding included),
    /// for a staged row the draw and cache positions of its first token (`u32::MAX` for the cache
    /// position of a row that continues at its slot's length), its recurrent-state checkpoint
    /// flags (`bit 0 = keep every block boundary`, `bit 1 = keep exact end`), and its checkpoint
    /// interval in tokens (`0` keeps every block boundary). A row on the device takes cache
    /// positions for all of its count, its future tokens' ids for the first `width`.
    pub rows: &'a Tensor,
    /// `[tokens]` U32: the token ids the host stages, a prompt row's prompt tokens; `u32::MAX`
    /// for a token of a row that continues from its progress on the device.
    pub staged: &'a Tensor,
    /// `[tokens]` I32: the rotary positions of the staged tokens, which a prompt's images give
    /// positions of their own; read for staged tokens only.
    pub staged_positions: &'a Tensor,
    /// `[tokens]` U32: the cache slots of the staged tokens, `u32::MAX` for one that writes none;
    /// read for staged tokens only.
    pub staged_slots: &'a Tensor,
    /// `[rows, pages]` U32: each row's page table, the call's own, the unit of each page of its
    /// keys and values (unit 0 for a page it holds none of).
    pub tables: &'a Tensor,
    /// `[rows, pages]` U32: each entry's writable bit, nonzero where a batch may write the
    /// page's block. A token of a row on the device writes only an entry whose bit is set.
    pub writable: &'a Tensor,
    /// `[rows, 2]` U32: each row's random stream, the low and high words of its key.
    pub seeds: &'a Tensor,
    /// `[rows, state_pages]` U32: each row's writable recurrent-state checkpoint block table
    /// (`u32::MAX` where a block is unmapped or read-only); unread when `state_page == 0`.
    pub state_tables: &'a Tensor,
    /// `[tokens]` U32: receives each token's id.
    pub ids: &'a mut Tensor,
    /// `[tokens]` I32: receives each token's parent among its row's tokens, −1 for the first.
    pub parents: &'a mut Tensor,
    /// `[tokens]` I32: receives each token's rotary position.
    pub positions: &'a mut Tensor,
    /// `[tokens]` U32: receives the cache slot each token's keys and values are written at;
    /// `u32::MAX` past its row's tokens and where the table holds no page.
    pub slots: &'a mut Tensor,
    /// `[2, tokens]` F32: receives each token's sampling and acceptance draws, at the position
    /// of the token its choice is.
    pub draws: &'a mut Tensor,
    /// `[rows]` U32: receives the keys each row's last token sees, its length and its tokens.
    pub seq_lens: &'a mut Tensor,
    /// `[rows]` U32: receives the token position each row checkpoints its recurrent state at
    /// (`0` for no checkpoint).
    pub checkpoints: &'a mut Tensor,
    /// `[rows]` U32: receives the physical block each row writes its recurrent-state checkpoint
    /// into (`u32::MAX` for no block).
    pub checkpoint_blocks: &'a mut Tensor,
    /// `[rows]` U32: receives 1 for a row a token of which, placed on the device, names an entry
    /// it may not write (past the table, without a page, or whose writable bit is clear) and so
    /// writes nothing; 0 for every other row. The base fails the row's call on it.
    pub refused: &'a mut Tensor,
    /// The tokens of a page of `tables`.
    pub page: usize,
    /// The tokens per recurrent-state checkpoint block of `state_tables`; `0` disables device
    /// checkpoint calculation and writes `0` / `u32::MAX`.
    pub state_page: usize,
    /// `[rows]` U32: for a staged row, the prompt token after its last staged token; `u32::MAX`
    /// for a row that ends the prompt or continues from the device.
    pub staged_following: &'a Tensor,
    /// `[tokens]` U32: receives the token after each token: for a staged token the next staged
    /// one, or `staged_following[row]` after the row's last; `u32::MAX` for a token whose
    /// following token this step chooses (a device row's, a prompt's last).
    pub following: &'a mut Tensor,
    /// `[tokens]` I32: receives each token's draw position, the position of the token its choice
    /// is (`drawn[t]` of the module documentation), which the step's commit reads.
    pub drawn: &'a mut Tensor,
}

impl Op for PrepareInputs {
    const NAME: &'static str = "prepare_inputs";
    type Args<'a> = PrepareArgs<'a>;

    fn arguments<'a>(arguments: &'a mut PrepareArgs<'_>) -> Vec<Arg<'a>> {
        vec![
            Arg::Read(arguments.lengths),
            Arg::Read(arguments.future),
            Arg::Read(arguments.future_parents),
            Arg::Read(arguments.logical),
            Arg::Read(arguments.sampling),
            Arg::Read(arguments.rows),
            Arg::Read(arguments.staged),
            Arg::Read(arguments.staged_positions),
            Arg::Read(arguments.staged_slots),
            Arg::Read(arguments.tables),
            Arg::Read(arguments.writable),
            Arg::Read(arguments.seeds),
            Arg::Read(arguments.state_tables),
            Arg::Write(arguments.ids),
            Arg::Write(arguments.parents),
            Arg::Write(arguments.positions),
            Arg::Write(arguments.slots),
            Arg::Write(arguments.draws),
            Arg::Write(arguments.seq_lens),
            Arg::Write(arguments.checkpoints),
            Arg::Write(arguments.checkpoint_blocks),
            Arg::Write(arguments.refused),
            Arg::from(arguments.page),
            Arg::from(arguments.state_page),
            Arg::Read(arguments.staged_following),
            Arg::Write(arguments.following),
            Arg::Write(arguments.drawn),
        ]
    }

    fn from_arguments<'a>(arguments: Vec<Arg<'a>>) -> Result<PrepareArgs<'a>> {
        let [
            lengths,
            future,
            future_parents,
            logical,
            sampling,
            rows,
            staged,
            staged_positions,
            staged_slots,
            tables,
            writable,
            seeds,
            state_tables,
            ids,
            parents,
            positions,
            slots,
            draws,
            seq_lens,
            checkpoints,
            checkpoint_blocks,
            refused,
            page,
            state_page,
            staged_following,
            following,
            drawn,
        ] = listed(Self::NAME, arguments)?;
        Ok(PrepareArgs {
            lengths: lengths.read()?,
            future: future.read()?,
            future_parents: future_parents.read()?,
            logical: logical.read()?,
            sampling: sampling.read()?,
            rows: rows.read()?,
            staged: staged.read()?,
            staged_positions: staged_positions.read()?,
            staged_slots: staged_slots.read()?,
            tables: tables.read()?,
            writable: writable.read()?,
            seeds: seeds.read()?,
            state_tables: state_tables.read()?,
            ids: ids.write()?,
            parents: parents.write()?,
            positions: positions.write()?,
            slots: slots.write()?,
            draws: draws.write()?,
            seq_lens: seq_lens.write()?,
            checkpoints: checkpoints.write()?,
            checkpoint_blocks: checkpoint_blocks.write()?,
            refused: refused.write()?,
            page: page.integer()?,
            state_page: state_page.integer()?,
            staged_following: staged_following.read()?,
            following: following.write()?,
            drawn: drawn.write()?,
        })
    }
}

/// The operator the base calls after every step's forward, on the step's stream and before the
/// step's results are read back: it applies the function's [`Outputs::commit`] and
/// [`Outputs::propose`] to the slots' progress. Its built-in kernel is
/// `builtin-kernels/kernels/sequence/commit/commit.py`.
///
/// Row `r` of the step lies on slot `s = rows[r, 0]`, holds tokens `first .. first + count`
/// (`rows[r, 1]`, `rows[r, 2]`), and is staged from `start = rows[r, 5]`, or continues from the
/// device where `start` is `u32::MAX`; its logits rows begin at `l = sampled[r, 0]`. A token
/// stands when its logits row's commit flag is set, every one when `commit` is unbound. A device
/// row's `path` is the row indices of its standing tokens in order, `a` of them:
///
/// ```text
/// inert row    s = u32::MAX: writes nothing
/// staged row   committed[r] = count                     lengths[s] = start + count
///  with a      future[s, 0] = tokens[l]                 future_parents[s, 0] = −1
///  logits      logical[s] = positions[last] + 1         sampling[s] = drawn[last] + 1
///  row         penalties[s, tokens[l]] += 1             last = first + count − 1
/// device row   the path is a root-to-node path of the row's tree:
///                parents[first + path[0]] = −1, parents[first + path[k]] = path[k − 1]
///              committed[r] = a                         lengths[s] += a
///              future[s, 0] = tokens[l + path[a − 1]]   future_parents[s, 0] = −1
///              logical[s] = positions[first + path[a − 1]] + 1
///              sampling[s] = drawn[first + path[a − 1]] + 1
///              penalties[s, tokens[l + path[k]]] += 1   for k < a
///              cache_from[first + k] = first + path[k]  for path[k] ≠ k: the path compacted
///              cache_into[first + k] = first + k
///              state_from[r] = token_blocks[first + path[a − 1]]
///              state_into[r] = live_blocks[r]           when token_blocks is bound, count > 1
/// proposal     future[s, 1..] = proposal[r]             future_parents[s, 1..] = proposal_parents[r] + 1
///              (unbound: u32::MAX and −1)
/// row error    committed[r] = u32::MAX and nothing else: a device row whose standing tokens are
///              no root-to-node path (none standing included), or a token a row commits at or
///              above the vocabulary
/// ```
///
/// A penalty counts only for a row whose flags (`sampled[r, 2]`) set bit 0. `cache_from`,
/// `cache_into`, `state_from` and `state_into` hold −1 wherever they name no move.
///
/// A path that is a prefix of its row's tokens is already in place. A compacted path moves after
/// the commit: the base calls [`CompactEntries`] over every appended context with `cache_into`
/// and `cache_from`, and `copy_rows_batch` over every overwritten context's views with
/// `state_into` and `state_from`, so the slot's `a` positions after its former length hold the
/// path's entries and its live block the state after the path's last token.
///
/// [`Outputs::commit`]: crate::model::Outputs::commit
/// [`Outputs::propose`]: crate::model::Outputs::propose
pub struct Commit;

/// The arguments of [`Commit`]. `rows` counts the step's rows, `tokens` its tokens, `logits` its
/// logits rows, `slots` the request slots, and `width` the most tokens a slot's next step holds.
pub struct CommitArgs<'a> {
    /// `[rows, 8]` U32: the step's [`PrepareArgs::rows`], read for each row's slot (field 0,
    /// `u32::MAX` for an inert padding row), first token (1), count (2) and staged start (5,
    /// `u32::MAX` for a row that continues from the device).
    pub rows: &'a Tensor,
    /// `[rows, 3]` U32: each row's first logits row, its number of logits rows, and its flags
    /// (bit 0: its committed tokens count toward its penalties).
    pub sampled: &'a Tensor,
    /// `[logits]` U32: the function's chosen tokens ([`Outputs::tokens`]), the token after each
    /// logits row's position.
    ///
    /// [`Outputs::tokens`]: crate::model::Outputs::tokens
    pub tokens: &'a Tensor,
    /// `[logits]` U32: the function's commit flags ([`Outputs::commit`]); unbound when it stated
    /// none, every logits row standing.
    ///
    /// [`Outputs::commit`]: crate::model::Outputs::commit
    pub commit: &'a Tensor,
    /// `[rows, width − 1]` U32: the tokens the function proposed ([`Outputs::propose`]); unbound
    /// when it proposed none.
    ///
    /// [`Outputs::propose`]: crate::model::Outputs::propose
    pub proposal: &'a Tensor,
    /// `[rows, width − 1]` I32: each proposed token's parent among the proposal, −1 for one that
    /// follows the next token; unbound with `proposal`.
    pub proposal_parents: &'a Tensor,
    /// `[tokens]` I32: each token's rotary position ([`PrepareArgs::positions`]).
    pub positions: &'a Tensor,
    /// `[tokens]` I32: each token's draw position ([`PrepareArgs::drawn`]).
    pub drawn: &'a Tensor,
    /// `[tokens]` I32: each token's parent among its row's tokens ([`PrepareArgs::parents`]): the
    /// tree a device row's standing tokens are checked against.
    pub parents: &'a Tensor,
    /// `[tokens]` U32: each token's cache slot ([`PrepareArgs::slots`]).
    pub slots: &'a Tensor,
    /// `[rows]` U32: each row's live state block; unbound for a model without an overwritten
    /// context.
    pub live_blocks: &'a Tensor,
    /// `[tokens]` U32: the block that holds the state after each token of a row of more than one
    /// token; unbound for a model without an overwritten context.
    pub token_blocks: &'a Tensor,
    /// `[slots + 1]` I32: each slot's length, the padding row's last.
    pub lengths: &'a mut Tensor,
    /// `[slots + 1, width]` U32: each slot's future tokens ([`PrepareArgs::future`]).
    pub future: &'a mut Tensor,
    /// `[slots + 1, width]` I32: each future token's parent ([`PrepareArgs::future_parents`]).
    pub future_parents: &'a mut Tensor,
    /// `[slots + 1]` I32: the rotary position of each slot's first future token.
    pub logical: &'a mut Tensor,
    /// `[slots + 1]` I32: the draw position of each slot's first future token.
    pub sampling: &'a mut Tensor,
    /// `[slots, vocabulary]` I32: the times each token was committed for a slot, which biases its
    /// later sampling.
    pub penalties: &'a mut Tensor,
    /// `[rows]` U32: the positions each row committed, `u32::MAX` for a row error; the host
    /// reads it back.
    pub committed: &'a mut Tensor,
    /// `[rows]` I32: the block whose state goes into each row's live block, −1 for none.
    pub state_from: &'a mut Tensor,
    /// `[rows]` I32: the live block each row's state goes into, −1 for none.
    pub state_into: &'a mut Tensor,
    /// `[tokens]` I32: the step token whose entries each compacted position takes, −1 for none.
    pub cache_from: &'a mut Tensor,
    /// `[tokens]` I32: the step token whose position takes them, −1 for none.
    pub cache_into: &'a mut Tensor,
    /// The tokens the model chooses among; a committed token at or above it is a row error.
    pub vocabulary: usize,
}

impl Op for Commit {
    const NAME: &'static str = "commit";
    type Args<'a> = CommitArgs<'a>;

    /// The tensors read, those written, then the vocabulary. A tensor that may be unbound
    /// (`commit`, `proposal`, `proposal_parents`, `live_blocks`, `token_blocks`) crosses as
    /// [`Arg::read_bound`]: the integer 0 when unbound.
    fn arguments<'a>(arguments: &'a mut CommitArgs<'_>) -> Vec<Arg<'a>> {
        vec![
            Arg::Read(arguments.rows),
            Arg::Read(arguments.sampled),
            Arg::Read(arguments.tokens),
            Arg::read_bound(arguments.commit),
            Arg::read_bound(arguments.proposal),
            Arg::read_bound(arguments.proposal_parents),
            Arg::Read(arguments.positions),
            Arg::Read(arguments.drawn),
            Arg::Read(arguments.parents),
            Arg::Read(arguments.slots),
            Arg::read_bound(arguments.live_blocks),
            Arg::read_bound(arguments.token_blocks),
            Arg::Write(arguments.lengths),
            Arg::Write(arguments.future),
            Arg::Write(arguments.future_parents),
            Arg::Write(arguments.logical),
            Arg::Write(arguments.sampling),
            Arg::Write(arguments.penalties),
            Arg::Write(arguments.committed),
            Arg::Write(arguments.state_from),
            Arg::Write(arguments.state_into),
            Arg::Write(arguments.cache_from),
            Arg::Write(arguments.cache_into),
            Arg::from(arguments.vocabulary),
        ]
    }

    fn from_arguments<'a>(arguments: Vec<Arg<'a>>) -> Result<CommitArgs<'a>> {
        let [
            rows,
            sampled,
            tokens,
            commit,
            proposal,
            proposal_parents,
            positions,
            drawn,
            parents,
            slots,
            live_blocks,
            token_blocks,
            lengths,
            future,
            future_parents,
            logical,
            sampling,
            penalties,
            committed,
            state_from,
            state_into,
            cache_from,
            cache_into,
            vocabulary,
        ] = listed(Self::NAME, arguments)?;
        Ok(CommitArgs {
            rows: rows.read()?,
            sampled: sampled.read()?,
            tokens: tokens.read()?,
            commit: commit.bound()?,
            proposal: proposal.bound()?,
            proposal_parents: proposal_parents.bound()?,
            positions: positions.read()?,
            drawn: drawn.read()?,
            parents: parents.read()?,
            slots: slots.read()?,
            live_blocks: live_blocks.bound()?,
            token_blocks: token_blocks.bound()?,
            lengths: lengths.write()?,
            future: future.write()?,
            future_parents: future_parents.write()?,
            logical: logical.write()?,
            sampling: sampling.write()?,
            penalties: penalties.write()?,
            committed: committed.write()?,
            state_from: state_from.write()?,
            state_into: state_into.write()?,
            cache_from: cache_from.write()?,
            cache_into: cache_into.write()?,
            vocabulary: vocabulary.integer()?,
        })
    }
}

/// Moves the entries of one appended context's compacted paths ([`Commit`]): for every step
/// token `j` whose `into[j]` and `from[j]` are both non-negative, the entry at cache slot
/// `slots[from[j]]` goes to cache slot `slots[into[j]]`, in every view. A view is one field of
/// one layer addressed by cache slot, `[units, page, entry]`, slot `u · page + o` being
/// `view[u, o]`; it is written in place.
///
/// Within a row the moves apply in increasing `j`, one after another: a path's `k`-th token
/// moves from row index `path[k] ≥ k` to `k`, so no move reads a position an earlier move of its
/// row wrote. Rows move in parallel; an inert row (slot `u32::MAX`) moves nothing.
///
/// The base calls it after [`Commit`] once for each appended context, with the slots that
/// context's rows write under its own page table, so one commit's moves serve every context.
pub struct CompactEntries;

/// The arguments of [`CompactEntries`].
pub struct CompactEntriesArgs<'a> {
    /// The context's fields of every layer, each a `[units, page, entry]` view addressed by cache
    /// slot, written in place.
    pub views: Vec<&'a mut Tensor>,
    /// `[rows, 8]` U32: the step's [`PrepareArgs::rows`], read for each row's slot (field 0),
    /// first token (1) and count (2).
    pub rows: &'a Tensor,
    /// `[tokens]` U32: the cache slot each of the step's tokens writes of this context.
    pub slots: &'a Tensor,
    /// `[tokens]` I32: the step token whose position takes the entries
    /// ([`CommitArgs::cache_into`]), −1 for none.
    pub into: &'a Tensor,
    /// `[tokens]` I32: the step token whose entries it takes ([`CommitArgs::cache_from`]), −1
    /// for none.
    pub from: &'a Tensor,
}

impl Op for CompactEntries {
    const NAME: &'static str = "compact_entries";
    type Args<'a> = CompactEntriesArgs<'a>;

    /// The base lists a list of tensors as its length and then each tensor: the views, then the
    /// rows, the slots and the two token columns.
    fn arguments<'a>(arguments: &'a mut CompactEntriesArgs<'_>) -> Vec<Arg<'a>> {
        let mut listed = vec![Arg::from(arguments.views.len())];
        listed.extend(arguments.views.iter_mut().map(|view| Arg::Write(view)));
        listed.push(Arg::Read(arguments.rows));
        listed.push(Arg::Read(arguments.slots));
        listed.push(Arg::Read(arguments.into));
        listed.push(Arg::Read(arguments.from));
        listed
    }

    fn from_arguments<'a>(arguments: Vec<Arg<'a>>) -> Result<CompactEntriesArgs<'a>> {
        let malformed =
            || crate::Error::new("`compact_entries` takes [n, views…, rows, slots, into, from]");

        let mut listed = arguments.into_iter();
        let views = listed.next().ok_or_else(malformed)?.integer::<usize>()?;
        let views = (0..views)
            .map(|_| listed.next().ok_or_else(malformed)?.write())
            .collect::<Result<Vec<_>>>()?;
        let rows = listed.next().ok_or_else(malformed)?.read()?;
        let slots = listed.next().ok_or_else(malformed)?.read()?;
        let into = listed.next().ok_or_else(malformed)?.read()?;
        let from = listed.next().ok_or_else(malformed)?.read()?;
        if listed.next().is_some() {
            return Err(malformed());
        }

        Ok(CompactEntriesArgs {
            views,
            rows,
            slots,
            into,
            from,
        })
    }
}

/// Judges which proposed tokens of a verification step stand, for chains and trees under either
/// exact-equality (`rates[0] < 0`) or synthetic (`rates[0] >= 0`) acceptance.
pub struct Accept;

/// The arguments of [`Accept`].
pub struct AcceptArgs<'a> {
    /// `[tokens]` U32: the target's chosen token at each position of the step.
    pub chosen: &'a Tensor,
    /// `[tokens]` U32: the step's input token ids (`Batch::ids`).
    pub ids: &'a Tensor,
    /// `[tokens]` I32: each token's parent among its row's tokens (`Batch::parents`), `-1` for
    /// the root and for columns carrying no proposal.
    pub parents: &'a Tensor,
    /// `[rows + 1]` U32: where each row's tokens begin in `ids`/`chosen`/`parents`, with the
    /// total after the last (`Batch::offsets`).
    pub offsets: &'a Tensor,
    /// `[drafts]` F32: conditional acceptance rates per draft depth (`0..drafts`); `rates[0] < 0`
    /// selects standard exact-equality acceptance, `rates[0] >= 0` selects synthetic acceptance.
    pub rates: &'a Tensor,
    /// `[2, tokens]` F32: the step's Philox uniform draws (`Batch::draws`), row 1 used for
    /// synthetic acceptance.
    pub draws: &'a Tensor,
    /// `[tokens]` U32: receives `1` for every standing (committed) position and `0` for every
    /// rejected or padding position.
    pub commit: &'a mut Tensor,
    /// `[tokens]` U32: receives each position's committed token (`ids[start + c]` when position
    /// `k` has standing child `c`, else `chosen[start + k]`).
    pub committed: &'a mut Tensor,
}

impl Op for Accept {
    const NAME: &'static str = "accept";
    type Args<'a> = AcceptArgs<'a>;

    fn arguments<'a>(arguments: &'a mut AcceptArgs<'_>) -> Vec<Arg<'a>> {
        vec![
            Arg::Read(arguments.chosen),
            Arg::Read(arguments.ids),
            Arg::Read(arguments.parents),
            Arg::Read(arguments.offsets),
            Arg::Read(arguments.rates),
            Arg::Read(arguments.draws),
            Arg::Write(arguments.commit),
            Arg::Write(arguments.committed),
        ]
    }

    fn from_arguments<'a>(arguments: Vec<Arg<'a>>) -> Result<AcceptArgs<'a>> {
        let [chosen, ids, parents, offsets, rates, draws, commit, committed] =
            listed(Self::NAME, arguments)?;
        Ok(AcceptArgs {
            chosen: chosen.read()?,
            ids: ids.read()?,
            parents: parents.read()?,
            offsets: offsets.read()?,
            rates: rates.read()?,
            draws: draws.read()?,
            commit: commit.write()?,
            committed: committed.write()?,
        })
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use std::mem::ManuallyDrop;

    use super::*;

    /// `N` tensors of handles `1..=N`, never released: they name storage no base holds.
    fn tensors<const N: usize>() -> [ManuallyDrop<Tensor>; N] {
        std::array::from_fn(|index| ManuallyDrop::new(Tensor::from_handle(index as u32 + 1)))
    }

    /// Each argument of a list as its access and its handle, or as its integer.
    fn described(arguments: &[Arg<'_>]) -> Vec<(&'static str, i128)> {
        arguments
            .iter()
            .map(|argument| match argument {
                Arg::Read(tensor) => ("read", i128::from(tensor.handle())),
                Arg::Write(tensor) => ("write", i128::from(tensor.handle())),
                Arg::Integer(value) => ("integer", *value),
                other => panic!("an operator's list holds no {other:?}"),
            })
            .collect()
    }

    /// A run of an expected argument list: tensors of the next handles, counted from 1 over the
    /// whole list, or one integer.
    enum Run {
        Read(u32),
        Write(u32),
        Integer(i128),
    }

    /// The argument list `runs` describe, as [`described`] states it.
    fn expected(runs: &[Run]) -> Vec<(&'static str, i128)> {
        let mut handle = 0;
        let mut next = |count: u32, access: &'static str| {
            (0..count)
                .map(|_| {
                    handle += 1;
                    (access, i128::from(handle))
                })
                .collect::<Vec<_>>()
        };

        runs.iter()
            .flat_map(|run| match *run {
                Run::Read(count) => next(count, "read"),
                Run::Write(count) => next(count, "write"),
                Run::Integer(value) => vec![("integer", value)],
            })
            .collect()
    }

    #[test]
    fn prepare_inputs_lists_its_arguments_in_order_and_reads_each_back_into_its_field() {
        let mut held = tensors::<25>();
        let [
            lengths,
            future,
            future_parents,
            logical,
            sampling,
            rows,
            staged,
            staged_positions,
            staged_slots,
            tables,
            writable,
            seeds,
            state_tables,
            ids,
            parents,
            positions,
            slots,
            draws,
            seq_lens,
            checkpoints,
            checkpoint_blocks,
            refused,
            staged_following,
            following,
            drawn,
        ] = &mut held;
        let mut arguments = PrepareArgs {
            lengths,
            future,
            future_parents,
            logical,
            sampling,
            rows,
            staged,
            staged_positions,
            staged_slots,
            tables,
            writable,
            seeds,
            state_tables,
            ids,
            parents,
            positions,
            slots,
            draws,
            seq_lens,
            checkpoints,
            checkpoint_blocks,
            refused,
            page: 16,
            state_page: 64,
            staged_following,
            following,
            drawn,
        };

        // The 13 tensors read, the 9 written and the two page sizes, then the following
        // token's tensor read and the two written.
        let list = PrepareInputs::arguments(&mut arguments);
        let runs = [
            Run::Read(13),
            Run::Write(9),
            Run::Integer(16),
            Run::Integer(64),
            Run::Read(1),
            Run::Write(2),
        ];
        assert_eq!(described(&list), expected(&runs));

        let read = PrepareInputs::from_arguments(list).unwrap();
        let fields = [
            read.lengths.handle(),
            read.future.handle(),
            read.future_parents.handle(),
            read.logical.handle(),
            read.sampling.handle(),
            read.rows.handle(),
            read.staged.handle(),
            read.staged_positions.handle(),
            read.staged_slots.handle(),
            read.tables.handle(),
            read.writable.handle(),
            read.seeds.handle(),
            read.state_tables.handle(),
            read.ids.handle(),
            read.parents.handle(),
            read.positions.handle(),
            read.slots.handle(),
            read.draws.handle(),
            read.seq_lens.handle(),
            read.checkpoints.handle(),
            read.checkpoint_blocks.handle(),
            read.refused.handle(),
            read.staged_following.handle(),
            read.following.handle(),
            read.drawn.handle(),
        ];
        assert_eq!(fields, std::array::from_fn(|index| index as u32 + 1));
        assert_eq!((read.page, read.state_page), (16, 64));
    }

    #[test]
    fn commit_lists_its_arguments_in_order_and_reads_each_back_into_its_field() {
        let mut held = tensors::<23>();
        let [
            rows,
            sampled,
            tokens,
            commit,
            proposal,
            proposal_parents,
            positions,
            drawn,
            parents,
            slots,
            live_blocks,
            token_blocks,
            lengths,
            future,
            future_parents,
            logical,
            sampling,
            penalties,
            committed,
            state_from,
            state_into,
            cache_from,
            cache_into,
        ] = &mut held;
        let mut arguments = CommitArgs {
            rows,
            sampled,
            tokens,
            commit,
            proposal,
            proposal_parents,
            positions,
            drawn,
            parents,
            slots,
            live_blocks,
            token_blocks,
            lengths,
            future,
            future_parents,
            logical,
            sampling,
            penalties,
            committed,
            state_from,
            state_into,
            cache_from,
            cache_into,
            vocabulary: 151_936,
        };

        // The 12 tensors read, the 11 written, then the vocabulary.
        let list = Commit::arguments(&mut arguments);
        let runs = [Run::Read(12), Run::Write(11), Run::Integer(151_936)];
        assert_eq!(described(&list), expected(&runs));

        let read = Commit::from_arguments(list).unwrap();
        let fields = [
            read.rows.handle(),
            read.sampled.handle(),
            read.tokens.handle(),
            read.commit.handle(),
            read.proposal.handle(),
            read.proposal_parents.handle(),
            read.positions.handle(),
            read.drawn.handle(),
            read.parents.handle(),
            read.slots.handle(),
            read.live_blocks.handle(),
            read.token_blocks.handle(),
            read.lengths.handle(),
            read.future.handle(),
            read.future_parents.handle(),
            read.logical.handle(),
            read.sampling.handle(),
            read.penalties.handle(),
            read.committed.handle(),
            read.state_from.handle(),
            read.state_into.handle(),
            read.cache_from.handle(),
            read.cache_into.handle(),
        ];
        assert_eq!(fields, std::array::from_fn(|index| index as u32 + 1));
        assert_eq!(read.vocabulary, 151_936);
    }

    #[test]
    fn commit_carries_the_tensors_a_step_lends_none_of_as_unbound() {
        // A step of a model without an overwritten context whose function stated no commit
        // flags and no proposal.
        let mut held = tensors::<18>();
        let [
            rows,
            sampled,
            tokens,
            positions,
            drawn,
            parents,
            slots,
            lengths,
            future,
            future_parents,
            logical,
            sampling,
            penalties,
            committed,
            state_from,
            state_into,
            cache_from,
            cache_into,
        ] = &mut held;
        let unbound = [(); 5].map(|()| Tensor::unbound());
        let [
            commit,
            proposal,
            proposal_parents,
            live_blocks,
            token_blocks,
        ] = &unbound;
        let mut arguments = CommitArgs {
            rows,
            sampled,
            tokens,
            commit,
            proposal,
            proposal_parents,
            positions,
            drawn,
            parents,
            slots,
            live_blocks,
            token_blocks,
            lengths,
            future,
            future_parents,
            logical,
            sampling,
            penalties,
            committed,
            state_from,
            state_into,
            cache_from,
            cache_into,
            vocabulary: 32,
        };

        // Each unbound tensor crosses as the integer 0, which names no handle.
        let list = Commit::arguments(&mut arguments);
        let runs = [
            Run::Read(3),
            Run::Integer(0),
            Run::Integer(0),
            Run::Integer(0),
            Run::Read(4),
            Run::Integer(0),
            Run::Integer(0),
            Run::Write(11),
            Run::Integer(32),
        ];
        assert_eq!(described(&list), expected(&runs));

        let read = Commit::from_arguments(list).unwrap();
        assert!(!read.commit.is_bound());
        assert!(!read.proposal.is_bound());
        assert!(!read.proposal_parents.is_bound());
        assert!(!read.live_blocks.is_bound());
        assert!(!read.token_blocks.is_bound());
        assert_eq!(
            (read.tokens.handle(), read.positions.handle()),
            (3, 4),
            "the bound tensors around them keep their places"
        );
        assert_eq!(read.cache_into.handle(), 18);
    }

    #[test]
    fn compact_entries_lists_its_views_and_reads_each_back_in_order() {
        let mut held = tensors::<7>();
        let [first, second, third, rows, slots, into, from] = &mut held;
        let views: Vec<&mut Tensor> = vec![first, second, third];
        let mut arguments = CompactEntriesArgs {
            views,
            rows,
            slots,
            into,
            from,
        };

        // The count of views, the views written, then the rows, slots and two token columns.
        let list = CompactEntries::arguments(&mut arguments);
        let runs = [Run::Integer(3), Run::Write(3), Run::Read(4)];
        assert_eq!(described(&list), expected(&runs));

        let read = CompactEntries::from_arguments(list).unwrap();
        let views: Vec<u32> = read.views.iter().map(|view| view.handle()).collect();
        assert_eq!(views, [1, 2, 3]);
        let columns = [
            read.rows.handle(),
            read.slots.handle(),
            read.into.handle(),
            read.from.handle(),
        ];
        assert_eq!(columns, [4, 5, 6, 7]);
    }

    #[test]
    fn compact_entries_refuses_a_list_of_more_views_than_it_holds() {
        let mut held = tensors::<5>();
        let [view, rows, slots, into, from] = &mut held;

        // A count of two views over a list holding one: the rows would be read as a view.
        let list = vec![
            Arg::from(2_usize),
            Arg::Write(view),
            Arg::Read(rows),
            Arg::Read(slots),
            Arg::Read(into),
            Arg::Read(from),
        ];
        assert!(CompactEntries::from_arguments(list).is_err());
    }
}
