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
//! random draws and following tokens, and each row's recurrent-state pages. Each is a function of
//! a position: a cache slot is a lookup of the row's page table of each layer, a draw is
//! Philox4x32-10 at the
//! request's key and the position of the token it chooses (the base's `philox` addressing), so
//! the host enumerates nothing. A row continues either from its staged prompt tokens or from its
//! progress on the device, whichever its staged ids name:
//!
//! ```text
//! staged row    ids[t]       = staged[t]
//!               parents[t]   = t − 1 within the row (−1 for its first)
//!               positions[t] = staged_positions[t]
//!               drawn[t]     = draw + t
//!               following[t] = staged[t + 1]                      staged_following[row] for its last
//! device row    ids[t]       = future[slot, t]                    0 past the slot's proposals
//!               parents[t]   = future_parents[slot, t]           −1 for t = 0; a chain, or a tree
//!               positions[t] = logical + depth(t)                 depth(first) = 0
//!               drawn[t]     = sampling + depth(t)
//!               refused[r]   = 1 when a token of the row takes NO_SLOT in a layer, 0 otherwise
//!               following[t] = u32::MAX                           the step chooses it
//!               draft_rows[t] = slot · (width − 1) + t − 1        for 0 < t < width proposed;
//!                               −1 for t = 0 and past the slot's proposals
//! every row     cache[t]     = start + t                          start: staged, or the slot's length
//!               slots[l, t]  = tables[l, row, cache[t] / page] · page + cache[t] % page
//!                              where the entry names a page and writable[row, cache[t] / page] ≠ 0,
//!                              NO_SLOT elsewhere (past the table, no page, or a page no batch may
//!                              write: a staged token's is a recomputed one, which refuses nothing)
//!               seq_lens[r]  = start + count
//!               draws[s, t]  = Philox(key, drawn[t], stage s)     s = 0 sampling, 1 acceptance
//!               draws[2 + d, t] = Philox(key, drawn[t] + 1 + d, stage 2)    d < drafts, for a
//!                              drafter that draws its drafts (Drafting::Sampled)
//!               checkpoints[r]         = the last b = k · page in (start, start + count] whose
//!                                        column k holds a page of every field f; 0 for none
//!               checkpoint_pages[f, r] = state_tables[r, k, f] · state_aligns[f]
//!               state_pages[f, r]      = ring(f, i)       i = rotation[slot]
//!               step_pages[f, t]       = ring(f, i)       for t = count − 1, a stride above one
//!                                        ring(f, (i + 1 + t) % R)              for t < count − 1
//!                                        none                                  for t ≥ count
//!                 where ring(f, 0) = state_tables[r, 0, f] · state_aligns[f], the live block,
//!                       ring(f, j) = spares[f, slot, j − 1] for 0 < j < R
//! ```
//!
//! A request slot's recurrent state lives in a **ring** of `R` pages of each layer field: page 0
//! the live block the state table names, pages `1 .. R` the slot's spare pages, which the base
//! keeps beside the arena (`spares`), and `rotation[slot]` names the ring page that holds the state
//! now. A step reads the state from that page and writes the state after its last token back
//! into it; a step of several tokens a row (a verification) keeps the state after each earlier
//! token in the next ring pages, none of them the one it read. Whichever tokens stand, the state
//! after the last of them is already in a page of the ring: [`Commit`] advances the rotation to
//! it, and nothing is copied.
//!
//! A table entry is a page's index in the device arena at the page's alignment, `u32::MAX` for
//! none: an appended context's page of one layer holds one block of `page` positions, so its slot
//! is the index times the page plus the position's place in it. A recurrent-state page is stated
//! as its byte offset in the arena, `u64::MAX` (`context::NO_PAGE`) for none, the columns the
//! overwritten context's kernels read ([`Field`](crate::context::Field)).
//!
//! `following` is the input a context declared [`after`](crate::context::Context::after) its
//! positions embeds: the prompt's token after each staged token is known on the host, and a
//! token whose successor the step itself chooses (a device row's, a prompt's last) has none yet.
//!
//! A drafter that draws its drafts ([`Drafting::Sampled`]) draws the draft at depth `d` after
//! the token a step chooses at token `t` with `draws[2 + d, t]`: the drafts take positions
//! `drawn[t] + 1 + d`, and their draws are the request's at those positions in a stage of their
//! own, so a draft, like a choice, is a function of the request's key and its position alone.
//!
//! `draft_rows` names, for each proposed token of a device row, its row of the **draft
//! distributions**, `[slots + 1, width − 1, vocabulary]` F32 read as `[(slots + 1) · (width − 1),
//! vocabulary]`: the distribution the token was drawn from, which the slot holds beside its
//! future tokens where the deployment's verification reads them
//! ([`Acceptance::keeps_distributions`]). A staged token was drawn from none (−1). In a chain a
//! token's column is its depth.
//!
//! Every step ends with [`Commit`], on the step's stream after its forward: it applies what the
//! function stated to the slots' progress, the rotation of each slot's state ring included, and
//! the base then moves the entries the commit names ([`CompactEntries`] over every appended
//! context), so the next step's [`PrepareInputs`] reads the committed progress without the host
//! taking part.
//!
//! [`Outputs::commit`]: crate::model::Outputs::commit
//! [`Outputs::propose`]: crate::model::Outputs::propose

use crate::Result;
pub use crate::boundary::{Acceptance, Drafting, Rule};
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
    /// `[rows, 6]` U32: each row's slot (its row of the slot tables), its first token among the
    /// step's, its token count, the tokens it takes in the step's layout (its padding included),
    /// and for a staged row the draw and cache positions of its first token (`u32::MAX` for the
    /// cache position of a row that continues at its slot's length). A row on the device takes
    /// cache positions for all of its count, its future tokens' ids for the first `width`.
    pub rows: &'a Tensor,
    /// `[tokens]` U32: the token ids the host stages, a prompt row's prompt tokens; `u32::MAX`
    /// for a token of a row that continues from its progress on the device.
    pub staged: &'a Tensor,
    /// `[tokens]` I32: the rotary positions of the staged tokens, which a prompt's images give
    /// positions of their own; read for staged tokens only.
    pub staged_positions: &'a Tensor,
    /// `[layers, rows, pages]` U32: each row's page table of each layer of the context, the
    /// call's own: the index in the device arena, at the page's alignment, of the layer's page
    /// of each block of the row, `u32::MAX` for a block the row holds no page of.
    pub tables: &'a Tensor,
    /// `[rows, pages]` U32: each block's writable bit, nonzero where a batch may write the
    /// block, shared by its layers' pages. A token writes only an entry whose bit is set.
    pub writable: &'a Tensor,
    /// `[rows, 2]` U32: each row's random stream, the low and high words of its key.
    pub seeds: &'a Tensor,
    /// `[rows, columns, fields]` U32: each row's state table of each layer field of the
    /// overwritten context, a column's fields side by side: column 0 its live page, column
    /// `k ≥ 1` the page that keeps the state after position `k · page`, each as the page's index in the device arena at
    /// `state_aligns[f]`, `u32::MAX` for none. Zero fields for a model without an overwritten
    /// context.
    pub state_tables: &'a Tensor,
    /// `[fields]` U32: the byte alignment of each layer field's pages, which a table entry counts
    /// in.
    pub state_aligns: &'a Tensor,
    /// `[tokens]` U32: receives each token's id.
    pub ids: &'a mut Tensor,
    /// `[tokens]` I32: receives each token's parent among its row's tokens, −1 for the first.
    pub parents: &'a mut Tensor,
    /// `[tokens]` I32: receives each token's rotary position.
    pub positions: &'a mut Tensor,
    /// `[layers, tokens]` U32: receives the cache slot each token's entry is written at in each
    /// layer; `u32::MAX` past its row's tokens and where the layer's table holds no page it may
    /// write.
    pub slots: &'a mut Tensor,
    /// `[2 + drafts, tokens]` F32: receives each token's sampling and acceptance draws, at the
    /// position of the token its choice is; then, for a deployment whose drafter draws its
    /// drafts ([`Drafting::Sampled`]), row `2 + d` the draw of the draft at depth `d` a drafter
    /// proposes after the token the step chooses there, at that position plus `1 + d` in the
    /// drafter's stage (2). A deployment that drafts no samples has the two rows alone.
    pub draws: &'a mut Tensor,
    /// `[rows]` U32: receives the keys each row's last token sees, its length and its tokens.
    pub seq_lens: &'a mut Tensor,
    /// `[rows]` U32: receives the token position each row checkpoints its recurrent state at
    /// (`0` for no checkpoint).
    pub checkpoints: &'a mut Tensor,
    /// `[fields, rows]` I64: receives the byte offset of the ring page that holds each row's
    /// state of each layer field (`rotation`), `u64::MAX` for none.
    pub state_pages: &'a mut Tensor,
    /// `[fields, rows]` I64: receives the byte offset of the page each row's checkpoint of each
    /// layer field goes into, `u64::MAX` where the row keeps none.
    pub checkpoint_pages: &'a mut Tensor,
    /// `[rows]` U32: receives each row's refusals, 0 for none. Bit 0 is set for a row a token of
    /// which, placed on the device, names an entry it may not write (past the table, without a
    /// page, or whose writable bit is clear) and so writes nothing; bit 1 for a row an entry of
    /// which, of `tables` or of `state_tables`, names a page whose bytes reach past `bound`,
    /// or a spare ring page outside the step pages, which takes no slot or page, and for a row
    /// of more tokens than its ring holds pages for. The base fails the row's call on either.
    pub refused: &'a mut Tensor,
    /// The positions of a page of `tables`, and between two columns of `state_tables`.
    pub page: usize,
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
    /// `[tokens]` I32: receives each token's row of the draft distributions, the one its draft
    /// was drawn from (`draft_rows[t]` of the module documentation), −1 for none.
    pub draft_rows: &'a mut Tensor,
    /// `[3]` I64, read when the operator runs, never when it is recorded, since the arena
    /// gives memory back and takes it again between the replays of one graph: the bytes of the
    /// device arena, from its start, that a table entry may name (the region's pages the arena
    /// holds now), then the first byte and the end of the mapped step pages the `spares` lie
    /// in.
    pub bound: &'a Tensor,
    /// `[fields]` I64: the bytes of a page of each layer field; an entry of field `f` names the
    /// bytes from `index · state_aligns[f]` on.
    pub state_bytes: &'a Tensor,
    /// `[fields, slots − 1, R − 1]` I64: the byte offsets of each request slot's spare pages
    /// of each layer field, ring pages `1 .. R` (module documentation), each inside the mapped
    /// step pages `[bound[1], bound[2])`. `R` is the ring's pages, at least the tokens of a row
    /// of the deployment's widest stride; a runner of no strided step keeps rings of one page
    /// (`R − 1 = 0`).
    pub spares: &'a Tensor,
    /// `[slots]` U32: the ring page that holds each slot's state, 0 the live block.
    pub rotation: &'a Tensor,
    /// `[fields, tokens]` I64 for a step that keeps the state after each token (a stride above
    /// one), `[fields, 0]` otherwise: receives the ring page that keeps each token's state after
    /// it (module documentation), `u64::MAX` past its row's tokens and for a row of no live
    /// page. A page outside its bound refuses the row (bit 1 of `refused`), as does a row of
    /// more tokens than its ring holds.
    pub step_pages: &'a mut Tensor,
    /// The byte alignment of a page of `tables`, which an entry counts in.
    pub align: usize,
    /// The bytes of a page of `tables`: an entry names the bytes from `index · align` on.
    pub page_bytes: usize,
}

impl Op for PrepareInputs {
    const NAME: &'static str = crate::abi::OP_PREPARE_INPUTS;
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
            Arg::Read(arguments.tables),
            Arg::Read(arguments.writable),
            Arg::Read(arguments.seeds),
            Arg::Read(arguments.state_tables),
            Arg::Read(arguments.state_aligns),
            Arg::Write(arguments.ids),
            Arg::Write(arguments.parents),
            Arg::Write(arguments.positions),
            Arg::Write(arguments.slots),
            Arg::Write(arguments.draws),
            Arg::Write(arguments.seq_lens),
            Arg::Write(arguments.checkpoints),
            Arg::Write(arguments.state_pages),
            Arg::Write(arguments.checkpoint_pages),
            Arg::Write(arguments.refused),
            Arg::from(arguments.page),
            Arg::Read(arguments.staged_following),
            Arg::Write(arguments.following),
            Arg::Write(arguments.drawn),
            Arg::Write(arguments.draft_rows),
            Arg::Read(arguments.bound),
            Arg::Read(arguments.state_bytes),
            Arg::Read(arguments.spares),
            Arg::Read(arguments.rotation),
            Arg::Write(arguments.step_pages),
            Arg::from(arguments.align),
            Arg::from(arguments.page_bytes),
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
            tables,
            writable,
            seeds,
            state_tables,
            state_aligns,
            ids,
            parents,
            positions,
            slots,
            draws,
            seq_lens,
            checkpoints,
            state_pages,
            checkpoint_pages,
            refused,
            page,
            staged_following,
            following,
            drawn,
            draft_rows,
            bound,
            state_bytes,
            spares,
            rotation,
            step_pages,
            align,
            page_bytes,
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
            tables: tables.read()?,
            writable: writable.read()?,
            seeds: seeds.read()?,
            state_tables: state_tables.read()?,
            state_aligns: state_aligns.read()?,
            ids: ids.write()?,
            parents: parents.write()?,
            positions: positions.write()?,
            slots: slots.write()?,
            draws: draws.write()?,
            seq_lens: seq_lens.write()?,
            checkpoints: checkpoints.write()?,
            state_pages: state_pages.write()?,
            checkpoint_pages: checkpoint_pages.write()?,
            refused: refused.write()?,
            page: page.integer()?,
            staged_following: staged_following.read()?,
            following: following.write()?,
            drawn: drawn.write()?,
            draft_rows: draft_rows.write()?,
            bound: bound.read()?,
            state_bytes: state_bytes.read()?,
            spares: spares.read()?,
            rotation: rotation.read()?,
            step_pages: step_pages.write()?,
            align: align.integer()?,
            page_bytes: page_bytes.integer()?,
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
///              rotation[s] = (rotation[s] + 1 + path[a − 1]) % R
///                                                       when path[a − 1] < count − 1
/// proposal     future[s, 1..] = proposal[r]             future_parents[s, 1..] = proposal_parents[r] + 1
///              (unbound: u32::MAX and −1)
///              distributions[s] = proposal_distributions[r]   (either unbound: nothing)
/// history      history[s] = the last w ids of history[s] followed by the ids the row commits:
///              ids[first .. first + count] of a staged row, ids[first + path[k]] for k < a of a
///              device row (w = history's width; unbound: nothing)
/// row error    committed[r] = u32::MAX and nothing else: a device row whose standing tokens are
///              no root-to-node path (none standing included), or a token a row commits at or
///              above the vocabulary
/// ```
///
/// A penalty counts only for a row whose flags (`sampled[r, 2]`) set bit 0. `cache_from` and
/// `cache_into` hold −1 wherever they name no move.
///
/// `distributions` is the slots' draft distributions ([`PrepareArgs::draft_rows`]): a row that
/// installs its proposal installs the distributions its tokens were drawn from with it, so the
/// slot's next verification reads them in place ([`AcceptArgs::draft`]). Within a step the
/// verification reads a slot's distributions in its forward, and the commit, behind the forward
/// on the step's stream, writes the new ones.
///
/// `history` is the token history of a model whose layers read the ids before each token
/// (`base::token_history`): the ids before each slot's next token, which a step lends the model
/// as each row's ids before its first token. The commit advances it with the row's length, so a
/// verification's history stays on the device however many of its drafts stand.
///
/// A path that is a prefix of its row's tokens is already in place. A compacted path moves after
/// the commit: the base calls [`CompactEntries`] over every appended context with `cache_into`
/// and `cache_from`, and [`CommitEntries`] writes the standing drafts of the fields whose writer
/// keeps them ([`KeptEntries`], a path in place included) from the step's entries, so the slot's
/// `a` positions after its former length hold the path's entries. The state after the path's
/// last token needs no move: [`PrepareInputs`] kept it in a page of the slot's state ring (`R`
/// pages, [`PrepareArgs::spares`]), and the rotation names that page from now on.
///
/// [`Outputs::commit`]: crate::model::Outputs::commit
/// [`Outputs::propose`]: crate::model::Outputs::propose
pub struct Commit;

/// The arguments of [`Commit`]. `rows` counts the step's rows, `tokens` its tokens, `logits` its
/// logits rows, `slots` the request slots, and `width` the most tokens a slot's next step holds.
pub struct CommitArgs<'a> {
    /// `[rows, 6]` U32: the step's [`PrepareArgs::rows`], read for each row's slot (field 0,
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
    /// `[rows, width − 1, vocabulary]` F32: the distribution each proposed token was drawn from
    /// ([`Proposal::drawn_from`]); unbound when the function stated none.
    ///
    /// [`Proposal::drawn_from`]: crate::model::Proposal::drawn_from
    pub proposal_distributions: &'a Tensor,
    /// `[tokens]` I32: each token's rotary position ([`PrepareArgs::positions`]).
    pub positions: &'a Tensor,
    /// `[tokens]` I32: each token's draw position ([`PrepareArgs::drawn`]).
    pub drawn: &'a Tensor,
    /// `[tokens]` I32: each token's parent among its row's tokens ([`PrepareArgs::parents`]): the
    /// tree a device row's standing tokens are checked against.
    pub parents: &'a Tensor,
    /// `[tokens]` U32: each token's id ([`PrepareArgs::ids`]): the ids `history` takes of the
    /// positions a row commits.
    pub ids: &'a Tensor,
    /// `[slots + 1]` I32: each slot's length, the padding row's last.
    pub lengths: &'a mut Tensor,
    /// `[slots + 1, width]` U32: each slot's future tokens ([`PrepareArgs::future`]).
    pub future: &'a mut Tensor,
    /// `[slots + 1, width]` I32: each future token's parent ([`PrepareArgs::future_parents`]).
    pub future_parents: &'a mut Tensor,
    /// `[slots + 1, width − 1, vocabulary]` F32: the distribution each slot's proposed future
    /// tokens were drawn from; `None` where the slots keep none
    /// ([`Acceptance::keeps_distributions`]).
    pub distributions: Option<&'a mut Tensor>,
    /// `[slots + 1]` I32: the rotary position of each slot's first future token.
    pub logical: &'a mut Tensor,
    /// `[slots + 1]` I32: the draw position of each slot's first future token.
    pub sampling: &'a mut Tensor,
    /// `[slots, vocabulary]` I32: the times each token was committed for a slot, which biases its
    /// later sampling.
    pub penalties: &'a mut Tensor,
    /// `[slots + 1, w]` U32: the `w` token ids before each slot's first future token, the oldest
    /// first, for a model whose layers read token ids; `None` for a model that reads none.
    pub history: Option<&'a mut Tensor>,
    /// `[rows]` U32: the positions each row committed, `u32::MAX` for a row error; the host
    /// reads it back.
    pub committed: &'a mut Tensor,
    /// `[slots + 1]` U32: the ring page that holds each slot's recurrent state
    /// ([`PrepareArgs::rotation`]), advanced to the page after each row's last standing token.
    pub rotation: &'a mut Tensor,
    /// `[tokens]` I32: the step token whose entries each compacted position takes, −1 for none.
    pub cache_from: &'a mut Tensor,
    /// `[tokens]` I32: the step token whose position takes them, −1 for none.
    pub cache_into: &'a mut Tensor,
    /// The tokens the model chooses among; a committed token at or above it is a row error.
    pub vocabulary: usize,
    /// The pages of a slot's state ring (`R`, [`PrepareArgs::spares`]); 1 for a model that
    /// keeps no recurrent state, or a runner of no strided step.
    pub ring: usize,
}

impl Op for Commit {
    const NAME: &'static str = crate::abi::OP_COMMIT;
    type Args<'a> = CommitArgs<'a>;

    /// The tensors read, those written, then the vocabulary and the ring's pages. A tensor that may be unbound
    /// (`commit`, `proposal`, `proposal_parents`, `proposal_distributions`) crosses as
    /// [`Arg::read_bound`], and the distributions and the history as [`Arg::write_bound`]: the
    /// integer 0 when unbound.
    fn arguments<'a>(arguments: &'a mut CommitArgs<'_>) -> Vec<Arg<'a>> {
        vec![
            Arg::Read(arguments.rows),
            Arg::Read(arguments.sampled),
            Arg::Read(arguments.tokens),
            Arg::read_bound(arguments.commit),
            Arg::read_bound(arguments.proposal),
            Arg::read_bound(arguments.proposal_parents),
            Arg::read_bound(arguments.proposal_distributions),
            Arg::Read(arguments.positions),
            Arg::Read(arguments.drawn),
            Arg::Read(arguments.parents),
            Arg::Read(arguments.ids),
            Arg::Write(arguments.lengths),
            Arg::Write(arguments.future),
            Arg::Write(arguments.future_parents),
            Arg::write_bound(arguments.distributions.as_deref_mut()),
            Arg::Write(arguments.logical),
            Arg::Write(arguments.sampling),
            Arg::Write(arguments.penalties),
            Arg::write_bound(arguments.history.as_deref_mut()),
            Arg::Write(arguments.committed),
            Arg::Write(arguments.rotation),
            Arg::Write(arguments.cache_from),
            Arg::Write(arguments.cache_into),
            Arg::from(arguments.vocabulary),
            Arg::from(arguments.ring),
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
            proposal_distributions,
            positions,
            drawn,
            parents,
            ids,
            lengths,
            future,
            future_parents,
            distributions,
            logical,
            sampling,
            penalties,
            history,
            committed,
            rotation,
            cache_from,
            cache_into,
            vocabulary,
            ring,
        ] = listed(Self::NAME, arguments)?;
        Ok(CommitArgs {
            rows: rows.read()?,
            sampled: sampled.read()?,
            tokens: tokens.read()?,
            commit: commit.bound()?,
            proposal: proposal.bound()?,
            proposal_parents: proposal_parents.bound()?,
            proposal_distributions: proposal_distributions.bound()?,
            positions: positions.read()?,
            drawn: drawn.read()?,
            parents: parents.read()?,
            ids: ids.read()?,
            lengths: lengths.write()?,
            future: future.write()?,
            future_parents: future_parents.write()?,
            distributions: distributions.bound_mut()?,
            logical: logical.write()?,
            sampling: sampling.write()?,
            penalties: penalties.write()?,
            history: history.bound_mut()?,
            committed: committed.write()?,
            rotation: rotation.write()?,
            cache_from: cache_from.write()?,
            cache_into: cache_into.write()?,
            vocabulary: vocabulary.integer()?,
            ring: ring.integer()?,
        })
    }
}

/// Moves the entries of the compacted paths of every appended context ([`Commit`]): for every
/// view `v` and every step token `j` whose `into[j]` and `from[j]` are both non-negative, the
/// entry at cache slot `slots[v][from[j]]` of view `v` goes to cache slot `slots[v][into[j]]`. The
/// views are the contexts' fields other than those whose writer keeps a verification's drafts
/// ([`KeptEntries`]), whose standing drafts [`CommitEntries`] writes from the step's entries. A
/// view is one field of one layer of one context addressed by cache slot, `[units, page, entry]`,
/// slot `u · page + o` being `view[u, o]`, `u` a page's index in the device arena at the page's
/// alignment; it is written in place.
///
/// Within a row the moves apply in increasing `j`, one after another: a path's `k`-th token
/// moves from row index `path[k] ≥ k` to `k`, so no move reads a position an earlier move of its
/// row wrote. Rows and views move in parallel; an inert row (slot `u32::MAX`) moves nothing.
///
/// The base calls it once after [`Commit`], over every such field of every layer of every
/// appended context, each view with the slots its layer's tokens write under its context's own
/// page table: one call serves the commit's moves in every context, and a step whose paths all
/// stand as prefixes (every `into[j]` −1, as in a chain) moves nothing.
pub struct CompactEntries;

/// The arguments of [`CompactEntries`].
pub struct CompactEntriesArgs<'a> {
    /// The fields of every layer of every appended context, each a `[units, page, entry]` view
    /// addressed by cache slot, written in place.
    pub views: Vec<&'a mut Tensor>,
    /// `[tokens]` U32, one for each of `views` in its order: the cache slot each of the step's
    /// tokens writes in the view's layer of its context (that layer's row of the context's
    /// [`PrepareArgs::slots`]).
    pub slots: Vec<&'a Tensor>,
    /// `[rows, 6]` U32: the step's [`PrepareArgs::rows`], read for each row's slot (field 0),
    /// first token (1) and count (2).
    pub rows: &'a Tensor,
    /// `[tokens]` I32: the step token whose position takes the entries
    /// ([`CommitArgs::cache_into`]), −1 for none.
    pub into: &'a Tensor,
    /// `[tokens]` I32: the step token whose entries it takes ([`CommitArgs::cache_from`]), −1
    /// for none.
    pub from: &'a Tensor,
}

impl Op for CompactEntries {
    const NAME: &'static str = crate::abi::OP_COMPACT_ENTRIES;
    type Args<'a> = CompactEntriesArgs<'a>;

    /// The base lists a list of tensors as its length and then each tensor: the views, the
    /// slots, then the rows and the two token columns.
    fn arguments<'a>(arguments: &'a mut CompactEntriesArgs<'_>) -> Vec<Arg<'a>> {
        let mut listed = vec![Arg::from(arguments.views.len())];
        listed.extend(arguments.views.iter_mut().map(|view| Arg::Write(view)));
        listed.push(Arg::from(arguments.slots.len()));
        listed.extend(arguments.slots.iter().map(|slots| Arg::Read(slots)));
        listed.push(Arg::Read(arguments.rows));
        listed.push(Arg::Read(arguments.into));
        listed.push(Arg::Read(arguments.from));
        listed
    }

    fn from_arguments<'a>(arguments: Vec<Arg<'a>>) -> Result<CompactEntriesArgs<'a>> {
        let malformed = || {
            crate::Error::new(
                "`compact_entries` takes [n, views…, n, slots…, rows, into, from], a slots \
                 column for each view",
            )
        };

        let mut listed = arguments.into_iter();
        let count = listed.next().ok_or_else(malformed)?.integer::<usize>()?;
        let views = (0..count)
            .map(|_| listed.next().ok_or_else(malformed)?.write())
            .collect::<Result<Vec<_>>>()?;
        if listed.next().ok_or_else(malformed)?.integer::<usize>()? != count {
            return Err(malformed());
        }
        let slots = (0..count)
            .map(|_| listed.next().ok_or_else(malformed)?.read())
            .collect::<Result<Vec<_>>>()?;
        let rows = listed.next().ok_or_else(malformed)?.read()?;
        let into = listed.next().ok_or_else(malformed)?.read()?;
        let from = listed.next().ok_or_else(malformed)?.read()?;
        if listed.next().is_some() {
            return Err(malformed());
        }

        Ok(CompactEntriesArgs {
            views,
            slots,
            rows,
            into,
            from,
        })
    }
}

/// Writes the drafts that stand of one appended context's fields stored in E4M3 ([`Commit`]):
/// the commit of a verification's quantized entries. A field's writer quantizes a draft (a token
/// past the first of its row's span) at its block's scale without growing it, and keeps its
/// unquantized entry in the step's entries (`context::Pages::entries`); this operator writes
/// each draft that stands from them, with the scale growth of a certain entry, so the entries a
/// block commits depend on no draft the step rejects.
///
/// Row `r` (`rows[r]`: slot, first token, count) stands `a = committed[r]` tokens, its first the
/// anchor the forward already wrote; each draft `k` of `1 .. a` is written at the cache slot
/// `slots[l, first + k]` of its view's layer `l` from the step entry of token
/// `from[first + k]` where that is non-negative (a compacted path) and of token `first + k`
/// otherwise. A row error (`u32::MAX`) and an inert row (slot `u32::MAX`) write nothing. The
/// drafts of a block are written together, in position order:
///
/// ```text
/// proposed = max(|standing drafts of the block|) / 448
/// scale    = max(scale, proposed)   when the block's first draft is past its first position
///            proposed               otherwise (the block holds nothing it commits before it)
/// block    = e4m3(block · old scale / scale)                       when the scale grew
/// draft    = e4m3(clamp(entry / scale, ±448))
/// ```
///
/// and the block's written flag raised. A block none of whose drafts stand is not touched.
///
/// The base calls it after [`Commit`] for a step of a stride above one, once for each appended
/// context that stores a field in E4M3 and whose writer keeps the drafts ([`KeptEntries`]), over
/// the views of those fields; [`CompactEntries`] moves the entries of the context's other fields.
pub struct CommitEntries;

/// The arguments of [`CommitEntries`].
pub struct CommitEntriesArgs<'a> {
    /// The context's E4M3 fields of every layer, each a `[units, page, entry]` view addressed by
    /// cache slot, written in place: layer 0's fields, then layer 1's, the same count each, so
    /// view `v` lies in layer `v / (views / layers)`.
    pub views: Vec<&'a mut Tensor>,
    /// `[units]` F32 of each view: its blocks' scales.
    pub scales: Vec<&'a mut Tensor>,
    /// `[tokens, entry]` F32 of each view: the step's entries of its field and layer.
    pub entries: Vec<&'a Tensor>,
    /// `[units]` U8: the blocks' written flags, which the context's fields share.
    pub written: &'a mut Tensor,
    /// `[rows, 6]` U32: the step's [`PrepareArgs::rows`], read for each row's slot (field 0),
    /// first token (1) and count (2).
    pub rows: &'a Tensor,
    /// `[layers, tokens]` U32: the cache slot each of the step's tokens writes of this context in
    /// each layer of the views ([`PrepareArgs::slots`]).
    pub slots: &'a Tensor,
    /// `[rows]` U32: the tokens each row commits ([`CommitArgs::committed`]).
    pub committed: &'a Tensor,
    /// `[tokens]` I32: the step token whose entry each token's position takes
    /// ([`CommitArgs::cache_from`]), −1 for its own.
    pub from: &'a Tensor,
}

impl Op for CommitEntries {
    const NAME: &'static str = crate::abi::OP_COMMIT_ENTRIES;
    type Args<'a> = CommitEntriesArgs<'a>;

    /// The base lists each list of tensors as its length and then each tensor: the views, their
    /// scales and their entries; then the written flags, the rows, the slots, the committed
    /// counts and the token sources.
    fn arguments<'a>(arguments: &'a mut CommitEntriesArgs<'_>) -> Vec<Arg<'a>> {
        let mut listed = vec![Arg::from(arguments.views.len())];
        listed.extend(arguments.views.iter_mut().map(|view| Arg::Write(view)));
        listed.push(Arg::from(arguments.scales.len()));
        listed.extend(arguments.scales.iter_mut().map(|scales| Arg::Write(scales)));
        listed.push(Arg::from(arguments.entries.len()));
        listed.extend(arguments.entries.iter().map(|entries| Arg::Read(entries)));
        listed.push(Arg::Write(arguments.written));
        listed.push(Arg::Read(arguments.rows));
        listed.push(Arg::Read(arguments.slots));
        listed.push(Arg::Read(arguments.committed));
        listed.push(Arg::Read(arguments.from));
        listed
    }

    fn from_arguments<'a>(arguments: Vec<Arg<'a>>) -> Result<CommitEntriesArgs<'a>> {
        let malformed = || {
            crate::Error::new(
                "`commit_entries` takes [n, views…, n, scales…, n, entries…, written, rows, \
                 slots, committed, from], the same n each",
            )
        };

        let mut listed = arguments.into_iter();
        let count = listed.next().ok_or_else(malformed)?.integer::<usize>()?;
        let views = (0..count)
            .map(|_| listed.next().ok_or_else(malformed)?.write())
            .collect::<Result<Vec<_>>>()?;
        if listed.next().ok_or_else(malformed)?.integer::<usize>()? != count {
            return Err(malformed());
        }
        let scales = (0..count)
            .map(|_| listed.next().ok_or_else(malformed)?.write())
            .collect::<Result<Vec<_>>>()?;
        if listed.next().ok_or_else(malformed)?.integer::<usize>()? != count {
            return Err(malformed());
        }
        let entries = (0..count)
            .map(|_| listed.next().ok_or_else(malformed)?.read())
            .collect::<Result<Vec<_>>>()?;
        let written = listed.next().ok_or_else(malformed)?.write()?;
        let rows = listed.next().ok_or_else(malformed)?.read()?;
        let slots = listed.next().ok_or_else(malformed)?.read()?;
        let committed = listed.next().ok_or_else(malformed)?.read()?;
        let from = listed.next().ok_or_else(malformed)?.read()?;
        if listed.next().is_some() {
            return Err(malformed());
        }

        Ok(CommitEntriesArgs {
            views,
            scales,
            entries,
            written,
            rows,
            slots,
            committed,
            from,
        })
    }
}

/// Writes whether the writer of an appended context's field keeps a verification's drafts in the
/// step's entries for [`CommitEntries`] (`kept[0] = 1`), or writes them final where they lie
/// (`0`). The writer decides this from the field's pages, the element type of the rows it writes
/// and the rank's kernels alone, the same for every step, so the base asks once for each
/// appended context that stores a field in E4M3, before its first step: for a context whose
/// writer keeps none, it allocates no step entries and calls no [`CommitEntries`], and
/// [`CompactEntries`] moves the field's entries as it moves the others'.
///
/// The package that registers the field's writer (the paged-attention kernels' `KvWrite`)
/// answers it.
pub struct KeptEntries;

/// The arguments of [`KeptEntries`].
pub struct KeptEntriesArgs<'a> {
    /// One layer's pages of the field, `[units, page, ..extents]` in the element type the cache
    /// stores it in: read for its shape and type only.
    pub pages: &'a Tensor,
    /// `[1, ..extents]` in the element type the field's rows are written from: read for its type
    /// only.
    pub rows: &'a Tensor,
    /// `[1]` U8, written: 1 when the writer keeps a verification's drafts, 0 when it writes them
    /// final.
    pub kept: &'a mut Tensor,
}

impl Op for KeptEntries {
    const NAME: &'static str = "kept_entries";
    type Args<'a> = KeptEntriesArgs<'a>;

    fn arguments<'a>(arguments: &'a mut KeptEntriesArgs<'_>) -> Vec<Arg<'a>> {
        vec![
            Arg::Read(arguments.pages),
            Arg::Read(arguments.rows),
            Arg::Write(arguments.kept),
        ]
    }

    fn from_arguments<'a>(arguments: Vec<Arg<'a>>) -> Result<KeptEntriesArgs<'a>> {
        let [pages, rows, kept] = listed(Self::NAME, arguments)?;
        Ok(KeptEntriesArgs {
            pages: pages.read()?,
            rows: rows.read()?,
            kept: kept.write()?,
        })
    }
}

/// Judges which proposed tokens of a verification step stand, by [`AcceptArgs::rule`]: over
/// chains and trees by the target's choices or the synthetic rates, and over chains by the
/// target's and the drafter's distributions (speculative sampling, block verification).
pub struct Accept;

pub struct AcceptArgs<'a> {
    /// `[tokens]` U32: the target's chosen token at each position of the step; read by the
    /// equality and synthetic rules, unbound under a rule that reads the distributions.
    pub chosen: &'a Tensor,
    /// `[tokens]` U32: the step's input token ids (`Batch::ids`).
    pub ids: &'a Tensor,
    /// `[tokens]` I32: each token's parent among its row's tokens (`Batch::parents`), `-1` for
    /// the root and for columns carrying no proposal.
    pub parents: &'a Tensor,
    /// `[rows + 1]` U32: where each row's tokens begin in `ids`/`chosen`/`parents`, with the
    /// total after the last (`Batch::offsets`).
    pub offsets: &'a Tensor,
    /// The rule the drafts are judged by.
    pub rule: Rule,
    /// `[drafts]` F32: conditional acceptance rates per draft depth (`0..drafts`), read by
    /// [`Rule::Synthetic`] alone.
    pub rates: &'a Tensor,
    /// `[2, tokens]` F32: the step's Philox uniform draws (`Batch::draws`): row 1 a draft's
    /// acceptance draw at its parent, row 0 the draw of the token a distribution rule commits
    /// after the drafts that stand.
    pub draws: &'a Tensor,
    /// `[tokens, vocabulary]` F32: the target's distribution at each position, the one its
    /// sampler draws from under the request's sampling parameters; unbound under a rule that
    /// reads none ([`Rule::reads_distributions`]).
    pub target: &'a Tensor,
    /// `[entries, vocabulary]` F32: the distributions the drafts were drawn from, read in place
    /// at `draft_rows` (`Batch::draft`, the slots' draft distributions the base keeps); unbound
    /// for a drafter that proposes its argmax, whose distribution is one-hot at each draft.
    pub draft: &'a Tensor,
    /// `[tokens]` I32: each token's row of `draft`, the distribution it was drawn from, −1 for
    /// none (`Batch::draft_rows`); read with `draft`. A draft without a row ends its row's chain.
    pub draft_rows: &'a Tensor,
    /// `[tokens]` U32: receives `1` for every standing (committed) position and `0` for every
    /// rejected or padding position.
    pub commit: &'a mut Tensor,
    /// `[tokens]` U32: receives each position's committed token (`ids[start + c]` when position
    /// `k` has standing child `c`, else the token `k` commits after it: `chosen[start + k]`, or
    /// the token a distribution rule draws).
    pub committed: &'a mut Tensor,
}

impl Op for Accept {
    const NAME: &'static str = "accept";
    type Args<'a> = AcceptArgs<'a>;

    fn arguments<'a>(arguments: &'a mut AcceptArgs<'_>) -> Vec<Arg<'a>> {
        vec![
            Arg::read_bound(arguments.chosen),
            Arg::Read(arguments.ids),
            Arg::Read(arguments.parents),
            Arg::Read(arguments.offsets),
            Arg::from(arguments.rule.code()),
            Arg::Read(arguments.rates),
            Arg::Read(arguments.draws),
            Arg::read_bound(arguments.target),
            Arg::read_bound(arguments.draft),
            Arg::read_bound(arguments.draft_rows),
            Arg::Write(arguments.commit),
            Arg::Write(arguments.committed),
        ]
    }

    fn from_arguments<'a>(arguments: Vec<Arg<'a>>) -> Result<AcceptArgs<'a>> {
        let [
            chosen,
            ids,
            parents,
            offsets,
            rule,
            rates,
            draws,
            target,
            draft,
            draft_rows,
            commit,
            committed,
        ] = listed(Self::NAME, arguments)?;
        Ok(AcceptArgs {
            chosen: chosen.bound()?,
            ids: ids.read()?,
            parents: parents.read()?,
            offsets: offsets.read()?,
            rule: Rule::of(rule.integer()?)?,
            rates: rates.read()?,
            draws: draws.read()?,
            target: target.bound()?,
            draft: draft.bound()?,
            draft_rows: draft_rows.bound()?,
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
                Arg::Clobber(tensor) => ("clobber", i128::from(tensor.handle())),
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
        let mut held = tensors::<32>();
        let [
            lengths,
            future,
            future_parents,
            logical,
            sampling,
            rows,
            staged,
            staged_positions,
            tables,
            writable,
            seeds,
            state_tables,
            state_aligns,
            ids,
            parents,
            positions,
            slots,
            draws,
            seq_lens,
            checkpoints,
            state_pages,
            checkpoint_pages,
            refused,
            staged_following,
            following,
            drawn,
            draft_rows,
            bound,
            state_bytes,
            spares,
            rotation,
            step_pages,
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
            tables,
            writable,
            seeds,
            state_tables,
            state_aligns,
            ids,
            parents,
            positions,
            slots,
            draws,
            seq_lens,
            checkpoints,
            state_pages,
            checkpoint_pages,
            refused,
            page: 16,
            staged_following,
            following,
            drawn,
            draft_rows,
            bound,
            state_bytes,
            spares,
            rotation,
            step_pages,
            align: 4096,
            page_bytes: 12288,
        };

        // The 13 tensors read, the 10 written and the page, then the following token's tensor
        // read and the three written, then the arena's bound, the state page bytes, the spare
        // pages and the rotation read, the step pages written, and the KV page's alignment and
        // bytes.
        let list = PrepareInputs::arguments(&mut arguments);
        let runs = [
            Run::Read(13),
            Run::Write(10),
            Run::Integer(16),
            Run::Read(1),
            Run::Write(3),
            Run::Read(4),
            Run::Write(1),
            Run::Integer(4096),
            Run::Integer(12288),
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
            read.tables.handle(),
            read.writable.handle(),
            read.seeds.handle(),
            read.state_tables.handle(),
            read.state_aligns.handle(),
            read.ids.handle(),
            read.parents.handle(),
            read.positions.handle(),
            read.slots.handle(),
            read.draws.handle(),
            read.seq_lens.handle(),
            read.checkpoints.handle(),
            read.state_pages.handle(),
            read.checkpoint_pages.handle(),
            read.refused.handle(),
            read.staged_following.handle(),
            read.following.handle(),
            read.drawn.handle(),
            read.draft_rows.handle(),
            read.bound.handle(),
            read.state_bytes.handle(),
            read.spares.handle(),
            read.rotation.handle(),
            read.step_pages.handle(),
        ];
        assert_eq!(fields, std::array::from_fn(|index| index as u32 + 1));
        assert_eq!(read.page, 16);
        assert_eq!((read.align, read.page_bytes), (4096, 12288));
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
            proposal_distributions,
            positions,
            drawn,
            parents,
            ids,
            lengths,
            future,
            future_parents,
            distributions,
            logical,
            sampling,
            penalties,
            history,
            committed,
            rotation,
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
            proposal_distributions,
            positions,
            drawn,
            parents,
            ids,
            lengths,
            future,
            future_parents,
            distributions: Some(distributions),
            logical,
            sampling,
            penalties,
            history: Some(history),
            committed,
            rotation,
            cache_from,
            cache_into,
            vocabulary: 151_936,
            ring: 4,
        };

        // The 11 tensors read, the 12 written, then the vocabulary and the ring's pages.
        let list = Commit::arguments(&mut arguments);
        let runs = [
            Run::Read(11),
            Run::Write(12),
            Run::Integer(151_936),
            Run::Integer(4),
        ];
        assert_eq!(described(&list), expected(&runs));

        let read = Commit::from_arguments(list).unwrap();
        let fields = [
            read.rows.handle(),
            read.sampled.handle(),
            read.tokens.handle(),
            read.commit.handle(),
            read.proposal.handle(),
            read.proposal_parents.handle(),
            read.proposal_distributions.handle(),
            read.positions.handle(),
            read.drawn.handle(),
            read.parents.handle(),
            read.ids.handle(),
            read.lengths.handle(),
            read.future.handle(),
            read.future_parents.handle(),
            read.distributions
                .as_ref()
                .map_or(0, |table| table.handle()),
            read.logical.handle(),
            read.sampling.handle(),
            read.penalties.handle(),
            read.history.as_ref().map_or(0, |history| history.handle()),
            read.committed.handle(),
            read.rotation.handle(),
            read.cache_from.handle(),
            read.cache_into.handle(),
        ];
        assert_eq!(fields, std::array::from_fn(|index| index as u32 + 1));
        assert_eq!((read.vocabulary, read.ring), (151_936, 4));
    }

    #[test]
    fn commit_carries_the_tensors_a_step_lends_none_of_as_unbound() {
        // A step of a model without an overwritten context whose function stated no commit
        // flags and no proposal, of a model that reads no token ids, over slots that keep no
        // draft distributions.
        let mut held = tensors::<17>();
        let [
            rows,
            sampled,
            tokens,
            positions,
            drawn,
            parents,
            ids,
            lengths,
            future,
            future_parents,
            logical,
            sampling,
            penalties,
            committed,
            rotation,
            cache_from,
            cache_into,
        ] = &mut held;
        let unbound = [(); 4].map(|()| Tensor::unbound());
        let [commit, proposal, proposal_parents, proposal_distributions] = &unbound;
        let mut arguments = CommitArgs {
            rows,
            sampled,
            tokens,
            commit,
            proposal,
            proposal_parents,
            proposal_distributions,
            positions,
            drawn,
            parents,
            ids,
            lengths,
            future,
            future_parents,
            distributions: None,
            logical,
            sampling,
            penalties,
            history: None,
            committed,
            rotation,
            cache_from,
            cache_into,
            vocabulary: 32,
            ring: 1,
        };

        // Each unbound tensor crosses as the integer 0, which names no handle.
        let list = Commit::arguments(&mut arguments);
        let runs = [
            Run::Read(3),
            Run::Integer(0),
            Run::Integer(0),
            Run::Integer(0),
            Run::Integer(0),
            Run::Read(4),
            Run::Write(3),
            Run::Integer(0),
            Run::Write(3),
            Run::Integer(0),
            Run::Write(4),
            Run::Integer(32),
            Run::Integer(1),
        ];
        assert_eq!(described(&list), expected(&runs));

        let read = Commit::from_arguments(list).unwrap();
        assert!(!read.commit.is_bound());
        assert!(!read.proposal.is_bound());
        assert!(!read.proposal_parents.is_bound());
        assert!(!read.proposal_distributions.is_bound());
        assert!(read.distributions.is_none());
        assert!(read.history.is_none());
        assert_eq!(
            (read.tokens.handle(), read.positions.handle()),
            (3, 4),
            "the bound tensors around them keep their places"
        );
        assert_eq!(read.cache_into.handle(), 17);
    }

    #[test]
    fn compact_entries_lists_its_views_and_their_slots_and_reads_each_back_in_order() {
        let mut held = tensors::<7>();
        let [first, second, first_slots, second_slots, rows, into, from] = &mut held;
        let views: Vec<&mut Tensor> = vec![first, second];
        let mut arguments = CompactEntriesArgs {
            views,
            slots: vec![first_slots, second_slots],
            rows,
            into,
            from,
        };

        // The count of views and the views written, the count of slots columns and the columns,
        // then the rows and two token columns.
        let list = CompactEntries::arguments(&mut arguments);
        let runs = [
            Run::Integer(2),
            Run::Write(2),
            Run::Integer(2),
            Run::Read(5),
        ];
        assert_eq!(described(&list), expected(&runs));

        let read = CompactEntries::from_arguments(list).unwrap();
        let views: Vec<u32> = read.views.iter().map(|view| view.handle()).collect();
        assert_eq!(views, [1, 2]);
        let slots: Vec<u32> = read.slots.iter().map(|slots| slots.handle()).collect();
        assert_eq!(slots, [3, 4]);
        let columns = [read.rows.handle(), read.into.handle(), read.from.handle()];
        assert_eq!(columns, [5, 6, 7]);
    }

    #[test]
    fn compact_entries_refuses_a_list_of_more_views_than_it_holds() {
        let mut held = tensors::<5>();
        let [view, slots, rows, into, from] = &mut held;

        // A count of two views over a list holding one: the slots count would be read as a view.
        let list = vec![
            Arg::from(2_usize),
            Arg::Write(view),
            Arg::from(1_usize),
            Arg::Read(slots),
            Arg::Read(rows),
            Arg::Read(into),
            Arg::Read(from),
        ];
        assert!(CompactEntries::from_arguments(list).is_err());
    }

    #[test]
    fn compact_entries_refuses_views_without_a_slots_column_each() {
        let mut held = tensors::<6>();
        let [first, second, slots, rows, into, from] = &mut held;

        // Two views and one slots column: the second view would move under no slots.
        let list = vec![
            Arg::from(2_usize),
            Arg::Write(first),
            Arg::Write(second),
            Arg::from(1_usize),
            Arg::Read(slots),
            Arg::Read(rows),
            Arg::Read(into),
            Arg::Read(from),
        ];
        assert!(CompactEntries::from_arguments(list).is_err());
    }

    #[test]
    fn commit_entries_lists_each_view_with_its_scales_and_entries() {
        let mut held = tensors::<11>();
        let [k, v, ks, vs, ke, ve, written, rows, slots, committed, from] = &mut held;
        let mut arguments = CommitEntriesArgs {
            views: vec![k, v],
            scales: vec![ks, vs],
            entries: vec![ke, ve],
            written,
            rows,
            slots,
            committed,
            from,
        };

        // Each list's count and tensors: the views and their scales written, their entries read;
        // then the written flags, the rows, slots, committed counts and token sources.
        let list = CommitEntries::arguments(&mut arguments);
        let runs = [
            Run::Integer(2),
            Run::Write(2),
            Run::Integer(2),
            Run::Write(2),
            Run::Integer(2),
            Run::Read(2),
            Run::Write(1),
            Run::Read(4),
        ];
        assert_eq!(described(&list), expected(&runs));

        let read = CommitEntries::from_arguments(list).unwrap();
        let handles =
            |tensors: &[&mut Tensor]| -> Vec<u32> { tensors.iter().map(|t| t.handle()).collect() };
        assert_eq!(handles(&read.views), vec![1, 2]);
        assert_eq!(handles(&read.scales), vec![3, 4]);
        let entries: Vec<u32> = read.entries.iter().map(|t| t.handle()).collect();
        assert_eq!(entries, [5, 6]);
        let columns = [
            read.written.handle(),
            read.rows.handle(),
            read.slots.handle(),
            read.committed.handle(),
            read.from.handle(),
        ];
        assert_eq!(columns, [7, 8, 9, 10, 11]);
    }
}
