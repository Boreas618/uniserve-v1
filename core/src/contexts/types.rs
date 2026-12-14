use core::cmp::Ordering;

use vstd::prelude::*;

use crate::collections::{DenseMap, FifoQueue, TableKey};
use crate::key::Key;

use super::keys::{Chained, Digests};

verus! {

/// Token identifier in a request's token sequence.
pub type Token = u32;

/// How a declared context evolves across steps.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), serde(rename_all = "snake_case"))]
pub enum Kind {
    /// Positions are appended at the tail and never overwritten once written.
    Append,
    /// A single value is overwritten in place by every step and snapshotted at block boundaries.
    Overwrite,
}

/// Declaration of one context of a model (`Contexts.tla` `Kind`, `Window`, `ByContent`, `Ahead`,
/// `After`).
#[derive(Debug, PartialEq, Eq, Hash)]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Serialize, serde::Deserialize))]
pub struct ContextDecl {
    /// Logical name declared by the model (e.g. `"kv"`, `"mtp"`, `"recurrent"`, `"vision"`).
    pub name: String,
    pub kind: Kind,
    /// Sliding window in positions; `0` means unbounded retention.
    pub window: usize,
    /// When true, each appended position depends only on its own token input (`content`).
    pub by_content: bool,
    /// Bytes per position (for `Append`) or bytes per value (for `Overwrite`).
    pub bytes_per_position: u64,
    /// Positions past a step's bound the step writes in this appended context (a drafter's
    /// chain). They are reserved with the step, never published, and unwritten until a later
    /// step computes them. `0` for an overwritten context.
    pub ahead: usize,
    /// The tokens past a position its content depends on (an entry that embeds the token
    /// after it). A step chooses one token after its last position, so this is `0` or `1`;
    /// `0` for an overwritten or `content` context. Block keys cover these tokens too.
    pub after: usize,
}

/// Lifecycle state of a request slot in the context layer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RequestState {
    Waiting,
    Running,
    Done,
    /// The slot of an ended request whose `Forget` arrived; `AddRequest` reuses it.
    Free,
}

/// Cache key form for a shared block.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum KeyForm {
    Content,
    Prefix,
    Snapshot,
    /// The partial last block of an appended context, holding a request's committed positions
    /// past its last full block (`Contexts.tla` `TailKey`). A tail is a leaf: no key chains
    /// from it, and its form keeps its digest apart from every block key of the same prefix.
    /// A request that continues the same tokens clones it into a private block; none maps it.
    Tail,
}

/// The key of a shared block. The executable identity is the SHA-256 chain digest of
/// [`crate::key`] (`keys::block_digest`); the token preimage is ghost.
///
/// Named backend assumption H1: SHA-256 chain digests do not collide. The layer compares keys by
/// `(digest)` alone; its proofs hold every shared position a request maps to the block whose
/// digest equals the digest of the request's own key for it (C1), and H1 turns that equality of
/// digests into equality of the token preimages, hence of contents.
pub struct BlockKey {
    pub computation: Key,
    pub ctx: usize,
    pub form: KeyForm,
    pub digest: Key,
    pub(crate) tokens: Ghost<Seq<Token>>,
}

/// Specification view of a [`BlockKey`]'s preimage.
pub ghost struct SpecKey {
    pub computation: Key,
    pub ctx: nat,
    pub form: KeyForm,
    pub tokens: Seq<Token>,
}

/// Specification model of one context position's content.
pub ghost struct SpecContent {
    pub computation: Key,
    pub ctx: nat,
    pub tokens: Seq<Token>,
}

/// The preimage of a key the buffer pool states without one (`BlockKey::stated`): no
/// property is assumed of it.
pub uninterp spec fn stated_tokens(computation: Key, ctx: nat, form: KeyForm, digest: Seq<u8>) -> Seq<Token>;

impl BlockKey {
    pub open(crate) spec fn spec_view(&self) -> SpecKey {
        SpecKey { computation: self.computation, ctx: self.ctx as nat, form: self.form, tokens: self.tokens@ }
    }

    pub open(crate) spec fn spec_digest(&self) -> Key {
        self.digest
    }

    /// The key of a shared block the buffer pool names by its digest alone (a block another
    /// scheduler published, or one restored from a tier).
    pub fn stated(computation: Key, ctx: usize, form: KeyForm, digest: Key) -> (res: BlockKey)
        ensures
            res.spec_view() == (SpecKey {
                computation,
                ctx: ctx as nat,
                form,
                tokens: stated_tokens(computation, ctx as nat, form, digest.0@),
            }),
            res.spec_digest() == digest,
    {
        BlockKey {
            computation,
            ctx,
            form,
            digest,
            tokens: Ghost(stated_tokens(computation, ctx as nat, form, digest.0@)),
        }
    }

    pub fn clone_key(&self) -> (res: BlockKey)
        ensures
            res.spec_view() == self.spec_view(),
            res.spec_digest() == self.spec_digest(),
    {
        BlockKey {
            computation: self.computation,
            ctx: self.ctx,
            form: self.form,
            digest: self.digest,
            tokens: self.tokens,
        }
    }
}

/// One block cell of a request's context table (`Contexts.tla` `None`, `Own`, `Ref(key)`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cell {
    /// The request holds no position of the block.
    Empty,
    /// The block's positions are private to the request; the buffer pool places their pages.
    Own,
    /// The block is the shared block of the request's group under this digest.
    Shared(Key),
}

/// A shared block the layer knows in one group, by its digest (`Contexts.tla` `shared`).
pub struct Shared {
    pub computation: Key,
    pub ctx: usize,
    pub form: KeyForm,
    /// The opaque page-set identity the buffer pool named for it (`Input::Learned`), if stated.
    pub id: Option<usize>,
    /// Whether this block currently sits inside a fenced arena byte range and must not be mapped
    /// by new admissions or resumptions (`Admit`), while existing holders remain untouched.
    pub fenced: bool,
    pub(crate) tokens: Ghost<Seq<Token>>,
    /// Ghost slot contents the block holds.
    pub(crate) val: Ghost<Seq<Option<SpecContent>>>,
}

impl Shared {
    pub open(crate) spec fn spec_key(&self) -> SpecKey {
        SpecKey { computation: self.computation, ctx: self.ctx as nat, form: self.form, tokens: self.tokens@ }
    }
}

/// In-flight step state for one running request (`Contexts.tla` `Picked` / `Forward`).
pub struct Step {
    /// Maximum position advance reserved at `Pick` time (`1 <= bound <= max_bound`) or `Import`
    /// time (through the record, within `max_len`).
    pub bound: usize,
    /// The reservation's upper position the buffer pool was asked to place (`Placed::through`).
    pub asked: usize,
    /// Whether the buffer pool placed the reservation (`Input::Placed`).
    pub placed: bool,
    /// Whether steps were in flight when this step reserved (it was pipelined behind them): each
    /// appended context's reservation then already reached its `ahead` past `asked - bound`. With
    /// `asked - bound` it fixes the context's reach before this step reserved, below which the
    /// buffer pool already held every private block (`spec_watermark`).
    pub pipelined: bool,
    /// Whether `Forward` has computed this step on device.
    pub forwarded: bool,
    /// Device committed position when this step ran (`0` until `forwarded`).
    pub base: usize,
    /// Exclusive upper position computed (`base + bound`, `0` until `forwarded`).
    pub top: usize,
    /// Committed position reached by this step (`base < committed_pos <= top`, `0` until `forwarded`).
    pub committed_pos: usize,
    /// The tokens this step's record holds past the record of the step before it (or the
    /// request's record): what `Forward` reported. Empty until `forwarded`.
    pub out: Vec<Token>,
    /// Ghost token sequence (length `top + 1`) the device computed positions past the committed
    /// ones over: its proposals and the token it sampled after them.
    pub(crate) inputs: Ghost<Seq<Token>>,
    /// Ghost record the step leaves (`Contexts.tla` step `out`): the previous record and `out`.
    pub(crate) record: Ghost<Seq<Token>>,
}

/// An input of a prompt (vLLM `PlaceholderRange` with the input's `mm_hash`): positions
/// `[offset, offset + length)` of the record are the rows the model's function `function`
/// computes for the input whose content digest is `digest`. The record's tokens there are the
/// placeholder the prompt's text stands at them; the keys of the blocks holding them cover the
/// digest and the rows (`keys::spec_rows`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Placeholder {
    /// The model function that computes the input's rows (an index into the deployment's
    /// function table).
    pub function: u32,
    /// The first position of the input's rows.
    pub offset: usize,
    /// The rows the input takes, one position each.
    pub length: usize,
    /// The digest of the input's content.
    pub digest: Key,
}

/// Half-open block index range `[start, end)` of appended context `context` whose shared blocks
/// the buffer pool already holds in place for the request (for example via `Request::Take` during
/// a same-layout continuation handoff).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CellRange {
    pub context: usize,
    pub start: usize,
    pub end: usize,
}

/// Request context record held inside [`Contexts`].
pub struct Request {
    pub state: RequestState,
    /// Committed token record (prompt followed by committed generated tokens).
    pub rec: Vec<Token>,
    /// The prompt's inputs, in the order of their positions; immutable while the request is
    /// registered.
    pub inputs: Vec<Placeholder>,
    /// The request's isolation key (an adapter's identity, a client's cache salt), fixed at
    /// `AddRequest`: the root of `chain`, so every key of the request's blocks covers it.
    pub(crate) salt: Ghost<Seq<u8>>,
    /// Whether the request skips reading the prefix cache (vLLM's
    /// `Request.skip_reading_prefix_cache`: a request whose cache policy reads nothing, or one
    /// that scores its prompt), fixed at `AddRequest`: it starts every admission at depth 0 and
    /// still publishes what it commits.
    pub skip_reading_prefix_cache: bool,
    /// Whether the request writes nothing to the prefix cache (a cache policy that writes
    /// nothing), fixed at `AddRequest`: its commits publish no block and take no snapshot, and the
    /// blocks they fill stay its own (`Contexts.tla` `NoWrite`).
    pub no_write: bool,
    /// Committed position currently held in this request's contexts.
    pub n: usize,
    /// Committed positions through which a commit handed the buffer pool every block the request
    /// filled in a context without a window. It equals `n` (an admission sets it to the depth the
    /// request starts at, and a request that gives its positions up returns it to `0`) except
    /// across commits that landed while publication was suspended (an uncommitted generation
    /// trial), which leave it where it was: the first commit after publication resumes
    /// publishes the blocks those commits kept private, from here on, so a trial's blocks leave
    /// the request's private (writable) pages once the trial ends rather than when the request
    /// does. A trial that is rolled back as untrusted preempts the request first, which gives
    /// those blocks up unpublished.
    pub published: usize,
    /// Group currently hosting this request's contexts.
    pub group: usize,
    /// `chain[k]`: the token chain digest of the record's first `k` blocks (`keys::chain_next`),
    /// for `k` in `0 ..= rec.len() / block_size`.
    pub chain: Vec<Key>,
    /// The digests of the record's blocks hashed with its chain off the layer's thread
    /// ([`Digests`]), kept while the request waits: its admission scans and maps its cached
    /// prefix with them when they are still of its record and the declaration.
    pub(crate) digests: Option<Digests>,
    /// `[ctx][block_idx]`: appended blocks and overwritten boundary snapshots.
    pub tab: Vec<Vec<Cell>>,
    /// `[ctx]`: active snapshot cell index for each `Kind::Overwrite` context (O(1) lookup for
    /// `land_snapshot`; populated on `Admit`, updated on `Commit`).
    pub(crate) snap_slot: Vec<Option<usize>>,
    /// `[ctx]`: whether the request holds the private value of each `Kind::Overwrite` context.
    pub live: Vec<bool>,
    /// FIFO queue of in-flight steps between `Pick` and `Commit`/`Discard`/`Withdraw`/`Fault`.
    pub steps: Vec<Step>,
    /// Ghost `[ctx][block_idx][slot]` contents of the request's private positions.
    pub(crate) pval: Ghost<Seq<Seq<Seq<Option<SpecContent>>>>>,
    /// Ghost `[ctx]` content of the request's private overwritten values.
    pub(crate) lval: Ghost<Seq<Option<SpecContent>>>,
}

/// Every input reaching [`Contexts`].
#[derive(Debug, PartialEq, Eq)]
pub enum Input {
    /// Register a waiting request with its home group, prompt tokens, placeholders, isolation key,
    /// prefix-cache flags, and optional precomputed chain in the lowest free slot or a new one.
    AddRequest(NewRequest),
    /// Admit waiting request `request`, mapping the deepest prefix all contexts reach.
    Admit { request: usize },
    /// Reserve `bound` positions for `request`'s next step past `upper(r)`, and each appended
    /// context's `ahead` past them.
    Pick { request: usize, bound: usize },
    /// P/D disaggregation: running request `request`, with no step in flight, reserves the
    /// positions past its committed ones through `through` (within its record) as one step that
    /// another host computed; it lands by `Placed`, `Forward` (the tokens that host committed
    /// past the record: one when `through` is the record's length, else none) and `Commit`,
    /// which publishes what it filled under the layer's own keys. Emits `Picked`.
    Import { request: usize, through: usize },
    /// The buffer pool placed every page of `request`'s oldest unplaced reservation, through
    /// position `through` (the reservation's `Picked::top`).
    Placed { request: usize, through: usize },
    /// The buffer pool could not place `request`'s unplaced reservations after migrating: the
    /// steps not placed are dropped and their positions released.
    Short { request: usize },
    /// Record device forward completion for `request`'s oldest unforwarded (placed) step,
    /// supplying the committed tokens emitted past `dev_rec(r)` (empty when
    /// `top < dev_rec.len()`, or `1..=(top - dev_rec.len() + 1)` tokens when
    /// `top >= dev_rec.len()`).
    Forward { request: usize, tokens: Vec<Token> },
    /// Land `request`'s oldest forwarded step (`steps[0]`), publishing filled blocks, taking the
    /// listed overwritten contexts' `snapshots` at the crossed committed boundary, and releasing
    /// positions past the remaining in-flight reservation. Any duplicate filled cell covered by
    /// `adopted` is already held shared in place by the buffer pool (for example via `Take`), so
    /// the cell transitions to `Cell::Shared` and counts as a holder instead of staying `Cell::Own`.
    Commit {
        request: usize,
        snapshots: Vec<usize>,
        adopted: Vec<CellRange>,
    },
    /// End waiting or running request `request`, whatever steps it has in flight (none of them
    /// commits), releasing all private positions.
    Discard { request: usize },
    /// Drop `request`'s newest step, which has not run, and release its reservation.
    Withdraw { request: usize },
    /// Running request `request`, whose committed positions end inside a block, publishes that
    /// partial last block of every appended context as a tail (`Contexts.tla` `KeepTail`), so
    /// that a request continuing its tokens (a migrated or resumed one) clones it instead of
    /// computing it again. Its cells are unchanged. A declaration with a context that takes no
    /// tail (an overwritten one, or one declared `content` or `after`) and a request that writes
    /// nothing keep none.
    KeepTail { request: usize },
    /// Preempt idle running request `request`, releasing private positions while keeping its
    /// token record.
    Preempt { request: usize },
    /// Reclaim unheld shared block `block` (the buffer pool's identity of it).
    Reclaim { block: usize },
    /// The buffer pool states it holds shared block `block` in `group` under `key`.
    Learned { group: usize, block: usize, key: BlockKey },
    /// The steps in flight on `group` are lost (a function trapped in them, or a rank of the
    /// group was lost): their writes are discarded; the group's running requests keep their
    /// committed positions unless a forwarded step overwrote an `Overwrite` context. Requests of
    /// other groups are untouched.
    Fault { group: usize },
    /// Replace the package computation digest (and optionally declarations) at a step boundary,
    /// dropping all running contexts. Returning to a prior computation digest maps blocks
    /// previously published under that digest again.
    Replace {
        /// Digest identifying the computation (weights, layout, and numerics) from this boundary on.
        computation: Key,
        /// Optional updated context declarations; `None` keeps existing declarations.
        decls: Option<Vec<ContextDecl>>,
    },
    /// Enable or suspend shared-cache publication (`Commit`, snapshots, and `KeepTail`): while
    /// suspended (an uncommitted generation trial), filled blocks stay private to their requests
    /// and never enter any group's shared catalogue.
    SetPublishing { publishing: bool },
    /// Marks (`fenced == true`) or unmarks (`fenced == false`) the shared block under `key` in
    /// `group` as fenced so new admissions/resumptions do not map it while existing holders stay
    /// untouched.
    SetFenced { group: usize, key: Key, fenced: bool },
    /// Move `request` to `group`, mapping shared blocks the group holds and copying the others.
    MoveGroup { request: usize, group: usize },
    /// A `Done` request's slot becomes reusable.
    Forget { request: usize },
    /// The buffer pool's copy of shared block `block` (its identity) of `group` to the host tier
    /// completed: the tier holds the block under its digest from now on.
    Store { group: usize, block: usize },
    /// The buffer pool loaded the tier's block under `digest` into `group`, under the identity
    /// `block`: the group knows it from now on, with the content the tier holds. Refused unless
    /// the tier holds `digest`, the group does not know it, and no block has the identity.
    Load { group: usize, block: usize, digest: Key },
    /// Evict unheld shared block `block` (the buffer pool's identity of it) to the host tier: it
    /// leaves its group, and the tier keeps its copy.
    Demote { block: usize },
    /// The buffer pool states that its host tier holds a block under `key` (`Contexts.tla`
    /// `TierLearned`): a copy another scheduler stored, with no identity in any group. The tier
    /// holds it from now on, as it holds a block this layer stored, until a `Load` states it in
    /// a group. Refused when the tier holds the digest, when the key names an undeclared context,
    /// or when it names a tail.
    TierLearned { key: BlockKey },
    /// The buffer pool's host tier no longer holds the block under `digest` (for example, a
    /// temporary switch-time host region was detached or a host block was evicted). The tier
    /// forgets it; nothing in any device group changes.
    TierEvict { digest: Key },
}

/// Every action [`Contexts`] asks of the buffer pool and the runner. The serving machine turns
/// each into the effect token its backend performs.
#[derive(Debug, PartialEq, Eq)]
pub enum Output {
    /// Request `request` was registered in slot `request`.
    Added { request: usize },
    /// Request `request` was admitted at committed prefix depth `prefix` in `group`, holding the
    /// shared blocks `mapped` (`(context, index, digest)`) and a private copy-on-write value of
    /// each overwritten context in `live`, copied from its snapshot at `prefix` (or initial).
    /// When `prefix` ends inside a block, every context continues from the tail its group holds
    /// there: `cloned` names, per context, the private block at `prefix / block_size` and the
    /// digest of the tail it is a copy of (`(context, index, digest)`). `reach` is the deepest
    /// block-aligned depth inside the record that every appended context without a window
    /// reaches in the group, at least `prefix`'s block (`prefix`'s block itself when every
    /// appended context has a window, or the request skips reading the cache): deeper when an
    /// overwritten context holds no snapshot or a windowed context no blocks there, so the
    /// request computes the positions from `prefix` to `reach` again for those alone.
    Admitted {
        request: usize,
        group: usize,
        prefix: usize,
        reach: usize,
        mapped: Vec<(usize, usize, Key)>,
        live: Vec<usize>,
        cloned: Vec<(usize, usize, Key)>,
    },
    /// A step's reservation: positions `[base, top)` and, per appended context, the positions
    /// through which its pages must be placed (`(context, through)`, `through = top + ahead`).
    Picked {
        request: usize,
        base: usize,
        top: usize,
        reserve: Vec<(usize, usize)>,
    },
    /// The oldest unplaced reservation of `request`, through `through`, is placed.
    Placed { request: usize, through: usize },
    /// Step forward completed for `request`.
    Forwarded { request: usize },
    /// Step committed for `request`.
    Committed {
        request: usize,
        committed_pos: usize,
        done: bool,
        /// Every block the kept positions newly filled and every snapshot taken, under its key
        /// (`(context, index, key)`): the buffer pool commits the request's own pages there
        /// under the key. A block or snapshot whose key the group did not know is the layer's
        /// shared block from now on; the pool makes its pages read-only shared ones (the
        /// read-only mapping assumption). One whose key the group knows already is a duplicate:
        /// the pool keeps whichever copy it still holds under the key, publishing the request's
        /// own when it holds none (another session evicted it), else leaving the request's pages
        /// private. A duplicate block stays the request's own cell until the request ends or its
        /// window passes it; a duplicate snapshot's cell names the group's block, whose content
        /// it holds.
        published: Vec<(usize, usize, BlockKey)>,
        /// Private blocks (`(context, index)`) newly filled by this step while shared cache
        /// publication is suppressed (`no_write` or `!publishing`) on a continuing request
        /// (`!done`): they stay `Cell::Own` and never enter the shared prefix cache, yet their
        /// bytes are finalized (`Request::Seal`) so pre-copy `Follow` and in-place `Take` can
        /// read them.
        sealed: Vec<(usize, usize)>,
        /// Cells the request no longer holds (`(context, index)`) whose pages the buffer pool
        /// holds for the request whatever it answers, which it releases.
        released: Vec<(usize, usize)>,
        /// Cells the request no longer holds that only a reservation the pool has not placed
        /// reserved (at or past `unplaced_mark`, the lowest watermark of the unplaced steps). The
        /// pool holds their blocks from the moment it takes the reservation's `Grow` until it
        /// answers, and gives them up if it answers short: they are released only once that
        /// answer states the reservation placed, and forgotten if it states it short (empty
        /// when every step is placed).
        dropped: Vec<(usize, usize)>,
    },
    /// Steps of `request` withdrawn (`Withdraw` or `Short`). `released` names the cells whose
    /// pages the buffer pool holds for the request whatever it answers, which it releases.
    /// `dropped` names the cells only a reservation the pool has not placed reserved: of a
    /// `Short`, the pool already gave their blocks up when it answered short, so nothing of them
    /// is released; of a `Withdraw` of an unplaced step, the pool holds them until it answers the
    /// reservation's `Grow`, so they are released only once that answer states them placed
    /// (empty when the withdrawn step was placed).
    Withdrawn {
        request: usize,
        steps: usize,
        released: Vec<(usize, usize)>,
        dropped: Vec<(usize, usize)>,
    },
    /// Waiting or running request `request` ended and gave up every cell: `released` names those
    /// whose pages the buffer pool holds for the request whatever it answers, which it releases;
    /// `dropped` those only a reservation the pool has not placed made private (at or past
    /// `unplaced_mark`), which the pool gives up if it answers short and otherwise frees with the
    /// owner's table when the request is forgotten, so they are never released.
    Discarded { request: usize, released: Vec<(usize, usize)>, dropped: Vec<(usize, usize)> },
    /// Request `request` was preempted and released every cell.
    Preempted { request: usize, released: Vec<(usize, usize)> },
    /// Request `request` kept its partial last block of each appended context as a tail
    /// (`KeepTail`): `published` names each tail its group did not know (`(context, index,
    /// key)`), each holding the request's first `tokens` positions of its block; its pages
    /// become read-only shared blocks under those keys, still held by the request.
    TailKept {
        request: usize,
        tokens: usize,
        published: Vec<(usize, usize, BlockKey)>,
    },
    /// Unheld shared block `block` of `group` under `digest` was reclaimed.
    Reclaimed { group: usize, block: usize, digest: Key },
    /// Shared block `block` of `group` under `digest` is known.
    Learned { group: usize, block: usize, digest: Key },
    /// Fault recovery completed: requests returned to waiting (`reset`), requests preserved
    /// (`kept`), and cells released (`(request, context, index)`).
    FaultRecovered {
        reset: Vec<usize>,
        kept: Vec<usize>,
        released: Vec<(usize, usize, usize)>,
    },
    /// Computation digest switched to `computation`; the running requests `reset` returned to
    /// waiting.
    Replaced { computation: Key, reset: Vec<usize> },
    /// Request `request` moved from `from` to `to`; the shared blocks `copied` were copied to
    /// `to` and the others it holds mapped there.
    MovedGroup {
        request: usize,
        from: usize,
        to: usize,
        copied: Vec<Key>,
    },
    /// The slot of ended request `request` is reusable.
    Forgotten { request: usize },
    /// The tier holds shared block `block` of `group` under `digest`.
    Stored { group: usize, block: usize, digest: Key },
    /// Group `group` knows the tier's block under `digest` as block `block`.
    Loaded { group: usize, block: usize, digest: Key },
    /// Unheld shared block `block` of `group` under `digest` left the group; the tier holds it.
    Demoted { group: usize, block: usize, digest: Key },
    /// The host tier holds the block the pool stated under `digest` (`Input::TierLearned`).
    TierLearned { digest: Key },
    /// The host tier no longer holds the block under `digest` (`Input::TierEvict`).
    TierEvicted { digest: Key },
    /// Input could not run in the current state (no state changed).
    Rejected { reason: &'static str },
}

/// Ghost map from shared digest to the set of `(request, ctx, block_index)` cells holding it.
pub(crate) type GroupHolders = Map<Key, Set<(int, int, int)>>;

/// Swapped-out per-group reference-count tables and ghost holder witness mutated together.
pub(crate) struct GroupHeld {
    pub(crate) held: DenseMap<Key, u128>,
    pub(crate) unheld: DenseMap<(Key, usize), usize>,
    pub(crate) holders: Ghost<GroupHolders>,
}

/// Registration parameters for a new request in [`Contexts`] ([`Input::AddRequest`]) and
/// [`crate::serving::Arrival`].
///
/// `salt` is the request's opaque isolation key (an adapter's identity, a client's cache salt): the
/// root of every key the request's blocks are named under, so requests of different salts never
/// share a block (C15 `SaltIsolated`). `skip_reading_prefix_cache` makes every admission of the
/// request start at depth 0, mapping nothing. `no_write` makes its commits publish nothing: the
/// blocks they fill stay its own.
#[derive(Debug, PartialEq, Eq)]
pub struct NewRequest {
    /// The group whose ranks compute the request's steps.
    pub home: usize,
    /// The prompt's tokens (non-empty, shorter than the length limit).
    pub prompt: Vec<Token>,
    /// The prompt's inputs, in the order of their positions: each takes rows of the prompt that no
    /// other input takes, at least one.
    pub inputs: Vec<Placeholder>,
    /// The request's isolation key, opaque to the core: an adapter's identity, a client's cache
    /// salt, or empty for none.
    pub salt: Vec<u8>,
    /// Whether admission skips reading cached prefix and host-tier blocks, starting at position 0.
    pub skip_reading_prefix_cache: bool,
    /// Whether commits publish no block and take no snapshot, keeping filled blocks private.
    pub no_write: bool,
    /// The chain values of the record computed beforehand, off the thread that steps the layer
    /// ([`Chained`]); computed here when absent or of another record or block size.
    pub chain: Option<Chained>,
}

/// Pure, deterministic context layer state machine (`Contexts.tla`), speaking positions only.
pub struct Contexts {
    pub(crate) block_size: usize,
    pub(crate) max_len: usize,
    pub(crate) max_bound: usize,
    pub(crate) max_in_flight: usize,
    /// The largest `ahead` any declaration may state (fixed at construction).
    pub(crate) max_ahead: usize,
    pub(crate) num_indices: usize,
    pub(crate) decls: Vec<ContextDecl>,
    /// Per group, the shared blocks the layer knows, by digest.
    pub(crate) shared: Vec<DenseMap<Key, Shared>>,
    /// Reverse index from buffer-pool block identity to `(group, digest)` for every shared block
    /// whose `id` is `Some(block)` (O(1) lookup for `Learned`, `Reclaim`, `Store`, `Load`, `Demote`).
    pub(crate) by_id: DenseMap<usize, (usize, Key)>,
    /// Per group, exact reference count of running-request table cells holding each shared digest
    /// (O(1) `Reclaim`/`Demote` holder checks and scheduler queries; never saturates under
    /// `cells_fit`).
    pub(crate) held: Vec<DenseMap<Key, u128>>,
    /// Per group, exact count of named (`id.is_some()`) shared blocks with zero holders, keyed by
    /// `(Shared::computation, Shared::ctx)` (O(1) computation-isolated unheld-block accounting).
    pub(crate) unheld_named: Vec<DenseMap<(Key, usize), usize>>,
    /// Per group, exact count of `KeyForm::Tail` shared blocks (O(1) zero-tail fast path in
    /// `tail_end`).
    pub(crate) tail_count: Vec<usize>,
    /// Ghost witness of the exact set of `(request, ctx, block_index)` cells holding each shared
    /// digest in each group, tying `held` to `reqs[*].tab`.
    pub(crate) holders: Ghost<Seq<GroupHolders>>,
    /// The blocks the host tier holds (`Contexts.tla` `tier`), by digest: copies of shared
    /// blocks whose store completed (`Input::Store`, `Input::Demote`), with their ghost
    /// content. A block of the tier counts in a group only once the pool loaded it there
    /// (`Input::Load`); the entries name no pool identity (`id` is `None`).
    pub(crate) tier: DenseMap<Key, Shared>,
    pub(crate) reqs: Vec<Request>,
    /// Lower bound on the lowest `RequestState::Free` slot in `reqs` (O(1) amortized `first_free`).
    pub(crate) free_hint: usize,
    /// Computation digest identifying the weights, layout, and numerics the serving declaration
    /// computes with.
    pub(crate) computation: Key,
    /// Whether commits and `KeepTail` publish filled blocks into the shared catalogue (`false`
    /// while an uncommitted trial generation executes).
    pub(crate) publishing: bool,
    /// Ghost history of every token prefix some request committed (`Contexts.tla` `ever`).
    pub(crate) ever: Ghost<Set<Seq<Token>>>,
    /// Ghost history of the digest of every key this layer handed the buffer pool to publish
    /// under (`Contexts.tla` `pubs`): each block and snapshot a commit took, duplicates
    /// included, and each tail `KeepTail` published. A private block a running request that
    /// writes holds within its committed positions is a duplicate whose digest is here, or one
    /// filled while publication was suspended (`skipped`) (C13).
    pub(crate) pubs: Ghost<Set<Seq<u8>>>,
    /// Ghost history of the digest of every filled block kept private because publication was
    /// suspended (`!publishing`). Never enters `shared` or `pubs`.
    pub(crate) skipped: Ghost<Set<Seq<u8>>>,
    pub(crate) outputs: FifoQueue<Output>,
}

pub fn key_form_eq(a: KeyForm, b: KeyForm) -> (res: bool)
    ensures
        res <==> (a == b),
{
    match (a, b) {
        (KeyForm::Content, KeyForm::Content) => true,
        (KeyForm::Prefix, KeyForm::Prefix) => true,
        (KeyForm::Snapshot, KeyForm::Snapshot) => true,
        (KeyForm::Tail, KeyForm::Tail) => true,
        _ => false,
    }
}

pub fn cell_eq(a: &Cell, b: &Cell) -> (res: bool)
    ensures
        res <==> (*a == *b),
{
    match (a, b) {
        (Cell::Empty, Cell::Empty) => true,
        (Cell::Own, Cell::Own) => true,
        (Cell::Shared(x), Cell::Shared(y)) => x.key_eq(y),
        _ => false,
    }
}

} // verus!

// ---------------------------------------------------------------------------
// Plain-Rust trait impls and constructors
// (outside `verus!`, zero `external_body`, zero exec `.unwrap()`)
// ---------------------------------------------------------------------------

impl Default for ContextDecl {
    fn default() -> Self {
        Self::append()
    }
}

impl Clone for ContextDecl {
    fn clone(&self) -> Self {
        Self {
            name: self.name.clone(),
            kind: self.kind,
            window: self.window,
            by_content: self.by_content,
            bytes_per_position: self.bytes_per_position,
            ahead: self.ahead,
            after: self.after,
        }
    }
}

impl ContextDecl {
    /// Constructs a declaration with default byte width and no `ahead` or `after` (used by
    /// formal model alignment).
    pub fn new(name: impl Into<String>, kind: Kind, window: usize, by_content: bool) -> Self {
        Self {
            name: name.into(),
            kind,
            window,
            by_content,
            bytes_per_position: 0,
            ahead: 0,
            after: 0,
        }
    }

    /// Unbounded appended context (full history retention).
    pub fn append() -> Self {
        Self::new(String::new(), Kind::Append, 0, false)
    }

    /// Appended context retaining the trailing `window` positions.
    pub fn windowed(window: usize) -> Self {
        Self::new(String::new(), Kind::Append, window, false)
    }

    /// Overwritten context kept live in place with checkpoints at block boundaries.
    pub fn overwrite() -> Self {
        Self::new(String::new(), Kind::Overwrite, 0, false)
    }

    /// A step writes this appended context at up to `positions` positions past its bound.
    #[must_use]
    pub fn ahead(mut self, positions: usize) -> Self {
        self.ahead = positions;
        self
    }

    /// Each position of this appended context depends on the `positions` tokens after it.
    #[must_use]
    pub fn after(mut self, positions: usize) -> Self {
        self.after = positions;
        self
    }

    /// Sliding-window bound in positions, or `None` when unbounded or overwritten.
    pub const fn window_positions(&self) -> Option<usize> {
        if matches!(self.kind, Kind::Append) && self.window > 0 {
            Some(self.window)
        } else {
            None
        }
    }

    /// Whether the context holds overwritten state and its checkpoints rather than appended rows.
    pub const fn is_overwrite(&self) -> bool {
        matches!(self.kind, Kind::Overwrite)
    }

    /// Whether the context retains full unbounded history on a required appended context.
    pub const fn is_full_history(&self) -> bool {
        matches!(self.kind, Kind::Append) && self.window == 0 && !self.by_content
    }

    /// Whether the context holds required appended rows every request needs.
    pub const fn required_rows(&self) -> bool {
        matches!(self.kind, Kind::Append) && !self.by_content
    }
}

impl Clone for BlockKey {
    fn clone(&self) -> Self {
        Self {
            computation: self.computation,
            ctx: self.ctx,
            form: self.form,
            digest: self.digest,
            tokens: self.tokens,
        }
    }
}

impl core::fmt::Debug for BlockKey {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("BlockKey")
            .field("computation", &self.computation)
            .field("ctx", &self.ctx)
            .field("form", &self.form)
            .field("digest", &self.digest)
            .finish()
    }
}

/// Keys are equal when their executable identities are: under H1 their preimages are too.
impl PartialEq for BlockKey {
    fn eq(&self, other: &Self) -> bool {
        self.computation == other.computation
            && self.ctx == other.ctx
            && self.form == other.form
            && self.digest == other.digest
    }
}

impl Eq for BlockKey {}

impl PartialOrd for Kind {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Kind {
    fn cmp(&self, other: &Self) -> Ordering {
        match (self, other) {
            (Self::Append, Self::Append) | (Self::Overwrite, Self::Overwrite) => Ordering::Equal,
            (Self::Append, Self::Overwrite) => Ordering::Less,
            (Self::Overwrite, Self::Append) => Ordering::Greater,
        }
    }
}

impl PartialOrd for RequestState {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for RequestState {
    fn cmp(&self, other: &Self) -> Ordering {
        let rank = |s: Self| match s {
            Self::Waiting => 0u8,
            Self::Running => 1,
            Self::Done => 2,
            Self::Free => 3,
        };
        rank(*self).cmp(&rank(*other))
    }
}

impl PartialOrd for KeyForm {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for KeyForm {
    fn cmp(&self, other: &Self) -> Ordering {
        let rank = |f: Self| match f {
            Self::Content => 0u8,
            Self::Prefix => 1,
            Self::Snapshot => 2,
            Self::Tail => 3,
        };
        rank(*self).cmp(&rank(*other))
    }
}

impl Clone for Shared {
    fn clone(&self) -> Self {
        Self {
            computation: self.computation,
            ctx: self.ctx,
            form: self.form,
            id: self.id,
            fenced: self.fenced,
            tokens: self.tokens,
            val: self.val,
        }
    }
}

impl core::fmt::Debug for Shared {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Shared")
            .field("computation", &self.computation)
            .field("ctx", &self.ctx)
            .field("form", &self.form)
            .field("id", &self.id)
            .field("fenced", &self.fenced)
            .finish()
    }
}

impl PartialEq for Shared {
    fn eq(&self, other: &Self) -> bool {
        self.computation == other.computation
            && self.ctx == other.ctx
            && self.form == other.form
            && self.id == other.id
            && self.fenced == other.fenced
    }
}

impl Eq for Shared {}

impl Clone for Step {
    fn clone(&self) -> Self {
        Self {
            bound: self.bound,
            asked: self.asked,
            placed: self.placed,
            pipelined: self.pipelined,
            forwarded: self.forwarded,
            base: self.base,
            top: self.top,
            committed_pos: self.committed_pos,
            out: self.out.clone(),
            inputs: self.inputs,
            record: self.record,
        }
    }
}

impl core::fmt::Debug for Step {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Step")
            .field("bound", &self.bound)
            .field("asked", &self.asked)
            .field("placed", &self.placed)
            .field("pipelined", &self.pipelined)
            .field("forwarded", &self.forwarded)
            .field("base", &self.base)
            .field("top", &self.top)
            .field("committed_pos", &self.committed_pos)
            .field("out", &self.out)
            .finish()
    }
}

impl PartialEq for Step {
    fn eq(&self, other: &Self) -> bool {
        self.bound == other.bound
            && self.asked == other.asked
            && self.placed == other.placed
            && self.pipelined == other.pipelined
            && self.forwarded == other.forwarded
            && self.base == other.base
            && self.top == other.top
            && self.committed_pos == other.committed_pos
            && self.out == other.out
    }
}

impl Eq for Step {}

impl Clone for Request {
    fn clone(&self) -> Self {
        Self {
            state: self.state,
            rec: self.rec.clone(),
            inputs: self.inputs.clone(),
            salt: self.salt,
            skip_reading_prefix_cache: self.skip_reading_prefix_cache,
            no_write: self.no_write,
            n: self.n,
            published: self.published,
            group: self.group,
            chain: self.chain.clone(),
            digests: self.digests.clone(),
            tab: self.tab.clone(),
            snap_slot: self.snap_slot.clone(),
            live: self.live.clone(),
            steps: self.steps.clone(),
            pval: self.pval,
            lval: self.lval,
        }
    }
}

impl core::fmt::Debug for Request {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Request")
            .field("state", &self.state)
            .field("rec", &self.rec)
            .field("inputs", &self.inputs)
            .field("skip_reading_prefix_cache", &self.skip_reading_prefix_cache)
            .field("no_write", &self.no_write)
            .field("n", &self.n)
            .field("published", &self.published)
            .field("group", &self.group)
            .field("tab", &self.tab)
            .field("live", &self.live)
            .field("steps", &self.steps)
            .finish()
    }
}

impl PartialEq for Request {
    fn eq(&self, other: &Self) -> bool {
        self.state == other.state
            && self.rec == other.rec
            && self.inputs == other.inputs
            && self.skip_reading_prefix_cache == other.skip_reading_prefix_cache
            && self.no_write == other.no_write
            && self.n == other.n
            && self.published == other.published
            && self.group == other.group
            && self.chain == other.chain
            && self.tab == other.tab
            && self.live == other.live
            && self.steps == other.steps
    }
}

impl Eq for Request {}

impl Clone for NewRequest {
    fn clone(&self) -> Self {
        Self {
            home: self.home,
            prompt: self.prompt.clone(),
            inputs: self.inputs.clone(),
            salt: self.salt.clone(),
            skip_reading_prefix_cache: self.skip_reading_prefix_cache,
            no_write: self.no_write,
            chain: self.chain.clone(),
        }
    }
}

impl Clone for Input {
    fn clone(&self) -> Self {
        match self {
            Self::AddRequest(req) => Self::AddRequest(req.clone()),
            Self::Admit { request } => Self::Admit { request: *request },
            Self::Pick { request, bound } => Self::Pick {
                request: *request,
                bound: *bound,
            },
            Self::Import { request, through } => Self::Import {
                request: *request,
                through: *through,
            },
            Self::Placed { request, through } => Self::Placed {
                request: *request,
                through: *through,
            },
            Self::Short { request } => Self::Short { request: *request },
            Self::Forward { request, tokens } => Self::Forward {
                request: *request,
                tokens: tokens.clone(),
            },
            Self::Commit {
                request,
                snapshots,
                adopted,
            } => Self::Commit {
                request: *request,
                snapshots: snapshots.clone(),
                adopted: adopted.clone(),
            },
            Self::Discard { request } => Self::Discard { request: *request },
            Self::Withdraw { request } => Self::Withdraw { request: *request },
            Self::KeepTail { request } => Self::KeepTail { request: *request },
            Self::Preempt { request } => Self::Preempt { request: *request },
            Self::Reclaim { block } => Self::Reclaim { block: *block },
            Self::Learned { group, block, key } => Self::Learned {
                group: *group,
                block: *block,
                key: key.clone(),
            },
            Self::Fault { group } => Self::Fault { group: *group },
            Self::Replace { computation, decls } => Self::Replace {
                computation: *computation,
                decls: decls.clone(),
            },
            Self::SetPublishing { publishing } => Self::SetPublishing {
                publishing: *publishing,
            },
            Self::SetFenced { group, key, fenced } => Self::SetFenced {
                group: *group,
                key: *key,
                fenced: *fenced,
            },
            Self::MoveGroup { request, group } => Self::MoveGroup {
                request: *request,
                group: *group,
            },
            Self::Forget { request } => Self::Forget { request: *request },
            Self::Store { group, block } => Self::Store {
                group: *group,
                block: *block,
            },
            Self::Load {
                group,
                block,
                digest,
            } => Self::Load {
                group: *group,
                block: *block,
                digest: *digest,
            },
            Self::Demote { block } => Self::Demote { block: *block },
            Self::TierLearned { key } => Self::TierLearned { key: key.clone() },
            Self::TierEvict { digest } => Self::TierEvict { digest: *digest },
        }
    }
}

impl Clone for Contexts {
    fn clone(&self) -> Self {
        Self {
            block_size: self.block_size,
            max_len: self.max_len,
            max_bound: self.max_bound,
            max_in_flight: self.max_in_flight,
            max_ahead: self.max_ahead,
            num_indices: self.num_indices,
            decls: self.decls.clone(),
            shared: self.shared.clone(),
            by_id: self.by_id.clone(),
            held: self.held.clone(),
            unheld_named: self.unheld_named.clone(),
            tail_count: self.tail_count.clone(),
            holders: self.holders,
            tier: self.tier.clone(),
            reqs: self.reqs.clone(),
            free_hint: self.free_hint,
            computation: self.computation,
            publishing: self.publishing,
            ever: self.ever,
            pubs: self.pubs,
            skipped: self.skipped,
            outputs: self.outputs.clone(),
        }
    }
}

impl core::fmt::Debug for Contexts {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Contexts")
            .field("block_size", &self.block_size)
            .field("max_len", &self.max_len)
            .field("max_bound", &self.max_bound)
            .field("max_in_flight", &self.max_in_flight)
            .field("max_ahead", &self.max_ahead)
            .field("num_indices", &self.num_indices)
            .field("decls", &self.decls)
            .field("shared", &self.shared)
            .field("tier", &self.tier)
            .field("reqs", &self.reqs)
            .field("computation", &self.computation)
            .field("publishing", &self.publishing)
            .field("outputs", &self.outputs)
            .finish()
    }
}

impl PartialEq for Contexts {
    fn eq(&self, other: &Self) -> bool {
        self.block_size == other.block_size
            && self.max_len == other.max_len
            && self.max_bound == other.max_bound
            && self.max_in_flight == other.max_in_flight
            && self.max_ahead == other.max_ahead
            && self.num_indices == other.num_indices
            && self.decls == other.decls
            && self.shared == other.shared
            && self.tier == other.tier
            && self.reqs == other.reqs
            && self.computation == other.computation
            && self.publishing == other.publishing
            && self.outputs == other.outputs
    }
}

impl Eq for Contexts {}

impl Clone for Output {
    fn clone(&self) -> Self {
        match self {
            Self::Added { request } => Self::Added { request: *request },
            Self::Admitted {
                request,
                group,
                prefix,
                reach,
                mapped,
                live,
                cloned,
            } => Self::Admitted {
                request: *request,
                group: *group,
                prefix: *prefix,
                reach: *reach,
                mapped: mapped.clone(),
                live: live.clone(),
                cloned: cloned.clone(),
            },
            Self::Picked {
                request,
                base,
                top,
                reserve,
            } => Self::Picked {
                request: *request,
                base: *base,
                top: *top,
                reserve: reserve.clone(),
            },
            Self::Placed { request, through } => Self::Placed {
                request: *request,
                through: *through,
            },
            Self::Forwarded { request } => Self::Forwarded { request: *request },
            Self::Committed {
                request,
                committed_pos,
                done,
                published,
                sealed,
                released,
                dropped,
            } => Self::Committed {
                request: *request,
                committed_pos: *committed_pos,
                done: *done,
                published: published.clone(),
                sealed: sealed.clone(),
                released: released.clone(),
                dropped: dropped.clone(),
            },
            Self::Withdrawn {
                request,
                steps,
                released,
                dropped,
            } => Self::Withdrawn {
                request: *request,
                steps: *steps,
                released: released.clone(),
                dropped: dropped.clone(),
            },
            Self::Discarded {
                request,
                released,
                dropped,
            } => Self::Discarded {
                request: *request,
                released: released.clone(),
                dropped: dropped.clone(),
            },
            Self::Preempted { request, released } => Self::Preempted {
                request: *request,
                released: released.clone(),
            },
            Self::TailKept {
                request,
                tokens,
                published,
            } => Self::TailKept {
                request: *request,
                tokens: *tokens,
                published: published.clone(),
            },
            Self::Reclaimed {
                group,
                block,
                digest,
            } => Self::Reclaimed {
                group: *group,
                block: *block,
                digest: *digest,
            },
            Self::Learned {
                group,
                block,
                digest,
            } => Self::Learned {
                group: *group,
                block: *block,
                digest: *digest,
            },
            Self::FaultRecovered {
                reset,
                kept,
                released,
            } => Self::FaultRecovered {
                reset: reset.clone(),
                kept: kept.clone(),
                released: released.clone(),
            },
            Self::Replaced { computation, reset } => Self::Replaced {
                computation: *computation,
                reset: reset.clone(),
            },
            Self::MovedGroup {
                request,
                from,
                to,
                copied,
            } => Self::MovedGroup {
                request: *request,
                from: *from,
                to: *to,
                copied: copied.clone(),
            },
            Self::Forgotten { request } => Self::Forgotten { request: *request },
            Self::Stored {
                group,
                block,
                digest,
            } => Self::Stored {
                group: *group,
                block: *block,
                digest: *digest,
            },
            Self::Loaded {
                group,
                block,
                digest,
            } => Self::Loaded {
                group: *group,
                block: *block,
                digest: *digest,
            },
            Self::Demoted {
                group,
                block,
                digest,
            } => Self::Demoted {
                group: *group,
                block: *block,
                digest: *digest,
            },
            Self::TierLearned { digest } => Self::TierLearned { digest: *digest },
            Self::TierEvicted { digest } => Self::TierEvicted { digest: *digest },
            Self::Rejected { reason } => Self::Rejected { reason },
        }
    }
}
