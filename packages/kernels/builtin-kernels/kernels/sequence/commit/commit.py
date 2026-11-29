"""A step's commit into the requests' progress on the device (``commit``).

After every step's forward the base applies what the step's function stated,
``Outputs::commit`` (which positions stand) and ``Outputs::propose`` (the
tokens the next step takes after its next token), to the progress
``prepare_inputs`` reads: each slot's length, its future tokens and their
parents, its rotary and sampling positions, and its penalty counts. One
program commits one row of the step.

``rows[r] = (slot, first, count, extent, draw, start, ...)`` is the step's
``prepare_inputs`` row; ``sampled[r] = (logits, logits rows, flags)`` the
row's first logits row, its number of logits rows and its flags (bit 0: its
committed tokens count toward its penalties). ``tokens[l]`` is the token the
function chose after logits row ``l``'s position.

- A row on no request slot (``slot == NONE``, a bucket's padding, or a slot
  at or past ``slots``, the padding row of the slot tables) writes no slot
  state; it states that it committed nothing and that no state or entry
  moves.
- A staged row (``start != NONE``, a prompt chunk) commits its ``count``
  positions: ``length = start + count``. When it samples, its token after its
  last position is the slot's next token, at the rotary and draw positions
  after its last token's, and its proposal is installed.
- A row on the device commits the positions that stand. Its standing set must
  be a root-to-node path of the step's proposal tree: token 0 stands, and each
  standing token's parent is the previous standing token. A path that is not
  a prefix of the row (a tree's branch) is compacted: the ``k``-th standing
  token, at row index ``i_k >= k``, moves to index ``k``, so the row commits
  its ``a`` standing positions as a prefix. This program states the moves of
  the cache entries (``cache_from[first + k] = first + i_k``,
  ``cache_into[first + k] = first + k``, step token indices, ``-1`` where no
  entry moves), which the base's ``compact_entries`` applies to every
  appended context, and the step token after which the row's recurrent state
  stands (``state_from``), whose state pages the base's ``copy_pages`` copies
  into the row's live pages; the slot's length grows by ``a`` and its next
  token is the one chosen after the last standing token.
- A row whose standing set is no such path, whose committed token is at or
  past the vocabulary, or whose tokens or logits rows lie past the step's, is
  a row error: ``committed = NONE`` and nothing is written but its own outputs
  (no state copy and no entry move).

For a model whose layers read the ``HISTORY`` ids before each token, a slot's
``history`` row holds the ids before its next token, the oldest first: a step
lends each row's as the ids before its first token. A row that commits
appends the ids (``ids``, the step's token ids) of the positions it commits,
in order, and keeps the last ``HISTORY``: a staged row's ``count`` tokens, a
device row's standing path. A row that commits nothing (padding, a row error)
leaves it as it was, so the history always ends where the slot's length does,
however many of a verification's drafts stand.

Where the slots keep the distributions their proposed tokens were drawn from
(``distributions``, ``[slots + 1, WIDTH - 1, vocabulary]`` F32, the
deployment's verification reading them), a second program,
``commit_distributions``, launched behind ``commit`` on the same stream, copies
each row's ``proposal_distributions[r]`` into its slot's ``distributions[s]``
wherever ``commit`` installed the row's proposal: a row on a request slot that
is no row error and either continues from the device or is a staged row that
samples. Every other row writes nothing, so a slot's distributions stay with
the proposal they belong to. One program copies one tile of one proposed
column of one row.

Every write is bounded by its tensor: a slot's state only for a request slot,
a penalty only for a token inside the vocabulary, and a row's moves only at
its tokens inside the step. A slot is unique within a step, so a row's reads
and writes of its slot need no ordering against another row's; penalty counts
accumulate atomically, since two standing tokens of a row may be one token.
"""

import triton
import triton.language as tl

# A field or a token that names nothing, and the row error.
NONE = tl.constexpr(0xFFFFFFFF)

# The fields of a row of `rows`, and of `sampled`.
FIELDS = tl.constexpr(6)
SAMPLED = tl.constexpr(3)


@triton.jit
def _greater(a, b):
    """The larger of two indices, the combination of a running maximum."""
    return tl.maximum(a, b)


@triton.jit
def _standing(commit, logits, t, standing_rows, STANDS_ALL: tl.constexpr):  # noqa: N803
    """Whether each token ``t`` of a row stands: a logits row of the row
    whose commit flag is set (every logits row when the step states none).
    """  # noqa: D205
    held = (t >= 0) & (t < standing_rows)
    if STANDS_ALL:
        stands = held
    else:
        flag = tl.load(commit + logits + t, mask=held, other=0)
        stands = held & (flag != 0)
    return stands


@triton.jit
def _clear(
    cache_from,
    cache_into,
    first,
    count,
    token_count,
    BLOCK: tl.constexpr,  # noqa: N803
):
    """States that no entry of a row's tokens inside the step moves."""
    lane = tl.arange(0, BLOCK)
    for start in range(0, count, BLOCK):
        t = start + lane
        inside = (t < count) & (first + t < token_count)
        tl.store(cache_from + first + t, -1, mask=inside)
        tl.store(cache_into + first + t, -1, mask=inside)


@triton.jit
def _propose(
    proposal,
    proposal_parents,
    future,
    future_parents,
    row,
    slot,
    vocabulary,
    WIDTH: tl.constexpr,  # noqa: N803
    PROPOSES: tl.constexpr,  # noqa: N803
    COLUMNS: tl.constexpr,  # noqa: N803
):
    """Installs a row's proposal in its slot's future columns ``1..WIDTH``:
    each proposed token, with its parent shifted past column 0, up to the
    first token past the vocabulary; ``NONE`` with no parent after it, and
    every column so when the step proposes nothing.
    """  # noqa: D205
    j = tl.arange(0, COLUMNS)
    held = j < WIDTH - 1
    if PROPOSES:
        offered = tl.load(
            proposal + row * (WIDTH - 1) + j, mask=held, other=NONE
        )
        parent = tl.load(
            proposal_parents + row * (WIDTH - 1) + j, mask=held, other=-1
        )
        # A row proposes its tokens up to the first past the vocabulary.
        past = (offered.to(tl.int64) >= vocabulary).to(tl.int32)
        proposed = held & (tl.cumsum(past, 0) == 0)
        token = tl.where(proposed, offered, NONE)
        parent = tl.where(proposed, parent + 1, -1)
    else:
        token = tl.full((COLUMNS,), NONE, tl.uint32)
        parent = tl.full((COLUMNS,), -1, tl.int32)
    tl.store(future + slot * WIDTH + 1 + j, token.to(tl.uint32), mask=held)
    tl.store(
        future_parents + slot * WIDTH + 1 + j, parent.to(tl.int32), mask=held
    )


@triton.jit
def _remember(
    history,
    slot,
    appended,
    total,
    HISTORY: tl.constexpr,  # noqa: N803
    HISTORY_BLOCK: tl.constexpr,  # noqa: N803
):
    """Advances a slot's history row by the ``total`` ids a row committed:
    column ``j`` takes the row's column ``j + total`` while that lies in the
    row, else the committed id ``appended[j]``, which holds the last
    ``HISTORY`` committed ids at the columns they end at.
    """  # noqa: D205
    j = tl.arange(0, HISTORY_BLOCK)
    held = j < HISTORY
    row = history + slot * HISTORY
    kept = held & (j + total < HISTORY)
    earlier = tl.load(row + j + total, mask=kept, other=0)
    ids = tl.where(kept, earlier, appended.to(tl.uint32))
    # Every lane's read of the row lands before any lane writes it: a lane may
    # read a column another lane writes.
    tl.debug_barrier()
    tl.store(row + j, ids, mask=held)


@triton.jit
def commit(
    rows,  # *u32 [rows, FIELDS]
    sampled,  # *u32 [rows, SAMPLED]
    tokens,  # *u32 [logit_count]
    commit,  # *u32 [logit_count]; unread when STANDS_ALL
    proposal,  # *u32 [rows, WIDTH - 1]; unread unless PROPOSES
    proposal_parents,  # *i32 [rows, WIDTH - 1]; unread unless PROPOSES
    positions,  # *i32 [token_count]
    drawn,  # *i32 [token_count]
    parents,  # *i32 [token_count]
    ids,  # *u32 [token_count]; unread unless HISTORY
    lengths,  # *i32 [slots + 1]
    future,  # *u32 [slots + 1, WIDTH]
    future_parents,  # *i32 [slots + 1, WIDTH]
    logical,  # *i32 [slots + 1]
    sampling,  # *i32 [slots + 1]
    penalties,  # *i32 [slots, vocabulary]
    history,  # *u32 [slots + 1, HISTORY]; untouched unless HISTORY
    committed,  # *u32 [rows]
    state_from,  # *i32 [rows]
    cache_from,  # *i32 [token_count]
    cache_into,  # *i32 [token_count]
    slots,  # the request slots: the rows of `penalties`
    token_count,  # the step's tokens
    logit_count,  # the step's logits rows
    vocabulary,  # the tokens a row of `penalties` counts
    WIDTH: tl.constexpr,  # noqa: N803  the future tokens a slot holds
    STANDS_ALL: tl.constexpr,  # noqa: N803  the step states no commit flags
    PROPOSES: tl.constexpr,  # noqa: N803  the step states a proposal
    BLOCK: tl.constexpr,  # noqa: N803  the tokens one pass over a row covers
    COLUMNS: tl.constexpr,  # noqa: N803  a power of two of at least WIDTH - 1
    HISTORY: tl.constexpr,  # noqa: N803  the ids a history row holds, 0 for none
    HISTORY_BLOCK: tl.constexpr,  # noqa: N803  a power of two of at least HISTORY
):
    row = tl.program_id(0).to(tl.int64)
    fields = rows + row * FIELDS
    slot_field = tl.load(fields)
    first = tl.load(fields + 1).to(tl.int64)
    count = tl.load(fields + 2).to(tl.int32)
    start = tl.load(fields + 5)
    logits = tl.load(sampled + row * SAMPLED).to(tl.int64)
    logits_rows = tl.load(sampled + row * SAMPLED + 1).to(tl.int32)
    counts_penalties = (tl.load(sampled + row * SAMPLED + 2) & 1) != 0
    slot = slot_field.to(tl.int64)
    lane = tl.arange(0, BLOCK)

    # The row's own outputs start as "nothing moves"; a row that commits a
    # state copy states it below.
    tl.store(state_from + row, -1)

    if slot >= slots:
        # Padding (NONE, or the slot tables' padding row): no slot state, and
        # nothing committed or moved.
        tl.store(committed + row, 0)
        _clear(cache_from, cache_into, first, count, token_count, BLOCK)
    elif start != NONE:
        # A staged row: its positions all stand, from its staged start.
        samples = (logits_rows > 0) & (count > 0)
        inside = (first + count <= token_count) & (
            ~samples | (logits + logits_rows <= logit_count)
        )
        chosen = tl.load(
            tokens + logits + logits_rows - 1, mask=samples & inside, other=0
        )
        refused = ~inside | (samples & (chosen.to(tl.int64) >= vocabulary))
        _clear(cache_from, cache_into, first, count, token_count, BLOCK)
        if refused:
            tl.store(committed + row, NONE)
        else:
            tl.store(committed + row, count.to(tl.uint32))
            tl.store(lengths + slot, (start + count.to(tl.uint32)).to(tl.int32))
            if HISTORY > 0:
                # The chunk's last ids, at the history columns they end at.
                j = tl.arange(0, HISTORY_BLOCK)
                tail = (j < HISTORY) & (j + count >= HISTORY)
                appended = tl.load(
                    ids + first + count - HISTORY + j, mask=tail, other=0
                )
                _remember(
                    history, slot, appended, count, HISTORY, HISTORY_BLOCK
                )
            if samples:
                last = first + count - 1
                tl.store(future + slot * WIDTH, chosen.to(tl.uint32))
                tl.store(future_parents + slot * WIDTH, -1)
                tl.store(logical + slot, tl.load(positions + last) + 1)
                tl.store(sampling + slot, tl.load(drawn + last) + 1)
                if counts_penalties:
                    counted = penalties + slot * vocabulary
                    tl.atomic_add(counted + chosen.to(tl.int64), 1)
                _propose(
                    proposal,
                    proposal_parents,
                    future,
                    future_parents,
                    row,
                    slot,
                    vocabulary,
                    WIDTH,
                    PROPOSES,
                    COLUMNS,
                )
    else:
        # A row on the device: its standing tokens, which must form a path
        # from the root. One pass in blocks of the row's tokens carries the
        # last standing index, the standing count, the prefix that stands
        # and whether every standing token continues the path.
        standing_rows = tl.minimum(count, logits_rows)
        inside = (first + count <= token_count) & (
            logits + standing_rows <= logit_count
        )
        standing_rows = tl.where(inside, standing_rows, 0)
        last = tl.full((), -1, tl.int32)
        total = tl.full((), 0, tl.int32)
        lead = count
        path = tl.full((), 1, tl.int32)
        for begin in range(0, count, BLOCK):
            t = begin + lane
            within = t < count
            stands = _standing(commit, logits, t, standing_rows, STANDS_ALL)
            # The standing token before each token: the running maximum of
            # the standing indices before it, the flags read one token back.
            before = _standing(commit, logits, t - 1, standing_rows, STANDS_ALL)
            previous = tl.associative_scan(
                tl.where(before, t - 1, -1), 0, _greater
            )
            previous = tl.maximum(previous, last)
            parent = tl.load(parents + first + t, mask=stands, other=-1)
            picked = tl.load(tokens + logits + t, mask=stands, other=0)
            # A standing token continues the path from the standing token
            # before it; only token 0, the root, has none before it.
            continues = (parent == previous) & ((previous >= 0) | (t == 0))
            valid = picked.to(tl.int64) < vocabulary
            good = ~stands | (continues & valid)
            path = tl.minimum(path, tl.min(good.to(tl.int32), 0))
            last = tl.maximum(last, tl.max(tl.where(stands, t, -1), 0))
            total += tl.sum(stands.to(tl.int32), 0)
            lead = tl.minimum(
                lead, tl.min(tl.where(within & ~stands, t, count), 0)
            )

        if (path == 0) | (total == 0):
            tl.store(committed + row, NONE)
            _clear(cache_from, cache_into, first, count, token_count, BLOCK)
        else:
            at = first + last
            chosen = tl.load(tokens + logits + last)
            tl.store(committed + row, total.to(tl.uint32))
            tl.store(lengths + slot, tl.load(lengths + slot) + total)
            tl.store(future + slot * WIDTH, chosen)
            tl.store(future_parents + slot * WIDTH, -1)
            tl.store(logical + slot, tl.load(positions + at) + 1)
            tl.store(sampling + slot, tl.load(drawn + at) + 1)
            if count > 1:
                # The state after the last standing token is the live state
                # the slot continues from: a step of several tokens keeps the
                # state after each in a page of its own.
                tl.store(state_from + row, at.to(tl.int32))
            _propose(
                proposal,
                proposal_parents,
                future,
                future_parents,
                row,
                slot,
                vocabulary,
                WIDTH,
                PROPOSES,
                COLUMNS,
            )

            # The standing tokens count toward the penalties, and the k-th
            # moves from index i_k to k. The tokens before `lead` stand at
            # their own index; every standing token after it moves to its
            # rank, so the destinations are exactly `lead..total` and the
            # two stores into `cache_from` below never meet. The history's
            # column `j` takes the id of the standing token of rank
            # `total - HISTORY + j`.
            rank = tl.full((), 0, tl.int32)
            column = tl.arange(0, HISTORY_BLOCK)
            ranked = total - HISTORY + column
            appended = tl.zeros((HISTORY_BLOCK,), tl.int64)
            for begin in range(0, count, BLOCK):
                t = begin + lane
                within = t < count
                stands = _standing(commit, logits, t, standing_rows, STANDS_ALL)
                picked = tl.load(tokens + logits + t, mask=stands, other=0)
                tl.atomic_add(
                    penalties + slot * vocabulary + picked.to(tl.int64),
                    1,
                    mask=stands & counts_penalties,
                )

                moved = (t >= lead) & (t < total)
                tl.store(
                    cache_into + first + t,
                    tl.where(moved, first + t, -1).to(tl.int32),
                    mask=within,
                )
                tl.store(cache_from + first + t, -1, mask=within & ~moved)
                standing = stands.to(tl.int32)
                ranks = rank + tl.cumsum(standing, 0) - standing
                tl.store(
                    cache_from + first + ranks,
                    (first + t).to(tl.int32),
                    mask=stands & (t > lead),
                )
                if HISTORY > 0:
                    own = tl.load(ids + first + t, mask=stands, other=0)
                    lands = stands[:, None] & (
                        ranks[:, None] == ranked[None, :]
                    )
                    appended += tl.sum(
                        tl.where(lands, own.to(tl.int64)[:, None], 0), 0
                    )
                rank += tl.sum(standing, 0)

            if HISTORY > 0:
                _remember(
                    history, slot, appended, total, HISTORY, HISTORY_BLOCK
                )


@triton.jit
def commit_distributions(
    rows,  # *u32 [rows, FIELDS]
    sampled,  # *u32 [rows, SAMPLED]
    committed,  # *u32 [rows], as `commit` wrote it
    proposal_distributions,  # *f32 [rows, WIDTH - 1, vocabulary]
    distributions,  # *f32 [slots + 1, WIDTH - 1, vocabulary]
    slots,  # the request slots
    vocabulary,  # the tokens of a distribution
    WIDTH: tl.constexpr,  # noqa: N803  the future tokens a slot holds
    BLOCK: tl.constexpr,  # noqa: N803  the tokens one program copies
):
    """Copies the distributions of row ``program_id(0)``'s proposed column
    ``program_id(1)``, tile ``program_id(2)`` of the vocabulary, into its slot,
    where ``commit`` installed the row's proposal (module documentation).
    """  # noqa: D205
    row = tl.program_id(0).to(tl.int64)
    column = tl.program_id(1).to(tl.int64)
    tile = tl.program_id(2).to(tl.int64)

    fields = rows + row * FIELDS
    slot = tl.load(fields).to(tl.int64)
    count = tl.load(fields + 2)
    start = tl.load(fields + 5)
    logits_rows = tl.load(sampled + row * SAMPLED + 1)
    stated = tl.load(committed + row)

    # `commit` installs a proposal for a row on a request slot that commits
    # (no row error): a row on the device, or a staged row that samples.
    installs = (
        (slot < slots)
        & (stated != NONE)
        & ((start == NONE) | ((logits_rows > 0) & (count > 0)))
    )
    if installs:
        lane = tile * BLOCK + tl.arange(0, BLOCK)
        inside = lane < vocabulary
        source = (row * (WIDTH - 1) + column) * vocabulary + lane
        values = tl.load(proposal_distributions + source, mask=inside)
        target = (slot * (WIDTH - 1) + column) * vocabulary + lane
        tl.store(distributions + target, values, mask=inside)
