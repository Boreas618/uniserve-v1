"""Verification acceptance over token trees and chains (``accept``).

Each program owns one request ``r`` whose tokens occupy ``[offsets[r], offsets[r+1])``
in the step's tensors. Position ``0`` of the row is its certain root token
(``parents == -1``); any later position ``j`` carries a draft token when
``0 <= parents[start + j] < count``.

The rule (``RULE``, ``AcceptArgs::rule``) decides which drafts stand:

- standard (``RULE == 0``) without draft distributions: a draft stands when its
  parent's chosen token equals it (``chosen[start + p] == ids[start + j]``), the
  rule of a drafter that proposes its argmax, which keeps the target's
  distribution;
- standard (``RULE == 0``) with draft distributions (``HAS_DRAFT``): speculative
  sampling (Leviathan et al., 2023, https://arxiv.org/abs/2211.17192) along the
  row's chain. The draft ``x`` at ``j`` stands when its parent stands and
  ``u * q(x) < p(x)``, ``u`` the parent's acceptance draw, ``p`` the target's
  distribution at the parent and ``q`` the one ``x`` was drawn from (``q_k``
  below for the draft after position ``k``). The last standing
  position ``k`` commits a token drawn from ``max(p_k - q_k, 0)`` normalized
  when its child was rejected, and from ``p_k`` when it has no child;
- synthetic (``RULE == 1``, vLLM 0.34.0's ``"synthetic"`` method):
  ``draws[1, start + p] < rates[depth(p)]``, whatever the tokens;
- block (``RULE == 2``): block verification (Sun et al., 2024,
  https://arxiv.org/abs/2403.10444) along the row's chain of ``n`` drafts. With
  ``c_0 = 1`` and ``c_i = min(c_{i-1} p_{i-1}(x_i) / q_{i-1}(x_i), 1)``, the
  residual mass ``r_i = sum_x max(c_i p_i(x) - q_i(x), 0)`` and
  ``h_i = r_i / (r_i + 1 - c_i)`` for ``i < n`` (``1`` when the denominator is
  zero) and ``h_n = c_n``, the row keeps its first ``tau`` drafts, ``tau`` the
  largest ``i >= 1`` whose acceptance draw ``eta_i <= h_i`` (``0`` without
  one), and commits after them a token drawn from ``max(c_tau p_tau - q_tau,
  0)`` normalized when ``tau < n``, from ``p_n`` when ``tau == n``. The
  committed tokens are distributed as the target's, and the expected count of
  kept drafts is at least speculative sampling's.

The distribution rules read the target's distribution at every position
(``target``, ``[tokens, vocabulary]`` F32) and the distribution each draft was
drawn from in place: row ``draft_rows[start + j]`` of ``draft``
(``[entries, vocabulary]`` F32, the slots' draft distributions the base keeps
between the step that proposed the drafts and this one); without ``draft``
(``HAS_DRAFT`` false) the drafter proposed its argmax, whose distribution is
one-hot at the draft. They hold over a chain: position ``j`` is a draft when
its parent is ``j - 1`` and, given ``draft``, it names a row of it
(``draft_rows[start + j] >= 0``); the first position that is not ends the
chain. Draft ``j``'s acceptance draw is
``draws[1, start + j - 1]``, its parent's; the token committed after the kept
drafts at position ``k`` draws ``draws[0, start + k]`` by inverse transform
sampling in token order, the masses summed in FP32.

Standing status propagates top-down from root ``0`` (if a standing parent has
multiple matching children in a tree, the lowest-indexed child stands). For each
position ``k`` in the row:

- ``commit[start + k] = 1`` if ``k`` stands, else ``0``;
- ``committed[start + k] = ids[start + c]`` if ``k`` has standing child ``c``,
  else the token ``k`` commits after it: ``chosen[start + k]`` under the
  equality and synthetic rules, the drawn token under the distribution rules
  (``0`` at a position past the kept drafts).
"""

import triton
import triton.language as tl

#: The rules, as ``AcceptArgs::rule`` numbers them.
STANDARD = tl.constexpr(0)
SYNTHETIC = tl.constexpr(1)
BLOCK_VERIFICATION = tl.constexpr(2)


@triton.jit
def _draft_row(
    draft_rows_ptr,
    child,
    HAS_DRAFT: tl.constexpr,  # noqa: N803
):
    """The row of ``draft`` the draft at step token ``child`` was drawn from.

    Zero without ``HAS_DRAFT``, where no row is read.
    """
    if HAS_DRAFT:
        return tl.load(draft_rows_ptr + child).to(tl.int64)
    return child * 0


@triton.jit
def _draft_probability(
    draft_ptr,
    draft_stride,
    draft_row,
    token,
    HAS_DRAFT: tl.constexpr,  # noqa: N803
):
    """``q(token)`` at ``draft_row``: one for a one-hot (argmax) drafter."""
    if HAS_DRAFT:
        return tl.load(draft_ptr + draft_row * draft_stride + token).to(
            tl.float32
        )
    return 1.0


@triton.jit
def _residual_tile(
    target_ptr,
    target_stride,
    draft_ptr,
    draft_stride,
    position,
    draft_row,
    scale,
    onehot,
    columns,
    vocabulary,
    WITH_DRAFT: tl.constexpr,  # noqa: N803
    HAS_DRAFT: tl.constexpr,  # noqa: N803
):
    """The residual mass ``max(scale * p(x) - q(x), 0)`` over one tile.

    The tile is ``columns`` of the target's row ``position``; ``q`` is zero
    without ``WITH_DRAFT``, ``draft``'s row ``draft_row`` with ``HAS_DRAFT``,
    and one-hot at ``onehot`` otherwise.
    """
    inside = columns < vocabulary
    p = tl.load(
        target_ptr + position * target_stride + columns, mask=inside, other=0.0
    ).to(tl.float32)
    mass = scale * p
    if WITH_DRAFT:
        if HAS_DRAFT:
            q = tl.load(
                draft_ptr + draft_row * draft_stride + columns,
                mask=inside,
                other=0.0,
            ).to(tl.float32)
        else:
            q = tl.where(columns == onehot, 1.0, 0.0)
        mass = mass - q
    return tl.where(inside, tl.maximum(mass, 0.0), 0.0)


@triton.jit
def _residual_mass(
    target_ptr,
    target_stride,
    draft_ptr,
    draft_stride,
    position,
    draft_row,
    scale,
    onehot,
    vocabulary,
    TILE: tl.constexpr,  # noqa: N803
    WITH_DRAFT: tl.constexpr,  # noqa: N803
    HAS_DRAFT: tl.constexpr,  # noqa: N803
):
    """``sum_x max(scale * p(x) - q(x), 0)`` over row ``position``."""
    total = tl.zeros([TILE], dtype=tl.float32)
    for first in range(0, vocabulary, TILE):
        columns = first + tl.arange(0, TILE)
        total += _residual_tile(
            target_ptr,
            target_stride,
            draft_ptr,
            draft_stride,
            position,
            draft_row,
            scale,
            onehot,
            columns,
            vocabulary,
            WITH_DRAFT,
            HAS_DRAFT,
        )
    return tl.sum(total, axis=0)


@triton.jit
def _residual_draw(
    target_ptr,
    target_stride,
    draft_ptr,
    draft_stride,
    position,
    draft_row,
    scale,
    onehot,
    draw,
    vocabulary,
    TILE: tl.constexpr,  # noqa: N803
    WITH_DRAFT: tl.constexpr,  # noqa: N803
    HAS_DRAFT: tl.constexpr,  # noqa: N803
):
    """The token drawn from ``max(scale * p - q, 0)`` normalized.

    Inverse transform sampling at ``draw`` in ``[0, 1)``, in token order: the
    first token whose cumulative mass exceeds ``draw`` of the total. When
    rounding leaves the bound at or past the last cumulative sum, the last token
    of positive mass.
    """
    total = _residual_mass(
        target_ptr,
        target_stride,
        draft_ptr,
        draft_stride,
        position,
        draft_row,
        scale,
        onehot,
        vocabulary,
        TILE,
        WITH_DRAFT,
        HAS_DRAFT,
    )
    bound = tl.minimum(tl.maximum(draw, 0.0), 1.0) * total
    running = 0.0
    zero = tl.full([], 0, dtype=tl.int64)
    vocab_i64 = vocabulary.to(tl.int64)
    found = vocab_i64
    last = zero
    for first in range(0, vocabulary, TILE):
        columns = first.to(tl.int64) + tl.arange(0, TILE).to(tl.int64)
        mass = _residual_tile(
            target_ptr,
            target_stride,
            draft_ptr,
            draft_stride,
            position,
            draft_row,
            scale,
            onehot,
            columns,
            vocab_i64,
            WITH_DRAFT,
            HAS_DRAFT,
        )
        cumulative = tl.cumsum(mass, axis=0) + running
        crossing = (cumulative > bound) & (mass > 0.0)
        found = tl.minimum(
            found, tl.min(tl.where(crossing, columns, vocab_i64), axis=0)
        )
        last = tl.maximum(
            last, tl.max(tl.where(mass > 0.0, columns, zero), axis=0)
        )
        running += tl.sum(mass, axis=0)
    return tl.where(found < vocab_i64, found, last)


@triton.jit
def _distribution_row(
    ids_ptr,
    parents_ptr,
    draws_ptr,
    target_ptr,
    target_stride,
    draft_ptr,
    draft_stride,
    draft_rows_ptr,
    commit_ptr,
    committed_ptr,
    start,
    count,
    tokens,
    vocabulary,
    RULE: tl.constexpr,  # noqa: N803
    BLOCK: tl.constexpr,  # noqa: N803
    TILE: tl.constexpr,  # noqa: N803
    HAS_DRAFT: tl.constexpr,  # noqa: N803
):
    """One row under speculative sampling or block verification.

    The rules are the module docstring's.
    """
    # The chain's drafts: positions 1.. whose parent is the position before
    # and, given the drafter's distributions, that name the one they were
    # drawn from.
    drafts = 0
    open_chain = count > 0
    for j in range(1, BLOCK):
        parent = tl.load(parents_ptr + start + j, mask=j < count, other=-1)
        open_chain = open_chain & (j < count) & (parent == j - 1)
        if HAS_DRAFT:
            drawn_from = tl.load(
                draft_rows_ptr + start + j, mask=j < count, other=-1
            )
            open_chain = open_chain & (drawn_from >= 0)
        drafts += open_chain.to(tl.int32)

    # `kept`: the drafts that stand; `scale`: the residual's `c_kept` (one under
    # speculative sampling).
    kept = 0
    scale = 1.0
    if RULE == BLOCK_VERIFICATION:
        joint = 1.0
        for i in range(1, BLOCK):
            if i <= drafts:
                token = tl.load(ids_ptr + start + i).to(tl.int64)
                p = tl.load(
                    target_ptr + (start + i - 1) * target_stride + token
                )
                q = _draft_probability(
                    draft_ptr,
                    draft_stride,
                    _draft_row(draft_rows_ptr, start + i, HAS_DRAFT),
                    token,
                    HAS_DRAFT,
                )
                ratio = tl.where(
                    q > 0.0, p / q, tl.where(p > 0.0, float("inf"), 0.0)
                )
                joint = tl.minimum(joint * ratio, 1.0)
                h = joint
                if i < drafts:
                    following = tl.load(ids_ptr + start + i + 1).to(tl.int64)
                    residual = _residual_mass(
                        target_ptr,
                        target_stride,
                        draft_ptr,
                        draft_stride,
                        start + i,
                        _draft_row(draft_rows_ptr, start + i + 1, HAS_DRAFT),
                        joint,
                        following,
                        vocabulary,
                        TILE,
                        True,
                        HAS_DRAFT,
                    )
                    denominator = residual + 1.0 - joint
                    h = tl.where(denominator > 0.0, residual / denominator, 1.0)
                eta = tl.load(draws_ptr + tokens + start + i - 1)
                stands = eta <= h
                kept = tl.where(stands, i, kept)
                scale = tl.where(stands, joint, scale)
    else:
        walking = count > 0
        for j in range(1, BLOCK):
            if walking & (j <= drafts):
                token = tl.load(ids_ptr + start + j).to(tl.int64)
                p = tl.load(
                    target_ptr + (start + j - 1) * target_stride + token
                )
                q = _draft_probability(
                    draft_ptr,
                    draft_stride,
                    _draft_row(draft_rows_ptr, start + j, HAS_DRAFT),
                    token,
                    HAS_DRAFT,
                )
                u = tl.load(draws_ptr + tokens + start + j - 1)
                walking = u * q < p
                kept = tl.where(walking, j, kept)

    # The token after the kept drafts: from the residual where a draft was
    # rejected, against the distribution the rejected draft was drawn from;
    # from the target's distribution after the last draft.
    position = start + kept
    rejected = kept < drafts
    following = tl.load(ids_ptr + position + 1, mask=rejected, other=0).to(
        tl.int64
    )
    draw = tl.load(draws_ptr + position)
    if rejected:
        token = _residual_draw(
            target_ptr,
            target_stride,
            draft_ptr,
            draft_stride,
            position,
            _draft_row(draft_rows_ptr, position + 1, HAS_DRAFT),
            scale,
            following,
            draw,
            vocabulary,
            TILE,
            True,
            HAS_DRAFT,
        )
    else:
        token = _residual_draw(
            target_ptr,
            target_stride,
            draft_ptr,
            draft_stride,
            position,
            tl.full([], 0, dtype=tl.int64),
            1.0,
            following,
            draw,
            vocabulary,
            TILE,
            False,
            HAS_DRAFT,
        )

    j = tl.arange(0, BLOCK)
    in_row = j < count
    child = tl.load(ids_ptr + start + j + 1, mask=in_row & (j < kept), other=0)
    committed = tl.where(
        j < kept, child, tl.where(j == kept, token, 0).to(tl.uint32)
    )
    tl.store(commit_ptr + start + j, (j <= kept).to(tl.uint32), mask=in_row)
    tl.store(committed_ptr + start + j, committed.to(tl.uint32), mask=in_row)


@triton.jit(do_not_specialize=["rows", "tokens", "vocabulary"])
def accept(
    chosen_ptr,
    ids_ptr,
    parents_ptr,
    offsets_ptr,
    rates_ptr,
    draws_ptr,
    target_ptr,
    draft_ptr,
    draft_rows_ptr,
    commit_ptr,
    committed_ptr,
    rows,
    tokens,
    vocabulary,
    target_stride,
    draft_stride,
    RULE: tl.constexpr,  # noqa: N803
    RATES_LEN: tl.constexpr,  # noqa: N803
    BLOCK: tl.constexpr,  # noqa: N803
    TILE: tl.constexpr,  # noqa: N803
    HAS_DRAFT: tl.constexpr,  # noqa: N803
):
    """Per-token ``commit`` flags and ``committed`` tokens, one program per request."""
    row = tl.program_id(0)
    if row >= rows:
        return

    start = tl.load(offsets_ptr + row).to(tl.int64)
    end = tl.load(offsets_ptr + row + 1).to(tl.int64)
    count = (end - start).to(tl.int32)
    j = tl.arange(0, BLOCK)

    if (RULE == BLOCK_VERIFICATION) or ((RULE == STANDARD) and HAS_DRAFT):
        if count > 0:
            _distribution_row(
                ids_ptr,
                parents_ptr,
                draws_ptr,
                target_ptr,
                target_stride,
                draft_ptr,
                draft_stride,
                draft_rows_ptr,
                commit_ptr,
                committed_ptr,
                start,
                count,
                tokens,
                vocabulary,
                RULE,
                BLOCK,
                TILE,
                HAS_DRAFT,
            )
    elif count > 0:
        in_row = j < count
        pos = start + j

        ids = tl.load(ids_ptr + pos, mask=in_row, other=0)
        parents = tl.load(parents_ptr + pos, mask=in_row, other=-1)
        chosen = tl.load(chosen_ptr + pos, mask=in_row, other=0)
        synthetic = RULE == SYNTHETIC

        is_root = (j == 0) & in_row
        has_parent = (j > 0) & in_row & (parents >= 0) & (parents < count)

        # Depth of each node along its parent pointers (root = 0, child of root = 1, ...).
        depth = tl.zeros([BLOCK], dtype=tl.int32)
        walk = tl.where(has_parent, parents, -1)
        for _ in tl.static_range(BLOCK):
            up = walk >= 0
            depth += up.to(tl.int32)
            safe_walk = tl.where(up, walk, 0)
            above = tl.load(
                parents_ptr + start + safe_walk,
                mask=up & (walk > 0),
                other=-1,
            )
            walk = tl.where(up, above, -1)

        # Evaluate edge acceptance `parent -> j`.
        safe_p = tl.where(has_parent, parents, 0)
        p_chosen = tl.load(
            chosen_ptr + start + safe_p, mask=has_parent, other=0
        )
        p_draw = tl.load(
            draws_ptr + tokens + start + safe_p,
            mask=has_parent & synthetic,
            other=1.0,
        )
        p_depth = depth - 1
        rate_ok = (p_depth >= 0) & (p_depth < RATES_LEN)
        safe_d = tl.where(rate_ok, p_depth, 0)
        rate = tl.load(
            rates_ptr + safe_d,
            mask=has_parent & synthetic & rate_ok,
            other=0.0,
        )
        edge_ok = has_parent & tl.where(
            synthetic,
            rate_ok & (p_draw < rate),
            p_chosen == ids,
        )

        # Propagate standing status top-down from root `j == 0`, breaking tree ties by
        # lowest index.
        standing = is_root
        for _ in tl.static_range(BLOCK):
            parent_stands = (
                tl.sum(
                    ((parents[:, None] == j[None, :]) & standing[None, :]).to(
                        tl.int32
                    ),
                    axis=1,
                )
                > 0
            )
            cand = edge_ok & parent_stands
            same_parent = (parents[:, None] == parents[None, :]) & cand[None, :]
            first_child = tl.min(
                tl.where(same_parent, j[None, :], BLOCK), axis=1
            )
            standing = standing | (cand & (j == first_child))

        # Committed token at each position k: standing child's id if k has one, else
        # chosen[k].
        is_child_of_k = (parents[None, :] == j[:, None]) & standing[None, :]
        has_standing_child = tl.sum(is_child_of_k.to(tl.int32), axis=1) > 0
        child_id = tl.sum(
            tl.where(is_child_of_k, ids[None, :].to(tl.int64), 0), axis=1
        ).to(tl.uint32)
        committed = tl.where(has_standing_child, child_id, chosen)

        tl.store(
            commit_ptr + pos,
            tl.where(standing, 1, 0).to(tl.uint32),
            mask=in_row,
        )
        tl.store(committed_ptr + pos, committed, mask=in_row)

    # Zero any trailing padding tokens past `offsets[rows]`.
    if row == rows - 1:
        for off in range(end.to(tl.int32), tokens.to(tl.int32), BLOCK):
            idx = off + j
            tail_mask = idx < tokens
            tl.store(
                commit_ptr + idx,
                tl.zeros([BLOCK], dtype=tl.uint32),
                mask=tail_mask,
            )
            tl.store(
                committed_ptr + idx,
                tl.zeros([BLOCK], dtype=tl.uint32),
                mask=tail_mask,
            )
