"""Verification acceptance over token trees and chains (``accept``).

Each program owns one request ``r`` whose tokens occupy ``[offsets[r], offsets[r+1])``
in the step's tensors. Position ``0`` of the row is its certain root token
(``parents == -1``); any later position ``j`` carries a draft token when
``0 <= parents[start + j] < count``.

Which draft edges ``p -> j`` stand depends on ``rates[0]``:

- standard (``rates[0] < 0``): ``chosen[start + p] == ids[start + j]``;
- synthetic (``rates[0] >= 0``, vLLM 0.34.0's ``"synthetic"`` method):
  ``draws[1, start + p] < rates[depth(p)]``.

Standing status propagates top-down from root ``0`` (if a standing parent has
multiple matching children in a tree, the lowest-indexed child stands). For each
position ``k`` in the row:

- ``commit[start + k] = 1`` if ``k`` stands, else ``0``;
- ``committed[start + k] = ids[start + c]`` if ``k`` has standing child ``c``,
  else ``chosen[start + k]``.
"""

import triton
import triton.language as tl


@triton.jit(do_not_specialize=["rows", "tokens"])
def accept(
    chosen_ptr,
    ids_ptr,
    parents_ptr,
    offsets_ptr,
    rates_ptr,
    draws_ptr,
    commit_ptr,
    committed_ptr,
    rows,
    tokens,
    RATES_LEN: tl.constexpr,  # noqa: N803
    BLOCK: tl.constexpr,  # noqa: N803
):
    """Per-token ``commit`` flags and ``committed`` tokens, one program per request."""
    row = tl.program_id(0)
    if row >= rows:
        return

    start = tl.load(offsets_ptr + row).to(tl.int64)
    end = tl.load(offsets_ptr + row + 1).to(tl.int64)
    count = (end - start).to(tl.int32)
    j = tl.arange(0, BLOCK)

    if count > 0:
        in_row = j < count
        pos = start + j

        ids = tl.load(ids_ptr + pos, mask=in_row, other=0)
        parents = tl.load(parents_ptr + pos, mask=in_row, other=-1)
        chosen = tl.load(chosen_ptr + pos, mask=in_row, other=0)
        synthetic = tl.load(rates_ptr) >= 0.0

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
        p_chosen = tl.load(chosen_ptr + start + safe_p, mask=has_parent, other=0)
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

        # Propagate standing status top-down from root `j == 0`, breaking tree ties by lowest index.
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
            first_child = tl.min(tl.where(same_parent, j[None, :], BLOCK), axis=1)
            standing = standing | (cand & (j == first_child))

        # Committed token at each position k: standing child's id if k has one, else chosen[k].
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
