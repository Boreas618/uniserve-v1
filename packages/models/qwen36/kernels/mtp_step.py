"""Multi-token prediction (MTP) step preparation and proposal packing kernels.

Three small Triton programs keep all MTP indexing on the device inside the
captured step graph:

- ``mtp_prepare_entries``: builds the entry-pass next token ids, MTP KV cache
  write slots (from the spanned ``mtp`` page table, masking rejected verify
  positions to ``NO_SLOT``), each row's last standing token index, last cache
  and rotary positions, and chained-step offsets/query flags.
- ``mtp_prepare_chain``: computes a chained draft step's rotary positions,
  visible KV lengths, and MTP KV cache write slots for step ``s >= 1``.
- ``mtp_pack_proposal``: packs ``D`` draft vectors ``[R] U32`` into
  ``Proposal { tokens: [R, D] U32, parents: [R, D] I32 }`` (chain ``-1, 0, ...``).
"""

import triton
import triton.language as tl

NO_SLOT = tl.constexpr(0xFFFFFFFF)


@triton.jit(do_not_specialize=["rows", "tokens", "max_pages", "vocab_cap"])
def mtp_prepare_entries(
    ids_ptr,  # *u32 [tokens]
    positions_ptr,  # *i32 [pos_axes * tokens]
    offsets_ptr,  # *u32 [rows + 1]
    lengths_ptr,  # *u32 [rows] (seq_lens)
    queries_ptr,  # *u32 [rows]
    tables_ptr,  # *u32 [rows, max_pages]
    chosen_ptr,  # *u32 [tokens] (verify: committed) or [rows] (prefill: chosen)
    commit_ptr,  # *u32 [tokens] (verify only; unused when IS_VERIFY == False)
    next_ids_ptr,  # *u32 [tokens]
    entry_slots_ptr,  # *u32 [tokens]
    last_idx_ptr,  # *u32 [rows]
    last_kv_pos_ptr,  # *u32 [rows]
    last_rope_pos_ptr,  # *i32 [pos_axes * rows]
    chain_offsets_ptr,  # *u32 [rows + 1]
    chain_queries_ptr,  # *u32 [rows]
    rows,
    tokens,
    max_pages,
    vocab_cap,
    PAGE: tl.constexpr,  # noqa: N803
    POS_AXES: tl.constexpr,  # noqa: N803
    IS_VERIFY: tl.constexpr,  # noqa: N803
    BLOCK: tl.constexpr,  # noqa: N803
):
    """Prepares MTP entry-pass inputs and per-row last-standing coordinates."""
    row = tl.program_id(0)
    if row >= rows:
        return

    tl.store(chain_offsets_ptr + row, row.to(tl.uint32))
    if row == rows - 1:
        tl.store(chain_offsets_ptr + rows, rows.to(tl.uint32))

    start = tl.load(offsets_ptr + row).to(tl.int64)
    end = tl.load(offsets_ptr + row + 1).to(tl.int64)
    count = (end - start).to(tl.int32)
    q = tl.load(queries_ptr + row).to(tl.int32)
    seq_len = tl.load(lengths_ptr + row).to(tl.int32)
    is_real = (q > 0) & (seq_len >= q) & (count > 0)
    kv_start = tl.where(is_real, seq_len - q, 0)
    table = tables_ptr + row.to(tl.int64) * max_pages
    cap_u32 = vocab_cap.to(tl.uint32)

    if IS_VERIFY:
        j = tl.arange(0, BLOCK)
        in_row = j < count
        pos = start + j
        c = tl.load(commit_ptr + pos, mask=in_row, other=0)
        comm = tl.load(chosen_ptr + pos, mask=in_row, other=0)
        comm = tl.minimum(comm, cap_u32)

        stands = in_row & (c != 0)
        write_this = is_real & stands & (j < q)
        kv_pos = kv_start + j
        pg = kv_pos // PAGE
        off = kv_pos % PAGE
        unit = tl.load(
            table + pg,
            mask=write_this & (pg >= 0) & (pg < max_pages),
            other=0,
        ).to(tl.int64)
        slot = tl.where(
            write_this & (unit != 0),
            (unit * PAGE + off.to(tl.int64)).to(tl.uint32),
            NO_SLOT,
        )
        tl.store(
            next_ids_ptr + pos,
            tl.where(is_real & in_row, comm, 0).to(tl.uint32),
            mask=in_row,
        )
        tl.store(entry_slots_ptr + pos, slot, mask=in_row)

        last_local = tl.max(tl.where(stands, j, 0), axis=0).to(tl.int32)
        last_tok = tl.where(is_real, start + last_local.to(tl.int64), 0)
        last_kv = tl.where(is_real, kv_start + last_local, 0)
    else:
        row_chosen = tl.load(chosen_ptr + row)
        row_chosen = tl.minimum(row_chosen, cap_u32)
        for base in range(0, count, BLOCK):
            j = base + tl.arange(0, BLOCK)
            in_row = j < count
            pos = start + j
            is_last = j == (count - 1)

            next_id = tl.load(
                ids_ptr + pos + 1, mask=in_row & (~is_last), other=0
            )
            nxt = tl.where(is_last, row_chosen, next_id)
            nxt = tl.minimum(nxt, cap_u32)

            kv_pos = kv_start + j
            pg = kv_pos // PAGE
            off = kv_pos % PAGE
            write_this = is_real & in_row
            unit = tl.load(
                table + pg,
                mask=write_this & (pg >= 0) & (pg < max_pages),
                other=0,
            ).to(tl.int64)
            slot = tl.where(
                write_this & (unit != 0),
                (unit * PAGE + off.to(tl.int64)).to(tl.uint32),
                NO_SLOT,
            )
            tl.store(
                next_ids_ptr + pos,
                tl.where(write_this, nxt, 0).to(tl.uint32),
                mask=in_row,
            )
            tl.store(entry_slots_ptr + pos, slot, mask=in_row)

        last_tok = tl.where(is_real, end - 1, 0)
        last_kv = tl.where(is_real, seq_len - 1, 0)

    tl.store(last_idx_ptr + row, last_tok.to(tl.uint32))
    tl.store(last_kv_pos_ptr + row, last_kv.to(tl.uint32))
    tl.store(chain_queries_ptr + row, tl.where(is_real, 1, 0).to(tl.uint32))

    for axis in tl.static_range(POS_AXES):
        rope_val = tl.load(
            positions_ptr + axis * tokens + last_tok,
            mask=is_real,
            other=0,
        )
        tl.store(last_rope_pos_ptr + axis * rows + row, rope_val)

    # Zero trailing padding tokens past `offsets[rows]`.
    if row == rows - 1:
        j_pad = tl.arange(0, BLOCK)
        for pad_off in range(end.to(tl.int32), tokens.to(tl.int32), BLOCK):
            idx = pad_off + j_pad
            m = idx < tokens
            tl.store(next_ids_ptr + idx, tl.zeros([BLOCK], dtype=tl.uint32), mask=m)
            tl.store(entry_slots_ptr + idx, tl.full([BLOCK], NO_SLOT, dtype=tl.uint32), mask=m)


@triton.jit(do_not_specialize=["rows", "max_pages", "step"])
def mtp_prepare_chain(
    last_kv_pos_ptr,  # *u32 [rows]
    last_rope_pos_ptr,  # *i32 [pos_axes * rows]
    chain_queries_ptr,  # *u32 [rows]
    tables_ptr,  # *u32 [rows, max_pages]
    chain_pos_ptr,  # *i32 [pos_axes * rows]
    chain_lens_ptr,  # *u32 [rows]
    chain_slots_ptr,  # *u32 [rows]
    rows,
    max_pages,
    step,
    PAGE: tl.constexpr,  # noqa: N803
    POS_AXES: tl.constexpr,  # noqa: N803
    BLOCK: tl.constexpr,  # noqa: N803
):
    """Computes rotary positions, KV lengths, and MTP write slots for chained draft step ``step``."""
    pid = tl.program_id(0)
    r = pid * BLOCK + tl.arange(0, BLOCK)
    in_rows = r < rows

    q = tl.load(chain_queries_ptr + r, mask=in_rows, other=0)
    active = in_rows & (q > 0)

    kv_base = tl.load(last_kv_pos_ptr + r, mask=active, other=0).to(tl.int32)
    kv_pos = kv_base + step.to(tl.int32)
    pg = kv_pos // PAGE
    off = kv_pos % PAGE
    unit = tl.load(
        tables_ptr + r.to(tl.int64) * max_pages + pg.to(tl.int64),
        mask=active & (pg >= 0) & (pg < max_pages),
        other=0,
    ).to(tl.int64)
    slot = tl.where(
        active & (unit != 0),
        (unit * PAGE + off.to(tl.int64)).to(tl.uint32),
        NO_SLOT,
    )
    kv_len = tl.where(active, (kv_pos + 1).to(tl.uint32), 0)

    tl.store(chain_lens_ptr + r, kv_len, mask=in_rows)
    tl.store(chain_slots_ptr + r, slot, mask=in_rows)

    for axis in tl.static_range(POS_AXES):
        base = tl.load(
            last_rope_pos_ptr + axis * rows + r, mask=active, other=0
        )
        val = tl.where(active, base + step.to(tl.int32), 0)
        tl.store(chain_pos_ptr + axis * rows + r, val, mask=in_rows)


@triton.jit(do_not_specialize=["rows", "step", "vocab_cap"])
def mtp_pack_proposal(
    draft_ptr,  # *u32 [rows]
    chain_queries_ptr,  # *u32 [rows]
    tokens_out_ptr,  # *u32 [rows, DRAFTS]
    parents_out_ptr,  # *i32 [rows, DRAFTS]
    rows,
    step,
    vocab_cap,
    DRAFTS: tl.constexpr,  # noqa: N803
    BLOCK: tl.constexpr,  # noqa: N803
):
    """Writes step ``step``'s proposed token into column ``step`` of ``Proposal``."""
    pid = tl.program_id(0)
    r = pid * BLOCK + tl.arange(0, BLOCK)
    in_rows = r < rows

    q = tl.load(chain_queries_ptr + r, mask=in_rows, other=0)
    active = in_rows & (q > 0)
    tok = tl.load(draft_ptr + r, mask=active, other=0)
    tok = tl.where(active, tl.minimum(tok, vocab_cap.to(tl.uint32)), NO_SLOT)
    parent = tl.where(active, step.to(tl.int32) - 1, -1)

    dst = r.to(tl.int64) * DRAFTS + step.to(tl.int64)
    tl.store(tokens_out_ptr + dst, tok, mask=in_rows)
    tl.store(parents_out_ptr + dst, parent, mask=in_rows)
