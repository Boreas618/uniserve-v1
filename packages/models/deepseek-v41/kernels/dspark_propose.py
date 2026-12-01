"""DSpark step prep (next_ids + last standing index) and Proposal packing."""

import triton
import triton.language as tl

NO_SLOT = tl.constexpr(0xFFFFFFFF)


@triton.jit(
    do_not_specialize=["rows", "tokens", "vocab_cap", "max_pages", "page_size"]
)
def dspark_prepare_entries(
    ids_ptr,  # *u32 [tokens]
    positions_ptr,  # *i32 [tokens]
    offsets_ptr,  # *u32 [rows + 1]
    tables_ptr,  # *u32 [rows, max_pages] (drafter spanned page table)
    chosen_ptr,  # *u32 [tokens] (verify: committed) or [rows] (prefill)
    commit_ptr,  # *u32 [tokens] (verify only)
    next_ids_ptr,  # *u32 [tokens]
    last_idx_ptr,  # *u32 [rows]
    draft_slots_ptr,  # *u32 [tokens] (drafter KV slots; NO_SLOT if unused)
    rows,
    tokens,
    vocab_cap,
    max_pages,
    page_size,
    IS_VERIFY: tl.constexpr,  # noqa: N803
    BLOCK: tl.constexpr,  # noqa: N803
):
    row = tl.program_id(0)
    if row >= rows:
        return
    start = tl.load(offsets_ptr + row).to(tl.int64)
    end = tl.load(offsets_ptr + row + 1).to(tl.int64)
    count = (end - start).to(tl.int32)
    cap_u32 = vocab_cap.to(tl.uint32)
    table_base = tables_ptr + row.to(tl.int64) * max_pages.to(tl.int64)
    page_i32 = page_size.to(tl.int32)
    max_pg_i32 = max_pages.to(tl.int32)
    no_slot = tl.full([BLOCK], NO_SLOT, dtype=tl.uint32)

    if IS_VERIFY:
        j = tl.arange(0, BLOCK)
        in_row = j < count
        pos = start + j
        c = tl.load(commit_ptr + pos, mask=in_row, other=0)
        comm = tl.minimum(
            tl.load(chosen_ptr + pos, mask=in_row, other=0), cap_u32
        )
        tl.store(next_ids_ptr + pos, tl.where(in_row, comm, 0), mask=in_row)
        stands = in_row & (c != 0)
        kv_pos = tl.load(positions_ptr + pos, mask=in_row, other=-1).to(
            tl.int32
        )
        pg = kv_pos // page_i32
        page_off = kv_pos - pg * page_i32
        valid_pg = stands & (kv_pos >= 0) & (pg >= 0) & (pg < max_pg_i32)
        unit = tl.load(
            table_base + tl.where(valid_pg, pg, 0).to(tl.int64),
            mask=valid_pg,
            other=NO_SLOT,
        ).to(tl.uint32)
        valid_slot = valid_pg & (unit != NO_SLOT)
        slot_val = (unit.to(tl.int64) * page_size + page_off.to(tl.int64)).to(
            tl.uint32
        )
        tl.store(
            draft_slots_ptr + pos,
            tl.where(valid_slot, slot_val, no_slot),
            mask=in_row,
        )
        last_local = tl.max(tl.where(stands, j, 0), axis=0).to(tl.int64)
        tl.store(
            last_idx_ptr + row,
            tl.where(count > 0, start + last_local, 0).to(tl.uint32),
        )
    else:
        row_chosen = tl.minimum(tl.load(chosen_ptr + row), cap_u32)
        for base in range(0, count, BLOCK):
            j = base + tl.arange(0, BLOCK)
            in_row = j < count
            pos = start + j
            is_last = j == (count - 1)
            next_id = tl.load(
                ids_ptr + pos + 1, mask=in_row & (~is_last), other=0
            )
            nxt = tl.minimum(tl.where(is_last, row_chosen, next_id), cap_u32)
            tl.store(next_ids_ptr + pos, tl.where(in_row, nxt, 0), mask=in_row)
            kv_pos = tl.load(positions_ptr + pos, mask=in_row, other=-1).to(
                tl.int32
            )
            pg = kv_pos // page_i32
            page_off = kv_pos - pg * page_i32
            valid_pg = in_row & (kv_pos >= 0) & (pg >= 0) & (pg < max_pg_i32)
            unit = tl.load(
                table_base + tl.where(valid_pg, pg, 0).to(tl.int64),
                mask=valid_pg,
                other=NO_SLOT,
            ).to(tl.uint32)
            valid_slot = valid_pg & (unit != NO_SLOT)
            slot_val = (
                unit.to(tl.int64) * page_size + page_off.to(tl.int64)
            ).to(tl.uint32)
            tl.store(
                draft_slots_ptr + pos,
                tl.where(valid_slot, slot_val, no_slot),
                mask=in_row,
            )
        tl.store(
            last_idx_ptr + row, tl.where(count > 0, end - 1, 0).to(tl.uint32)
        )

    if row == rows - 1:
        j_pad = tl.arange(0, BLOCK)
        for pad_off in range(end.to(tl.int32), tokens.to(tl.int32), BLOCK):
            idx = pad_off + j_pad
            tl.store(
                next_ids_ptr + idx,
                tl.zeros([BLOCK], dtype=tl.uint32),
                mask=idx < tokens,
            )
            tl.store(draft_slots_ptr + idx, no_slot, mask=idx < tokens)


@triton.jit(do_not_specialize=["rows", "step", "vocab_cap"])
def dspark_pack_proposal(
    draft_ptr,  # *u32 [rows]
    tokens_out_ptr,  # *u32 [rows, DRAFTS]
    parents_out_ptr,  # *i32 [rows, DRAFTS]
    rows,
    step,
    vocab_cap,
    DRAFTS: tl.constexpr,  # noqa: N803
    BLOCK: tl.constexpr,  # noqa: N803
):
    pid = tl.program_id(0)
    r = pid * BLOCK + tl.arange(0, BLOCK)
    in_rows = r < rows
    tok = tl.minimum(
        tl.load(draft_ptr + r, mask=in_rows, other=0), vocab_cap.to(tl.uint32)
    )
    dst = r.to(tl.int64) * DRAFTS + step.to(tl.int64)
    tl.store(tokens_out_ptr + dst, tok, mask=in_rows)
    tl.store(
        parents_out_ptr + dst,
        tl.full([BLOCK], step - 1, dtype=tl.int32),
        mask=in_rows,
    )
