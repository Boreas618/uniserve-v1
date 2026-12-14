//! The wire encoding of the records: what each field's bytes are, as specifications, and the
//! verified writers that append them.

// The records' imports and types.
use super::*;

verus! {

/// Wire tag byte for [`Medium`].
pub open spec fn spec_tier_byte(tier: Medium) -> u8 {
    match tier {
        Medium::Device => 0,
        Medium::Host => 1,
        Medium::Remote => 2,
    }
}

/// Whether `group` lies in the valid wire range `0..GROUPS`.
pub open spec fn spec_valid_group(group: GroupId) -> bool {
    group.0 < GROUPS
}

/// Whether `stamps` fits in a `u32` length prefix and carries only valid group identifiers.
pub open spec fn spec_valid_stamps(stamps: Seq<(GroupId, u64)>) -> bool {
    &&& stamps.len() <= u32::MAX
    &&& forall|i: int| 0 <= i < stamps.len() ==> spec_valid_group((#[trigger] stamps[i]).0)
}

/// Whether `tier` is a valid offload target for [`Request::Store`] (`Host` or `Remote`).
pub open spec fn spec_valid_store_tier(tier: Medium) -> bool {
    !matches!(tier, Medium::Device)
}

/// Whether `code` lies in the valid wire transport domain (`0..=MAX_TRANSPORT_CODE`).
pub open spec fn spec_valid_transport(code: TransportCode) -> bool {
    code.0 <= 1
}

/// Wire tag byte for [`Cause`].
pub open spec fn spec_cause_byte(cause: Cause) -> u8 {
    match cause {
        Cause::Owner => 0,
        Cause::Position => 1,
        Cause::Key => 2,
        Cause::Group => 3,
        Cause::Class => 4,
        Cause::Size => 5,
        Cause::Copy => 6,
        Cause::Request => 7,
    }
}

/// Spec encoding of a sequence of 32-byte keys (without the leading count).
pub open spec fn spec_keys_body(keys: Seq<Key>) -> Seq<u8>
    decreases keys.len(),
{
    if keys.len() == 0 {
        Seq::empty()
    } else {
        spec_keys_body(keys.drop_last()) + keys.last().0@
    }
}

/// Spec encoding of a length-prefixed key list.
pub open spec fn spec_encode_keys(keys: Seq<Key>) -> Seq<u8> {
    spec_u32_to_le_bytes(keys.len() as u32) + spec_keys_body(keys)
}

/// Spec encoding of one entry of an import's tables, `(class, first position, count)`.
pub open spec fn spec_encode_table(table: (u8, u32, u32)) -> Seq<u8> {
    seq![table.0] + spec_u32_to_le_bytes(table.1) + spec_u32_to_le_bytes(table.2)
}

/// Spec encoding of an import's tables (without the leading count).
pub open spec fn spec_tables_body(tables: Seq<(u8, u32, u32)>) -> Seq<u8>
    decreases tables.len(),
{
    if tables.len() == 0 {
        Seq::empty()
    } else {
        spec_tables_body(tables.drop_last()) + spec_encode_table(tables.last())
    }
}

/// Spec encoding of an import's length-prefixed tables.
pub open spec fn spec_encode_tables(tables: Seq<(u8, u32, u32)>) -> Seq<u8> {
    spec_u32_to_le_bytes(tables.len() as u32) + spec_tables_body(tables)
}

/// Spec encoding of one [`Page`].
pub open spec fn spec_encode_page(page: Page) -> Seq<u8> {
    spec_u32_to_le_bytes(page.arena) + spec_u64_to_le_bytes(page.offset) + spec_u64_to_le_bytes(page.bytes)
}

/// Spec encoding of a sequence of pages (without the leading count).
pub open spec fn spec_pages_body(pages: Seq<Page>) -> Seq<u8>
    decreases pages.len(),
{
    if pages.len() == 0 {
        Seq::empty()
    } else {
        spec_pages_body(pages.drop_last()) + spec_encode_page(pages.last())
    }
}

/// Spec encoding of a length-prefixed page list.
pub open spec fn spec_encode_pages(pages: Seq<Page>) -> Seq<u8> {
    spec_u32_to_le_bytes(pages.len() as u32) + spec_pages_body(pages)
}

/// Spec encoding of one [`Location`].
pub open spec fn spec_encode_location(location: Location) -> Seq<u8> {
    match location {
        Location::Page(page) => seq![0u8] + spec_encode_page(page),
        Location::Tier(tier) => seq![1u8] + spec_u32_to_le_bytes(tier),
    }
}

/// Spec encoding of what a demand copies.
pub open spec fn spec_encode_copy_of(copy_of: Option<Location>) -> Seq<u8> {
    match copy_of {
        None => seq![0u8],
        Some(location) => seq![1u8] + spec_encode_location(location),
    }
}

/// Spec encoding of one [`Demand`].
pub open spec fn spec_encode_demand(d: Demand) -> Seq<u8> {
    spec_u64_to_le_bytes(d.owner.0)
        + spec_u32_to_le_bytes(d.context)
        + spec_u32_to_le_bytes(d.position)
        + spec_u32_to_le_bytes(d.arena)
        + spec_u64_to_le_bytes(d.bytes)
        + spec_u64_to_le_bytes(d.align)
        + seq![if d.optional { 1u8 } else { 0u8 }]
        + spec_encode_copy_of(d.copy_of)
}

/// Spec encoding of a sequence of demands (without the leading count).
pub open spec fn spec_demands_body(demands: Seq<Demand>) -> Seq<u8>
    decreases demands.len(),
{
    if demands.len() == 0 {
        Seq::empty()
    } else {
        spec_demands_body(demands.drop_last()) + spec_encode_demand(demands.last())
    }
}

/// Spec encoding of a length-prefixed demand list.
pub open spec fn spec_encode_demands(demands: Seq<Demand>) -> Seq<u8> {
    spec_u32_to_le_bytes(demands.len() as u32) + spec_demands_body(demands)
}

/// Spec encoding of one offset an allocator answered.
pub open spec fn spec_encode_offset(offset: Option<u64>) -> Seq<u8> {
    match offset {
        None => seq![0u8],
        Some(o) => seq![1u8] + spec_u64_to_le_bytes(o),
    }
}

/// Spec encoding of a sequence of offsets (without the leading count).
pub open spec fn spec_offsets_body(offsets: Seq<Option<u64>>) -> Seq<u8>
    decreases offsets.len(),
{
    if offsets.len() == 0 {
        Seq::empty()
    } else {
        spec_offsets_body(offsets.drop_last()) + spec_encode_offset(offsets.last())
    }
}

/// Spec encoding of a length-prefixed offset list.
pub open spec fn spec_encode_offsets(offsets: Seq<Option<u64>>) -> Seq<u8> {
    spec_u32_to_le_bytes(offsets.len() as u32) + spec_offsets_body(offsets)
}

/// Spec encoding of one move an allocator answered.
pub open spec fn spec_encode_move(m: (Page, Location)) -> Seq<u8> {
    spec_encode_page(m.0) + spec_encode_location(m.1)
}

/// Spec encoding of a sequence of moves (without the leading count).
pub open spec fn spec_moves_body(moves: Seq<(Page, Location)>) -> Seq<u8>
    decreases moves.len(),
{
    if moves.len() == 0 {
        Seq::empty()
    } else {
        spec_moves_body(moves.drop_last()) + spec_encode_move(moves.last())
    }
}

/// Spec encoding of a length-prefixed move list.
pub open spec fn spec_encode_moves(moves: Seq<(Page, Location)>) -> Seq<u8> {
    spec_u32_to_le_bytes(moves.len() as u32) + spec_moves_body(moves)
}

/// Spec encoding of one reach of a `Grow` item: a context class and the position after the last
/// one its owner's step needs placed in it.
pub open spec fn spec_encode_reach(reach: (u8, u32)) -> Seq<u8> {
    seq![reach.0] + spec_u32_to_le_bytes(reach.1)
}

/// Spec encoding of a sequence of reaches (without the leading count).
pub open spec fn spec_reaches_body(reaches: Seq<(u8, u32)>) -> Seq<u8>
    decreases reaches.len(),
{
    if reaches.len() == 0 {
        Seq::empty()
    } else {
        spec_reaches_body(reaches.drop_last()) + spec_encode_reach(reaches.last())
    }
}

/// Spec encoding of a length-prefixed reach list.
pub open spec fn spec_encode_reaches(reaches: Seq<(u8, u32)>) -> Seq<u8> {
    spec_u32_to_le_bytes(reaches.len() as u32) + spec_reaches_body(reaches)
}

/// Spec encoding of one item of a `Grow`: its owner and the reach of each of its context classes.
pub open spec fn spec_encode_item(item: (OwnerId, Vec<(u8, u32)>)) -> Seq<u8> {
    spec_u64_to_le_bytes(item.0.0) + spec_encode_reaches(item.1@)
}

/// Spec encoding of a sequence of `Grow` items (without the leading count).
pub open spec fn spec_items_body(items: Seq<(OwnerId, Vec<(u8, u32)>)>) -> Seq<u8>
    decreases items.len(),
{
    if items.len() == 0 {
        Seq::empty()
    } else {
        spec_items_body(items.drop_last()) + spec_encode_item(items.last())
    }
}

/// Spec encoding of a length-prefixed item list.
pub open spec fn spec_encode_items(items: Seq<(OwnerId, Vec<(u8, u32)>)>) -> Seq<u8> {
    spec_u32_to_le_bytes(items.len() as u32) + spec_items_body(items)
}

/// Spec encoding of one block a `Place` states: its class, position and pages.
pub open spec fn spec_encode_placed(block: (u8, u32, Vec<Page>)) -> Seq<u8> {
    seq![block.0] + spec_u32_to_le_bytes(block.1) + spec_encode_pages(block.2@)
}

/// Spec encoding of a sequence of placed blocks (without the leading count).
pub open spec fn spec_placed_body(blocks: Seq<(u8, u32, Vec<Page>)>) -> Seq<u8>
    decreases blocks.len(),
{
    if blocks.len() == 0 {
        Seq::empty()
    } else {
        spec_placed_body(blocks.drop_last()) + spec_encode_placed(blocks.last())
    }
}

/// Spec encoding of a length-prefixed list of placed blocks.
pub open spec fn spec_encode_placed_blocks(blocks: Seq<(u8, u32, Vec<Page>)>) -> Seq<u8> {
    spec_u32_to_le_bytes(blocks.len() as u32) + spec_placed_body(blocks)
}

/// Spec encoding of the places a question states as held.
pub open spec fn spec_encode_held(held: Option<Vec<Page>>) -> Seq<u8> {
    match held {
        None => seq![0u8],
        Some(pages) => seq![1u8] + spec_encode_pages(pages@),
    }
}

/// Spec encoding of an optional owner.
pub open spec fn spec_encode_opt_owner(owner: Option<OwnerId>) -> Seq<u8> {
    match owner {
        None => seq![0u8],
        Some(o) => seq![1u8] + spec_u64_to_le_bytes(o.0),
    }
}

/// Spec encoding of a sequence of stamps (without the leading count).
pub open spec fn spec_stamps_body(stamps: Seq<(GroupId, u64)>) -> Seq<u8>
    decreases stamps.len(),
{
    if stamps.len() == 0 {
        Seq::empty()
    } else {
        let last = stamps.last();
        spec_stamps_body(stamps.drop_last()) + seq![last.0.0] + spec_u64_to_le_bytes(last.1)
    }
}

/// Spec encoding of a length-prefixed stamp list.
pub open spec fn spec_encode_stamps(stamps: Seq<(GroupId, u64)>) -> Seq<u8> {
    spec_u32_to_le_bytes(stamps.len() as u32) + spec_stamps_body(stamps)
}

/// Spec encoding of a sequence of `(class, reservation)` pairs (without the leading count).
pub open spec fn spec_reservations_body(reservations: Seq<(u8, u64)>) -> Seq<u8>
    decreases reservations.len(),
{
    if reservations.len() == 0 {
        Seq::empty()
    } else {
        let last = reservations.last();
        spec_reservations_body(reservations.drop_last()) + seq![last.0] + spec_u64_to_le_bytes(last.1)
    }
}

/// Spec encoding of a length-prefixed `(class, reservation)` list.
pub open spec fn spec_encode_reservations(reservations: Seq<(u8, u64)>) -> Seq<u8> {
    spec_u32_to_le_bytes(reservations.len() as u32) + spec_reservations_body(reservations)
}

/// Spec encoding of an optional UTF-8 byte payload.
pub open spec fn spec_encode_opt_bytes(text: Option<Seq<u8>>) -> Seq<u8> {
    match text {
        None => seq![0u8],
        Some(bytes) => seq![1u8] + spec_u32_to_le_bytes(bytes.len() as u32) + bytes,
    }
}

/// Spec encoding of a sequence of `u64` words (without leading count).
pub open spec fn spec_u64s_body(values: Seq<u64>) -> Seq<u8>
    decreases values.len(),
{
    if values.len() == 0 {
        Seq::empty()
    } else {
        spec_u64s_body(values.drop_last()) + spec_u64_to_le_bytes(values.last())
    }
}

/// Spec encoding of a sequence of page lists (`Vec<Vec<Page>>`, without leading count).
pub open spec fn spec_blocks_body(blocks: Seq<Vec<Page>>) -> Seq<u8>
    decreases blocks.len(),
{
    if blocks.len() == 0 {
        Seq::empty()
    } else {
        spec_blocks_body(blocks.drop_last()) + spec_encode_pages(blocks.last()@)
    }
}

/// Spec encoding of one listing entry.
pub open spec fn spec_encode_listing_entry(e: (Key, u8, u16, u8, Groups, Groups)) -> Seq<u8> {
    e.0.0@
        + seq![e.1]
        + spec_u16_to_le_bytes(e.2)
        + seq![e.3]
        + spec_u64_to_le_bytes(e.4)
        + spec_u64_to_le_bytes(e.5)
}

/// Spec encoding of listing entries (without leading count).
pub open spec fn spec_listing_body(entries: Seq<(Key, u8, u16, u8, Groups, Groups)>) -> Seq<u8>
    decreases entries.len(),
{
    if entries.len() == 0 {
        Seq::empty()
    } else {
        spec_listing_body(entries.drop_last()) + spec_encode_listing_entry(entries.last())
    }
}

/// Spec encoding of one run of an owner's shared blocks (`Completion::Owners`).
pub open spec fn spec_encode_owner_run(run: (u32, OwnerId, u8, u32, u32)) -> Seq<u8> {
    spec_u32_to_le_bytes(run.0)
        + spec_u64_to_le_bytes(run.1.0)
        + seq![run.2]
        + spec_u32_to_le_bytes(run.3)
        + spec_u32_to_le_bytes(run.4)
}

/// Spec encoding of runs of owners' shared blocks (without leading count).
pub open spec fn spec_owner_runs_body(runs: Seq<(u32, OwnerId, u8, u32, u32)>) -> Seq<u8>
    decreases runs.len(),
{
    if runs.len() == 0 {
        Seq::empty()
    } else {
        spec_owner_runs_body(runs.drop_last()) + spec_encode_owner_run(runs.last())
    }
}

/// Spec encoding of a [`Request`] record under `id`.
pub open spec fn spec_encode_request(id: RequestId, req: Request) -> Seq<u8> {
    spec_u64_to_le_bytes(id.0) + match req {
        Request::Attach { owner, group } => {
            seq![0u8] + spec_u64_to_le_bytes(owner.0) + seq![group.0]
        }
        Request::Detach { owner, after } => {
            seq![1u8] + spec_u64_to_le_bytes(owner.0) + spec_encode_stamps(after@)
        }
        Request::Pin { owner, class, at, keys } => {
            seq![3u8]
                + spec_u64_to_le_bytes(owner.0)
                + seq![class]
                + spec_u32_to_le_bytes(at)
                + spec_encode_keys(keys@)
        }
        Request::Release { owner, class, at, count, after } => {
            seq![4u8]
                + spec_u64_to_le_bytes(owner.0)
                + seq![class]
                + spec_u32_to_le_bytes(at)
                + spec_u32_to_le_bytes(count)
                + spec_encode_stamps(after@)
        }
        Request::Commit { owner, class, at, key, tokens, after } => {
            seq![5u8]
                + spec_u64_to_le_bytes(owner.0)
                + seq![class]
                + spec_u32_to_le_bytes(at)
                + key.0@
                + spec_u16_to_le_bytes(tokens)
                + spec_encode_stamps(after@)
        }
        Request::Clone { owner, class, at, key } => {
            seq![6u8]
                + spec_u64_to_le_bytes(owner.0)
                + seq![class]
                + spec_u32_to_le_bytes(at)
                + key.0@
        }
        Request::Lend { owner, lease, after } => {
            seq![7u8]
                + spec_u64_to_le_bytes(owner.0)
                + spec_u64_to_le_bytes(lease)
                + spec_encode_stamps(after@)
        }
        Request::Evict { keys } => {
            seq![8u8] + spec_encode_keys(keys@)
        }
        Request::Load { owner, class, at, keys } => {
            seq![10u8]
                + spec_u64_to_le_bytes(owner.0)
                + seq![class]
                + spec_u32_to_le_bytes(at)
                + spec_encode_keys(keys@)
        }
        Request::Store { group, keys, tier, reservation } => match reservation {
            None => seq![11u8] + seq![group.0] + spec_encode_keys(keys@) + seq![spec_tier_byte(tier)],
            Some(r) => seq![30u8]
                + seq![group.0]
                + spec_encode_keys(keys@)
                + seq![spec_tier_byte(tier)]
                + spec_u64_to_le_bytes(r),
        },
        Request::EvictHost { keys } => {
            seq![31u8] + spec_encode_keys(keys@)
        }
        Request::Save { owner, key, units } => {
            seq![12u8] + spec_u64_to_le_bytes(owner.0) + key.0@ + spec_u32_to_le_bytes(units)
        }
        Request::Restore { owner, key } => {
            seq![13u8] + spec_u64_to_le_bytes(owner.0) + key.0@
        }
        Request::Finish { copy, ok, after } => {
            seq![14u8]
                + spec_u64_to_le_bytes(copy.0)
                + seq![if ok { 1u8 } else { 0u8 }]
                + spec_encode_stamps(after@)
        }
        Request::Prefetch { group, class, units, keys, deadline } => {
            seq![15u8]
                + seq![group.0]
                + seq![class]
                + spec_u32_to_le_bytes(units)
                + spec_encode_keys(keys@)
                + spec_u64_to_le_bytes(deadline)
        }
        Request::List => seq![16u8],
        Request::SetTarget { arena, bytes } => {
            seq![17u8] + spec_u32_to_le_bytes(arena) + spec_u64_to_le_bytes(bytes)
        }
        Request::Replicate { owner, class, at, from, group, after } => {
            seq![18u8]
                + spec_u64_to_le_bytes(owner.0)
                + seq![class]
                + spec_u32_to_le_bytes(at)
                + seq![from]
                + seq![group.0]
                + spec_encode_stamps(after@)
        }
        Request::Import { owner, tables, lender, follow, transport, trace } => {
            let endpoint_bytes = match lender.endpoint {
                Some(s) => Some(encode_utf8(s@)),
                None => None,
            };
            seq![19u8]
                + spec_u64_to_le_bytes(owner.0)
                + spec_encode_tables(tables@)
                + spec_encode_opt_bytes(endpoint_bytes)
                + spec_u32_to_le_bytes(lender.session)
                + spec_u64_to_le_bytes(lender.owner.0)
                + seq![if follow { 1u8 } else { 0u8 }]
                + seq![transport.0]
                + spec_u64_to_le_bytes(trace)
        }
        Request::Grow { group, stamp, items } => {
            seq![21u8] + seq![group.0] + spec_u64_to_le_bytes(stamp) + spec_encode_items(items@)
        }
        Request::Reply { question, offsets, moves } => {
            seq![22u8]
                + spec_u64_to_le_bytes(question)
                + spec_encode_offsets(offsets@)
                + spec_encode_moves(moves@)
        }
        Request::Moved { id, ok, after } => {
            seq![23u8]
                + spec_u64_to_le_bytes(id)
                + seq![if ok { 1u8 } else { 0u8 }]
                + spec_encode_stamps(after@)
        }
        Request::Instance => seq![24u8],
        Request::Lease { arena } => seq![25u8] + spec_u32_to_le_bytes(arena),
        Request::Owners => seq![26u8],
        Request::Admission { open } => seq![33u8, if open { 1u8 } else { 0u8 }],
        Request::Seal { owner, class, at, after } => {
            seq![34u8]
                + spec_u64_to_le_bytes(owner.0)
                + seq![class]
                + spec_u32_to_le_bytes(at)
                + spec_encode_stamps(after@)
        }
        Request::Take { owner, session, lent, class, at, count } => {
            seq![28u8]
                + spec_u64_to_le_bytes(owner.0)
                + spec_u32_to_le_bytes(session)
                + spec_u64_to_le_bytes(lent.0)
                + seq![class]
                + spec_u32_to_le_bytes(at)
                + spec_u32_to_le_bytes(count)
        }
        Request::SwapOut { owner, reservations } => if reservations@.len() == 0 {
            seq![29u8] + spec_u64_to_le_bytes(owner.0)
        } else {
            seq![32u8] + spec_u64_to_le_bytes(owner.0) + spec_encode_reservations(reservations@)
        },
    }
}

/// Spec encoding of a [`Completion`] record under `id`.
pub open spec fn spec_encode_completion(id: RequestId, comp: Completion) -> Seq<u8> {
    spec_u64_to_le_bytes(id.0) + match comp {
        Completion::Done => seq![0u8],
        Completion::Refused { cause } => seq![1u8] + seq![spec_cause_byte(cause)],
        Completion::Attached { slot } => seq![3u8] + spec_u32_to_le_bytes(slot),
        Completion::Pinned { blocks, host } => {
            seq![5u8]
                + spec_u32_to_le_bytes(blocks@.len() as u32)
                + spec_blocks_body(blocks@)
                + spec_u32_to_le_bytes(host)
        }
        Completion::Committed => seq![6u8],
        Completion::Duplicate => seq![7u8],
        Completion::Copy { group, keys, from, to, encodings, parts } => {
            let enc_bytes = match encodings {
                None => seq![0u8],
                Some((src, dst)) => seq![1u8] + src@ + dst@,
            };
            seq![8u8]
                + seq![group.0]
                + spec_encode_keys(keys@)
                + spec_encode_pages(from@)
                + spec_encode_pages(to@)
                + enc_bytes
                + spec_u32_to_le_bytes(parts@.len() as u32)
                + spec_u64s_body(parts@)
        }
        Completion::Cloned => seq![9u8],
        Completion::Loaded => seq![10u8],
        Completion::Stored { keys } => seq![11u8] + spec_encode_keys(keys@),
        Completion::Saved => seq![12u8],
        Completion::Restored => seq![13u8],
        Completion::Imported { pages } => seq![14u8] + spec_encode_pages(pages@),
        Completion::Failed => seq![15u8],
        Completion::Evicted { keys } => seq![16u8] + spec_encode_keys(keys@),
        Completion::Prefetched { found } => seq![17u8] + spec_u32_to_le_bytes(found),
        Completion::Listing { keys } => {
            seq![18u8] + spec_u32_to_le_bytes(keys@.len() as u32) + spec_listing_body(keys@)
        }
        Completion::Resized { bytes } => seq![19u8] + spec_u64_to_le_bytes(bytes),
        Completion::Replicated { pages } => seq![20u8] + spec_encode_pages(pages@),
        Completion::Upcall { question, migrate, demands, held, arena } => {
            match arena {
                None => seq![22u8]
                    + spec_u64_to_le_bytes(question)
                    + seq![if migrate { 1u8 } else { 0u8 }]
                    + spec_encode_demands(demands@)
                    + spec_encode_held(held),
                Some(a) => seq![32u8]
                    + spec_u32_to_le_bytes(a)
                    + spec_u64_to_le_bytes(question)
                    + seq![if migrate { 1u8 } else { 0u8 }]
                    + spec_encode_demands(demands@)
                    + spec_encode_held(held),
            }
        }
        Completion::Place { owner, through, blocks } => {
            seq![23u8]
                + spec_u64_to_le_bytes(owner.0)
                + spec_u32_to_le_bytes(through)
                + spec_encode_placed_blocks(blocks@)
        }
        Completion::Move { id, page, to, after } => {
            seq![24u8]
                + spec_u64_to_le_bytes(id)
                + spec_encode_page(page)
                + spec_encode_location(to)
                + spec_encode_stamps(after@)
        }
        Completion::Repoint { id, page, to, after } => {
            seq![34u8]
                + spec_u64_to_le_bytes(id)
                + spec_encode_page(page)
                + spec_encode_page(to)
                + spec_encode_stamps(after@)
        }
        Completion::Freed { pages } => seq![25u8] + spec_encode_pages(pages@),
        Completion::Undone { pages } => seq![35u8] + spec_encode_pages(pages@),
        Completion::Shortage { owner, rollback_pages } => {
            seq![26u8] + spec_encode_opt_owner(owner) + spec_encode_pages(rollback_pages@)
        }
        Completion::Returned { owner } => seq![27u8] + spec_u64_to_le_bytes(owner.0),
        Completion::Fixed { pages, fixed } => {
            seq![30u8] + spec_encode_pages(pages@) + seq![if fixed { 1u8 } else { 0u8 }]
        }
        Completion::Owners { runs } => {
            seq![28u8] + spec_u32_to_le_bytes(runs@.len() as u32) + spec_owner_runs_body(runs@)
        }
        Completion::Taken { blocks } => {
            seq![31u8] + spec_u32_to_le_bytes(blocks@.len() as u32) + spec_blocks_body(blocks@)
        }
        Completion::Followed { blocks, pages, done } => {
            seq![33u8]
                + spec_encode_reaches(blocks@)
                + spec_encode_pages(pages@)
                + seq![if done { 1u8 } else { 0u8 }]
        }
    }
}

/// Wire domain validity for [`Request`]: every list/text length fits in `u32`, every [`GroupId`]
/// is below [`GROUPS`], `Store::tier` is an offload tier (`Host` or `Remote`), and
/// `Import::transport` lies in `0..=MAX_TRANSPORT_CODE`.
pub open spec fn spec_request_wire_valid(req: Request) -> bool {
    match req {
        Request::Attach { group, .. } => spec_valid_group(group),
        Request::Detach { after, .. } => spec_valid_stamps(after@),
        Request::Pin { keys, .. } => keys@.len() <= u32::MAX,
        Request::Release { after, .. } => spec_valid_stamps(after@),
        Request::Commit { after, .. } => spec_valid_stamps(after@),
        Request::Seal { after, .. } => spec_valid_stamps(after@),
        Request::Clone { .. } => true,
        Request::Lend { after, .. } => spec_valid_stamps(after@),
        Request::Evict { keys } => keys@.len() <= u32::MAX,
        Request::Load { keys, .. } => keys@.len() <= u32::MAX,
        Request::EvictHost { keys } => keys@.len() <= u32::MAX,
        Request::Store { group, keys, tier, .. } => {
            &&& spec_valid_group(group)
            &&& keys@.len() <= u32::MAX
            &&& spec_valid_store_tier(tier)
        }
        Request::Save { .. } | Request::Restore { .. } => true,
        Request::Finish { after, .. } => spec_valid_stamps(after@),
        Request::Prefetch { group, keys, .. } => {
            &&& spec_valid_group(group)
            &&& keys@.len() <= u32::MAX
        }
        Request::List | Request::SetTarget { .. } => true,
        Request::Replicate { group, after, .. } => {
            &&& spec_valid_group(group)
            &&& spec_valid_stamps(after@)
        }
        Request::Import { tables, lender, transport, .. } => {
            &&& tables@.len() <= u32::MAX
            &&& match lender.endpoint {
                Some(s) => encode_utf8(s@).len() <= u32::MAX,
                None => true,
            }
            &&& spec_valid_transport(transport)
        }
        Request::Grow { group, items, .. } => {
            &&& spec_valid_group(group)
            &&& items@.len() <= u32::MAX
            &&& forall|i: int| 0 <= i < items@.len() ==> (#[trigger] items@[i]).1@.len() <= u32::MAX
        }
        Request::Reply { offsets, moves, .. } => {
            &&& offsets@.len() <= u32::MAX
            &&& moves@.len() <= u32::MAX
        }
        Request::Moved { after, .. } => spec_valid_stamps(after@),
        Request::Instance
        | Request::Lease { .. }
        | Request::Owners
        | Request::Take { .. }
        | Request::Admission { .. } => true,
        Request::SwapOut { reservations, .. } => reservations@.len() <= u32::MAX,
    }
}

/// Wire domain validity for [`Completion`]: every list/nested list length fits in `u32` and every
/// [`GroupId`] is below [`GROUPS`].
pub open spec fn spec_completion_wire_valid(comp: Completion) -> bool {
    match comp {
        Completion::Done
        | Completion::Refused { .. }
        | Completion::Attached { .. }
        | Completion::Committed
        | Completion::Duplicate
        | Completion::Cloned
        | Completion::Loaded
        | Completion::Saved
        | Completion::Restored
        | Completion::Failed
        | Completion::Prefetched { .. }
        | Completion::Resized { .. }
        | Completion::Returned { .. } => true,
        Completion::Shortage { rollback_pages, .. } => rollback_pages@.len() <= u32::MAX,
        Completion::Pinned { blocks, .. } => {
            &&& blocks@.len() <= u32::MAX
            &&& forall|i: int| 0 <= i < blocks@.len() ==> (#[trigger] blocks@[i])@.len() <= u32::MAX
        }
        Completion::Taken { blocks } => {
            &&& blocks@.len() <= u32::MAX
            &&& forall|i: int| 0 <= i < blocks@.len() ==> (#[trigger] blocks@[i])@.len() <= u32::MAX
        }
        Completion::Copy { group, keys, from, to, parts, .. } => {
            &&& spec_valid_group(group)
            &&& keys@.len() <= u32::MAX
            &&& from@.len() <= u32::MAX
            &&& to@.len() <= u32::MAX
            &&& parts@.len() <= u32::MAX
        }
        Completion::Stored { keys } | Completion::Evicted { keys } => keys@.len() <= u32::MAX,
        Completion::Imported { pages }
        | Completion::Replicated { pages }
        | Completion::Freed { pages }
        | Completion::Undone { pages }
        | Completion::Fixed { pages, .. } => pages@.len() <= u32::MAX,
        Completion::Followed { blocks, pages, .. } => {
            blocks@.len() <= u32::MAX && pages@.len() <= u32::MAX
        }
        Completion::Listing { keys } => keys@.len() <= u32::MAX,
        Completion::Upcall { demands, held, .. } => {
            &&& demands@.len() <= u32::MAX
            &&& match held {
                Some(pages) => pages@.len() <= u32::MAX,
                None => true,
            }
        }
        Completion::Place { blocks, .. } => {
            &&& blocks@.len() <= u32::MAX
            &&& forall|i: int| 0 <= i < blocks@.len() ==> (#[trigger] blocks@[i]).2@.len() <= u32::MAX
        }
        Completion::Move { after, .. } | Completion::Repoint { after, .. } => {
            spec_valid_stamps(after@)
        }
        Completion::Owners { runs } => runs@.len() <= u32::MAX,
    }
}

pub(super) fn push_u8_decimal(out: &mut String, n: u8) {
    if n >= 100 {
        out.push((b'0' + (n / 100)) as char);
        out.push((b'0' + ((n / 10) % 10)) as char);
        out.push((b'0' + (n % 10)) as char);
    } else if n >= 10 {
        out.push((b'0' + (n / 10)) as char);
        out.push((b'0' + (n % 10)) as char);
    } else {
        out.push((b'0' + n) as char);
    }
}

pub(super) fn wire_err(msg: &str) -> WireError {
    WireError(msg.to_owned())
}

pub(super) fn wire_err_u8(prefix: &str, value: u8, suffix: &str) -> WireError {
    let mut s = prefix.to_owned();
    push_u8_decimal(&mut s, value);
    s.push_str(suffix);
    WireError(s)
}

pub(super) fn tier_byte(tier: Medium) -> (res: u8)
    requires
        spec_valid_store_tier(tier),
    ensures
        res == spec_tier_byte(tier),
{
    assert!(!matches!(tier, Medium::Device), "store tier must be Host or Remote");
    match tier {
        Medium::Device => 0,
        Medium::Host => 1,
        Medium::Remote => 2,
    }
}

/// Appends a wire group byte after checking `group.0 < GROUPS`.
pub(super) fn push_group(out: &mut Vec<u8>, group: GroupId)
    requires
        spec_valid_group(group),
    ensures
        final(out)@ =~= old(out)@ + seq![group.0],
{
    assert!(group.0 < GROUPS, "group id exceeds GROUPS");
    out.push(group.0);
}

/// Appends a `u32` list length prefix after checking `len <= u32::MAX`.
pub(super) fn push_len_u32(out: &mut Vec<u8>, len: usize)
    requires
        len <= u32::MAX,
    ensures
        final(out)@ =~= old(out)@ + spec_u32_to_le_bytes(len as u32),
{
    assert!(len <= u32::MAX as usize, "wire list length exceeds u32::MAX");
    push_u32_le(out, len as u32);
}

pub(super) fn cause_byte(cause: Cause) -> (res: u8)
    ensures
        res == spec_cause_byte(cause),
{
    match cause {
        Cause::Owner => 0,
        Cause::Position => 1,
        Cause::Key => 2,
        Cause::Group => 3,
        Cause::Class => 4,
        Cause::Size => 5,
        Cause::Copy => 6,
        Cause::Request => 7,
    }
}

pub(super) fn push_u16_le(out: &mut Vec<u8>, value: u16)
    ensures
        final(out)@ =~= old(out)@ + spec_u16_to_le_bytes(value),
{
    out.push((value & 0xff) as u8);
    out.push(((value >> 8) & 0xff) as u8);
    proof {
        reveal(spec_u16_to_le_bytes);
    }
}

pub(super) fn push_u32_le(out: &mut Vec<u8>, value: u32)
    ensures
        final(out)@ =~= old(out)@ + spec_u32_to_le_bytes(value),
{
    out.push((value & 0xff) as u8);
    out.push(((value >> 8) & 0xff) as u8);
    out.push(((value >> 16) & 0xff) as u8);
    out.push(((value >> 24) & 0xff) as u8);
    proof {
        reveal(spec_u32_to_le_bytes);
    }
}

pub(super) fn push_u64_le(out: &mut Vec<u8>, value: u64)
    ensures
        final(out)@ =~= old(out)@ + spec_u64_to_le_bytes(value),
{
    out.push((value & 0xff) as u8);
    out.push(((value >> 8) & 0xff) as u8);
    out.push(((value >> 16) & 0xff) as u8);
    out.push(((value >> 24) & 0xff) as u8);
    out.push(((value >> 32) & 0xff) as u8);
    out.push(((value >> 40) & 0xff) as u8);
    out.push(((value >> 48) & 0xff) as u8);
    out.push(((value >> 56) & 0xff) as u8);
    proof {
        reveal(spec_u64_to_le_bytes);
    }
}

pub(super) fn push_slice(out: &mut Vec<u8>, bytes: &[u8])
    ensures
        final(out)@ =~= old(out)@ + bytes@,
{
    let ghost base = old(out)@;
    let mut i: usize = 0;
    while i < bytes.len()
        invariant
            i <= bytes@.len(),
            out@ =~= base + bytes@.subrange(0, i as int),
        decreases bytes@.len() - i,
    {
        out.push(bytes[i]);
        proof {
            assert(bytes@.subrange(0, (i + 1) as int) =~= bytes@.subrange(0, i as int).push(bytes@[i as int]));
        }
        i += 1;
    }
    proof {
        assert(bytes@.subrange(0, bytes@.len() as int) =~= bytes@);
    }
}

pub(super) fn push_keys(out: &mut Vec<u8>, keys: &[Key])
    requires
        keys@.len() <= u32::MAX,
    ensures
        final(out)@ =~= old(out)@ + spec_encode_keys(keys@),
{
    let ghost base = old(out)@ + spec_u32_to_le_bytes(keys@.len() as u32);
    push_len_u32(out, keys.len());
    let mut i: usize = 0;
    while i < keys.len()
        invariant
            i <= keys@.len(),
            out@ =~= base + spec_keys_body(keys@.subrange(0, i as int)),
        decreases keys@.len() - i,
    {
        let ghost prev = keys@.subrange(0, i as int);
        let ghost next = keys@.subrange(0, (i + 1) as int);
        push_slice(out, &keys[i].0);
        proof {
            assert(next.drop_last() =~= prev);
            assert(next.last() == keys@[i as int]);
            assert(spec_keys_body(next) =~= spec_keys_body(prev) + keys@[i as int].0@);
            assert((base + spec_keys_body(prev)) + keys@[i as int].0@ =~= base + spec_keys_body(next));
        }
        i += 1;
    }
    proof {
        assert(keys@.subrange(0, keys@.len() as int) =~= keys@);
    }
}

pub(super) fn push_table(out: &mut Vec<u8>, table: &(u8, u32, u32))
    ensures
        final(out)@ =~= old(out)@ + spec_encode_table(*table),
{
    out.push(table.0);
    push_u32_le(out, table.1);
    push_u32_le(out, table.2);
}

pub(super) fn push_tables(out: &mut Vec<u8>, tables: &[(u8, u32, u32)])
    requires
        tables@.len() <= u32::MAX,
    ensures
        final(out)@ =~= old(out)@ + spec_encode_tables(tables@),
{
    let ghost base = old(out)@ + spec_u32_to_le_bytes(tables@.len() as u32);
    push_len_u32(out, tables.len());
    let mut i: usize = 0;
    while i < tables.len()
        invariant
            i <= tables@.len(),
            out@ =~= base + spec_tables_body(tables@.subrange(0, i as int)),
        decreases tables@.len() - i,
    {
        let ghost prev = tables@.subrange(0, i as int);
        let ghost next = tables@.subrange(0, (i + 1) as int);
        push_table(out, &tables[i]);
        proof {
            assert(next.drop_last() =~= prev);
            assert(next.last() == tables@[i as int]);
            assert(spec_tables_body(next) =~= spec_tables_body(prev) + spec_encode_table(tables@[i as int]));
            assert((base + spec_tables_body(prev)) + spec_encode_table(tables@[i as int])
                =~= base + spec_tables_body(next));
        }
        i += 1;
    }
    proof {
        assert(tables@.subrange(0, tables@.len() as int) =~= tables@);
    }
}

pub(super) fn push_page(out: &mut Vec<u8>, page: &Page)
    ensures
        final(out)@ =~= old(out)@ + spec_encode_page(*page),
{
    push_u32_le(out, page.arena);
    push_u64_le(out, page.offset);
    push_u64_le(out, page.bytes);
}

pub(super) fn push_pages(out: &mut Vec<u8>, pages: &[Page])
    requires
        pages@.len() <= u32::MAX,
    ensures
        final(out)@ =~= old(out)@ + spec_encode_pages(pages@),
{
    let ghost base = old(out)@ + spec_u32_to_le_bytes(pages@.len() as u32);
    push_len_u32(out, pages.len());
    let mut i: usize = 0;
    while i < pages.len()
        invariant
            i <= pages@.len(),
            out@ =~= base + spec_pages_body(pages@.subrange(0, i as int)),
        decreases pages@.len() - i,
    {
        let ghost prev = pages@.subrange(0, i as int);
        let ghost next = pages@.subrange(0, (i + 1) as int);
        push_page(out, &pages[i]);
        proof {
            assert(next.drop_last() =~= prev);
            assert(next.last() == pages@[i as int]);
            assert(spec_pages_body(next) =~= spec_pages_body(prev) + spec_encode_page(pages@[i as int]));
            assert((base + spec_pages_body(prev)) + spec_encode_page(pages@[i as int])
                =~= base + spec_pages_body(next));
        }
        i += 1;
    }
    proof {
        assert(pages@.subrange(0, pages@.len() as int) =~= pages@);
    }
}

pub(super) fn push_location(out: &mut Vec<u8>, location: &Location)
    ensures
        final(out)@ =~= old(out)@ + spec_encode_location(*location),
{
    match location {
        Location::Page(page) => {
            out.push(0);
            push_page(out, page);
        }
        Location::Tier(tier) => {
            out.push(1);
            push_u32_le(out, *tier);
        }
    }
}

pub(super) fn push_copy_of(out: &mut Vec<u8>, copy_of: &Option<Location>)
    ensures
        final(out)@ =~= old(out)@ + spec_encode_copy_of(*copy_of),
{
    match copy_of {
        None => out.push(0),
        Some(location) => {
            out.push(1);
            push_location(out, location);
        }
    }
}

pub(super) fn push_demand(out: &mut Vec<u8>, demand: &Demand)
    ensures
        final(out)@ =~= old(out)@ + spec_encode_demand(*demand),
{
    let ghost base = old(out)@;
    push_u64_le(out, demand.owner.0);
    push_u32_le(out, demand.context);
    push_u32_le(out, demand.position);
    push_u32_le(out, demand.arena);
    push_u64_le(out, demand.bytes);
    push_u64_le(out, demand.align);
    out.push(if demand.optional { 1 } else { 0 });
    push_copy_of(out, &demand.copy_of);
    proof {
        assert(out@ =~= base + spec_u64_to_le_bytes(demand.owner.0) + spec_u32_to_le_bytes(demand.context)
            + spec_u32_to_le_bytes(demand.position) + spec_u32_to_le_bytes(demand.arena)
            + spec_u64_to_le_bytes(demand.bytes) + spec_u64_to_le_bytes(demand.align)
            + seq![if demand.optional { 1u8 } else { 0u8 }] + spec_encode_copy_of(demand.copy_of));
    }
}

pub(super) fn push_demands(out: &mut Vec<u8>, demands: &[Demand])
    requires
        demands@.len() <= u32::MAX,
    ensures
        final(out)@ =~= old(out)@ + spec_encode_demands(demands@),
{
    let ghost base = old(out)@ + spec_u32_to_le_bytes(demands@.len() as u32);
    push_len_u32(out, demands.len());
    let mut i: usize = 0;
    while i < demands.len()
        invariant
            i <= demands@.len(),
            out@ =~= base + spec_demands_body(demands@.subrange(0, i as int)),
        decreases demands@.len() - i,
    {
        let ghost prev = demands@.subrange(0, i as int);
        let ghost next = demands@.subrange(0, (i + 1) as int);
        push_demand(out, &demands[i]);
        proof {
            assert(next.drop_last() =~= prev);
            assert(next.last() == demands@[i as int]);
            assert(spec_demands_body(next) =~= spec_demands_body(prev) + spec_encode_demand(demands@[i as int]));
            assert((base + spec_demands_body(prev)) + spec_encode_demand(demands@[i as int])
                =~= base + spec_demands_body(next));
        }
        i += 1;
    }
    proof {
        assert(demands@.subrange(0, demands@.len() as int) =~= demands@);
    }
}

pub(super) fn push_offsets(out: &mut Vec<u8>, offsets: &[Option<u64>])
    requires
        offsets@.len() <= u32::MAX,
    ensures
        final(out)@ =~= old(out)@ + spec_encode_offsets(offsets@),
{
    let ghost base = old(out)@ + spec_u32_to_le_bytes(offsets@.len() as u32);
    push_len_u32(out, offsets.len());
    let mut i: usize = 0;
    while i < offsets.len()
        invariant
            i <= offsets@.len(),
            out@ =~= base + spec_offsets_body(offsets@.subrange(0, i as int)),
        decreases offsets@.len() - i,
    {
        let ghost prev = offsets@.subrange(0, i as int);
        let ghost next = offsets@.subrange(0, (i + 1) as int);
        match offsets[i] {
            None => out.push(0),
            Some(offset) => {
                out.push(1);
                push_u64_le(out, offset);
            }
        }
        proof {
            assert(next.drop_last() =~= prev);
            assert(next.last() == offsets@[i as int]);
            assert(spec_offsets_body(next) =~= spec_offsets_body(prev) + spec_encode_offset(offsets@[i as int]));
            assert((base + spec_offsets_body(prev)) + spec_encode_offset(offsets@[i as int])
                =~= base + spec_offsets_body(next));
        }
        i += 1;
    }
    proof {
        assert(offsets@.subrange(0, offsets@.len() as int) =~= offsets@);
    }
}

pub(super) fn push_moves(out: &mut Vec<u8>, moves: &[(Page, Location)])
    requires
        moves@.len() <= u32::MAX,
    ensures
        final(out)@ =~= old(out)@ + spec_encode_moves(moves@),
{
    let ghost base = old(out)@ + spec_u32_to_le_bytes(moves@.len() as u32);
    push_len_u32(out, moves.len());
    let mut i: usize = 0;
    while i < moves.len()
        invariant
            i <= moves@.len(),
            out@ =~= base + spec_moves_body(moves@.subrange(0, i as int)),
        decreases moves@.len() - i,
    {
        let ghost prev = moves@.subrange(0, i as int);
        let ghost next = moves@.subrange(0, (i + 1) as int);
        push_page(out, &moves[i].0);
        push_location(out, &moves[i].1);
        proof {
            assert(next.drop_last() =~= prev);
            assert(next.last() == moves@[i as int]);
            assert(spec_moves_body(next) =~= spec_moves_body(prev) + spec_encode_move(moves@[i as int]));
            assert((base + spec_moves_body(prev)) + spec_encode_move(moves@[i as int])
                =~= base + spec_moves_body(next));
        }
        i += 1;
    }
    proof {
        assert(moves@.subrange(0, moves@.len() as int) =~= moves@);
    }
}

pub(super) fn push_reaches(out: &mut Vec<u8>, reaches: &[(u8, u32)])
    requires
        reaches@.len() <= u32::MAX,
    ensures
        final(out)@ =~= old(out)@ + spec_encode_reaches(reaches@),
{
    let ghost base = old(out)@ + spec_u32_to_le_bytes(reaches@.len() as u32);
    push_len_u32(out, reaches.len());
    let mut i: usize = 0;
    while i < reaches.len()
        invariant
            i <= reaches@.len(),
            out@ =~= base + spec_reaches_body(reaches@.subrange(0, i as int)),
        decreases reaches@.len() - i,
    {
        let ghost prev = reaches@.subrange(0, i as int);
        let ghost next = reaches@.subrange(0, (i + 1) as int);
        out.push(reaches[i].0);
        push_u32_le(out, reaches[i].1);
        proof {
            assert(next.drop_last() =~= prev);
            assert(next.last() == reaches@[i as int]);
            assert(spec_reaches_body(next) =~= spec_reaches_body(prev) + spec_encode_reach(reaches@[i as int]));
            assert((base + spec_reaches_body(prev)) + spec_encode_reach(reaches@[i as int])
                =~= base + spec_reaches_body(next));
        }
        i += 1;
    }
    proof {
        assert(reaches@.subrange(0, reaches@.len() as int) =~= reaches@);
    }
}

pub(super) fn push_items(out: &mut Vec<u8>, items: &[(OwnerId, Vec<(u8, u32)>)])
    requires
        items@.len() <= u32::MAX,
        forall|i: int| 0 <= i < items@.len() ==> (#[trigger] items@[i]).1@.len() <= u32::MAX,
    ensures
        final(out)@ =~= old(out)@ + spec_encode_items(items@),
{
    let ghost base = old(out)@ + spec_u32_to_le_bytes(items@.len() as u32);
    push_len_u32(out, items.len());
    let mut i: usize = 0;
    while i < items.len()
        invariant
            i <= items@.len(),
            forall|k: int| 0 <= k < items@.len() ==> (#[trigger] items@[k]).1@.len() <= u32::MAX,
            out@ =~= base + spec_items_body(items@.subrange(0, i as int)),
        decreases items@.len() - i,
    {
        let ghost prev = items@.subrange(0, i as int);
        let ghost next = items@.subrange(0, (i + 1) as int);
        push_u64_le(out, items[i].0.0);
        push_reaches(out, items[i].1.as_slice());
        proof {
            assert(next.drop_last() =~= prev);
            assert(next.last() == items@[i as int]);
            assert(spec_items_body(next) =~= spec_items_body(prev) + spec_encode_item(items@[i as int]));
            assert((base + spec_items_body(prev)) + spec_encode_item(items@[i as int])
                =~= base + spec_items_body(next));
        }
        i += 1;
    }
    proof {
        assert(items@.subrange(0, items@.len() as int) =~= items@);
    }
}

pub(super) fn push_placed_blocks(out: &mut Vec<u8>, blocks: &[(u8, u32, Vec<Page>)])
    requires
        blocks@.len() <= u32::MAX,
        forall|i: int| 0 <= i < blocks@.len() ==> (#[trigger] blocks@[i]).2@.len() <= u32::MAX,
    ensures
        final(out)@ =~= old(out)@ + spec_encode_placed_blocks(blocks@),
{
    let ghost base = old(out)@ + spec_u32_to_le_bytes(blocks@.len() as u32);
    push_len_u32(out, blocks.len());
    let mut i: usize = 0;
    while i < blocks.len()
        invariant
            i <= blocks@.len(),
            forall|k: int| 0 <= k < blocks@.len() ==> (#[trigger] blocks@[k]).2@.len() <= u32::MAX,
            out@ =~= base + spec_placed_body(blocks@.subrange(0, i as int)),
        decreases blocks@.len() - i,
    {
        let ghost prev = blocks@.subrange(0, i as int);
        let ghost next = blocks@.subrange(0, (i + 1) as int);
        out.push(blocks[i].0);
        push_u32_le(out, blocks[i].1);
        push_pages(out, blocks[i].2.as_slice());
        proof {
            assert(next.drop_last() =~= prev);
            assert(next.last() == blocks@[i as int]);
            assert(spec_placed_body(next) =~= spec_placed_body(prev) + spec_encode_placed(blocks@[i as int]));
            assert((base + spec_placed_body(prev)) + spec_encode_placed(blocks@[i as int])
                =~= base + spec_placed_body(next));
        }
        i += 1;
    }
    proof {
        assert(blocks@.subrange(0, blocks@.len() as int) =~= blocks@);
    }
}

pub(super) fn push_held(out: &mut Vec<u8>, held: &Option<Vec<Page>>)
    requires
        match *held {
            Some(pages) => pages@.len() <= u32::MAX,
            None => true,
        },
    ensures
        final(out)@ =~= old(out)@ + spec_encode_held(*held),
{
    match held {
        None => out.push(0),
        Some(pages) => {
            out.push(1);
            push_pages(out, pages.as_slice());
        }
    }
}

pub(super) fn push_opt_owner(out: &mut Vec<u8>, owner: &Option<OwnerId>)
    ensures
        final(out)@ =~= old(out)@ + spec_encode_opt_owner(*owner),
{
    match owner {
        None => out.push(0),
        Some(o) => {
            out.push(1);
            push_u64_le(out, o.0);
        }
    }
}

pub(super) fn push_stamps(out: &mut Vec<u8>, stamps: &Stamps)
    requires
        spec_valid_stamps(stamps@),
    ensures
        final(out)@ =~= old(out)@ + spec_encode_stamps(stamps@),
{
    let ghost base = old(out)@ + spec_u32_to_le_bytes(stamps@.len() as u32);
    push_len_u32(out, stamps.len());
    let mut i: usize = 0;
    while i < stamps.len()
        invariant
            i <= stamps@.len(),
            spec_valid_stamps(stamps@),
            out@ =~= base + spec_stamps_body(stamps@.subrange(0, i as int)),
        decreases stamps@.len() - i,
    {
        let ghost prev = stamps@.subrange(0, i as int);
        let ghost next = stamps@.subrange(0, (i + 1) as int);
        let (group, sequence) = stamps[i];
        push_group(out, group);
        push_u64_le(out, sequence);
        proof {
            assert(next.drop_last() =~= prev);
            assert(next.last() == stamps@[i as int]);
            assert(spec_stamps_body(next)
                =~= spec_stamps_body(prev) + seq![group.0] + spec_u64_to_le_bytes(sequence));
            assert(((base + spec_stamps_body(prev)) + seq![group.0]) + spec_u64_to_le_bytes(sequence)
                =~= base + spec_stamps_body(next));
        }
        i += 1;
    }
    proof {
        assert(stamps@.subrange(0, stamps@.len() as int) =~= stamps@);
    }
}

pub(super) fn push_reservations(out: &mut Vec<u8>, reservations: &Vec<(u8, u64)>)
    requires
        reservations@.len() <= u32::MAX,
    ensures
        final(out)@ =~= old(out)@ + spec_encode_reservations(reservations@),
{
    let ghost base = old(out)@ + spec_u32_to_le_bytes(reservations@.len() as u32);
    push_len_u32(out, reservations.len());
    let mut i: usize = 0;
    while i < reservations.len()
        invariant
            i <= reservations@.len(),
            out@ =~= base + spec_reservations_body(reservations@.subrange(0, i as int)),
        decreases reservations@.len() - i,
    {
        let ghost prev = reservations@.subrange(0, i as int);
        let ghost next = reservations@.subrange(0, (i + 1) as int);
        let (class, reservation) = reservations[i];
        out.push(class);
        push_u64_le(out, reservation);
        proof {
            assert(next.drop_last() =~= prev);
            assert(next.last() == reservations@[i as int]);
            assert(spec_reservations_body(next)
                =~= spec_reservations_body(prev) + seq![class] + spec_u64_to_le_bytes(reservation));
            assert(((base + spec_reservations_body(prev)) + seq![class])
                + spec_u64_to_le_bytes(reservation) =~= base + spec_reservations_body(next));
        }
        i += 1;
    }
    proof {
        assert(reservations@.subrange(0, reservations@.len() as int) =~= reservations@);
    }
}

pub(super) fn push_opt_text(out: &mut Vec<u8>, text: &Option<String>)
    requires
        match *text {
            Some(s) => encode_utf8(s@).len() <= u32::MAX,
            None => true,
        },
    ensures
        final(out)@ =~= old(out)@ + spec_encode_opt_bytes(
            match *text {
                Some(s) => Some(encode_utf8(s@)),
                None => None,
            },
        ),
{
    match text {
        None => {
            out.push(0);
        }
        Some(s) => {
            out.push(1);
            let bytes = s.as_str().as_bytes();
            push_len_u32(out, bytes.len());
            push_slice(out, bytes);
        }
    }
}

} // verus!
