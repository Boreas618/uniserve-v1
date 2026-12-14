//! [`Completion`] records, encoded and decoded field by field.

// The records' imports and types.
use super::*;

verus! {

pub(super) fn push_blocks(out: &mut Vec<u8>, blocks: &[Vec<Page>])
    requires
        blocks@.len() <= u32::MAX,
        forall|i: int| 0 <= i < blocks@.len() ==> (#[trigger] blocks@[i])@.len() <= u32::MAX,
    ensures
        final(out)@ =~= old(out)@ + spec_u32_to_le_bytes(blocks@.len() as u32)
            + spec_blocks_body(blocks@),
{
    let ghost base = out@ + spec_u32_to_le_bytes(blocks@.len() as u32);
    push_len_u32(out, blocks.len());
    let mut i: usize = 0;
    while i < blocks.len()
        invariant
            i <= blocks@.len(),
            forall|k: int| 0 <= k < blocks@.len() ==> (#[trigger] blocks@[k])@.len() <= u32::MAX,
            out@ =~= base + spec_blocks_body(blocks@.subrange(0, i as int)),
        decreases blocks@.len() - i,
    {
        let ghost prev = blocks@.subrange(0, i as int);
        let ghost next = blocks@.subrange(0, (i + 1) as int);
        push_pages(out, blocks[i].as_slice());
        proof {
            assert(next.drop_last() =~= prev);
            assert(next.last() == blocks@[i as int]);
            assert(spec_blocks_body(next)
                =~= spec_blocks_body(prev) + spec_encode_pages(blocks@[i as int]@));
            assert((base + spec_blocks_body(prev)) + spec_encode_pages(blocks@[i as int]@)
                =~= base + spec_blocks_body(next));
        }
        i += 1;
    }
    proof {
        assert(blocks@.subrange(0, blocks@.len() as int) =~= blocks@);
    }
}

pub(super) fn push_u64s(out: &mut Vec<u8>, parts: &[u64])
    requires
        parts@.len() <= u32::MAX,
    ensures
        final(out)@ =~= old(out)@ + spec_u32_to_le_bytes(parts@.len() as u32)
            + spec_u64s_body(parts@),
{
    let ghost base = out@ + spec_u32_to_le_bytes(parts@.len() as u32);
    push_len_u32(out, parts.len());
    let mut i: usize = 0;
    while i < parts.len()
        invariant
            i <= parts@.len(),
            out@ =~= base + spec_u64s_body(parts@.subrange(0, i as int)),
        decreases parts@.len() - i,
    {
        let ghost prev = parts@.subrange(0, i as int);
        let ghost next = parts@.subrange(0, (i + 1) as int);
        push_u64_le(out, parts[i]);
        proof {
            assert(next.drop_last() =~= prev);
            assert(next.last() == parts@[i as int]);
            assert(spec_u64s_body(next)
                =~= spec_u64s_body(prev) + spec_u64_to_le_bytes(parts@[i as int]));
            assert((base + spec_u64s_body(prev)) + spec_u64_to_le_bytes(parts@[i as int])
                =~= base + spec_u64s_body(next));
        }
        i += 1;
    }
    proof {
        assert(parts@.subrange(0, parts@.len() as int) =~= parts@);
    }
}

pub(super) fn push_listing_entries(out: &mut Vec<u8>, keys: &[(Key, u8, u16, u8, Groups, Groups)])
    requires
        keys@.len() <= u32::MAX,
    ensures
        final(out)@ =~= old(out)@ + spec_u32_to_le_bytes(keys@.len() as u32)
            + spec_listing_body(keys@),
{
    let ghost base = out@ + spec_u32_to_le_bytes(keys@.len() as u32);
    push_len_u32(out, keys.len());
    let mut i: usize = 0;
    while i < keys.len()
        invariant
            i <= keys@.len(),
            out@ =~= base + spec_listing_body(keys@.subrange(0, i as int)),
        decreases keys@.len() - i,
    {
        let ghost prev = keys@.subrange(0, i as int);
        let ghost next = keys@.subrange(0, (i + 1) as int);
        let (key, class, tokens, tiers, groups, hosts) = keys[i];
        push_slice(out, &key.0);
        out.push(class);
        push_u16_le(out, tokens);
        out.push(tiers);
        push_u64_le(out, groups);
        push_u64_le(out, hosts);
        proof {
            assert(next.drop_last() =~= prev);
            assert(next.last() == keys@[i as int]);
            assert(spec_listing_body(next)
                =~= spec_listing_body(prev) + spec_encode_listing_entry(keys@[i as int]));
            assert((base + spec_listing_body(prev)) + spec_encode_listing_entry(keys@[i as int])
                =~= base + spec_listing_body(next));
        }
        i += 1;
    }
    proof {
        assert(keys@.subrange(0, keys@.len() as int) =~= keys@);
    }
}

pub(super) fn push_owner_runs(out: &mut Vec<u8>, runs: &[(u32, OwnerId, u8, u32, u32)])
    requires
        runs@.len() <= u32::MAX,
    ensures
        final(out)@ =~= old(out)@ + spec_u32_to_le_bytes(runs@.len() as u32)
            + spec_owner_runs_body(runs@),
{
    let ghost base = out@ + spec_u32_to_le_bytes(runs@.len() as u32);
    push_len_u32(out, runs.len());
    let mut i: usize = 0;
    while i < runs.len()
        invariant
            i <= runs@.len(),
            out@ =~= base + spec_owner_runs_body(runs@.subrange(0, i as int)),
        decreases runs@.len() - i,
    {
        let ghost prev = runs@.subrange(0, i as int);
        let ghost next = runs@.subrange(0, (i + 1) as int);
        let (session, owner, class, at, count) = runs[i];
        push_u32_le(out, session);
        push_u64_le(out, owner.0);
        out.push(class);
        push_u32_le(out, at);
        push_u32_le(out, count);
        proof {
            assert(next.drop_last() =~= prev);
            assert(next.last() == runs@[i as int]);
            assert(spec_owner_runs_body(next)
                =~= spec_owner_runs_body(prev) + spec_encode_owner_run(runs@[i as int]));
            assert((base + spec_owner_runs_body(prev)) + spec_encode_owner_run(runs@[i as int])
                =~= base + spec_owner_runs_body(next));
        }
        i += 1;
    }
    proof {
        assert(runs@.subrange(0, runs@.len() as int) =~= runs@);
    }
}

/// Decoded `(block_count, owner, class, start, count)` run inside a completion message.
pub(super) type OwnerRun = (u32, OwnerId, u8, u32, u32);

/// Decoded listing entry `(key, class, flags, status, device_groups, host_groups)`.
pub(super) type ListingEntry = (Key, u8, u16, u8, Groups, Groups);

/// Optional `(source_encoding, target_encoding)` pair on a transfer completion.
pub(super) type EncodingPair = ([u8; 32], [u8; 32]);

pub(super) fn read_owner_runs(
    reader: &mut Reader<'_>,
) -> (res: Result<Vec<OwnerRun>, WireError>)
    requires
        old(reader).wf(),
    ensures
        final(reader).wf(),
        final(reader).buf == old(reader).buf,
        match res {
            Ok(rs) => {
                &&& rs@.len() <= u32::MAX
                &&& old(reader).rem() =~= spec_u32_to_le_bytes(rs@.len() as u32)
                    + spec_owner_runs_body(rs@) + final(reader).rem()
            }
            Err(_) => true,
        },
{
    let count = reader.length(21)?;
    let ghost after_len = reader.rem();
    let mut runs: Vec<(u32, OwnerId, u8, u32, u32)> = Vec::with_capacity(count);
    let mut i: usize = 0;
    while i < count
        invariant
            i <= count,
            count <= u32::MAX,
            reader.wf(),
            reader.buf == old(reader).buf,
            runs@.len() == i,
            after_len =~= spec_owner_runs_body(runs@) + reader.rem(),
        decreases count - i,
    {
        let session = reader.word()?;
        let owner = OwnerId(reader.long()?);
        let class = reader.byte()?;
        let at = reader.word()?;
        let held = reader.word()?;
        let run = (session, owner, class, at, held);
        let ghost prev = runs@;
        runs.push(run);
        proof {
            assert(runs@.drop_last() =~= prev);
            assert(runs@.last() == run);
            assert(spec_owner_runs_body(runs@)
                =~= spec_owner_runs_body(prev) + spec_encode_owner_run(run));
            assert(after_len =~= spec_owner_runs_body(runs@) + reader.rem());
        }
        i += 1;
    }
    proof {
        assert(old(reader).rem() =~= spec_u32_to_le_bytes(runs@.len() as u32)
            + spec_owner_runs_body(runs@) + reader.rem());
    }
    Ok(runs)
}

pub(super) fn read_blocks(reader: &mut Reader<'_>) -> (res: Result<Vec<Vec<Page>>, WireError>)
    requires
        old(reader).wf(),
    ensures
        final(reader).wf(),
        final(reader).buf == old(reader).buf,
        match res {
            Ok(bs) => {
                &&& bs@.len() <= u32::MAX
                &&& forall|k: int| 0 <= k < bs@.len() ==> (#[trigger] bs@[k])@.len() <= u32::MAX
                &&& old(reader).rem() =~= spec_u32_to_le_bytes(bs@.len() as u32)
                    + spec_blocks_body(bs@) + final(reader).rem()
            }
            Err(_) => true,
        },
{
    let count = reader.length(4)?;
    let ghost after_len = reader.rem();
    let mut blocks: Vec<Vec<Page>> = Vec::with_capacity(count);
    let mut i: usize = 0;
    while i < count
        invariant
            i <= count,
            count <= u32::MAX,
            reader.wf(),
            reader.buf == old(reader).buf,
            blocks@.len() == i,
            forall|k: int| 0 <= k < blocks@.len() ==> (#[trigger] blocks@[k])@.len() <= u32::MAX,
            after_len =~= spec_blocks_body(blocks@) + reader.rem(),
        decreases count - i,
    {
        let pages = reader.pages()?;
        let ghost prev = blocks@;
        blocks.push(pages);
        proof {
            assert(blocks@.drop_last() =~= prev);
            assert(blocks@.last() == pages);
            assert(spec_blocks_body(blocks@) =~= spec_blocks_body(prev) + spec_encode_pages(pages@));
            assert(after_len =~= spec_blocks_body(blocks@) + reader.rem());
        }
        i += 1;
    }
    proof {
        assert(old(reader).rem() =~= spec_u32_to_le_bytes(blocks@.len() as u32)
            + spec_blocks_body(blocks@) + reader.rem());
    }
    Ok(blocks)
}

pub(super) fn read_u64s(reader: &mut Reader<'_>) -> (res: Result<Vec<u64>, WireError>)
    requires
        old(reader).wf(),
    ensures
        final(reader).wf(),
        final(reader).buf == old(reader).buf,
        match res {
            Ok(ps) => {
                &&& ps@.len() <= u32::MAX
                &&& old(reader).rem() =~= spec_u32_to_le_bytes(ps@.len() as u32)
                    + spec_u64s_body(ps@) + final(reader).rem()
            }
            Err(_) => true,
        },
{
    let count = reader.length(8)?;
    let ghost after_len = reader.rem();
    let mut parts: Vec<u64> = Vec::with_capacity(count);
    let mut i: usize = 0;
    while i < count
        invariant
            i <= count,
            count <= u32::MAX,
            reader.wf(),
            reader.buf == old(reader).buf,
            parts@.len() == i,
            after_len =~= spec_u64s_body(parts@) + reader.rem(),
        decreases count - i,
    {
        let p = reader.long()?;
        let ghost prev = parts@;
        parts.push(p);
        proof {
            assert(parts@.drop_last() =~= prev);
            assert(parts@.last() == p);
            assert(spec_u64s_body(parts@) =~= spec_u64s_body(prev) + spec_u64_to_le_bytes(p));
            assert(after_len =~= spec_u64s_body(parts@) + reader.rem());
        }
        i += 1;
    }
    proof {
        assert(old(reader).rem() =~= spec_u32_to_le_bytes(parts@.len() as u32)
            + spec_u64s_body(parts@) + reader.rem());
    }
    Ok(parts)
}

pub(super) fn read_listing_entries(
    reader: &mut Reader<'_>,
) -> (res: Result<Vec<ListingEntry>, WireError>)
    requires
        old(reader).wf(),
    ensures
        final(reader).wf(),
        final(reader).buf == old(reader).buf,
        match res {
            Ok(ks) => {
                &&& ks@.len() <= u32::MAX
                &&& old(reader).rem() =~= spec_u32_to_le_bytes(ks@.len() as u32)
                    + spec_listing_body(ks@) + final(reader).rem()
            }
            Err(_) => true,
        },
{
    let count = reader.length(52)?;
    let ghost after_len = reader.rem();
    let mut keys: Vec<(Key, u8, u16, u8, Groups, Groups)> = Vec::with_capacity(count);
    let mut i: usize = 0;
    while i < count
        invariant
            i <= count,
            count <= u32::MAX,
            reader.wf(),
            reader.buf == old(reader).buf,
            keys@.len() == i,
            after_len =~= spec_listing_body(keys@) + reader.rem(),
        decreases count - i,
    {
        let k = reader.key()?;
        let class = reader.byte()?;
        let tokens = reader.short()?;
        let tiers = reader.byte()?;
        let groups = reader.long()?;
        let hosts = reader.long()?;
        let entry = (k, class, tokens, tiers, groups, hosts);
        let ghost prev = keys@;
        keys.push(entry);
        proof {
            assert(keys@.drop_last() =~= prev);
            assert(keys@.last() == entry);
            assert(spec_listing_body(keys@)
                =~= spec_listing_body(prev) + spec_encode_listing_entry(entry));
            assert(after_len =~= spec_listing_body(keys@) + reader.rem());
        }
        i += 1;
    }
    proof {
        assert(old(reader).rem() =~= spec_u32_to_le_bytes(keys@.len() as u32)
            + spec_listing_body(keys@) + reader.rem());
    }
    Ok(keys)
}

impl Completion {
    pub(super) fn encode_part_a(&self, id: RequestId, record: &mut Vec<u8>)
        requires
            spec_completion_wire_valid(*self),
            matches!(
                *self,
                Self::Done
                    | Self::Refused {.. }
                    | Self::Attached {.. }
                    | Self::Pinned {.. }
                    | Self::Committed
                    | Self::Duplicate
            ),
        ensures
            final(record)@ =~= old(record)@ + spec_encode_completion(id, *self),
    {
        push_u64_le(record, id.0);
        match self {
            Self::Done => {
                record.push(0);
            }
            Self::Refused { cause } => {
                record.push(1);
                record.push(cause_byte(*cause));
            }
            Self::Attached { slot } => {
                record.push(3);
                push_u32_le(record, *slot);
            }
            Self::Pinned { blocks, host } => {
                record.push(5);
                push_blocks(record, blocks.as_slice());
                push_u32_le(record, *host);
            }
            Self::Committed => {
                record.push(6);
            }
            Self::Duplicate => {
                record.push(7);
            }
            _ => {}
        }
    }

    pub(super) fn encode_copy(&self, id: RequestId, record: &mut Vec<u8>)
        requires
            spec_completion_wire_valid(*self),
            matches!(*self, Self::Copy {.. }),
        ensures
            final(record)@ =~= old(record)@ + spec_encode_completion(id, *self),
    {
        if let Self::Copy {
            group,
            keys,
            from,
            to,
            encodings,
            parts,
        } = self
        {
            let ghost base = record@;
            let ghost hdr = spec_u64_to_le_bytes(id.0);
            push_u64_le(record, id.0);
            let ghost b0 = seq![8u8];
            record.push(8);
            proof {
                assert(record@ == (base + hdr) + b0);
                lemma_seq_append(base, hdr, b0);
            }
            let ghost b1 = b0 + seq![group.0];
            push_group(record, *group);
            proof {
                assert(record@ == (base + (hdr + b0)) + seq![group.0]);
                lemma_seq_append(base, hdr + b0, seq![group.0]);
                lemma_seq_append(hdr, b0, seq![group.0]);
            }
            let ghost b2 = b1 + spec_encode_keys(keys@);
            push_keys(record, keys.as_slice());
            proof {
                lemma_seq_append(base, hdr + b1, spec_encode_keys(keys@));
                lemma_seq_append(hdr, b1, spec_encode_keys(keys@));
            }
            let ghost b3 = b2 + spec_encode_pages(from@);
            push_pages(record, from.as_slice());
            proof {
                lemma_seq_append(base, hdr + b2, spec_encode_pages(from@));
                lemma_seq_append(hdr, b2, spec_encode_pages(from@));
            }
            let ghost b5 = b3 + spec_encode_pages(to@);
            push_pages(record, to.as_slice());
            proof {
                lemma_seq_append(base, hdr + b3, spec_encode_pages(to@));
                lemma_seq_append(hdr, b3, spec_encode_pages(to@));
            }
            let ghost enc_bytes = match *encodings {
                None => seq![0u8],
                Some((src, dst)) => seq![1u8] + src@ + dst@,
            };
            let ghost before_enc = record@;
            match encodings {
                Some((source, destination)) => {
                    record.push(1);
                    push_slice(record, source);
                    push_slice(record, destination);
                    proof {
                        assert(record@ =~= before_enc + enc_bytes);
                    }
                }
                None => {
                    record.push(0);
                    proof {
                        assert(record@ =~= before_enc + enc_bytes);
                    }
                }
            }
            let ghost b6 = b5 + enc_bytes;
            proof {
                lemma_seq_append(base, hdr + b5, enc_bytes);
                lemma_seq_append(hdr, b5, enc_bytes);
            }
            let ghost plen = spec_u32_to_le_bytes(parts@.len() as u32);
            let ghost pbody = spec_u64s_body(parts@);
            let ghost b7 = b6 + plen;
            let ghost b8 = b7 + pbody;
            push_u64s(record, parts.as_slice());
            proof {
                lemma_seq_append(base, hdr + b6, plen);
                lemma_seq_append(hdr, b6, plen);
                lemma_seq_append(base, hdr + b7, pbody);
                lemma_seq_append(hdr, b7, pbody);
                assert(spec_encode_completion(id, *self) == hdr + b8);
            }
        }
    }

    pub(super) fn encode_part_b(&self, id: RequestId, record: &mut Vec<u8>)
        requires
            spec_completion_wire_valid(*self),
            matches!(
                *self,
                Self::Copy {.. }
                    | Self::Cloned
                    | Self::Loaded
                    | Self::Stored {.. }
                    | Self::Saved
                    | Self::Restored
                    | Self::Imported {.. }
            ),
        ensures
            final(record)@ =~= old(record)@ + spec_encode_completion(id, *self),
    {
        match self {
            Self::Copy {.. } => {
                self.encode_copy(id, record);
            }
            Self::Cloned => {
                push_u64_le(record, id.0);
                record.push(9);
            }
            Self::Loaded => {
                push_u64_le(record, id.0);
                record.push(10);
            }
            Self::Stored { keys } => {
                push_u64_le(record, id.0);
                record.push(11);
                push_keys(record, keys.as_slice());
            }
            Self::Saved => {
                push_u64_le(record, id.0);
                record.push(12);
            }
            Self::Restored => {
                push_u64_le(record, id.0);
                record.push(13);
            }
            Self::Imported { pages } => {
                push_u64_le(record, id.0);
                record.push(14);
                push_pages(record, pages.as_slice());
            }
            _ => {}
        }
    }

    pub(super) fn encode_part_c(&self, id: RequestId, record: &mut Vec<u8>)
        requires
            spec_completion_wire_valid(*self),
            matches!(
                *self,
                Self::Failed
                    | Self::Evicted {.. }
                    | Self::Prefetched {.. }
                    | Self::Listing {.. }
                    | Self::Resized {.. }
                    | Self::Replicated {.. }
            ),
        ensures
            final(record)@ =~= old(record)@ + spec_encode_completion(id, *self),
    {
        push_u64_le(record, id.0);
        match self {
            Self::Failed => {
                record.push(15);
            }
            Self::Evicted { keys } => {
                record.push(16);
                push_keys(record, keys.as_slice());
            }
            Self::Prefetched { found } => {
                record.push(17);
                push_u32_le(record, *found);
            }
            Self::Listing { keys } => {
                record.push(18);
                push_listing_entries(record, keys.as_slice());
            }
            Self::Resized { bytes } => {
                record.push(19);
                push_u64_le(record, *bytes);
            }
            Self::Replicated { pages } => {
                record.push(20);
                push_pages(record, pages.as_slice());
            }
            _ => {}
        }
    }

    /// Appends the record of a pre-v20 `Upcall` (tag 22, `arena: None`).
    pub(super) fn encode_upcall_plain(&self, id: RequestId, record: &mut Vec<u8>)
        requires
            spec_completion_wire_valid(*self),
            matches!(*self, Self::Upcall { arena: None, .. }),
        ensures
            final(record)@ =~= old(record)@ + spec_encode_completion(id, *self),
    {
        if let Self::Upcall { question, migrate, demands, held, arena: None } = self {
            push_u64_le(record, id.0);
            let ghost base = record@;
            record.push(22);
            push_u64_le(record, *question);
            record.push(if *migrate { 1 } else { 0 });
            push_demands(record, demands.as_slice());
            push_held(record, held);
            proof {
                assert(record@ =~= base + seq![22u8] + spec_u64_to_le_bytes(*question)
                    + seq![if *migrate { 1u8 } else { 0u8 }] + spec_encode_demands(demands@)
                    + spec_encode_held(*held));
            }
        }
    }

    /// Appends the record of a v20+ `Upcall` carrying an arena tag (tag 32, `arena: Some(a)`).
    pub(super) fn encode_upcall_arena(&self, id: RequestId, record: &mut Vec<u8>)
        requires
            spec_completion_wire_valid(*self),
            matches!(*self, Self::Upcall { arena: Some(_), .. }),
        ensures
            final(record)@ =~= old(record)@ + spec_encode_completion(id, *self),
    {
        if let Self::Upcall { question, migrate, demands, held, arena: Some(a) } = self {
            push_u64_le(record, id.0);
            let ghost base = record@;
            record.push(32);
            push_u32_le(record, *a);
            push_u64_le(record, *question);
            record.push(if *migrate { 1 } else { 0 });
            push_demands(record, demands.as_slice());
            push_held(record, held);
            proof {
                assert(record@ =~= base + seq![32u8] + spec_u32_to_le_bytes(*a)
                    + spec_u64_to_le_bytes(*question) + seq![if *migrate { 1u8 } else { 0u8 }]
                    + spec_encode_demands(demands@) + spec_encode_held(*held));
            }
        }
    }

    pub(super) fn encode_part_d(&self, id: RequestId, record: &mut Vec<u8>)
        requires
            spec_completion_wire_valid(*self),
            matches!(
                *self,
                Self::Place {.. } | Self::Move {.. } | Self::Freed {.. } | Self::Shortage {.. }
                    | Self::Returned {.. }
            ),
        ensures
            final(record)@ =~= old(record)@ + spec_encode_completion(id, *self),
    {
        push_u64_le(record, id.0);
        let ghost base = record@;
        match self {
            Self::Place { owner, through, blocks } => {
                record.push(23);
                push_u64_le(record, owner.0);
                push_u32_le(record, *through);
                push_placed_blocks(record, blocks.as_slice());
                proof {
                    assert(record@ =~= base + seq![23u8] + spec_u64_to_le_bytes(owner.0)
                        + spec_u32_to_le_bytes(*through) + spec_encode_placed_blocks(blocks@));
                }
            }
            Self::Move { id: moved, page, to, after } => {
                record.push(24);
                push_u64_le(record, *moved);
                push_page(record, page);
                push_location(record, to);
                push_stamps(record, after);
                proof {
                    assert(record@ =~= base + seq![24u8] + spec_u64_to_le_bytes(*moved)
                        + spec_encode_page(*page) + spec_encode_location(*to) + spec_encode_stamps(after@));
                }
            }
            Self::Freed { pages } => {
                record.push(25);
                push_pages(record, pages.as_slice());
            }
            Self::Shortage { owner, rollback_pages } => {
                record.push(26);
                push_opt_owner(record, owner);
                push_pages(record, rollback_pages.as_slice());
                proof {
                    assert(record@ =~= base + seq![26u8] + spec_encode_opt_owner(*owner)
                        + spec_encode_pages(rollback_pages@));
                }
            }
            Self::Returned { owner } => {
                record.push(27);
                push_u64_le(record, owner.0);
            }
            _ => {}
        }
    }

    /// Appends the wire record of this completion of request `id` to `record`.
    pub fn encode(&self, id: RequestId, record: &mut Vec<u8>)
        requires
            spec_completion_wire_valid(*self),
        ensures
            final(record)@ =~= old(record)@ + spec_encode_completion(id, *self),
    {
        match self {
            Self::Done
            | Self::Refused {.. }
            | Self::Attached {.. }
            | Self::Pinned {.. }
            | Self::Committed
            | Self::Duplicate => self.encode_part_a(id, record),
            Self::Copy {.. }
            | Self::Cloned
            | Self::Loaded
            | Self::Stored {.. }
            | Self::Saved
            | Self::Restored
            | Self::Imported {.. } => self.encode_part_b(id, record),
            Self::Failed
            | Self::Evicted {.. }
            | Self::Prefetched {.. }
            | Self::Listing {.. }
            | Self::Resized {.. }
            | Self::Replicated {.. } => self.encode_part_c(id, record),
            Self::Upcall { arena: None, .. } => self.encode_upcall_plain(id, record),
            Self::Upcall { arena: Some(_), .. } => self.encode_upcall_arena(id, record),
            Self::Place {.. }
            | Self::Move {.. }
            | Self::Freed {.. }
            | Self::Shortage {.. }
            | Self::Returned {.. } => self.encode_part_d(id, record),
            Self::Fixed {.. } => self.encode_fixed(id, record),
            Self::Owners { runs } => {
                push_u64_le(record, id.0);
                record.push(28);
                push_owner_runs(record, runs.as_slice());
            }
            Self::Taken { blocks } => {
                push_u64_le(record, id.0);
                record.push(31);
                push_blocks(record, blocks.as_slice());
            }
            Self::Followed {.. } => self.encode_followed(id, record),
            Self::Repoint {.. } => self.encode_repoint(id, record),
            Self::Undone { pages } => {
                push_u64_le(record, id.0);
                record.push(35);
                push_pages(record, pages.as_slice());
            }
        }
    }

    /// Appends the record of a `Repoint` (variant 34): its identity, source page, existing target
    /// page, and barrier stamps.
    pub(super) fn encode_repoint(&self, id: RequestId, record: &mut Vec<u8>)
        requires
            spec_completion_wire_valid(*self),
            matches!(*self, Self::Repoint {.. }),
        ensures
            final(record)@ =~= old(record)@ + spec_encode_completion(id, *self),
    {
        if let Self::Repoint { id: moved, page, to, after } = self {
            push_u64_le(record, id.0);
            let ghost base = record@;
            record.push(34);
            push_u64_le(record, *moved);
            push_page(record, page);
            push_page(record, to);
            push_stamps(record, after);
            proof {
                assert(record@ =~= base + seq![34u8] + spec_u64_to_le_bytes(*moved)
                    + spec_encode_page(*page) + spec_encode_page(*to) + spec_encode_stamps(after@));
            }
        }
    }

    /// Appends the record of a `Followed`: its landed `(class, position)` blocks, its pages, then
    /// whether the follow ended.
    pub(super) fn encode_followed(&self, id: RequestId, record: &mut Vec<u8>)
        requires
            spec_completion_wire_valid(*self),
            matches!(*self, Self::Followed {.. }),
        ensures
            final(record)@ =~= old(record)@ + spec_encode_completion(id, *self),
    {
        if let Self::Followed { blocks, pages, done } = self {
            push_u64_le(record, id.0);
            let ghost base = record@;
            record.push(33);
            push_reaches(record, blocks.as_slice());
            push_pages(record, pages.as_slice());
            record.push(if *done { 1 } else { 0 });
            proof {
                assert(record@ =~= base + seq![33u8]
                    + spec_encode_reaches(blocks@)
                    + spec_encode_pages(pages@)
                    + seq![if *done { 1u8 } else { 0u8 }]);
            }
        }
    }

    /// Appends the record of a `Fixed`: its places, then whether they are fixed.
    pub(super) fn encode_fixed(&self, id: RequestId, record: &mut Vec<u8>)
        requires
            spec_completion_wire_valid(*self),
            matches!(*self, Self::Fixed {.. }),
        ensures
            final(record)@ =~= old(record)@ + spec_encode_completion(id, *self),
    {
        if let Self::Fixed { pages, fixed } = self {
            push_u64_le(record, id.0);
            let ghost base = record@;
            record.push(30);
            push_pages(record, pages.as_slice());
            record.push(if *fixed { 1 } else { 0 });
            proof {
                assert(record@ =~= base + seq![30u8] + spec_encode_pages(pages@)
                    + seq![if *fixed { 1u8 } else { 0u8 }]);
            }
        }
    }

    pub(super) fn decode_tag_a(
        Ghost(id): Ghost<RequestId>,
        tag: u8,
        reader: &mut Reader<'_>,
    ) -> (res: Result<Self, WireError>)
        requires
            old(reader).wf(),
            tag <= 7,
        ensures
            final(reader).wf(),
            final(reader).buf == old(reader).buf,
            match res {
                Ok(comp) => spec_completion_wire_valid(comp)
                    && spec_u64_to_le_bytes(id.0) + seq![tag] + old(reader).rem()
                        =~= spec_encode_completion(id, comp) + final(reader).rem(),
                Err(_) => true,
            },
    {
        match tag {
            0 => Ok(Self::Done),
            1 => {
                let cause = match reader.byte()? {
                    0 => Cause::Owner,
                    1 => Cause::Position,
                    2 => Cause::Key,
                    3 => Cause::Group,
                    4 => Cause::Class,
                    5 => Cause::Size,
                    6 => Cause::Copy,
                    7 => Cause::Request,
                    other => {
                        return Err(wire_err_u8("a refusal states cause ", other, ""));
                    }
                };
                Ok(Self::Refused { cause })
            }
            2 | 4 => Err(wire_err_u8(
                "completion variant ",
                tag,
                " is of no version this build speaks",
            )),
            3 => Ok(Self::Attached {
                slot: reader.word()?,
            }),
            5 => {
                let blocks = read_blocks(reader)?;
                let host = reader.word()?;
                Ok(Self::Pinned { blocks, host })
            }
            6 => Ok(Self::Committed),
            _ => Ok(Self::Duplicate),
        }
    }

    pub(super) fn read_opt_encodings(
        reader: &mut Reader<'_>,
    ) -> (res: Result<Option<EncodingPair>, WireError>)
        requires
            old(reader).wf(),
        ensures
            final(reader).wf(),
            final(reader).buf == old(reader).buf,
            match res {
                Ok(None) => old(reader).rem() =~= seq![0u8] + final(reader).rem(),
                Ok(Some((src, dst))) => old(reader).rem()
                    =~= (seq![1u8] + src@ + dst@) + final(reader).rem(),
                Err(_) => true,
            },
    {
        if reader.flag()? {
            let src = reader.digest()?;
            let dst = reader.digest()?;
            proof {
                assert(old(reader).rem() =~= (seq![1u8] + src@ + dst@) + reader.rem());
            }
            Ok(Some((src, dst)))
        } else {
            Ok(None)
        }
    }

    pub(super) fn decode_copy(
        Ghost(id): Ghost<RequestId>,
        reader: &mut Reader<'_>,
    ) -> (res: Result<Self, WireError>)
        requires
            old(reader).wf(),
        ensures
            final(reader).wf(),
            final(reader).buf == old(reader).buf,
            match res {
                Ok(comp) => spec_completion_wire_valid(comp)
                    && spec_u64_to_le_bytes(id.0) + seq![8u8] + old(reader).rem()
                        =~= spec_encode_completion(id, comp) + final(reader).rem(),
                Err(_) => true,
            },
    {
        let ghost b0 = seq![8u8];
        let ghost r0 = reader.rem();
        let group = reader.group()?;
        let ghost r1 = reader.rem();
        let ghost b1 = b0 + seq![group.0];
        proof {
            lemma_seq_step(b0, seq![group.0], r1, r0);
        }
        let keys = reader.keys()?;
        let ghost r2 = reader.rem();
        let ghost b2 = b1 + spec_encode_keys(keys@);
        proof {
            lemma_seq_step(b1, spec_encode_keys(keys@), r2, r1);
        }
        let from = reader.pages()?;
        let ghost r3 = reader.rem();
        let ghost b3 = b2 + spec_encode_pages(from@);
        proof {
            lemma_seq_step(b2, spec_encode_pages(from@), r3, r2);
        }
        let to = reader.pages()?;
        let ghost r5 = reader.rem();
        let ghost b5 = b3 + spec_encode_pages(to@);
        proof {
            lemma_seq_step(b3, spec_encode_pages(to@), r5, r3);
        }
        let encodings = Self::read_opt_encodings(reader)?;
        let ghost r6 = reader.rem();
        let ghost enc_bytes = match encodings {
            None => seq![0u8],
            Some((src, dst)) => seq![1u8] + src@ + dst@,
        };
        let ghost b6 = b5 + enc_bytes;
        proof {
            lemma_seq_step(b5, enc_bytes, r6, r5);
        }
        let parts = read_u64s(reader)?;
        let ghost r7 = reader.rem();
        let ghost plen = spec_u32_to_le_bytes(parts@.len() as u32);
        let ghost pbody = spec_u64s_body(parts@);
        let ghost b8 = b6 + plen + pbody;
        let comp = Self::Copy {
            group,
            keys,
            from,
            to,
            encodings,
            parts,
        };
        proof {
            lemma_seq_step2(b6, plen, pbody, r7, r6);
            assert(b0 + r0 == b8 + r7);
            assert(spec_encode_completion(id, comp) == spec_u64_to_le_bytes(id.0) + b8);
            lemma_seq_step(spec_u64_to_le_bytes(id.0), b0, r0, b0 + r0);
            lemma_seq_step(spec_u64_to_le_bytes(id.0), b8, r7, b8 + r7);
        }
        Ok(comp)
    }

    pub(super) fn decode_tag_b(
        Ghost(id): Ghost<RequestId>,
        tag: u8,
        reader: &mut Reader<'_>,
    ) -> (res: Result<Self, WireError>)
        requires
            old(reader).wf(),
            8 <= tag && tag <= 14,
        ensures
            final(reader).wf(),
            final(reader).buf == old(reader).buf,
            match res {
                Ok(comp) => spec_completion_wire_valid(comp)
                    && spec_u64_to_le_bytes(id.0) + seq![tag] + old(reader).rem()
                        =~= spec_encode_completion(id, comp) + final(reader).rem(),
                Err(_) => true,
            },
    {
        match tag {
            8 => Self::decode_copy(Ghost(id), reader),
            9 => Ok(Self::Cloned),
            10 => Ok(Self::Loaded),
            11 => Ok(Self::Stored {
                keys: reader.keys()?,
            }),
            12 => Ok(Self::Saved),
            13 => Ok(Self::Restored),
            _ => Ok(Self::Imported {
                pages: reader.pages()?,
            }),
        }
    }

    pub(super) fn decode_tag_c(
        Ghost(id): Ghost<RequestId>,
        tag: u8,
        reader: &mut Reader<'_>,
    ) -> (res: Result<Self, WireError>)
        requires
            old(reader).wf(),
            15 <= tag && tag <= 21,
        ensures
            final(reader).wf(),
            final(reader).buf == old(reader).buf,
            match res {
                Ok(comp) => spec_completion_wire_valid(comp)
                    && spec_u64_to_le_bytes(id.0) + seq![tag] + old(reader).rem()
                        =~= spec_encode_completion(id, comp) + final(reader).rem(),
                Err(_) => true,
            },
    {
        match tag {
            15 => Ok(Self::Failed),
            16 => Ok(Self::Evicted {
                keys: reader.keys()?,
            }),
            17 => Ok(Self::Prefetched {
                found: reader.word()?,
            }),
            18 => Ok(Self::Listing {
                keys: read_listing_entries(reader)?,
            }),
            19 => Ok(Self::Resized {
                bytes: reader.long()?,
            }),
            20 => Ok(Self::Replicated {
                pages: reader.pages()?,
            }),
            _ => Err(wire_err("completion variant 21 is of no version this build speaks")),
        }
    }

    pub(super) fn decode_upcall(
        Ghost(id): Ghost<RequestId>,
        reader: &mut Reader<'_>,
    ) -> (res: Result<Self, WireError>)
        requires
            old(reader).wf(),
        ensures
            final(reader).wf(),
            final(reader).buf == old(reader).buf,
            match res {
                Ok(comp) => spec_completion_wire_valid(comp)
                    && spec_u64_to_le_bytes(id.0) + seq![22u8] + old(reader).rem()
                        =~= spec_encode_completion(id, comp) + final(reader).rem(),
                Err(_) => true,
            },
    {
        let ghost b0 = seq![22u8];
        let ghost r0 = reader.rem();
        let question = reader.long()?;
        let ghost r1 = reader.rem();
        let ghost b1 = b0 + spec_u64_to_le_bytes(question);
        proof {
            lemma_seq_step(b0, spec_u64_to_le_bytes(question), r1, r0);
        }
        let migrate = reader.flag()?;
        let ghost r2 = reader.rem();
        let ghost b2 = b1 + seq![if migrate { 1u8 } else { 0u8 }];
        proof {
            lemma_seq_step(b1, seq![if migrate { 1u8 } else { 0u8 }], r2, r1);
        }
        let demands = reader.demands()?;
        let ghost r3 = reader.rem();
        let ghost b3 = b2 + spec_encode_demands(demands@);
        proof {
            lemma_seq_step(b2, spec_encode_demands(demands@), r3, r2);
        }
        let held = reader.held()?;
        let ghost r4 = reader.rem();
        let ghost b4 = b3 + spec_encode_held(held);
        let comp = Self::Upcall { question, migrate, demands, held, arena: None };
        proof {
            lemma_seq_step(b3, spec_encode_held(held), r4, r3);
            assert(b0 + r0 == b4 + r4);
            assert(spec_encode_completion(id, comp) == spec_u64_to_le_bytes(id.0) + b4);
            lemma_seq_step(spec_u64_to_le_bytes(id.0), b0, r0, b0 + r0);
            lemma_seq_step(spec_u64_to_le_bytes(id.0), b4, r4, b4 + r4);
        }
        Ok(comp)
    }

    /// Decodes an arena-tagged `Upcall` (variant 32).
    pub(super) fn decode_upcall_arena(
        Ghost(id): Ghost<RequestId>,
        reader: &mut Reader<'_>,
    ) -> (res: Result<Self, WireError>)
        requires
            old(reader).wf(),
        ensures
            final(reader).wf(),
            final(reader).buf == old(reader).buf,
            match res {
                Ok(comp) => spec_completion_wire_valid(comp)
                    && spec_u64_to_le_bytes(id.0) + seq![32u8] + old(reader).rem()
                        =~= spec_encode_completion(id, comp) + final(reader).rem(),
                Err(_) => true,
            },
    {
        let ghost b0 = seq![32u8];
        let ghost r0 = reader.rem();
        let arena = reader.word()?;
        let ghost r1 = reader.rem();
        let ghost b1 = b0 + spec_u32_to_le_bytes(arena);
        proof {
            lemma_seq_step(b0, spec_u32_to_le_bytes(arena), r1, r0);
        }
        let question = reader.long()?;
        let ghost r2 = reader.rem();
        let ghost b2 = b1 + spec_u64_to_le_bytes(question);
        proof {
            lemma_seq_step(b1, spec_u64_to_le_bytes(question), r2, r1);
        }
        let migrate = reader.flag()?;
        let ghost r3 = reader.rem();
        let ghost b3 = b2 + seq![if migrate { 1u8 } else { 0u8 }];
        proof {
            lemma_seq_step(b2, seq![if migrate { 1u8 } else { 0u8 }], r3, r2);
        }
        let demands = reader.demands()?;
        let ghost r4 = reader.rem();
        let ghost b4 = b3 + spec_encode_demands(demands@);
        proof {
            lemma_seq_step(b3, spec_encode_demands(demands@), r4, r3);
        }
        let held = reader.held()?;
        let ghost r5 = reader.rem();
        let ghost b5 = b4 + spec_encode_held(held);
        let comp = Self::Upcall { question, migrate, demands, held, arena: Some(arena) };
        proof {
            lemma_seq_step(b4, spec_encode_held(held), r5, r4);
            assert(b0 + r0 == b5 + r5);
            assert(spec_encode_completion(id, comp) == spec_u64_to_le_bytes(id.0) + b5);
            lemma_seq_step(spec_u64_to_le_bytes(id.0), b0, r0, b0 + r0);
            lemma_seq_step(spec_u64_to_le_bytes(id.0), b5, r5, b5 + r5);
        }
        Ok(comp)
    }

    pub(super) fn decode_place(
        Ghost(id): Ghost<RequestId>,
        reader: &mut Reader<'_>,
    ) -> (res: Result<Self, WireError>)
        requires
            old(reader).wf(),
        ensures
            final(reader).wf(),
            final(reader).buf == old(reader).buf,
            match res {
                Ok(comp) => spec_completion_wire_valid(comp)
                    && spec_u64_to_le_bytes(id.0) + seq![23u8] + old(reader).rem()
                        =~= spec_encode_completion(id, comp) + final(reader).rem(),
                Err(_) => true,
            },
    {
        let ghost b0 = seq![23u8];
        let ghost r0 = reader.rem();
        let owner = OwnerId(reader.long()?);
        let ghost r1 = reader.rem();
        let ghost b1 = b0 + spec_u64_to_le_bytes(owner.0);
        proof {
            lemma_seq_step(b0, spec_u64_to_le_bytes(owner.0), r1, r0);
        }
        let through = reader.word()?;
        let ghost r2 = reader.rem();
        let ghost b2 = b1 + spec_u32_to_le_bytes(through);
        proof {
            lemma_seq_step(b1, spec_u32_to_le_bytes(through), r2, r1);
        }
        let blocks = reader.placed_blocks()?;
        let ghost r3 = reader.rem();
        let ghost b3 = b2 + spec_encode_placed_blocks(blocks@);
        let comp = Self::Place { owner, through, blocks };
        proof {
            lemma_seq_step(b2, spec_encode_placed_blocks(blocks@), r3, r2);
            assert(b0 + r0 == b3 + r3);
            assert(spec_encode_completion(id, comp) == spec_u64_to_le_bytes(id.0) + b3);
            lemma_seq_step(spec_u64_to_le_bytes(id.0), b0, r0, b0 + r0);
            lemma_seq_step(spec_u64_to_le_bytes(id.0), b3, r3, b3 + r3);
        }
        Ok(comp)
    }

    pub(super) fn decode_move(
        Ghost(id): Ghost<RequestId>,
        reader: &mut Reader<'_>,
    ) -> (res: Result<Self, WireError>)
        requires
            old(reader).wf(),
        ensures
            final(reader).wf(),
            final(reader).buf == old(reader).buf,
            match res {
                Ok(comp) => spec_completion_wire_valid(comp)
                    && spec_u64_to_le_bytes(id.0) + seq![24u8] + old(reader).rem()
                        =~= spec_encode_completion(id, comp) + final(reader).rem(),
                Err(_) => true,
            },
    {
        let ghost b0 = seq![24u8];
        let ghost r0 = reader.rem();
        let moved = reader.long()?;
        let ghost r1 = reader.rem();
        let ghost b1 = b0 + spec_u64_to_le_bytes(moved);
        proof {
            lemma_seq_step(b0, spec_u64_to_le_bytes(moved), r1, r0);
        }
        let page = reader.page()?;
        let ghost r2 = reader.rem();
        let ghost b2 = b1 + spec_encode_page(page);
        proof {
            lemma_seq_step(b1, spec_encode_page(page), r2, r1);
        }
        let to = reader.location()?;
        let ghost r3 = reader.rem();
        let ghost b3 = b2 + spec_encode_location(to);
        proof {
            lemma_seq_step(b2, spec_encode_location(to), r3, r2);
        }
        let after = reader.stamps()?;
        let ghost r4 = reader.rem();
        let ghost b4 = b3 + spec_encode_stamps(after@);
        let comp = Self::Move { id: moved, page, to, after };
        proof {
            lemma_seq_step(b3, spec_encode_stamps(after@), r4, r3);
            assert(b0 + r0 == b4 + r4);
            assert(spec_encode_completion(id, comp) == spec_u64_to_le_bytes(id.0) + b4);
            lemma_seq_step(spec_u64_to_le_bytes(id.0), b0, r0, b0 + r0);
            lemma_seq_step(spec_u64_to_le_bytes(id.0), b4, r4, b4 + r4);
        }
        Ok(comp)
    }

    /// Decodes a `Repoint` (variant 34) after the record's identity and tag.
    pub(super) fn decode_repoint(
        Ghost(id): Ghost<RequestId>,
        reader: &mut Reader<'_>,
    ) -> (res: Result<Self, WireError>)
        requires
            old(reader).wf(),
        ensures
            final(reader).wf(),
            final(reader).buf == old(reader).buf,
            match res {
                Ok(comp) => spec_completion_wire_valid(comp)
                    && spec_u64_to_le_bytes(id.0) + seq![34u8] + old(reader).rem()
                        =~= spec_encode_completion(id, comp) + final(reader).rem(),
                Err(_) => true,
            },
    {
        let ghost b0 = seq![34u8];
        let ghost r0 = reader.rem();
        let moved = reader.long()?;
        let ghost r1 = reader.rem();
        let ghost b1 = b0 + spec_u64_to_le_bytes(moved);
        proof {
            lemma_seq_step(b0, spec_u64_to_le_bytes(moved), r1, r0);
        }
        let page = reader.page()?;
        let ghost r2 = reader.rem();
        let ghost b2 = b1 + spec_encode_page(page);
        proof {
            lemma_seq_step(b1, spec_encode_page(page), r2, r1);
        }
        let to = reader.page()?;
        let ghost r3 = reader.rem();
        let ghost b3 = b2 + spec_encode_page(to);
        proof {
            lemma_seq_step(b2, spec_encode_page(to), r3, r2);
        }
        let after = reader.stamps()?;
        let ghost r4 = reader.rem();
        let ghost b4 = b3 + spec_encode_stamps(after@);
        let comp = Self::Repoint { id: moved, page, to, after };
        proof {
            lemma_seq_step(b3, spec_encode_stamps(after@), r4, r3);
            assert(b0 + r0 == b4 + r4);
            assert(spec_encode_completion(id, comp) == spec_u64_to_le_bytes(id.0) + b4);
            lemma_seq_step(spec_u64_to_le_bytes(id.0), b0, r0, b0 + r0);
            lemma_seq_step(spec_u64_to_le_bytes(id.0), b4, r4, b4 + r4);
        }
        Ok(comp)
    }

    pub(super) fn decode_shortage(
        Ghost(id): Ghost<RequestId>,
        reader: &mut Reader<'_>,
    ) -> (res: Result<Self, WireError>)
        requires
            old(reader).wf(),
        ensures
            final(reader).wf(),
            final(reader).buf == old(reader).buf,
            match res {
                Ok(comp) => spec_completion_wire_valid(comp)
                    && spec_u64_to_le_bytes(id.0) + seq![26u8] + old(reader).rem()
                        =~= spec_encode_completion(id, comp) + final(reader).rem(),
                Err(_) => true,
            },
    {
        let ghost b0 = seq![26u8];
        let ghost r0 = reader.rem();
        let owner = reader.opt_owner()?;
        let ghost r1 = reader.rem();
        let ghost b1 = b0 + spec_encode_opt_owner(owner);
        proof {
            lemma_seq_step(b0, spec_encode_opt_owner(owner), r1, r0);
        }
        let rollback_pages = reader.pages()?;
        let ghost r2 = reader.rem();
        let ghost b2 = b1 + spec_encode_pages(rollback_pages@);
        let comp = Self::Shortage { owner, rollback_pages };
        proof {
            lemma_seq_step(b1, spec_encode_pages(rollback_pages@), r2, r1);
            assert(b0 + r0 == b2 + r2);
            assert(spec_encode_completion(id, comp) == spec_u64_to_le_bytes(id.0) + b2);
            lemma_seq_step(spec_u64_to_le_bytes(id.0), b0, r0, b0 + r0);
            lemma_seq_step(spec_u64_to_le_bytes(id.0), b2, r2, b2 + r2);
        }
        Ok(comp)
    }

    /// Decodes completion variants 22 through 27 after the record's identity and tag.
    ///
    /// Every variant of three or more fields is decoded by its own function whose proof chains
    /// [`lemma_seq_step`] over the fields read so far: proving such a variant's re-encoding
    /// inline leaves the solver to rediscover the concatenation's associativity through
    /// extensional sequence reasoning, and with several such variants sharing one query that
    /// search grows large enough for its cost to vary with the queries the solver ran before it.
    pub(super) fn decode_tag_d(
        Ghost(id): Ghost<RequestId>,
        tag: u8,
        reader: &mut Reader<'_>,
    ) -> (res: Result<Self, WireError>)
        requires
            old(reader).wf(),
            22 <= tag && tag <= 27,
        ensures
            final(reader).wf(),
            final(reader).buf == old(reader).buf,
            match res {
                Ok(comp) => spec_completion_wire_valid(comp)
                    && spec_u64_to_le_bytes(id.0) + seq![tag] + old(reader).rem()
                        =~= spec_encode_completion(id, comp) + final(reader).rem(),
                Err(_) => true,
            },
    {
        match tag {
            22 => Self::decode_upcall(Ghost(id), reader),
            23 => Self::decode_place(Ghost(id), reader),
            24 => Self::decode_move(Ghost(id), reader),
            25 => Ok(Self::Freed {
                pages: reader.pages()?,
            }),
            26 => Self::decode_shortage(Ghost(id), reader),
            _ => Ok(Self::Returned {
                owner: OwnerId(reader.long()?),
            }),
        }
    }

    /// Decodes a `Fixed` (variant 30) after the record's identity and tag: its places, then
    /// whether they are fixed.
    pub(super) fn decode_fixed(
        Ghost(id): Ghost<RequestId>,
        reader: &mut Reader<'_>,
    ) -> (res: Result<Self, WireError>)
        requires
            old(reader).wf(),
        ensures
            final(reader).wf(),
            final(reader).buf == old(reader).buf,
            match res {
                Ok(comp) => spec_completion_wire_valid(comp)
                    && spec_u64_to_le_bytes(id.0) + seq![30u8] + old(reader).rem()
                        =~= spec_encode_completion(id, comp) + final(reader).rem(),
                Err(_) => true,
            },
    {
        let ghost b0 = seq![30u8];
        let ghost r0 = reader.rem();
        let pages = reader.pages()?;
        let ghost r1 = reader.rem();
        let ghost b1 = b0 + spec_encode_pages(pages@);
        proof {
            lemma_seq_step(b0, spec_encode_pages(pages@), r1, r0);
        }
        let fixed = reader.flag()?;
        let ghost r2 = reader.rem();
        let ghost b2 = b1 + seq![if fixed { 1u8 } else { 0u8 }];
        let comp = Self::Fixed { pages, fixed };
        proof {
            lemma_seq_step(b1, seq![if fixed { 1u8 } else { 0u8 }], r2, r1);
            assert(b0 + r0 == b2 + r2);
            assert(spec_encode_completion(id, comp) == spec_u64_to_le_bytes(id.0) + b2);
            lemma_seq_step(spec_u64_to_le_bytes(id.0), b0, r0, b0 + r0);
            lemma_seq_step(spec_u64_to_le_bytes(id.0), b2, r2, b2 + r2);
        }
        Ok(comp)
    }

    /// Decodes a `Followed` (variant 33) after the record's identity and tag: its landed pages,
    /// then whether the follow ended.
    pub(super) fn decode_followed(
        Ghost(id): Ghost<RequestId>,
        reader: &mut Reader<'_>,
    ) -> (res: Result<Self, WireError>)
        requires
            old(reader).wf(),
        ensures
            final(reader).wf(),
            final(reader).buf == old(reader).buf,
            match res {
                Ok(comp) => spec_completion_wire_valid(comp)
                    && spec_u64_to_le_bytes(id.0) + seq![33u8] + old(reader).rem()
                        =~= spec_encode_completion(id, comp) + final(reader).rem(),
                Err(_) => true,
            },
    {
        let ghost b0 = seq![33u8];
        let ghost r0 = reader.rem();
        let blocks = reader.reaches()?;
        let ghost r1 = reader.rem();
        let ghost b1 = b0 + spec_encode_reaches(blocks@);
        proof {
            lemma_seq_step(b0, spec_encode_reaches(blocks@), r1, r0);
        }
        let pages = reader.pages()?;
        let ghost r2 = reader.rem();
        let ghost b2 = b1 + spec_encode_pages(pages@);
        proof {
            lemma_seq_step(b1, spec_encode_pages(pages@), r2, r1);
        }
        let done = reader.flag()?;
        let ghost r3 = reader.rem();
        let ghost b3 = b2 + seq![if done { 1u8 } else { 0u8 }];
        let comp = Self::Followed { blocks, pages, done };
        proof {
            lemma_seq_step(b2, seq![if done { 1u8 } else { 0u8 }], r3, r2);
            assert(b0 + r0 == b3 + r3);
            assert(spec_encode_completion(id, comp) == spec_u64_to_le_bytes(id.0) + b3);
            lemma_seq_step(spec_u64_to_le_bytes(id.0), b0, r0, b0 + r0);
            lemma_seq_step(spec_u64_to_le_bytes(id.0), b3, r3, b3 + r3);
        }
        Ok(comp)
    }

    /// Reads a completion and the number of the request it responds to from a wire record.
    ///
    /// # Errors
    ///
    /// Returns [`WireError`] when the record is malformed or of another version.
    pub fn decode(record: &[u8]) -> (res: Result<(RequestId, Self), WireError>)
        ensures
            match res {
                Ok((id, comp)) => spec_completion_wire_valid(comp)
                    && record@ =~= spec_encode_completion(id, comp),
                Err(_) => true,
            },
    {
        let mut reader = Reader::new(record);
        let id = RequestId(reader.long()?);
        let tag = reader.byte()?;
        let completion = if tag <= 7 {
            Self::decode_tag_a(Ghost(id), tag, &mut reader)?
        } else if tag <= 14 {
            Self::decode_tag_b(Ghost(id), tag, &mut reader)?
        } else if tag <= 21 {
            Self::decode_tag_c(Ghost(id), tag, &mut reader)?
        } else if tag <= 27 {
            Self::decode_tag_d(Ghost(id), tag, &mut reader)?
        } else if tag == 28 {
            let ghost rem = reader.rem();
            let runs = read_owner_runs(&mut reader)?;
            proof {
                assert(spec_u64_to_le_bytes(id.0) + seq![tag] + rem
                    =~= spec_encode_completion(id, Self::Owners { runs }) + reader.rem());
            }
            Self::Owners { runs }
        } else if tag == 29 {
            return Err(wire_err(
                "completion variant 29 is of no version this build speaks",
            ));
        } else if tag == 30 {
            Self::decode_fixed(Ghost(id), &mut reader)?
        } else if tag == 31 {
            let ghost rem = reader.rem();
            let blocks = read_blocks(&mut reader)?;
            proof {
                assert(spec_u64_to_le_bytes(id.0) + seq![tag] + rem
                    =~= spec_encode_completion(id, Self::Taken { blocks }) + reader.rem());
            }
            Self::Taken { blocks }
        } else if tag == 32 {
            Self::decode_upcall_arena(Ghost(id), &mut reader)?
        } else if tag == 33 {
            Self::decode_followed(Ghost(id), &mut reader)?
        } else if tag == 34 {
            Self::decode_repoint(Ghost(id), &mut reader)?
        } else if tag == 35 {
            let ghost rem = reader.rem();
            let pages = reader.pages()?;
            proof {
                assert(spec_u64_to_le_bytes(id.0) + seq![tag] + rem
                    =~= spec_encode_completion(id, Self::Undone { pages }) + reader.rem());
            }
            Self::Undone { pages }
        } else {
            return Err(wire_err_u8(
                "completion variant ",
                tag,
                " is of no version this build speaks (27)",
            ));
        };
        reader.end()?;
        proof {
            assert(record@ =~= spec_encode_completion(id, completion));
        }
        Ok((id, completion))
    }
}

} // verus!
