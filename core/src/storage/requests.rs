//! [`Request`] records: the request number every record begins with, and each request
//! encoded and decoded field by field.

// The records' imports and types.
use super::*;

verus! {

/// The request number a record begins with, readable even when the rest is malformed.
pub fn number(record: &[u8]) -> (res: Option<RequestId>)
    ensures
        record@.len() < 8 ==> res.is_none(),
        record@.len() >= 8 ==> res == Some(RequestId(spec_u64_from_le_bytes(record@.subrange(0, 8)))),
{
    if record.len() < 8 {
        return None;
    }
    let id = (record[0] as u64)
        | ((record[1] as u64) << 8)
        | ((record[2] as u64) << 16)
        | ((record[3] as u64) << 24)
        | ((record[4] as u64) << 32)
        | ((record[5] as u64) << 40)
        | ((record[6] as u64) << 48)
        | ((record[7] as u64) << 56);
    proof {
        reveal(spec_u64_from_le_bytes);
    }
    Some(RequestId(id))
}

/// Any encoded [`Request`] record begins with its [`RequestId`], so [`number`] always recovers it.
pub proof fn lemma_number_of_encoded_request(id: RequestId, req: Request)
    ensures
        spec_encode_request(id, req).len() >= 8,
        spec_u64_from_le_bytes(spec_encode_request(id, req).subrange(0, 8)) == id.0,
{
    lemma_u64_to_from_le(id.0);
    assert(spec_encode_request(id, req).subrange(0, 8) =~= spec_u64_to_le_bytes(id.0));
}

/// Any encoded [`Completion`] record begins with its [`RequestId`], so [`number`] always recovers it.
pub proof fn lemma_number_of_encoded_completion(id: RequestId, comp: Completion)
    ensures
        spec_encode_completion(id, comp).len() >= 8,
        spec_u64_from_le_bytes(spec_encode_completion(id, comp).subrange(0, 8)) == id.0,
{
    lemma_u64_to_from_le(id.0);
    assert(spec_encode_completion(id, comp).subrange(0, 8) =~= spec_u64_to_le_bytes(id.0));
}

/// Intermediate decoded form of [`Request`] carrying raw UTF-8 bytes for `Import::lender.endpoint`
/// so all wire-level bounds checks and framing invariants verify inside `verus!`.
pub(super) enum DecodedRequest {
    Ready(Request),
    Import {
        owner: OwnerId,
        tables: Vec<(u8, u32, u32)>,
        endpoint: Option<Vec<u8>>,
        session: u32,
        lender_owner: OwnerId,
        push: bool,
        transport: TransportCode,
        trace: u64,
    },
}

impl DecodedRequest {
    pub(super) open spec fn spec_encode(self, id: RequestId) -> Seq<u8> {
        match self {
            Self::Ready(req) => spec_encode_request(id, req),
            Self::Import {
                owner,
                tables,
                endpoint,
                session,
                lender_owner,
                push,
                transport,
                trace,
            } => {
                let ep = match endpoint {
                    Some(v) => Some(v@),
                    None => None,
                };
                spec_u64_to_le_bytes(id.0)
                    + seq![19u8]
                    + spec_u64_to_le_bytes(owner.0)
                    + spec_encode_tables(tables@)
                    + spec_encode_opt_bytes(ep)
                    + spec_u32_to_le_bytes(session)
                    + spec_u64_to_le_bytes(lender_owner.0)
                    + seq![if push { 1u8 } else { 0u8 }]
                    + seq![transport.0]
                    + spec_u64_to_le_bytes(trace)
            }
        }
    }
}

pub(super) fn push_blocks(out: &mut Vec<u8>, blocks: &[Vec<Page>])
    ensures
        final(out)@ =~= old(out)@ + spec_u32_to_le_bytes(blocks@.len() as u32)
            + spec_blocks_body(blocks@),
{
    let ghost base = out@ + spec_u32_to_le_bytes(blocks@.len() as u32);
    push_u32_le(out, blocks.len() as u32);
    let mut i: usize = 0;
    while i < blocks.len()
        invariant
            i <= blocks@.len(),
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
    ensures
        final(out)@ =~= old(out)@ + spec_u32_to_le_bytes(parts@.len() as u32)
            + spec_u64s_body(parts@),
{
    let ghost base = out@ + spec_u32_to_le_bytes(parts@.len() as u32);
    push_u32_le(out, parts.len() as u32);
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
    ensures
        final(out)@ =~= old(out)@ + spec_u32_to_le_bytes(keys@.len() as u32)
            + spec_listing_body(keys@),
{
    let ghost base = out@ + spec_u32_to_le_bytes(keys@.len() as u32);
    push_u32_le(out, keys.len() as u32);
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
    ensures
        final(out)@ =~= old(out)@ + spec_u32_to_le_bytes(runs@.len() as u32)
            + spec_owner_runs_body(runs@),
{
    let ghost base = out@ + spec_u32_to_le_bytes(runs@.len() as u32);
    push_u32_le(out, runs.len() as u32);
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

pub(super) fn read_owner_runs(
    reader: &mut Reader<'_>,
) -> (res: Result<Vec<(u32, OwnerId, u8, u32, u32)>, WireError>)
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
) -> (res: Result<Vec<(Key, u8, u16, u8, Groups, Groups)>, WireError>)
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

impl Request {
    pub(super) fn encode_part_a(&self, id: RequestId, record: &mut Vec<u8>)
        requires
            matches!(
                *self,
                Self::Attach {.. }
                    | Self::Detach {.. }
                    | Self::Pin {.. }
                    | Self::Release {.. }
                    | Self::Commit {.. }
                    | Self::Clone {.. }
            ),
        ensures
            final(record)@ =~= old(record)@ + spec_encode_request(id, *self),
    {
        push_u64_le(record, id.0);
        match self {
            Self::Attach { owner, group } => {
                record.push(0);
                push_u64_le(record, owner.0);
                record.push(group.0);
            }
            Self::Detach { owner, after } => {
                record.push(1);
                push_u64_le(record, owner.0);
                push_stamps(record, after);
            }
            Self::Pin { owner, class, at, keys } => {
                record.push(3);
                push_u64_le(record, owner.0);
                record.push(*class);
                push_u32_le(record, *at);
                push_keys(record, keys.as_slice());
            }
            Self::Release { owner, class, at, count, after } => {
                record.push(4);
                push_u64_le(record, owner.0);
                record.push(*class);
                push_u32_le(record, *at);
                push_u32_le(record, *count);
                push_stamps(record, after);
            }
            Self::Commit { owner, class, at, key, tokens, after } => {
                record.push(5);
                push_u64_le(record, owner.0);
                record.push(*class);
                push_u32_le(record, *at);
                push_slice(record, &key.0);
                push_u16_le(record, *tokens);
                push_stamps(record, after);
            }
            Self::Clone { owner, class, at, key } => {
                record.push(6);
                push_u64_le(record, owner.0);
                record.push(*class);
                push_u32_le(record, *at);
                push_slice(record, &key.0);
            }
            _ => {}
        }
    }

    pub(super) fn encode_part_b(&self, id: RequestId, record: &mut Vec<u8>)
        requires
            matches!(
                *self,
                Self::Lend {.. }
                    | Self::Evict {.. }
                    | Self::Load {.. }
                    | Self::Store {.. }
                    | Self::Save {.. }
                    | Self::Restore {.. }
            ),
        ensures
            final(record)@ =~= old(record)@ + spec_encode_request(id, *self),
    {
        push_u64_le(record, id.0);
        match self {
            Self::Lend { owner, lease, after } => {
                record.push(7);
                push_u64_le(record, owner.0);
                push_u64_le(record, *lease);
                push_stamps(record, after);
            }
            Self::Evict { keys } => {
                record.push(8);
                push_keys(record, keys.as_slice());
            }
            Self::Load { owner, class, at, keys } => {
                let ghost base = record@;
                record.push(10);
                push_u64_le(record, owner.0);
                record.push(*class);
                push_u32_le(record, *at);
                push_keys(record, keys.as_slice());
                proof {
                    assert(record@ =~= base + seq![10u8] + spec_u64_to_le_bytes(owner.0)
                        + seq![*class] + spec_u32_to_le_bytes(*at) + spec_encode_keys(keys@));
                }
            }
            Self::Store { group, keys, tier } => {
                let ghost base = record@;
                record.push(11);
                record.push(group.0);
                push_keys(record, keys.as_slice());
                record.push(tier_byte(*tier));
                proof {
                    assert(record@ =~= base + seq![11u8] + seq![group.0]
                        + spec_encode_keys(keys@) + seq![spec_tier_byte(*tier)]);
                }
            }
            Self::Save { owner, key, units } => {
                record.push(12);
                push_u64_le(record, owner.0);
                push_slice(record, &key.0);
                push_u32_le(record, *units);
            }
            Self::Restore { owner, key } => {
                record.push(13);
                push_u64_le(record, owner.0);
                push_slice(record, &key.0);
            }
            _ => {}
        }
    }

    pub(super) fn encode_import(&self, id: RequestId, record: &mut Vec<u8>)
        requires
            matches!(*self, Self::Import {.. }),
        ensures
            final(record)@ =~= old(record)@ + spec_encode_request(id, *self),
    {
        if let Self::Import {
            owner,
            tables,
            lender,
            push,
            transport,
            trace,
        } = self
        {
            let ghost base = record@;
            let ghost hdr = spec_u64_to_le_bytes(id.0);
            push_u64_le(record, id.0);
            let ghost b0 = seq![19u8];
            record.push(19);
            proof {
                assert(record@ == (base + hdr) + b0);
                lemma_seq_append(base, hdr, b0);
            }
            let ghost b1 = b0 + spec_u64_to_le_bytes(owner.0);
            push_u64_le(record, owner.0);
            proof {
                lemma_seq_append(base, hdr + b0, spec_u64_to_le_bytes(owner.0));
                lemma_seq_append(hdr, b0, spec_u64_to_le_bytes(owner.0));
            }
            let ghost b2 = b1 + spec_encode_tables(tables@);
            push_tables(record, tables.as_slice());
            proof {
                lemma_seq_append(base, hdr + b1, spec_encode_tables(tables@));
                lemma_seq_append(hdr, b1, spec_encode_tables(tables@));
            }
            let ghost ep = match &lender.endpoint {
                Some(s) => Some(encode_utf8(s@)),
                None => None,
            };
            let ghost b3 = b2 + spec_encode_opt_bytes(ep);
            push_opt_text(record, &lender.endpoint);
            proof {
                lemma_seq_append(base, hdr + b2, spec_encode_opt_bytes(ep));
                lemma_seq_append(hdr, b2, spec_encode_opt_bytes(ep));
            }
            let ghost b4 = b3 + spec_u32_to_le_bytes(lender.session);
            push_u32_le(record, lender.session);
            proof {
                lemma_seq_append(base, hdr + b3, spec_u32_to_le_bytes(lender.session));
                lemma_seq_append(hdr, b3, spec_u32_to_le_bytes(lender.session));
            }
            let ghost b5 = b4 + spec_u64_to_le_bytes(lender.owner.0);
            push_u64_le(record, lender.owner.0);
            proof {
                lemma_seq_append(base, hdr + b4, spec_u64_to_le_bytes(lender.owner.0));
                lemma_seq_append(hdr, b4, spec_u64_to_le_bytes(lender.owner.0));
            }
            let push_b = if *push { 1u8 } else { 0u8 };
            let ghost b6 = b5 + seq![push_b];
            record.push(push_b);
            proof {
                assert(record@ == (base + (hdr + b5)) + seq![push_b]);
                lemma_seq_append(base, hdr + b5, seq![push_b]);
                lemma_seq_append(hdr, b5, seq![push_b]);
            }
            let ghost b7 = b6 + seq![transport.0];
            record.push(transport.0);
            proof {
                assert(record@ == (base + (hdr + b6)) + seq![transport.0]);
                lemma_seq_append(base, hdr + b6, seq![transport.0]);
                lemma_seq_append(hdr, b6, seq![transport.0]);
            }
            let ghost b8 = b7 + spec_u64_to_le_bytes(*trace);
            push_u64_le(record, *trace);
            proof {
                lemma_seq_append(base, hdr + b7, spec_u64_to_le_bytes(*trace));
                lemma_seq_append(hdr, b7, spec_u64_to_le_bytes(*trace));
                assert(spec_encode_request(id, *self) == hdr + b8);
            }
        }
    }

    pub(super) fn encode_part_c(&self, id: RequestId, record: &mut Vec<u8>)
        requires
            matches!(
                *self,
                Self::Finish {.. }
                    | Self::Prefetch {.. }
                    | Self::List
                    | Self::Resize {.. }
                    | Self::Replicate {.. }
                    | Self::Import {.. }
            ),
        ensures
            final(record)@ =~= old(record)@ + spec_encode_request(id, *self),
    {
        match self {
            Self::Import {.. } => {
                self.encode_import(id, record);
            }
            Self::Finish { copy, ok, after } => {
                push_u64_le(record, id.0);
                record.push(14);
                push_u64_le(record, copy.0);
                record.push(if *ok { 1 } else { 0 });
                push_stamps(record, after);
            }
            Self::Prefetch { group, class, units, keys, deadline } => {
                push_u64_le(record, id.0);
                record.push(15);
                record.push(group.0);
                record.push(*class);
                push_u32_le(record, *units);
                push_keys(record, keys.as_slice());
                push_u64_le(record, *deadline);
            }
            Self::List => {
                push_u64_le(record, id.0);
                record.push(16);
            }
            Self::Resize { arena, bytes } => {
                push_u64_le(record, id.0);
                record.push(17);
                push_u32_le(record, *arena);
                push_u64_le(record, *bytes);
            }
            Self::Replicate { owner, class, at, from, group, after } => {
                push_u64_le(record, id.0);
                record.push(18);
                push_u64_le(record, owner.0);
                record.push(*class);
                push_u32_le(record, *at);
                record.push(*from);
                record.push(group.0);
                push_stamps(record, after);
            }
            _ => {}
        }
    }

    pub(super) fn encode_part_d(&self, id: RequestId, record: &mut Vec<u8>)
        requires
            matches!(
                *self,
                Self::Grow {.. } | Self::Reply {.. } | Self::Moved {.. } | Self::Instance | Self::Lease {.. }
                    | Self::Owners | Self::Take {.. }
            ),
        ensures
            final(record)@ =~= old(record)@ + spec_encode_request(id, *self),
    {
        push_u64_le(record, id.0);
        match self {
            Self::Grow { group, stamp, items } => {
                record.push(21);
                record.push(group.0);
                push_u64_le(record, *stamp);
                push_items(record, items.as_slice());
            }
            Self::Reply { question, offsets, moves } => {
                let ghost base = record@;
                record.push(22);
                push_u64_le(record, *question);
                push_offsets(record, offsets.as_slice());
                push_moves(record, moves.as_slice());
                proof {
                    assert(record@ =~= base + seq![22u8] + spec_u64_to_le_bytes(*question)
                        + spec_encode_offsets(offsets@) + spec_encode_moves(moves@));
                }
            }
            Self::Moved { id: moved, ok, after } => {
                record.push(23);
                push_u64_le(record, *moved);
                record.push(if *ok { 1 } else { 0 });
                push_stamps(record, after);
            }
            Self::Instance => {
                record.push(24);
            }
            Self::Lease { arena } => {
                record.push(25);
                push_u32_le(record, *arena);
            }
            Self::Owners => {
                record.push(26);
            }
            Self::Take { owner, session, lent, class, at, count } => {
                let ghost base = record@;
                record.push(28);
                push_u64_le(record, owner.0);
                push_u32_le(record, *session);
                push_u64_le(record, lent.0);
                record.push(*class);
                push_u32_le(record, *at);
                push_u32_le(record, *count);
                proof {
                    assert(record@ =~= base
                        + seq![28u8]
                        + spec_u64_to_le_bytes(owner.0)
                        + spec_u32_to_le_bytes(*session)
                        + spec_u64_to_le_bytes(lent.0)
                        + seq![*class]
                        + spec_u32_to_le_bytes(*at)
                        + spec_u32_to_le_bytes(*count));
                }
            }
            _ => {}
        }
    }

    /// Appends the wire record of this request under `id` to `record`.
    pub fn encode(&self, id: RequestId, record: &mut Vec<u8>)
        ensures
            final(record)@ =~= old(record)@ + spec_encode_request(id, *self),
    {
        match self {
            Self::Attach {.. }
            | Self::Detach {.. }
            | Self::Pin {.. }
            | Self::Release {.. }
            | Self::Commit {.. }
            | Self::Clone {.. } => self.encode_part_a(id, record),
            Self::Lend {.. }
            | Self::Evict {.. }
            | Self::Load {.. }
            | Self::Store {.. }
            | Self::Save {.. }
            | Self::Restore {.. } => self.encode_part_b(id, record),
            Self::Finish {.. }
            | Self::Prefetch {.. }
            | Self::List
            | Self::Resize {.. }
            | Self::Replicate {.. }
            | Self::Import {.. } => self.encode_part_c(id, record),
            Self::Grow {.. }
            | Self::Reply {.. }
            | Self::Moved {.. }
            | Self::Instance
            | Self::Lease {.. }
            | Self::Owners
            | Self::Take {.. } => self.encode_part_d(id, record),
        }
    }

    pub(super) fn decode_commit(
        Ghost(id): Ghost<RequestId>,
        reader: &mut Reader<'_>,
    ) -> (res: Result<DecodedRequest, WireError>)
        requires
            old(reader).wf(),
        ensures
            final(reader).wf(),
            final(reader).buf == old(reader).buf,
            match res {
                Ok(decoded) => spec_u64_to_le_bytes(id.0) + seq![5u8] + old(reader).rem()
                    =~= decoded.spec_encode(id) + final(reader).rem(),
                Err(_) => true,
            },
    {
        let owner = OwnerId(reader.long()?);
        let class = reader.byte()?;
        let at = reader.word()?;
        let ghost mid = reader.rem();
        proof {
            assert(old(reader).rem() =~= spec_u64_to_le_bytes(owner.0) + seq![class]
                + spec_u32_to_le_bytes(at) + mid);
        }
        let key = reader.key()?;
        let tokens = reader.short()?;
        let after = reader.stamps()?;
        proof {
            assert(mid =~= key.0@ + spec_u16_to_le_bytes(tokens)
                + spec_encode_stamps(after@) + reader.rem());
        }
        Ok(DecodedRequest::Ready(Self::Commit {
            owner,
            class,
            at,
            key,
            tokens,
            after,
        }))
    }

    pub(super) fn decode_release(
        Ghost(id): Ghost<RequestId>,
        reader: &mut Reader<'_>,
    ) -> (res: Result<DecodedRequest, WireError>)
        requires
            old(reader).wf(),
        ensures
            final(reader).wf(),
            final(reader).buf == old(reader).buf,
            match res {
                Ok(decoded) => spec_u64_to_le_bytes(id.0) + seq![4u8] + old(reader).rem()
                    =~= decoded.spec_encode(id) + final(reader).rem(),
                Err(_) => true,
            },
    {
        let ghost b0 = seq![4u8];
        let ghost r0 = reader.rem();
        let owner = OwnerId(reader.long()?);
        let ghost r1 = reader.rem();
        let ghost b1 = b0 + spec_u64_to_le_bytes(owner.0);
        proof {
            lemma_seq_step(b0, spec_u64_to_le_bytes(owner.0), r1, r0);
        }
        let class = reader.byte()?;
        let ghost r2 = reader.rem();
        let ghost b2 = b1 + seq![class];
        proof {
            lemma_seq_step(b1, seq![class], r2, r1);
        }
        let at = reader.word()?;
        let ghost r3 = reader.rem();
        let ghost b3 = b2 + spec_u32_to_le_bytes(at);
        proof {
            lemma_seq_step(b2, spec_u32_to_le_bytes(at), r3, r2);
        }
        let count = reader.word()?;
        let ghost r4 = reader.rem();
        let ghost b4 = b3 + spec_u32_to_le_bytes(count);
        proof {
            lemma_seq_step(b3, spec_u32_to_le_bytes(count), r4, r3);
        }
        let after = reader.stamps()?;
        let ghost r5 = reader.rem();
        let ghost b5 = b4 + spec_encode_stamps(after@);
        let decoded = DecodedRequest::Ready(Self::Release {
            owner,
            class,
            at,
            count,
            after,
        });
        proof {
            lemma_seq_step(b4, spec_encode_stamps(after@), r5, r4);
            assert(b0 + r0 == b5 + r5);
            assert(decoded.spec_encode(id) == spec_u64_to_le_bytes(id.0) + b5);
            lemma_seq_step(spec_u64_to_le_bytes(id.0), b0, r0, b0 + r0);
            lemma_seq_step(spec_u64_to_le_bytes(id.0), b5, r5, b5 + r5);
        }
        Ok(decoded)
    }

    pub(super) fn decode_pin(
        Ghost(id): Ghost<RequestId>,
        reader: &mut Reader<'_>,
    ) -> (res: Result<DecodedRequest, WireError>)
        requires
            old(reader).wf(),
        ensures
            final(reader).wf(),
            final(reader).buf == old(reader).buf,
            match res {
                Ok(decoded) => spec_u64_to_le_bytes(id.0) + seq![3u8] + old(reader).rem()
                    =~= decoded.spec_encode(id) + final(reader).rem(),
                Err(_) => true,
            },
    {
        let ghost b0 = seq![3u8];
        let ghost r0 = reader.rem();
        let owner = OwnerId(reader.long()?);
        let ghost r1 = reader.rem();
        let ghost b1 = b0 + spec_u64_to_le_bytes(owner.0);
        proof {
            lemma_seq_step(b0, spec_u64_to_le_bytes(owner.0), r1, r0);
        }
        let class = reader.byte()?;
        let ghost r2 = reader.rem();
        let ghost b2 = b1 + seq![class];
        proof {
            lemma_seq_step(b1, seq![class], r2, r1);
        }
        let at = reader.word()?;
        let ghost r3 = reader.rem();
        let ghost b3 = b2 + spec_u32_to_le_bytes(at);
        proof {
            lemma_seq_step(b2, spec_u32_to_le_bytes(at), r3, r2);
        }
        let keys = reader.keys()?;
        let ghost r4 = reader.rem();
        let ghost b4 = b3 + spec_encode_keys(keys@);
        let decoded = DecodedRequest::Ready(Self::Pin {
            owner,
            class,
            at,
            keys,
        });
        proof {
            lemma_seq_step(b3, spec_encode_keys(keys@), r4, r3);
            assert(b0 + r0 == b4 + r4);
            assert(decoded.spec_encode(id) == spec_u64_to_le_bytes(id.0) + b4);
            lemma_seq_step(spec_u64_to_le_bytes(id.0), b0, r0, b0 + r0);
            lemma_seq_step(spec_u64_to_le_bytes(id.0), b4, r4, b4 + r4);
        }
        Ok(decoded)
    }

    pub(super) fn decode_tag_a(
        Ghost(id): Ghost<RequestId>,
        tag: u8,
        reader: &mut Reader<'_>,
    ) -> (res: Result<DecodedRequest, WireError>)
        requires
            old(reader).wf(),
            tag <= 6,
        ensures
            final(reader).wf(),
            final(reader).buf == old(reader).buf,
            match res {
                Ok(decoded) => spec_u64_to_le_bytes(id.0) + seq![tag] + old(reader).rem()
                    =~= decoded.spec_encode(id) + final(reader).rem(),
                Err(_) => true,
            },
    {
        match tag {
            0 => Ok(DecodedRequest::Ready(Self::Attach {
                owner: OwnerId(reader.long()?),
                group: GroupId(reader.byte()?),
            })),
            1 => Ok(DecodedRequest::Ready(Self::Detach {
                owner: OwnerId(reader.long()?),
                after: reader.stamps()?,
            })),
            2 => Err(wire_err("request variant 2 is of no version this build speaks")),
            3 => Self::decode_pin(Ghost(id), reader),
            4 => Self::decode_release(Ghost(id), reader),
            5 => Self::decode_commit(Ghost(id), reader),
            _ => Ok(DecodedRequest::Ready(Self::Clone {
                owner: OwnerId(reader.long()?),
                class: reader.byte()?,
                at: reader.word()?,
                key: reader.key()?,
            })),
        }
    }

    pub(super) fn decode_load(
        Ghost(id): Ghost<RequestId>,
        reader: &mut Reader<'_>,
    ) -> (res: Result<DecodedRequest, WireError>)
        requires
            old(reader).wf(),
        ensures
            final(reader).wf(),
            final(reader).buf == old(reader).buf,
            match res {
                Ok(decoded) => spec_u64_to_le_bytes(id.0) + seq![10u8] + old(reader).rem()
                    =~= decoded.spec_encode(id) + final(reader).rem(),
                Err(_) => true,
            },
    {
        let ghost b0 = seq![10u8];
        let ghost r0 = reader.rem();
        let owner = OwnerId(reader.long()?);
        let ghost r1 = reader.rem();
        let ghost b1 = b0 + spec_u64_to_le_bytes(owner.0);
        proof {
            lemma_seq_step(b0, spec_u64_to_le_bytes(owner.0), r1, r0);
        }
        let class = reader.byte()?;
        let ghost r2 = reader.rem();
        let ghost b2 = b1 + seq![class];
        proof {
            lemma_seq_step(b1, seq![class], r2, r1);
        }
        let at = reader.word()?;
        let ghost r3 = reader.rem();
        let ghost b3 = b2 + spec_u32_to_le_bytes(at);
        proof {
            lemma_seq_step(b2, spec_u32_to_le_bytes(at), r3, r2);
        }
        let keys = reader.keys()?;
        let ghost r4 = reader.rem();
        let ghost b4 = b3 + spec_encode_keys(keys@);
        let decoded = DecodedRequest::Ready(Self::Load {
            owner,
            class,
            at,
            keys,
        });
        proof {
            lemma_seq_step(b3, spec_encode_keys(keys@), r4, r3);
            assert(b0 + r0 == b4 + r4);
            assert(decoded.spec_encode(id) == spec_u64_to_le_bytes(id.0) + b4);
            lemma_seq_step(spec_u64_to_le_bytes(id.0), b0, r0, b0 + r0);
            lemma_seq_step(spec_u64_to_le_bytes(id.0), b4, r4, b4 + r4);
        }
        Ok(decoded)
    }

    pub(super) fn decode_store(
        Ghost(id): Ghost<RequestId>,
        reader: &mut Reader<'_>,
    ) -> (res: Result<DecodedRequest, WireError>)
        requires
            old(reader).wf(),
        ensures
            final(reader).wf(),
            final(reader).buf == old(reader).buf,
            match res {
                Ok(decoded) => spec_u64_to_le_bytes(id.0) + seq![11u8] + old(reader).rem()
                    =~= decoded.spec_encode(id) + final(reader).rem(),
                Err(_) => true,
            },
    {
        let ghost b0 = seq![11u8];
        let ghost r0 = reader.rem();
        let group = GroupId(reader.byte()?);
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
        let tier_raw = reader.byte()?;
        let tier = match tier_raw {
            1 => Medium::Host,
            2 => Medium::Remote,
            other => return Err(wire_err_u8("a store names tier ", other, "")),
        };
        let ghost r3 = reader.rem();
        let ghost b3 = b2 + seq![spec_tier_byte(tier)];
        let decoded = DecodedRequest::Ready(Self::Store { group, keys, tier });
        proof {
            assert(tier_raw == spec_tier_byte(tier));
            lemma_seq_step(b2, seq![spec_tier_byte(tier)], r3, r2);
            assert(b0 + r0 == b3 + r3);
            assert(decoded.spec_encode(id) == spec_u64_to_le_bytes(id.0) + b3);
            lemma_seq_step(spec_u64_to_le_bytes(id.0), b0, r0, b0 + r0);
            lemma_seq_step(spec_u64_to_le_bytes(id.0), b3, r3, b3 + r3);
        }
        Ok(decoded)
    }

    pub(super) fn decode_lend(
        Ghost(id): Ghost<RequestId>,
        reader: &mut Reader<'_>,
    ) -> (res: Result<DecodedRequest, WireError>)
        requires
            old(reader).wf(),
        ensures
            final(reader).wf(),
            final(reader).buf == old(reader).buf,
            match res {
                Ok(decoded) => spec_u64_to_le_bytes(id.0) + seq![7u8] + old(reader).rem()
                    =~= decoded.spec_encode(id) + final(reader).rem(),
                Err(_) => true,
            },
    {
        let ghost b0 = seq![7u8];
        let ghost r0 = reader.rem();
        let owner = OwnerId(reader.long()?);
        let ghost r1 = reader.rem();
        let ghost b1 = b0 + spec_u64_to_le_bytes(owner.0);
        proof {
            lemma_seq_step(b0, spec_u64_to_le_bytes(owner.0), r1, r0);
        }
        let lease = reader.long()?;
        let ghost r2 = reader.rem();
        let ghost b2 = b1 + spec_u64_to_le_bytes(lease);
        proof {
            lemma_seq_step(b1, spec_u64_to_le_bytes(lease), r2, r1);
        }
        let after = reader.stamps()?;
        let ghost r3 = reader.rem();
        let ghost b3 = b2 + spec_encode_stamps(after@);
        let decoded = DecodedRequest::Ready(Self::Lend { owner, lease, after });
        proof {
            lemma_seq_step(b2, spec_encode_stamps(after@), r3, r2);
            assert(b0 + r0 == b3 + r3);
            assert(decoded.spec_encode(id) == spec_u64_to_le_bytes(id.0) + b3);
            lemma_seq_step(spec_u64_to_le_bytes(id.0), b0, r0, b0 + r0);
            lemma_seq_step(spec_u64_to_le_bytes(id.0), b3, r3, b3 + r3);
        }
        Ok(decoded)
    }

    pub(super) fn decode_save(
        Ghost(id): Ghost<RequestId>,
        reader: &mut Reader<'_>,
    ) -> (res: Result<DecodedRequest, WireError>)
        requires
            old(reader).wf(),
        ensures
            final(reader).wf(),
            final(reader).buf == old(reader).buf,
            match res {
                Ok(decoded) => spec_u64_to_le_bytes(id.0) + seq![12u8] + old(reader).rem()
                    =~= decoded.spec_encode(id) + final(reader).rem(),
                Err(_) => true,
            },
    {
        let ghost b0 = seq![12u8];
        let ghost r0 = reader.rem();
        let owner = OwnerId(reader.long()?);
        let ghost r1 = reader.rem();
        let ghost b1 = b0 + spec_u64_to_le_bytes(owner.0);
        proof {
            lemma_seq_step(b0, spec_u64_to_le_bytes(owner.0), r1, r0);
        }
        let key = reader.key()?;
        let ghost r2 = reader.rem();
        let ghost b2 = b1 + key.0@;
        proof {
            lemma_seq_step(b1, key.0@, r2, r1);
        }
        let units = reader.word()?;
        let ghost r3 = reader.rem();
        let ghost b3 = b2 + spec_u32_to_le_bytes(units);
        let decoded = DecodedRequest::Ready(Self::Save { owner, key, units });
        proof {
            lemma_seq_step(b2, spec_u32_to_le_bytes(units), r3, r2);
            assert(b0 + r0 == b3 + r3);
            assert(decoded.spec_encode(id) == spec_u64_to_le_bytes(id.0) + b3);
            lemma_seq_step(spec_u64_to_le_bytes(id.0), b0, r0, b0 + r0);
            lemma_seq_step(spec_u64_to_le_bytes(id.0), b3, r3, b3 + r3);
        }
        Ok(decoded)
    }

    /// Decodes request variants 7 through 13 after the record's identity and tag.
    ///
    /// Every variant of three or more fields is decoded by its own function whose proof chains
    /// [`lemma_seq_step`] over the fields read so far. Proving such a variant's re-encoding inline
    /// leaves the solver to rediscover the concatenation's associativity through extensional
    /// sequence reasoning, and with several such variants sharing one query that search grows
    /// large enough for its cost to vary with the queries the solver ran before it.
    pub(super) fn decode_tag_b(
        Ghost(id): Ghost<RequestId>,
        tag: u8,
        reader: &mut Reader<'_>,
    ) -> (res: Result<DecodedRequest, WireError>)
        requires
            old(reader).wf(),
            7 <= tag && tag <= 13,
        ensures
            final(reader).wf(),
            final(reader).buf == old(reader).buf,
            match res {
                Ok(decoded) => spec_u64_to_le_bytes(id.0) + seq![tag] + old(reader).rem()
                    =~= decoded.spec_encode(id) + final(reader).rem(),
                Err(_) => true,
            },
    {
        match tag {
            7 => Self::decode_lend(Ghost(id), reader),
            8 => Ok(DecodedRequest::Ready(Self::Evict {
                keys: reader.keys()?,
            })),
            9 => Err(wire_err("request variant 9 is of no version this build speaks")),
            10 => Self::decode_load(Ghost(id), reader),
            11 => Self::decode_store(Ghost(id), reader),
            12 => Self::decode_save(Ghost(id), reader),
            _ => Ok(DecodedRequest::Ready(Self::Restore {
                owner: OwnerId(reader.long()?),
                key: reader.key()?,
            })),
        }
    }

    pub(super) fn decode_replicate(
        Ghost(id): Ghost<RequestId>,
        reader: &mut Reader<'_>,
    ) -> (res: Result<DecodedRequest, WireError>)
        requires
            old(reader).wf(),
        ensures
            final(reader).wf(),
            final(reader).buf == old(reader).buf,
            match res {
                Ok(decoded) => spec_u64_to_le_bytes(id.0) + seq![18u8] + old(reader).rem()
                    =~= decoded.spec_encode(id) + final(reader).rem(),
                Err(_) => true,
            },
    {
        let owner = OwnerId(reader.long()?);
        let class = reader.byte()?;
        let at = reader.word()?;
        let ghost mid = reader.rem();
        proof {
            assert(old(reader).rem() =~= spec_u64_to_le_bytes(owner.0) + seq![class]
                + spec_u32_to_le_bytes(at) + mid);
        }
        let from = reader.byte()?;
        let group = GroupId(reader.byte()?);
        let after = reader.stamps()?;
        proof {
            assert(mid =~= seq![from] + seq![group.0] + spec_encode_stamps(after@) + reader.rem());
        }
        Ok(DecodedRequest::Ready(Self::Replicate {
            owner,
            class,
            at,
            from,
            group,
            after,
        }))
    }

    pub(super) fn decode_import(
        Ghost(id): Ghost<RequestId>,
        reader: &mut Reader<'_>,
    ) -> (res: Result<DecodedRequest, WireError>)
        requires
            old(reader).wf(),
        ensures
            final(reader).wf(),
            final(reader).buf == old(reader).buf,
            match res {
                Ok(decoded) => spec_u64_to_le_bytes(id.0) + seq![19u8] + old(reader).rem()
                    =~= decoded.spec_encode(id) + final(reader).rem(),
                Err(_) => true,
            },
    {
        let ghost b0 = spec_u64_to_le_bytes(id.0) + seq![19u8];
        let ghost r0 = reader.rem();
        let owner = OwnerId(reader.long()?);
        let ghost r1 = reader.rem();
        let ghost b1 = b0 + spec_u64_to_le_bytes(owner.0);
        proof {
            lemma_seq_step(b0, spec_u64_to_le_bytes(owner.0), r1, r0);
        }
        let tables = reader.tables()?;
        let ghost r2 = reader.rem();
        let ghost b2 = b1 + spec_encode_tables(tables@);
        proof {
            lemma_seq_step(b1, spec_encode_tables(tables@), r2, r1);
        }
        let endpoint = reader.opt_bytes()?;
        let ghost r3 = reader.rem();
        let ghost ep = match &endpoint {
            Some(v) => Some(v@),
            None => None,
        };
        let ghost b3 = b2 + spec_encode_opt_bytes(ep);
        proof {
            lemma_seq_step(b2, spec_encode_opt_bytes(ep), r3, r2);
        }
        let session = reader.word()?;
        let ghost r4 = reader.rem();
        let ghost b4 = b3 + spec_u32_to_le_bytes(session);
        proof {
            lemma_seq_step(b3, spec_u32_to_le_bytes(session), r4, r3);
        }
        let lender_owner = OwnerId(reader.long()?);
        let ghost r5 = reader.rem();
        let ghost b5 = b4 + spec_u64_to_le_bytes(lender_owner.0);
        proof {
            lemma_seq_step(b4, spec_u64_to_le_bytes(lender_owner.0), r5, r4);
        }
        let push = reader.flag()?;
        let ghost r6 = reader.rem();
        let ghost b6 = b5 + seq![if push { 1u8 } else { 0u8 }];
        proof {
            lemma_seq_step(b5, seq![if push { 1u8 } else { 0u8 }], r6, r5);
        }
        let code = reader.byte()?;
        if code > 1 {
            return Err(wire_err_u8("an import names transport ", code, ""));
        }
        let ghost r7 = reader.rem();
        let ghost b7 = b6 + seq![code];
        proof {
            lemma_seq_step(b6, seq![code], r7, r6);
        }
        let trace = reader.long()?;
        let ghost r8 = reader.rem();
        let ghost b8 = b7 + spec_u64_to_le_bytes(trace);
        let decoded = DecodedRequest::Import {
            owner,
            tables,
            endpoint,
            session,
            lender_owner,
            push,
            transport: TransportCode(code),
            trace,
        };
        proof {
            lemma_seq_step(b7, spec_u64_to_le_bytes(trace), r8, r7);
            assert(b0 + r0 == b8 + r8);
            assert(decoded.spec_encode(id) == b8);
        }
        Ok(decoded)
    }

    pub(super) fn decode_prefetch(
        Ghost(id): Ghost<RequestId>,
        reader: &mut Reader<'_>,
    ) -> (res: Result<DecodedRequest, WireError>)
        requires
            old(reader).wf(),
        ensures
            final(reader).wf(),
            final(reader).buf == old(reader).buf,
            match res {
                Ok(decoded) => spec_u64_to_le_bytes(id.0) + seq![15u8] + old(reader).rem()
                    =~= decoded.spec_encode(id) + final(reader).rem(),
                Err(_) => true,
            },
    {
        let ghost b0 = seq![15u8];
        let ghost r0 = reader.rem();
        let group = GroupId(reader.byte()?);
        let ghost r1 = reader.rem();
        let ghost b1 = b0 + seq![group.0];
        proof {
            lemma_seq_step(b0, seq![group.0], r1, r0);
        }
        let class = reader.byte()?;
        let ghost r2 = reader.rem();
        let ghost b2 = b1 + seq![class];
        proof {
            lemma_seq_step(b1, seq![class], r2, r1);
        }
        let units = reader.word()?;
        let ghost r3 = reader.rem();
        let ghost b3 = b2 + spec_u32_to_le_bytes(units);
        proof {
            lemma_seq_step(b2, spec_u32_to_le_bytes(units), r3, r2);
        }
        let keys = reader.keys()?;
        let ghost r4 = reader.rem();
        let ghost b4 = b3 + spec_encode_keys(keys@);
        proof {
            lemma_seq_step(b3, spec_encode_keys(keys@), r4, r3);
        }
        let deadline = reader.long()?;
        let ghost r5 = reader.rem();
        let ghost b5 = b4 + spec_u64_to_le_bytes(deadline);
        let decoded = DecodedRequest::Ready(Self::Prefetch {
            group,
            class,
            units,
            keys,
            deadline,
        });
        proof {
            lemma_seq_step(b4, spec_u64_to_le_bytes(deadline), r5, r4);
            assert(b0 + r0 == b5 + r5);
            assert(decoded.spec_encode(id) == spec_u64_to_le_bytes(id.0) + b5);
            lemma_seq_step(spec_u64_to_le_bytes(id.0), b0, r0, b0 + r0);
            lemma_seq_step(spec_u64_to_le_bytes(id.0), b5, r5, b5 + r5);
        }
        Ok(decoded)
    }

    pub(super) fn decode_tag_c(
        Ghost(id): Ghost<RequestId>,
        tag: u8,
        reader: &mut Reader<'_>,
    ) -> (res: Result<DecodedRequest, WireError>)
        requires
            old(reader).wf(),
            14 <= tag && tag <= 20,
        ensures
            final(reader).wf(),
            final(reader).buf == old(reader).buf,
            match res {
                Ok(decoded) => spec_u64_to_le_bytes(id.0) + seq![tag] + old(reader).rem()
                    =~= decoded.spec_encode(id) + final(reader).rem(),
                Err(_) => true,
            },
    {
        match tag {
            14 => Ok(DecodedRequest::Ready(Self::Finish {
                copy: RequestId(reader.long()?),
                ok: reader.flag()?,
                after: reader.stamps()?,
            })),
            15 => Self::decode_prefetch(Ghost(id), reader),
            16 => Ok(DecodedRequest::Ready(Self::List)),
            17 => Ok(DecodedRequest::Ready(Self::Resize {
                arena: reader.word()?,
                bytes: reader.long()?,
            })),
            18 => Self::decode_replicate(Ghost(id), reader),
            19 => Self::decode_import(Ghost(id), reader),
            _ => Err(wire_err("request variant 20 is of no version this build speaks")),
        }
    }

    pub(super) fn decode_grow(
        Ghost(id): Ghost<RequestId>,
        reader: &mut Reader<'_>,
    ) -> (res: Result<DecodedRequest, WireError>)
        requires
            old(reader).wf(),
        ensures
            final(reader).wf(),
            final(reader).buf == old(reader).buf,
            match res {
                Ok(decoded) => spec_u64_to_le_bytes(id.0) + seq![21u8] + old(reader).rem()
                    =~= decoded.spec_encode(id) + final(reader).rem(),
                Err(_) => true,
            },
    {
        let ghost b0 = seq![21u8];
        let ghost r0 = reader.rem();
        let group = GroupId(reader.byte()?);
        let ghost r1 = reader.rem();
        let ghost b1 = b0 + seq![group.0];
        proof {
            lemma_seq_step(b0, seq![group.0], r1, r0);
        }
        let stamp = reader.long()?;
        let ghost r2 = reader.rem();
        let ghost b2 = b1 + spec_u64_to_le_bytes(stamp);
        proof {
            lemma_seq_step(b1, spec_u64_to_le_bytes(stamp), r2, r1);
        }
        let items = reader.items()?;
        let ghost r3 = reader.rem();
        let ghost b3 = b2 + spec_encode_items(items@);
        let decoded = DecodedRequest::Ready(Self::Grow { group, stamp, items });
        proof {
            lemma_seq_step(b2, spec_encode_items(items@), r3, r2);
            assert(b0 + r0 == b3 + r3);
            assert(decoded.spec_encode(id) == spec_u64_to_le_bytes(id.0) + b3);
            lemma_seq_step(spec_u64_to_le_bytes(id.0), b0, r0, b0 + r0);
            lemma_seq_step(spec_u64_to_le_bytes(id.0), b3, r3, b3 + r3);
        }
        Ok(decoded)
    }

    pub(super) fn decode_answer(
        Ghost(id): Ghost<RequestId>,
        reader: &mut Reader<'_>,
    ) -> (res: Result<DecodedRequest, WireError>)
        requires
            old(reader).wf(),
        ensures
            final(reader).wf(),
            final(reader).buf == old(reader).buf,
            match res {
                Ok(decoded) => spec_u64_to_le_bytes(id.0) + seq![22u8] + old(reader).rem()
                    =~= decoded.spec_encode(id) + final(reader).rem(),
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
        let offsets = reader.offsets()?;
        let ghost r2 = reader.rem();
        let ghost b2 = b1 + spec_encode_offsets(offsets@);
        proof {
            lemma_seq_step(b1, spec_encode_offsets(offsets@), r2, r1);
        }
        let moves = reader.moves()?;
        let ghost r3 = reader.rem();
        let ghost b3 = b2 + spec_encode_moves(moves@);
        let decoded = DecodedRequest::Ready(Self::Reply { question, offsets, moves });
        proof {
            lemma_seq_step(b2, spec_encode_moves(moves@), r3, r2);
            assert(b0 + r0 == b3 + r3);
            assert(decoded.spec_encode(id) == spec_u64_to_le_bytes(id.0) + b3);
            lemma_seq_step(spec_u64_to_le_bytes(id.0), b0, r0, b0 + r0);
            lemma_seq_step(spec_u64_to_le_bytes(id.0), b3, r3, b3 + r3);
        }
        Ok(decoded)
    }

    pub(super) fn decode_moved(
        Ghost(id): Ghost<RequestId>,
        reader: &mut Reader<'_>,
    ) -> (res: Result<DecodedRequest, WireError>)
        requires
            old(reader).wf(),
        ensures
            final(reader).wf(),
            final(reader).buf == old(reader).buf,
            match res {
                Ok(decoded) => spec_u64_to_le_bytes(id.0) + seq![23u8] + old(reader).rem()
                    =~= decoded.spec_encode(id) + final(reader).rem(),
                Err(_) => true,
            },
    {
        let ghost b0 = seq![23u8];
        let ghost r0 = reader.rem();
        let moved = reader.long()?;
        let ghost r1 = reader.rem();
        let ghost b1 = b0 + spec_u64_to_le_bytes(moved);
        proof {
            lemma_seq_step(b0, spec_u64_to_le_bytes(moved), r1, r0);
        }
        let ok = reader.flag()?;
        let ghost r2 = reader.rem();
        let ghost b2 = b1 + seq![if ok { 1u8 } else { 0u8 }];
        proof {
            lemma_seq_step(b1, seq![if ok { 1u8 } else { 0u8 }], r2, r1);
        }
        let after = reader.stamps()?;
        let ghost r3 = reader.rem();
        let ghost b3 = b2 + spec_encode_stamps(after@);
        let decoded = DecodedRequest::Ready(Self::Moved { id: moved, ok, after });
        proof {
            lemma_seq_step(b2, spec_encode_stamps(after@), r3, r2);
            assert(b0 + r0 == b3 + r3);
            assert(decoded.spec_encode(id) == spec_u64_to_le_bytes(id.0) + b3);
            lemma_seq_step(spec_u64_to_le_bytes(id.0), b0, r0, b0 + r0);
            lemma_seq_step(spec_u64_to_le_bytes(id.0), b3, r3, b3 + r3);
        }
        Ok(decoded)
    }

    pub(super) fn decode_take(
        Ghost(id): Ghost<RequestId>,
        reader: &mut Reader<'_>,
    ) -> (res: Result<DecodedRequest, WireError>)
        requires
            old(reader).wf(),
        ensures
            final(reader).wf(),
            final(reader).buf == old(reader).buf,
            match res {
                Ok(decoded) => spec_u64_to_le_bytes(id.0) + seq![28u8] + old(reader).rem()
                    =~= decoded.spec_encode(id) + final(reader).rem(),
                Err(_) => true,
            },
    {
        let ghost b0 = seq![28u8];
        let ghost r0 = reader.rem();
        let owner = OwnerId(reader.long()?);
        let ghost r1 = reader.rem();
        let ghost b1 = b0 + spec_u64_to_le_bytes(owner.0);
        proof {
            lemma_seq_step(b0, spec_u64_to_le_bytes(owner.0), r1, r0);
        }
        let session = reader.word()?;
        let ghost r2 = reader.rem();
        let ghost b2 = b1 + spec_u32_to_le_bytes(session);
        proof {
            lemma_seq_step(b1, spec_u32_to_le_bytes(session), r2, r1);
        }
        let lent = OwnerId(reader.long()?);
        let ghost r3 = reader.rem();
        let ghost b3 = b2 + spec_u64_to_le_bytes(lent.0);
        proof {
            lemma_seq_step(b2, spec_u64_to_le_bytes(lent.0), r3, r2);
        }
        let class = reader.byte()?;
        let ghost r4 = reader.rem();
        let ghost b4 = b3 + seq![class];
        proof {
            lemma_seq_step(b3, seq![class], r4, r3);
        }
        let at = reader.word()?;
        let ghost r5 = reader.rem();
        let ghost b5 = b4 + spec_u32_to_le_bytes(at);
        proof {
            lemma_seq_step(b4, spec_u32_to_le_bytes(at), r5, r4);
        }
        let count = reader.word()?;
        let ghost r6 = reader.rem();
        let ghost b6 = b5 + spec_u32_to_le_bytes(count);
        let decoded = DecodedRequest::Ready(Self::Take {
            owner,
            session,
            lent,
            class,
            at,
            count,
        });
        proof {
            lemma_seq_step(b5, spec_u32_to_le_bytes(count), r6, r5);
            assert(b0 + r0 == b6 + r6);
            assert(decoded.spec_encode(id) == spec_u64_to_le_bytes(id.0) + b6);
            lemma_seq_step(spec_u64_to_le_bytes(id.0), b0, r0, b0 + r0);
            lemma_seq_step(spec_u64_to_le_bytes(id.0), b6, r6, b6 + r6);
        }
        Ok(decoded)
    }

    /// Decodes request variants 21 through 28 after the record's identity and tag.
    ///
    /// Every variant of three or more fields is decoded by its own function whose proof chains
    /// [`lemma_seq_step`] over the fields read so far, as [`Self::decode_tag_b`] does.
    pub(super) fn decode_tag_d(
        Ghost(id): Ghost<RequestId>,
        tag: u8,
        reader: &mut Reader<'_>,
    ) -> (res: Result<DecodedRequest, WireError>)
        requires
            old(reader).wf(),
            21 <= tag && tag <= 28,
        ensures
            final(reader).wf(),
            final(reader).buf == old(reader).buf,
            match res {
                Ok(decoded) => spec_u64_to_le_bytes(id.0) + seq![tag] + old(reader).rem()
                    =~= decoded.spec_encode(id) + final(reader).rem(),
                Err(_) => true,
            },
    {
        match tag {
            21 => Self::decode_grow(Ghost(id), reader),
            22 => Self::decode_answer(Ghost(id), reader),
            23 => Self::decode_moved(Ghost(id), reader),
            24 => Ok(DecodedRequest::Ready(Self::Instance)),
            25 => Ok(DecodedRequest::Ready(Self::Lease { arena: reader.word()? })),
            26 => Ok(DecodedRequest::Ready(Self::Owners)),
            27 => Err(wire_err("request variant 27 is of no version this build speaks")),
            _ => Self::decode_take(Ghost(id), reader),
        }
    }

    /// Verified wire decoder proving bounds safety and exact encode-decode soundness:
    /// every decoded request re-encodes to the exact input byte sequence.
    pub(super) fn decode_raw(record: &[u8]) -> (res: Result<(RequestId, DecodedRequest), WireError>)
        ensures
            match res {
                Ok((id, decoded)) => record@ =~= decoded.spec_encode(id),
                Err(_) => true,
            },
    {
        let mut reader = Reader::new(record);
        let id = RequestId(reader.long()?);
        let tag = reader.byte()?;
        let request = if tag <= 6 {
            Self::decode_tag_a(Ghost(id), tag, &mut reader)?
        } else if tag <= 13 {
            Self::decode_tag_b(Ghost(id), tag, &mut reader)?
        } else if tag <= 20 {
            Self::decode_tag_c(Ghost(id), tag, &mut reader)?
        } else if tag <= 28 {
            Self::decode_tag_d(Ghost(id), tag, &mut reader)?
        } else {
            return Err(wire_err_u8(
                "request variant ",
                tag,
                " is of no version this build speaks (16 to 18)",
            ));
        };
        reader.end()?;
        proof {
            assert(record@ =~= request.spec_encode(id));
        }
        Ok((id, request))
    }
}

pub(super) proof fn lemma_seq_append(a: Seq<u8>, b: Seq<u8>, c: Seq<u8>)
    ensures
        (a + b) + c == a + (b + c),
{
    assert((a + b) + c =~= a + (b + c));
}

pub(super) proof fn lemma_seq_step(prefix: Seq<u8>, chunk: Seq<u8>, rest: Seq<u8>, rem: Seq<u8>)
    requires
        rem == chunk + rest,
    ensures
        prefix + rem == (prefix + chunk) + rest,
{
    assert(prefix + rem =~= (prefix + chunk) + rest);
}

pub(super) proof fn lemma_seq_step2(
    prefix: Seq<u8>,
    c1: Seq<u8>,
    c2: Seq<u8>,
    rest: Seq<u8>,
    rem: Seq<u8>,
)
    requires
        rem == c1 + c2 + rest,
    ensures
        prefix + rem == (prefix + c1 + c2) + rest,
{
    assert(prefix + rem =~= (prefix + c1 + c2) + rest);
}

} // verus!
