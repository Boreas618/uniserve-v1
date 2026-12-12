//! The verified reader of a record's bytes: each field read back as the encoding wrote it, or
//! a [`WireError`] that names what is malformed.

// The records' imports and types.
use super::*;

verus! {

/// Decoded `(owner, [(class, count), ...])` record inside a wire item list.
pub(super) type OwnerItems = (OwnerId, Vec<(u8, u32)>);

pub(super) struct Reader<'a> {
    pub(super) buf: &'a [u8],
    pub(super) pos: usize,
}

impl<'a> Reader<'a> {
    pub(super) open spec fn wf(&self) -> bool {
        self.pos <= self.buf@.len()
    }

    pub(super) open spec fn rem(&self) -> Seq<u8> {
        self.buf@.subrange(self.pos as int, self.buf@.len() as int)
    }

    pub(super) fn new(buf: &'a [u8]) -> (res: Self)
        ensures
            res.wf(),
            res.pos == 0,
            res.rem() =~= buf@,
    {
        Self { buf, pos: 0 }
    }

    pub(super) fn take_offset(&mut self, count: usize) -> (res: Result<usize, WireError>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).buf == old(self).buf,
            old(self).rem().len() < count ==> res.is_err() && final(self).pos == old(self).pos,
            old(self).rem().len() >= count ==> (
                res == Ok(old(self).pos)
                && final(self).pos == old(self).pos + count
                && final(self).rem() =~= old(self).rem().skip(count as int)
            ),
    {
        if self.buf.len() - self.pos < count {
            return Err(wire_err("a record ends inside a field"));
        }
        let start = self.pos;
        self.pos = start + count;
        Ok(start)
    }

    pub(super) fn byte(&mut self) -> (res: Result<u8, WireError>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).buf == old(self).buf,
            match res {
                Ok(v) => {
                    &&& old(self).rem().len() >= 1
                    &&& v == old(self).rem()[0]
                    &&& final(self).pos == old(self).pos + 1
                    &&& old(self).rem() =~= seq![v] + final(self).rem()
                }
                Err(_) => old(self).rem().len() < 1,
            },
    {
        let start = self.take_offset(1)?;
        let v = self.buf[start];
        proof {
            assert(old(self).rem() =~= seq![v] + self.rem());
        }
        Ok(v)
    }

    /// Reads one [`GroupId`] byte and rejects any value at or above [`GROUPS`].
    pub(super) fn group(&mut self) -> (res: Result<GroupId, WireError>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).buf == old(self).buf,
            match res {
                Ok(group) => {
                    &&& spec_valid_group(group)
                    &&& old(self).rem() =~= seq![group.0] + final(self).rem()
                }
                Err(_) => old(self).rem().len() < 1 || old(self).rem()[0] >= GROUPS,
            },
    {
        let g = self.byte()?;
        if g >= GROUPS {
            return Err(wire_err_u8("group ", g, " is out of range"));
        }
        Ok(GroupId(g))
    }

    pub(super) fn short(&mut self) -> (res: Result<u16, WireError>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).buf == old(self).buf,
            match res {
                Ok(v) => {
                    &&& old(self).rem().len() >= 2
                    &&& v == spec_u16_from_le_bytes(old(self).rem().subrange(0, 2))
                    &&& final(self).pos == old(self).pos + 2
                    &&& old(self).rem() =~= spec_u16_to_le_bytes(v) + final(self).rem()
                }
                Err(_) => old(self).rem().len() < 2,
            },
    {
        let start = self.take_offset(2)?;
        let v = (self.buf[start] as u16) | ((self.buf[start + 1] as u16) << 8);
        proof {
            reveal(spec_u16_from_le_bytes);
            lemma_u16_from_to_le(old(self).rem().subrange(0, 2));
            assert(old(self).rem() =~= spec_u16_to_le_bytes(v) + self.rem());
        }
        Ok(v)
    }

    pub(super) fn word(&mut self) -> (res: Result<u32, WireError>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).buf == old(self).buf,
            match res {
                Ok(v) => {
                    &&& old(self).rem().len() >= 4
                    &&& v == spec_u32_from_le_bytes(old(self).rem().subrange(0, 4))
                    &&& final(self).pos == old(self).pos + 4
                    &&& old(self).rem() =~= spec_u32_to_le_bytes(v) + final(self).rem()
                }
                Err(_) => old(self).rem().len() < 4,
            },
    {
        let start = self.take_offset(4)?;
        let v = (self.buf[start] as u32)
            | ((self.buf[start + 1] as u32) << 8)
            | ((self.buf[start + 2] as u32) << 16)
            | ((self.buf[start + 3] as u32) << 24);
        proof {
            reveal(spec_u32_from_le_bytes);
            lemma_u32_from_to_le(old(self).rem().subrange(0, 4));
            assert(old(self).rem() =~= spec_u32_to_le_bytes(v) + self.rem());
        }
        Ok(v)
    }

    pub(super) fn long(&mut self) -> (res: Result<u64, WireError>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).buf == old(self).buf,
            match res {
                Ok(v) => {
                    &&& old(self).rem().len() >= 8
                    &&& v == spec_u64_from_le_bytes(old(self).rem().subrange(0, 8))
                    &&& final(self).pos == old(self).pos + 8
                    &&& old(self).rem() =~= spec_u64_to_le_bytes(v) + final(self).rem()
                }
                Err(_) => old(self).rem().len() < 8,
            },
    {
        let start = self.take_offset(8)?;
        let v = (self.buf[start] as u64)
            | ((self.buf[start + 1] as u64) << 8)
            | ((self.buf[start + 2] as u64) << 16)
            | ((self.buf[start + 3] as u64) << 24)
            | ((self.buf[start + 4] as u64) << 32)
            | ((self.buf[start + 5] as u64) << 40)
            | ((self.buf[start + 6] as u64) << 48)
            | ((self.buf[start + 7] as u64) << 56);
        proof {
            reveal(spec_u64_from_le_bytes);
            lemma_u64_from_to_le(old(self).rem().subrange(0, 8));
            assert(old(self).rem() =~= spec_u64_to_le_bytes(v) + self.rem());
        }
        Ok(v)
    }

    pub(super) fn digest(&mut self) -> (res: Result<[u8; 32], WireError>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).buf == old(self).buf,
            match res {
                Ok(d) => {
                    &&& old(self).rem().len() >= 32
                    &&& final(self).pos == old(self).pos + 32
                    &&& old(self).rem() =~= d@ + final(self).rem()
                }
                Err(_) => old(self).rem().len() < 32,
            },
    {
        let start = self.take_offset(32)?;
        let mut digest = [0u8; 32];
        let mut i: usize = 0;
        while i < 32
            invariant
                i <= 32,
                start <= self.buf.len() - 32,
                digest@.subrange(0, i as int) =~= self.buf@.subrange(start as int, (start + i) as int),
            decreases 32 - i,
        {
            digest[i] = self.buf[start + i];
            i += 1;
        }
        proof {
            assert(digest@ =~= old(self).rem().subrange(0, 32));
            assert(old(self).rem() =~= digest@ + self.rem());
        }
        Ok(digest)
    }

    pub(super) fn key(&mut self) -> (res: Result<Key, WireError>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).buf == old(self).buf,
            match res {
                Ok(k) => {
                    &&& old(self).rem().len() >= 32
                    &&& final(self).pos == old(self).pos + 32
                    &&& old(self).rem() =~= k.0@ + final(self).rem()
                }
                Err(_) => old(self).rem().len() < 32,
            },
    {
        let d = self.digest()?;
        Ok(Key(d))
    }

    pub(super) fn length(&mut self, least: usize) -> (res: Result<usize, WireError>)
        requires
            old(self).wf(),
            least > 0,
        ensures
            final(self).wf(),
            final(self).buf == old(self).buf,
            match res {
                Ok(n) => {
                    &&& n <= u32::MAX
                    &&& (n as int) * (least as int) <= final(self).rem().len()
                    &&& old(self).rem() =~= spec_u32_to_le_bytes(n as u32) + final(self).rem()
                }
                Err(_) => {
                    old(self).rem().len() < 4
                        || (spec_u32_from_le_bytes(old(self).rem().subrange(0, 4)) as int)
                            * (least as int) > old(self).rem().len() - 4
                }
            },
    {
        let raw = self.word()?;
        let length = raw as usize;
        let rem = self.buf.len() - self.pos;
        if length > rem / least {
            proof {
                assert((length as int) * (least as int) > rem as int) by (nonlinear_arith)
                    requires
                        least > 0,
                        length > rem / least,
;
            }
            return Err(wire_err("a list is longer than its record"));
        }
        proof {
            assert((length as int) * (least as int) <= rem as int) by (nonlinear_arith)
                requires
                    least > 0,
                    length <= rem / least,
;
        }
        Ok(length)
    }

    pub(super) fn keys(&mut self) -> (res: Result<Vec<Key>, WireError>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).buf == old(self).buf,
            match res {
                Ok(ks) => {
                    &&& ks@.len() <= u32::MAX
                    &&& old(self).rem() =~= spec_encode_keys(ks@) + final(self).rem()
                }
                Err(_) => true,
            },
    {
        let count = self.length(32)?;
        let ghost after_len = self.rem();
        let mut out: Vec<Key> = Vec::with_capacity(count);
        let mut i: usize = 0;
        while i < count
            invariant
                i <= count,
                count <= u32::MAX,
                self.wf(),
                self.buf == old(self).buf,
                out@.len() == i,
                after_len =~= spec_keys_body(out@) + self.rem(),
            decreases count - i,
        {
            let k = self.key()?;
            let ghost prev_out = out@;
            out.push(k);
            proof {
                assert(out@.drop_last() =~= prev_out);
                assert(out@.last() == k);
                assert(spec_keys_body(out@) =~= spec_keys_body(prev_out) + k.0@);
                assert(after_len =~= spec_keys_body(out@) + self.rem());
            }
            i += 1;
        }
        proof {
            assert(old(self).rem() =~= spec_encode_keys(out@) + self.rem());
        }
        Ok(out)
    }

    pub(super) fn table(&mut self) -> (res: Result<(u8, u32, u32), WireError>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).buf == old(self).buf,
            match res {
                Ok(t) => old(self).rem() =~= spec_encode_table(t) + final(self).rem(),
                Err(_) => old(self).rem().len() < 9,
            },
    {
        let t0 = self.byte()?;
        let t1 = self.word()?;
        let t2 = self.word()?;
        proof {
            assert(old(self).rem() =~= spec_encode_table((t0, t1, t2)) + self.rem());
        }
        Ok((t0, t1, t2))
    }

    pub(super) fn tables(&mut self) -> (res: Result<Vec<(u8, u32, u32)>, WireError>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).buf == old(self).buf,
            match res {
                Ok(ts) => {
                    &&& ts@.len() <= u32::MAX
                    &&& old(self).rem() =~= spec_encode_tables(ts@) + final(self).rem()
                }
                Err(_) => true,
            },
    {
        let count = self.length(9)?;
        let ghost after_len = self.rem();
        let mut out: Vec<(u8, u32, u32)> = Vec::with_capacity(count);
        let mut i: usize = 0;
        while i < count
            invariant
                i <= count,
                count <= u32::MAX,
                self.wf(),
                self.buf == old(self).buf,
                out@.len() == i,
                after_len =~= spec_tables_body(out@) + self.rem(),
            decreases count - i,
        {
            let t = self.table()?;
            let ghost prev_out = out@;
            out.push(t);
            proof {
                assert(out@.drop_last() =~= prev_out);
                assert(out@.last() == t);
                assert(spec_tables_body(out@) =~= spec_tables_body(prev_out) + spec_encode_table(t));
                assert(after_len =~= spec_tables_body(out@) + self.rem());
            }
            i += 1;
        }
        proof {
            assert(old(self).rem() =~= spec_encode_tables(out@) + self.rem());
        }
        Ok(out)
    }

    pub(super) fn page(&mut self) -> (res: Result<Page, WireError>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).buf == old(self).buf,
            match res {
                Ok(p) => old(self).rem() =~= spec_encode_page(p) + final(self).rem(),
                Err(_) => true,
            },
    {
        let arena = self.word()?;
        let offset = self.long()?;
        let bytes = self.long()?;
        let page = Page { arena, offset, bytes };
        proof {
            assert(old(self).rem() =~= spec_encode_page(page) + self.rem());
        }
        Ok(page)
    }

    pub(super) fn pages(&mut self) -> (res: Result<Vec<Page>, WireError>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).buf == old(self).buf,
            match res {
                Ok(ps) => {
                    &&& ps@.len() <= u32::MAX
                    &&& old(self).rem() =~= spec_encode_pages(ps@) + final(self).rem()
                }
                Err(_) => true,
            },
    {
        let count = self.length(20)?;
        let ghost after_len = self.rem();
        let mut out: Vec<Page> = Vec::with_capacity(count);
        let mut i: usize = 0;
        while i < count
            invariant
                i <= count,
                count <= u32::MAX,
                self.wf(),
                self.buf == old(self).buf,
                out@.len() == i,
                after_len =~= spec_pages_body(out@) + self.rem(),
            decreases count - i,
        {
            let p = self.page()?;
            let ghost prev_out = out@;
            out.push(p);
            proof {
                assert(out@.drop_last() =~= prev_out);
                assert(out@.last() == p);
                assert(spec_pages_body(out@) =~= spec_pages_body(prev_out) + spec_encode_page(p));
                assert(after_len =~= spec_pages_body(out@) + self.rem());
            }
            i += 1;
        }
        proof {
            assert(old(self).rem() =~= spec_encode_pages(out@) + self.rem());
        }
        Ok(out)
    }

    pub(super) fn location(&mut self) -> (res: Result<Location, WireError>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).buf == old(self).buf,
            match res {
                Ok(l) => old(self).rem() =~= spec_encode_location(l) + final(self).rem(),
                Err(_) => true,
            },
    {
        let tag = self.byte()?;
        let ghost r1 = self.rem();
        if tag == 0 {
            let page = self.page()?;
            proof {
                assert(old(self).rem() =~= seq![0u8] + r1);
                assert(old(self).rem() =~= spec_encode_location(Location::Page(page)) + self.rem());
            }
            Ok(Location::Page(page))
        } else if tag == 1 {
            let tier = self.word()?;
            proof {
                assert(old(self).rem() =~= seq![1u8] + r1);
                assert(old(self).rem() =~= spec_encode_location(Location::Tier(tier)) + self.rem());
            }
            Ok(Location::Tier(tier))
        } else {
            Err(wire_err_u8("a location states kind ", tag, ""))
        }
    }

    pub(super) fn copy_of(&mut self) -> (res: Result<Option<Location>, WireError>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).buf == old(self).buf,
            match res {
                Ok(c) => old(self).rem() =~= spec_encode_copy_of(c) + final(self).rem(),
                Err(_) => true,
            },
    {
        if self.flag()? {
            let ghost r1 = self.rem();
            let location = self.location()?;
            proof {
                assert(old(self).rem() =~= seq![1u8] + r1);
                assert(old(self).rem() =~= spec_encode_copy_of(Some(location)) + self.rem());
            }
            Ok(Some(location))
        } else {
            Ok(None)
        }
    }

    pub(super) fn demand(&mut self) -> (res: Result<Demand, WireError>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).buf == old(self).buf,
            match res {
                Ok(d) => old(self).rem() =~= spec_encode_demand(d) + final(self).rem(),
                Err(_) => true,
            },
    {
        let ghost r0 = self.rem();
        let owner = OwnerId(self.long()?);
        let ghost r1 = self.rem();
        let context = self.word()?;
        let ghost r2 = self.rem();
        let position = self.word()?;
        let ghost r3 = self.rem();
        let arena = self.word()?;
        let ghost r4 = self.rem();
        let bytes = self.long()?;
        let ghost r5 = self.rem();
        let align = self.long()?;
        let ghost r6 = self.rem();
        let optional = self.flag()?;
        let ghost r7 = self.rem();
        let copy_of = self.copy_of()?;
        let demand = Demand { owner, context, position, arena, bytes, align, optional, copy_of };
        proof {
            let b1 = spec_u64_to_le_bytes(owner.0);
            let b2 = b1 + spec_u32_to_le_bytes(context);
            let b3 = b2 + spec_u32_to_le_bytes(position);
            let b4 = b3 + spec_u32_to_le_bytes(arena);
            let b5 = b4 + spec_u64_to_le_bytes(bytes);
            let b6 = b5 + spec_u64_to_le_bytes(align);
            let b7 = b6 + seq![if optional { 1u8 } else { 0u8 }];
            let b8 = b7 + spec_encode_copy_of(copy_of);
            lemma_seq_step(Seq::empty(), b1, r1, r0);
            lemma_seq_step(b1, spec_u32_to_le_bytes(context), r2, r1);
            lemma_seq_step(b2, spec_u32_to_le_bytes(position), r3, r2);
            lemma_seq_step(b3, spec_u32_to_le_bytes(arena), r4, r3);
            lemma_seq_step(b4, spec_u64_to_le_bytes(bytes), r5, r4);
            lemma_seq_step(b5, spec_u64_to_le_bytes(align), r6, r5);
            lemma_seq_step(b6, seq![if optional { 1u8 } else { 0u8 }], r7, r6);
            lemma_seq_step(b7, spec_encode_copy_of(copy_of), self.rem(), r7);
            assert(Seq::<u8>::empty() + r0 =~= r0);
            assert(spec_encode_demand(demand) == b8);
        }
        Ok(demand)
    }

    pub(super) fn demands(&mut self) -> (res: Result<Vec<Demand>, WireError>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).buf == old(self).buf,
            match res {
                Ok(ds) => {
                    &&& ds@.len() <= u32::MAX
                    &&& old(self).rem() =~= spec_encode_demands(ds@) + final(self).rem()
                }
                Err(_) => true,
            },
    {
        let count = self.length(38)?;
        let ghost after_len = self.rem();
        let mut out: Vec<Demand> = Vec::with_capacity(count);
        let mut i: usize = 0;
        while i < count
            invariant
                i <= count,
                count <= u32::MAX,
                self.wf(),
                self.buf == old(self).buf,
                out@.len() == i,
                after_len =~= spec_demands_body(out@) + self.rem(),
            decreases count - i,
        {
            let d = self.demand()?;
            let ghost prev_out = out@;
            out.push(d);
            proof {
                assert(out@.drop_last() =~= prev_out);
                assert(out@.last() == d);
                assert(spec_demands_body(out@) =~= spec_demands_body(prev_out) + spec_encode_demand(d));
                assert(after_len =~= spec_demands_body(out@) + self.rem());
            }
            i += 1;
        }
        proof {
            assert(old(self).rem() =~= spec_encode_demands(out@) + self.rem());
        }
        Ok(out)
    }

    pub(super) fn offset(&mut self) -> (res: Result<Option<u64>, WireError>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).buf == old(self).buf,
            match res {
                Ok(o) => old(self).rem() =~= spec_encode_offset(o) + final(self).rem(),
                Err(_) => true,
            },
    {
        if self.flag()? {
            let ghost r1 = self.rem();
            let offset = self.long()?;
            proof {
                assert(old(self).rem() =~= seq![1u8] + r1);
                assert(old(self).rem() =~= spec_encode_offset(Some(offset)) + self.rem());
            }
            Ok(Some(offset))
        } else {
            Ok(None)
        }
    }

    pub(super) fn offsets(&mut self) -> (res: Result<Vec<Option<u64>>, WireError>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).buf == old(self).buf,
            match res {
                Ok(os) => {
                    &&& os@.len() <= u32::MAX
                    &&& old(self).rem() =~= spec_encode_offsets(os@) + final(self).rem()
                }
                Err(_) => true,
            },
    {
        let count = self.length(1)?;
        let ghost after_len = self.rem();
        let mut out: Vec<Option<u64>> = Vec::with_capacity(count);
        let mut i: usize = 0;
        while i < count
            invariant
                i <= count,
                count <= u32::MAX,
                self.wf(),
                self.buf == old(self).buf,
                out@.len() == i,
                after_len =~= spec_offsets_body(out@) + self.rem(),
            decreases count - i,
        {
            let o = self.offset()?;
            let ghost prev_out = out@;
            out.push(o);
            proof {
                assert(out@.drop_last() =~= prev_out);
                assert(out@.last() == o);
                assert(spec_offsets_body(out@) =~= spec_offsets_body(prev_out) + spec_encode_offset(o));
                assert(after_len =~= spec_offsets_body(out@) + self.rem());
            }
            i += 1;
        }
        proof {
            assert(old(self).rem() =~= spec_encode_offsets(out@) + self.rem());
        }
        Ok(out)
    }

    pub(super) fn moves(&mut self) -> (res: Result<Vec<(Page, Location)>, WireError>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).buf == old(self).buf,
            match res {
                Ok(ms) => {
                    &&& ms@.len() <= u32::MAX
                    &&& old(self).rem() =~= spec_encode_moves(ms@) + final(self).rem()
                }
                Err(_) => true,
            },
    {
        let count = self.length(25)?;
        let ghost after_len = self.rem();
        let mut out: Vec<(Page, Location)> = Vec::with_capacity(count);
        let mut i: usize = 0;
        while i < count
            invariant
                i <= count,
                count <= u32::MAX,
                self.wf(),
                self.buf == old(self).buf,
                out@.len() == i,
                after_len =~= spec_moves_body(out@) + self.rem(),
            decreases count - i,
        {
            let ghost r0 = self.rem();
            let page = self.page()?;
            let ghost r1 = self.rem();
            let to = self.location()?;
            let m = (page, to);
            let ghost prev_out = out@;
            out.push(m);
            proof {
                lemma_seq_step(Seq::empty(), spec_encode_page(page), r1, r0);
                lemma_seq_step(spec_encode_page(page), spec_encode_location(to), self.rem(), r1);
                assert(Seq::<u8>::empty() + r0 =~= r0);
                assert(r0 =~= spec_encode_move(m) + self.rem());
                assert(out@.drop_last() =~= prev_out);
                assert(out@.last() == m);
                assert(spec_moves_body(out@) =~= spec_moves_body(prev_out) + spec_encode_move(m));
                assert(after_len =~= spec_moves_body(out@) + self.rem());
            }
            i += 1;
        }
        proof {
            assert(old(self).rem() =~= spec_encode_moves(out@) + self.rem());
        }
        Ok(out)
    }

    pub(super) fn reaches(&mut self) -> (res: Result<Vec<(u8, u32)>, WireError>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).buf == old(self).buf,
            match res {
                Ok(rs) => {
                    &&& rs@.len() <= u32::MAX
                    &&& old(self).rem() =~= spec_encode_reaches(rs@) + final(self).rem()
                }
                Err(_) => true,
            },
    {
        let count = self.length(5)?;
        let ghost after_len = self.rem();
        let mut out: Vec<(u8, u32)> = Vec::with_capacity(count);
        let mut i: usize = 0;
        while i < count
            invariant
                i <= count,
                count <= u32::MAX,
                self.wf(),
                self.buf == old(self).buf,
                out@.len() == i,
                after_len =~= spec_reaches_body(out@) + self.rem(),
            decreases count - i,
        {
            let ghost r0 = self.rem();
            let class = self.byte()?;
            let ghost r1 = self.rem();
            let through = self.word()?;
            let reach = (class, through);
            let ghost prev_out = out@;
            out.push(reach);
            proof {
                lemma_seq_step(Seq::empty(), seq![class], r1, r0);
                lemma_seq_step(seq![class], spec_u32_to_le_bytes(through), self.rem(), r1);
                assert(Seq::<u8>::empty() + r0 =~= r0);
                assert(r0 =~= spec_encode_reach(reach) + self.rem());
                assert(out@.drop_last() =~= prev_out);
                assert(out@.last() == reach);
                assert(spec_reaches_body(out@) =~= spec_reaches_body(prev_out) + spec_encode_reach(reach));
                assert(after_len =~= spec_reaches_body(out@) + self.rem());
            }
            i += 1;
        }
        proof {
            assert(old(self).rem() =~= spec_encode_reaches(out@) + self.rem());
        }
        Ok(out)
    }

    pub(super) fn items(&mut self) -> (res: Result<Vec<OwnerItems>, WireError>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).buf == old(self).buf,
            match res {
                Ok(is) => {
                    &&& is@.len() <= u32::MAX
                    &&& forall|k: int| 0 <= k < is@.len() ==> (#[trigger] is@[k]).1@.len() <= u32::MAX
                    &&& old(self).rem() =~= spec_encode_items(is@) + final(self).rem()
                }
                Err(_) => true,
            },
    {
        let count = self.length(12)?;
        let ghost after_len = self.rem();
        let mut out: Vec<(OwnerId, Vec<(u8, u32)>)> = Vec::with_capacity(count);
        let mut i: usize = 0;
        while i < count
            invariant
                i <= count,
                count <= u32::MAX,
                self.wf(),
                self.buf == old(self).buf,
                out@.len() == i,
                forall|k: int| 0 <= k < out@.len() ==> (#[trigger] out@[k]).1@.len() <= u32::MAX,
                after_len =~= spec_items_body(out@) + self.rem(),
            decreases count - i,
        {
            let ghost r0 = self.rem();
            let owner = OwnerId(self.long()?);
            let ghost r1 = self.rem();
            let reaches = self.reaches()?;
            let ghost encoded = spec_encode_reaches(reaches@);
            let item = (owner, reaches);
            let ghost prev_out = out@;
            out.push(item);
            proof {
                lemma_seq_step(Seq::empty(), spec_u64_to_le_bytes(owner.0), r1, r0);
                lemma_seq_step(spec_u64_to_le_bytes(owner.0), encoded, self.rem(), r1);
                assert(Seq::<u8>::empty() + r0 =~= r0);
                assert(r0 =~= spec_encode_item(item) + self.rem());
                assert(out@.drop_last() =~= prev_out);
                assert(out@.last() == item);
                assert(spec_items_body(out@) =~= spec_items_body(prev_out) + spec_encode_item(item));
                assert(after_len =~= spec_items_body(out@) + self.rem());
            }
            i += 1;
        }
        proof {
            assert(old(self).rem() =~= spec_encode_items(out@) + self.rem());
        }
        Ok(out)
    }

    pub(super) fn placed_blocks(&mut self) -> (res: Result<Vec<(u8, u32, Vec<Page>)>, WireError>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).buf == old(self).buf,
            match res {
                Ok(bs) => {
                    &&& bs@.len() <= u32::MAX
                    &&& forall|k: int| 0 <= k < bs@.len() ==> (#[trigger] bs@[k]).2@.len() <= u32::MAX
                    &&& old(self).rem() =~= spec_encode_placed_blocks(bs@) + final(self).rem()
                }
                Err(_) => true,
            },
    {
        let count = self.length(9)?;
        let ghost after_len = self.rem();
        let mut out: Vec<(u8, u32, Vec<Page>)> = Vec::with_capacity(count);
        let mut i: usize = 0;
        while i < count
            invariant
                i <= count,
                count <= u32::MAX,
                self.wf(),
                self.buf == old(self).buf,
                out@.len() == i,
                forall|k: int| 0 <= k < out@.len() ==> (#[trigger] out@[k]).2@.len() <= u32::MAX,
                after_len =~= spec_placed_body(out@) + self.rem(),
            decreases count - i,
        {
            let ghost r0 = self.rem();
            let class = self.byte()?;
            let ghost r1 = self.rem();
            let at = self.word()?;
            let ghost r2 = self.rem();
            let pages = self.pages()?;
            let ghost pages_view = pages@;
            let block = (class, at, pages);
            let ghost prev_out = out@;
            out.push(block);
            proof {
                lemma_seq_step(Seq::empty(), seq![class], r1, r0);
                lemma_seq_step(seq![class], spec_u32_to_le_bytes(at), r2, r1);
                lemma_seq_step(seq![class] + spec_u32_to_le_bytes(at), spec_encode_pages(pages_view), self.rem(), r2);
                assert(Seq::<u8>::empty() + r0 =~= r0);
                assert(out@.last() == block);
                assert(r0 =~= spec_encode_placed(out@.last()) + self.rem());
                assert(out@.drop_last() =~= prev_out);
                assert(spec_placed_body(out@) =~= spec_placed_body(prev_out) + spec_encode_placed(out@.last()));
                assert(after_len =~= spec_placed_body(out@) + self.rem());
            }
            i += 1;
        }
        proof {
            assert(old(self).rem() =~= spec_encode_placed_blocks(out@) + self.rem());
        }
        Ok(out)
    }

    pub(super) fn held(&mut self) -> (res: Result<Option<Vec<Page>>, WireError>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).buf == old(self).buf,
            match res {
                Ok(h) => {
                    &&& match h {
                        Some(pages) => pages@.len() <= u32::MAX,
                        None => true,
                    }
                    &&& old(self).rem() =~= spec_encode_held(h) + final(self).rem()
                }
                Err(_) => true,
            },
    {
        if self.flag()? {
            let ghost r1 = self.rem();
            let pages = self.pages()?;
            proof {
                assert(old(self).rem() =~= seq![1u8] + r1);
                assert(old(self).rem() =~= spec_encode_held(Some(pages)) + self.rem());
            }
            Ok(Some(pages))
        } else {
            Ok(None)
        }
    }

    pub(super) fn opt_owner(&mut self) -> (res: Result<Option<OwnerId>, WireError>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).buf == old(self).buf,
            match res {
                Ok(o) => old(self).rem() =~= spec_encode_opt_owner(o) + final(self).rem(),
                Err(_) => true,
            },
    {
        if self.flag()? {
            let ghost r1 = self.rem();
            let owner = OwnerId(self.long()?);
            proof {
                assert(old(self).rem() =~= seq![1u8] + r1);
                assert(old(self).rem() =~= spec_encode_opt_owner(Some(owner)) + self.rem());
            }
            Ok(Some(owner))
        } else {
            Ok(None)
        }
    }

    pub(super) fn stamps(&mut self) -> (res: Result<Stamps, WireError>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).buf == old(self).buf,
            match res {
                Ok(ss) => {
                    &&& spec_valid_stamps(ss@)
                    &&& old(self).rem() =~= spec_encode_stamps(ss@) + final(self).rem()
                }
                Err(_) => true,
            },
    {
        let count = self.length(9)?;
        let ghost after_len = self.rem();
        let mut out: Stamps = Vec::with_capacity(count);
        let mut i: usize = 0;
        while i < count
            invariant
                i <= count,
                count <= u32::MAX,
                self.wf(),
                self.buf == old(self).buf,
                out@.len() == i,
                forall|k: int| 0 <= k < out@.len() ==> spec_valid_group((#[trigger] out@[k]).0),
                after_len =~= spec_stamps_body(out@) + self.rem(),
            decreases count - i,
        {
            let group = self.group()?;
            let seq_num = self.long()?;
            let ghost prev_out = out@;
            out.push((group, seq_num));
            proof {
                assert(out@.drop_last() =~= prev_out);
                assert(out@.last() == (group, seq_num));
                assert(spec_stamps_body(out@)
                    =~= spec_stamps_body(prev_out) + seq![group.0] + spec_u64_to_le_bytes(seq_num));
                assert(after_len =~= spec_stamps_body(out@) + self.rem());
            }
            i += 1;
        }
        proof {
            assert(old(self).rem() =~= spec_encode_stamps(out@) + self.rem());
        }
        Ok(out)
    }

    pub(super) fn reservations(&mut self) -> (res: Result<Vec<(u8, u64)>, WireError>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).buf == old(self).buf,
            match res {
                Ok(rs) => {
                    &&& rs@.len() <= u32::MAX
                    &&& old(self).rem() =~= spec_encode_reservations(rs@) + final(self).rem()
                }
                Err(_) => true,
            },
    {
        let count = self.length(9)?;
        let ghost after_len = self.rem();
        let mut out: Vec<(u8, u64)> = Vec::with_capacity(count);
        let mut i: usize = 0;
        while i < count
            invariant
                i <= count,
                count <= u32::MAX,
                self.wf(),
                self.buf == old(self).buf,
                out@.len() == i,
                after_len =~= spec_reservations_body(out@) + self.rem(),
            decreases count - i,
        {
            let class = self.byte()?;
            let reservation = self.long()?;
            let ghost prev_out = out@;
            out.push((class, reservation));
            proof {
                assert(out@.drop_last() =~= prev_out);
                assert(out@.last() == (class, reservation));
                assert(spec_reservations_body(out@)
                    =~= spec_reservations_body(prev_out) + seq![class]
                        + spec_u64_to_le_bytes(reservation));
                assert(after_len =~= spec_reservations_body(out@) + self.rem());
            }
            i += 1;
        }
        proof {
            assert(old(self).rem() =~= spec_encode_reservations(out@) + self.rem());
        }
        Ok(out)
    }

    pub(super) fn flag(&mut self) -> (res: Result<bool, WireError>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).buf == old(self).buf,
            match res {
                Ok(b) => old(self).rem() =~= seq![if b { 1u8 } else { 0u8 }] + final(self).rem(),
                Err(_) => old(self).rem().len() < 1 || (old(self).rem()[0] != 0 && old(self).rem()[0] != 1),
            },
    {
        match self.byte()? {
            0 => Ok(false),
            1 => Ok(true),
            other => Err(wire_err_u8("", other, " is not a flag")),
        }
    }

    pub(super) fn opt_bytes(&mut self) -> (res: Result<Option<Vec<u8>>, WireError>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).buf == old(self).buf,
            match res {
                Ok(None) => old(self).rem() =~= spec_encode_opt_bytes(None) + final(self).rem(),
                Ok(Some(v)) => {
                    &&& v@.len() <= u32::MAX
                    &&& old(self).rem() =~= spec_encode_opt_bytes(Some(v@)) + final(self).rem()
                }
                Err(_) => true,
            },
    {
        if !self.flag()? {
            return Ok(None);
        }
        let length = self.length(1)?;
        let start = self.take_offset(length)?;
        let mut bytes: Vec<u8> = Vec::with_capacity(length);
        let mut i: usize = 0;
        while i < length
            invariant
                i <= length,
                start <= self.buf.len() - length,
                bytes@ =~= self.buf@.subrange(start as int, (start + i) as int),
            decreases length - i,
        {
            bytes.push(self.buf[start + i]);
            proof {
                assert(self.buf@.subrange(start as int, (start + i + 1) as int)
                    =~= self.buf@.subrange(start as int, (start + i) as int).push(self.buf@[(start + i) as int]));
            }
            i += 1;
        }
        proof {
            assert(bytes@ =~= self.buf@.subrange(start as int, (start + length) as int));
            assert(old(self).rem() =~= spec_encode_opt_bytes(Some(bytes@)) + self.rem());
        }
        Ok(Some(bytes))
    }

    pub(super) fn end(&self) -> (res: Result<(), WireError>)
        requires
            self.wf(),
        ensures
            res.is_ok() <==> self.rem().len() == 0,
    {
        if self.pos == self.buf.len() {
            Ok(())
        } else {
            Err(wire_err("a record has bytes after its last field"))
        }
    }
}

} // verus!
