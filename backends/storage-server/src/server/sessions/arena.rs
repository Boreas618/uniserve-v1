//! The copies of a handoff's arena pages between replicas of other tensor-parallel layouts.
//!
//! A page of a device arena lies inside a rank's units, at any offset its allocator chose, and
//! holds a block of a context: every attention layer's keys and values of the block's positions,
//! or every recurrent layer's state of each field, each layer's part at its place in the page.
//! Each rank states, per class the model
//! splits over the tensor-parallel group, which ranges of the model's axes the bytes of each
//! page hold (`storage::protocol::UnitLayout::arena`): a page's parts, each `rows` rows that
//! concatenate ranges of the field's axes (a key/value plane's row is one position's heads, a
//! convolution window's row one input's query, key and value channels). Two ranks hold the same
//! entries of an axis alike, so each range a destination rank's row holds is copied from the
//! source ranks that hold it: per destination rank, page, part and range, one span per stretch
//! of the range one source rank holds, its rows at each side's row pitch, or one plain copy when
//! the stretch is the whole row on both sides. A stretch several source ranks hold (heads
//! replicated over a group larger than their count) is read from one of them, chosen alike for
//! every page: one on the destination's host before one of another host, then the rank of the
//! destination's part, then the first by part.
//!
//! A page's bytes lie in its rank's one field of the region, unit after unit; a span that would
//! cross the end of a run of the rank's units (a storage of its own) is split there. Spans that
//! continue one another are joined.
//!
//! Each side's pages of a block are numbered as the session's class states them (one, the block),
//! and a page's parts in the order each rank describes them, layer by layer. An FP8 part is
//! refused: its scale lies outside the page's bytes, in the engine's per-page state, so no copy
//! of the page carries it.

use std::collections::BTreeMap;

use evoserve::kv::Transport;
use storage::protocol::{ArenaClass, AxisRange, PagePart, Region, Span};

use super::handoff::{self, Rank, RunIndex};
use super::imports::{byte_at, sole_field};
use crate::buffer_pool::NamedPage;

/// One block a handoff copies: its class, the lender's pages of it and the importer's, each in
/// the order the class numbers a block's pages.
pub(super) type Block<'a> = (u8, &'a [NamedPage], &'a [NamedPage]);

/// The description rank `rank` states of arena class `class`; `None` for a rank that describes
/// no page of it.
pub(super) fn described(rank: &Rank, class: u8) -> Option<&ArenaClass> {
    rank.layout
        .as_ref()?
        .arena
        .iter()
        .find(|described| described.class == class)
}

/// One rank of a side with what locates its pages' bytes: its part, its one field of the region
/// and its runs, indexed.
struct Holder<'a> {
    part: u32,
    rank: &'a Rank,
    field: &'a str,
    runs: RunIndex<'a>,
}

impl<'a> Holder<'a> {
    fn new(part: u32, rank: &'a Rank) -> Result<Self, String> {
        Ok(Self {
            part,
            rank,
            field: sole_field(rank)?,
            runs: RunIndex::new(&rank.runs),
        })
    }
}

/// A source rank's part `k` of one page: the rank, the part's description, and the page's first
/// byte in the rank's part of the region.
struct Held<'a, 'b> {
    holder: &'b Holder<'a>,
    part: &'b PagePart,
    page: u64,
}

/// One copy before it is placed in storage: `rows` rows of `bytes` from byte `source` of the
/// source rank's part of the region to byte `destination` of the destination rank's, at the two
/// pitches (zero for one row).
struct Copy {
    source: u64,
    destination: u64,
    bytes: u64,
    rows: u64,
    source_pitch: u64,
    destination_pitch: u64,
}

/// The spans that copy `blocks` from the lender's ranks `source` into the importer's ranks
/// `destination`, by part, each end of another host reached over `transport`, every rank of
/// both sides describing each block's class.
///
/// # Errors
///
/// A rank that describes no page of a block's class; a block of another count of pages than a
/// side describes, or a page of other bytes; a part another rank describes in other rows,
/// another FP8 representation or ranges of other axes, extents or element bytes; a range of a
/// destination part no source rank holds; an FP8 part; a byte no run of its rank holds.
pub(super) fn spans(
    source: &BTreeMap<u32, Rank>,
    destination: &BTreeMap<u32, Rank>,
    blocks: &[Block<'_>],
    transport: Transport,
) -> Result<Vec<Span>, String> {
    let sources = source
        .iter()
        .map(|(&part, rank)| Holder::new(part, rank))
        .collect::<Result<Vec<_>, String>>()?;

    let mut placed = Vec::new();
    for (&part, rank) in destination {
        let target = Holder::new(part, rank)?;
        for &(class, lent, imported) in blocks {
            let wanted = described(rank, class)
                .ok_or_else(|| format!("rank {part} describes no page of class {class}"))?;
            if imported.len() != wanted.pages.len() {
                return Err(format!(
                    "a block of class {class} of {} pages, where rank {part} describes {}",
                    imported.len(),
                    wanted.pages.len()
                ));
            }
            let held = sources
                .iter()
                .map(|holder| {
                    let class_of = described(holder.rank, class).ok_or_else(|| {
                        format!(
                            "rank {} of the lender describes no page of class {class}",
                            holder.part
                        )
                    })?;
                    if lent.len() != class_of.pages.len() {
                        return Err(format!(
                            "a lent block of class {class} of {} pages, where rank {} describes {}",
                            lent.len(),
                            holder.part,
                            class_of.pages.len()
                        ));
                    }
                    Ok((holder, class_of))
                })
                .collect::<Result<Vec<_>, String>>()?;

            for (index, ((_, at, bytes), page)) in imported.iter().zip(&wanted.pages).enumerate() {
                if *bytes != page.bytes {
                    return Err(format!(
                        "a page of {bytes} bytes, where rank {part} describes {}",
                        page.bytes
                    ));
                }
                for (number, want) in page.parts.iter().enumerate() {
                    let parts = held
                        .iter()
                        .map(|&(holder, class_of)| {
                            let (_, read, lent_bytes) = &lent[index];
                            let page = &class_of.pages[index];
                            if *lent_bytes != page.bytes {
                                return Err(format!(
                                    "a lent page of {lent_bytes} bytes, where rank {} describes {}",
                                    holder.part, page.bytes
                                ));
                            }
                            let part = page.parts.get(number).ok_or_else(|| {
                                format!(
                                    "rank {} describes no part {number} of page {index} of class \
                                     {class}",
                                    holder.part
                                )
                            })?;
                            alike(want, part).map_err(|reason| {
                                format!(
                                    "the replicas hold part {number} of page {index} of class \
                                     {class} in other representations: {reason}"
                                )
                            })?;
                            Ok(Held {
                                holder,
                                part,
                                page: *read,
                            })
                        })
                        .collect::<Result<Vec<_>, String>>()?;
                    copy_part(&parts, (&target, *at, want), transport, &mut placed)?;
                }
            }
        }
    }
    Ok(handoff::merge(placed))
}

/// Whether a source rank's part `part` holds what the destination's `want` holds of its axes:
/// the same rows, FP8 representation, and axes in the same order, each of the same extent and
/// element bytes. Why not, otherwise.
fn alike(want: &PagePart, part: &PagePart) -> Result<(), String> {
    if want.rows != part.rows || want.scaled != part.scaled {
        return Err(format!(
            "{} and {} rows, FP8 {} and {}",
            part.rows, want.rows, part.scaled, want.scaled
        ));
    }
    let axes = |part: &PagePart| -> Vec<(u32, u64, u64)> {
        part.ranges
            .iter()
            .map(|range| (range.axis, range.extent, range.element))
            .collect()
    };
    if axes(want) != axes(part) {
        return Err(format!(
            "axes (index, extent, element bytes) {:?} and {:?}",
            axes(part),
            axes(want)
        ));
    }
    Ok(())
}

/// The spans of one destination part `want` of the page at byte `page` of `target`'s part of the
/// region, from the source ranks' same part of the lent page, `parts`.
fn copy_part(
    parts: &[Held<'_, '_>],
    (target, page, want): (&Holder<'_>, u64, &PagePart),
    transport: Transport,
    placed: &mut Vec<Span>,
) -> Result<(), String> {
    if want.scaled {
        return Err(
            "an FP8 part's scale lies outside its page's bytes, which no copy of the page carries"
                .to_owned(),
        );
    }
    let destination_row = want.row_bytes();

    // Where each range begins in a destination row.
    let mut within = 0;
    for (axis, range) in want.ranges.iter().enumerate() {
        let end = range.start + range.count;
        let mut entry = range.start;
        while entry < end {
            let (held, from) = holder_of(parts, target, axis, entry).ok_or_else(|| {
                format!(
                    "no rank of the lender holds entry {entry} of axis {axis} (of {}) that rank {} \
                     holds",
                    range.extent, target.part
                )
            })?;
            let last = end.min(from.start + from.count);
            let bytes = (last - entry) * range.element;
            let source_row = held.part.row_bytes();
            let source_within: u64 = held.part.ranges[..axis].iter().map(AxisRange::bytes).sum();
            let source =
                held.page + held.part.offset + source_within + (entry - from.start) * range.element;
            let destination = page + want.offset + within + (entry - range.start) * range.element;

            // A stretch that is every row's whole on both sides is one plain copy of the part.
            let copy = if want.rows == 1 || (bytes == source_row && bytes == destination_row) {
                Copy {
                    source,
                    destination,
                    bytes: bytes * want.rows,
                    rows: 1,
                    source_pitch: 0,
                    destination_pitch: 0,
                }
            } else {
                Copy {
                    source,
                    destination,
                    bytes,
                    rows: want.rows,
                    source_pitch: source_row,
                    destination_pitch: destination_row,
                }
            };
            place(held.holder, target, copy, transport, placed)?;
            entry = last;
        }
        within += range.bytes();
    }
    Ok(())
}

/// The source rank whose part holds entry `entry` of the `axis`-th axis, with its range of the
/// axis: of several that hold it, one on the destination's host before one of another, then the
/// rank of the destination's part, then the first by part.
fn holder_of<'p, 'a, 'b>(
    parts: &'p [Held<'a, 'b>],
    target: &Holder<'_>,
    axis: usize,
    entry: u64,
) -> Option<(&'p Held<'a, 'b>, &'b AxisRange)> {
    parts
        .iter()
        .filter_map(|held| {
            let range = held.part.ranges.get(axis)?;
            (range.start <= entry && entry < range.start + range.count).then_some((held, range))
        })
        .min_by_key(|(held, _)| {
            (
                held.holder.rank.endpoint != target.rank.endpoint,
                held.holder.part != target.part,
                held.holder.part,
            )
        })
}

/// Places `copy` from `from`'s part of the region into `to`'s in the storages their runs hold,
/// pushing its spans to `placed`, each end of another host reached over `transport`: rows that
/// lie whole in one run on both sides are one span, and a row that crosses the end of a run on a
/// side is copied piece by piece, a piece in each run.
fn place(
    from: &Holder<'_>,
    to: &Holder<'_>,
    copy: Copy,
    transport: Transport,
    placed: &mut Vec<Span>,
) -> Result<(), String> {
    let Copy {
        source,
        destination,
        bytes,
        rows,
        source_pitch,
        destination_pitch,
    } = copy;
    let mut push = |(read, source_offset): (Region, u64),
                    (write, destination_offset): (Region, u64),
                    bytes: u64,
                    rows: u64| {
        let pitched = rows > 1;
        placed.push(Span {
            source: handoff::region_at(from.rank.endpoint.as_deref(), read, transport),
            source_offset,
            destination: handoff::region_at(to.rank.endpoint.as_deref(), write, transport),
            destination_offset,
            bytes,
            rows,
            source_pitch: if pitched { source_pitch } else { 0 },
            destination_pitch: if pitched { destination_pitch } else { 0 },
        });
    };
    // The rows from one whose `bytes` all lie in a run that has `left` bytes from its first.
    let fitting = |left: u64, pitch: u64| match (left >= bytes, pitch) {
        (false, _) => 0,
        (true, 0) => u64::MAX,
        (true, pitch) => (left - bytes) / pitch + 1,
    };

    let mut row = 0;
    while row < rows {
        let (read, read_left) = byte_at(&from.runs, from.field, source + row * source_pitch)?;
        let (write, write_left) =
            byte_at(&to.runs, to.field, destination + row * destination_pitch)?;
        let whole = (rows - row)
            .min(fitting(read_left, source_pitch))
            .min(fitting(write_left, destination_pitch));
        if whole > 0 {
            push(read, write, bytes, whole);
            row += whole;
            continue;
        }

        let mut done = 0;
        while done < bytes {
            let (read, read_left) =
                byte_at(&from.runs, from.field, source + row * source_pitch + done)?;
            let (write, write_left) = byte_at(
                &to.runs,
                to.field,
                destination + row * destination_pitch + done,
            )?;
            let stretch = (bytes - done).min(read_left).min(write_left);
            push(read, write, stretch, 1);
            done += stretch;
        }
        row += 1;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use storage::protocol::{ArenaPage, UnitLayout, UnitRun};
    use storage::{Key, Location};

    use super::*;

    /// The bytes of one unit of a rank's part of the arena region. A rank's part is eight units
    /// in two storages (runs) of four, so a page across byte `4 * UNIT` crosses the end of a run.
    const UNIT: u64 = 1024;
    /// The positions of an attention page, and the bytes of one key/value head of a position.
    const POSITIONS: u64 = 4;
    const HEAD: u64 = 16;
    /// The key/value heads of the model's attention layers.
    const HEADS: u64 = 4;

    fn key(side: u8, part: u32, storage: u8) -> Key {
        let mut key = [0; 32];
        key[0] = side;
        key[1] = part as u8;
        key[2] = storage;
        Key(key)
    }

    /// Where byte `byte` of a rank's part lies: its storage and offset there, as the rank's two
    /// runs of four units hold it.
    fn address(side: u8, part: u32, byte: u64) -> (Key, usize) {
        let unit = byte / UNIT;
        let storage = (unit / 4) as u8;
        let offset = (unit % 4) * UNIT + byte % UNIT;
        (key(side, part, storage), offset as usize)
    }

    /// A rank of `side` describing `class`, its part on the host whose server is `endpoint`.
    fn rank(side: u8, part: u32, endpoint: Option<&str>, class: ArenaClass) -> Rank {
        let run = |storage: u8| UnitRun {
            field: "arena".to_owned(),
            key: key(side, part, storage),
            location: Location::Host { numa_node: None },
            first: 4 * u32::from(storage),
            count: 4,
            offset: 0,
            bytes: UNIT,
        };
        Rank {
            endpoint: endpoint.map(str::to_owned),
            runs: vec![run(0), run(1)],
            layout: Some(UnitLayout {
                columns: 1,
                classes: Vec::new(),
                arena: vec![class],
            }),
        }
    }

    fn range(axis: u32, extent: u64, (start, count): (u64, u64), element: u64) -> AxisRange {
        AxisRange {
            axis,
            extent,
            start,
            count,
            element,
        }
    }

    /// The heads rank `rank` of `ranks` holds of [`HEADS`]: its block, or the one head
    /// consecutive ranks share when they outnumber the heads.
    fn heads(rank: u32, ranks: u32) -> (u64, u64) {
        let (rank, ranks) = (u64::from(rank), u64::from(ranks));
        match ranks <= HEADS {
            true => (rank * HEADS / ranks, HEADS / ranks),
            false => (rank / (ranks / HEADS), 1),
        }
    }

    /// An attention class of two layers on rank `rank` of `ranks`: a page a layer, its keys
    /// then its values, each [`POSITIONS`] rows of the rank's heads, from a multiple of 256
    /// bytes.
    fn attention(rank: u32, ranks: u32, scaled: bool) -> ArenaClass {
        let heads = range(0, HEADS, heads(rank, ranks), HEAD);
        let part = |offset| PagePart {
            offset,
            rows: POSITIONS,
            ranges: vec![heads],
            scaled,
        };
        ArenaClass {
            class: 0,
            pages: vec![
                ArenaPage {
                    bytes: 512,
                    parts: vec![part(0), part(256)],
                };
                2
            ],
        }
    }

    /// A gated delta network's class of one layer on rank `rank` of `ranks`: its convolution
    /// window, three inputs of the rank's query, key and value channels, then its matrices, one
    /// row of its value heads.
    fn recurrent(rank: u32, ranks: u32) -> ArenaClass {
        let share = |extent: u64| {
            let each = extent / u64::from(ranks);
            (u64::from(rank) * each, each)
        };
        let window = PagePart {
            offset: 0,
            rows: 3,
            ranges: vec![
                range(0, 8, share(8), 2),
                range(1, 8, share(8), 2),
                range(2, 16, share(16), 2),
            ],
            scaled: false,
        };
        let matrices = PagePart {
            offset: 0,
            rows: 1,
            ranges: vec![range(0, 4, share(4), 64)],
            scaled: false,
        };
        ArenaClass {
            class: 1,
            pages: vec![
                ArenaPage {
                    bytes: 256,
                    parts: vec![window],
                },
                ArenaPage {
                    bytes: 256,
                    parts: vec![matrices],
                },
            ],
        }
    }

    /// The bytes of every storage of a side, by key.
    type Memory = BTreeMap<Key, Vec<u8>>;

    fn memory(side: u8, ranks: u32) -> Memory {
        (0..ranks)
            .flat_map(|part| (0..2).map(move |storage| key(side, part, storage)))
            .map(|key| (key, vec![0; (4 * UNIT) as usize]))
            .collect()
    }

    /// Byte `byte` of entry `entry` of axis `axis` of row `row` of part `part` of a block's page
    /// `page`: the logical content every layout holds a part of.
    fn content(page: usize, part: usize, row: u64, axis: u32, entry: u64, byte: u64) -> u8 {
        (page as u64 * 67 + part as u64 * 41 + row * 29 + u64::from(axis) * 13 + entry * 7 + byte)
            as u8
    }

    /// Writes a block's pages at `pages` (offsets in every rank's part) as ranks laid out as
    /// `classes` hold them.
    fn write(memory: &mut Memory, side: u8, classes: &[ArenaClass], pages: &[u64]) {
        for (part, class) in classes.iter().enumerate() {
            for (index, (page, at)) in class.pages.iter().zip(pages).enumerate() {
                for (number, held) in page.parts.iter().enumerate() {
                    let mut byte = at + held.offset;
                    for row in 0..held.rows {
                        for range in &held.ranges {
                            for entry in range.start..range.start + range.count {
                                for within in 0..range.element {
                                    let (key, offset) = address(side, part as u32, byte);
                                    memory.get_mut(&key).unwrap()[offset] =
                                        content(index, number, row, range.axis, entry, within);
                                    byte += 1;
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    /// Runs `spans` as the Transfer Server runs them: row by row at the pitches.
    fn run(spans: &[Span], from: &Memory, into: &mut Memory) {
        let key = |region: &Region| match region {
            Region::Remote { region, .. } => match region.as_ref() {
                Region::Tensor { key, .. } => *key,
                other => panic!("a span names a tensor, not {other:?}"),
            },
            Region::Tensor { key, .. } => *key,
            other => panic!("a span names a tensor, not {other:?}"),
        };
        for span in spans {
            for row in 0..span.rows {
                let start = (span.source_offset + row * span.source_pitch) as usize;
                let bytes = from[&key(&span.source)][start..start + span.bytes as usize].to_vec();
                let at = (span.destination_offset + row * span.destination_pitch) as usize;
                into.get_mut(&key(&span.destination)).unwrap()[at..at + bytes.len()]
                    .copy_from_slice(&bytes);
            }
        }
    }

    fn side(side: u8, endpoint: Option<&str>, classes: &[ArenaClass]) -> BTreeMap<u32, Rank> {
        classes
            .iter()
            .enumerate()
            .map(|(part, class)| {
                (
                    part as u32,
                    rank(side, part as u32, endpoint, class.clone()),
                )
            })
            .collect()
    }

    /// Named pages of the arena region at `offsets`, each of `bytes`.
    fn named(offsets: &[u64], bytes: u64) -> Vec<NamedPage> {
        offsets
            .iter()
            .map(|offset| ("kv".to_owned(), *offset, bytes))
            .collect()
    }

    /// Lends a block laid out as `from` at `lent` into one laid out as `to` at `imported`, and
    /// compares what the copies wrote with the block written directly in the destination's
    /// layout. Returns the spans.
    fn transfer(
        from: &[ArenaClass],
        to: &[ArenaClass],
        (lent, imported): (&[u64], &[u64]),
    ) -> Vec<Span> {
        let class = to[0].class;
        let bytes = to[0].pages[0].bytes;
        let mut source = memory(1, from.len() as u32);
        write(&mut source, 1, from, lent);

        let (lent, imported) = (named(lent, bytes), named(imported, bytes));
        let placed = spans(
            &side(1, Some("lender:1"), from),
            &side(2, None, to),
            &[(class, &lent, &imported)],
            Transport::Nixl,
        )
        .unwrap();

        let mut copied = memory(2, to.len() as u32);
        run(&placed, &source, &mut copied);
        let mut expected = memory(2, to.len() as u32);
        let at: Vec<u64> = imported.iter().map(|(_, offset, _)| *offset).collect();
        write(&mut expected, 2, to, &at);
        assert_eq!(
            copied,
            expected,
            "{} ranks into {}: the copies write the destination's layout",
            from.len(),
            to.len()
        );
        placed
    }

    fn attention_ranks(ranks: u32) -> Vec<ArenaClass> {
        (0..ranks)
            .map(|rank| attention(rank, ranks, false))
            .collect()
    }

    fn recurrent_ranks(ranks: u32) -> Vec<ArenaClass> {
        (0..ranks).map(|rank| recurrent(rank, ranks)).collect()
    }

    /// An attention page of one rank's every head splits over two ranks' halves of them, and two
    /// ranks' halves gather into one rank's page: each destination row takes its heads from the
    /// rank that holds them, a pitched copy of every position.
    #[test]
    fn attention_pages_reshard_their_heads_between_one_rank_and_two() {
        let pages: (&[u64], &[u64]) = (&[0, 512], &[1024, 2048]);

        let split = transfer(&attention_ranks(1), &attention_ranks(2), pages);
        assert!(split.iter().all(|span| span.rows == POSITIONS));

        let gathered = transfer(&attention_ranks(2), &attention_ranks(1), pages);
        assert!(gathered.iter().all(|span| span.rows == POSITIONS));
    }

    /// Two heads held by four ranks, each head by two of them: a destination rank reads each head
    /// from one rank that holds it, the rank of its own part when that one does, so equal
    /// layouts copy each rank's whole page from the rank of its part.
    #[test]
    fn replicated_heads_are_read_from_one_rank_that_holds_them() {
        let two = |rank, ranks| {
            let mut class = attention(rank, ranks, false);
            for page in &mut class.pages {
                for part in &mut page.parts {
                    let (start, count) = match ranks {
                        4 => (u64::from(rank) / 2, 1),
                        _ => (0, 2),
                    };
                    part.ranges = vec![range(0, 2, (start, count), HEAD)];
                }
            }
            class
        };
        let four: Vec<ArenaClass> = (0..4).map(|rank| two(rank, 4)).collect();
        let one = vec![two(0, 1)];
        let pages: (&[u64], &[u64]) = (&[0, 512], &[1024, 2048]);

        let gathered = transfer(&four, &one, pages);
        // Head 0 from part 0 (the destination's own), head 1 from part 2 (the first of its two).
        let parts: Vec<u8> = gathered
            .iter()
            .map(|span| match &span.source {
                Region::Remote { region, .. } => match region.as_ref() {
                    Region::Tensor { key, .. } => key.0[1],
                    _ => unreachable!(),
                },
                _ => unreachable!(),
            })
            .collect();
        assert!(parts.iter().all(|part| *part == 0 || *part == 2));
        assert!(parts.contains(&0) && parts.contains(&2));

        transfer(&one, &four, pages);
        let same = transfer(&four, &four, pages);
        assert!(same.iter().all(|span| {
            let Region::Remote { region, .. } = &span.source else {
                unreachable!()
            };
            let (Region::Tensor { key: read, .. }, Region::Tensor { key: write, .. }) =
                (region.as_ref(), &span.destination)
            else {
                unreachable!()
            };
            read.0[1] == write.0[1] && span.rows == 1
        }));
    }

    /// A convolution window's row concatenates the rank's query, key and value channels, three
    /// axes: each is resharded on its own between one rank and two, and the matrices by their
    /// heads.
    #[test]
    fn a_window_of_three_slices_reshards_each_slice_on_its_own() {
        let pages: (&[u64], &[u64]) = (&[0, 256], &[1024, 1280]);
        transfer(&recurrent_ranks(1), &recurrent_ranks(2), pages);
        transfer(&recurrent_ranks(2), &recurrent_ranks(1), pages);
        transfer(&recurrent_ranks(2), &recurrent_ranks(2), pages);
    }

    /// A page across the end of a run of its rank's units continues in the next run's storage:
    /// its rows are copied into each, whichever side the page crosses on.
    #[test]
    fn a_page_across_the_end_of_a_run_is_copied_into_each_run() {
        // Byte 4 · UNIT is where the second run begins: the source's fourth row of keys, and the
        // destination window's second row, lie across it.
        let across = 4 * UNIT - 200;
        let placed = transfer(
            &attention_ranks(1),
            &attention_ranks(2),
            (&[across, 0], &[2048, 1024]),
        );
        let storages: std::collections::BTreeSet<u8> = placed
            .iter()
            .filter_map(|span| match &span.source {
                Region::Remote { region, .. } => match region.as_ref() {
                    Region::Tensor { key, .. } => Some(key.0[2]),
                    _ => None,
                },
                _ => None,
            })
            .collect();
        assert_eq!(storages.len(), 2);

        transfer(
            &recurrent_ranks(2),
            &recurrent_ranks(1),
            (&[1024, 1280], &[4 * UNIT - 100, 0]),
        );
    }

    /// Equal layouts copy each part whole, one plain copy, and parts and pages that follow one
    /// another join: one rank's two consecutive pages of two adjacent parts are one copy, and
    /// two ranks' parts apart from one another one copy each.
    #[test]
    fn equal_layouts_copy_whole_parts_and_join_consecutive_ones() {
        let pages: (&[u64], &[u64]) = (&[0, 512], &[1024, 1536]);

        let one = transfer(&attention_ranks(1), &attention_ranks(1), pages);
        assert_eq!(one.len(), 1);
        assert_eq!((one[0].bytes, one[0].rows), (1024, 1));

        // Each rank's part of 128 bytes lies at 0 and 256 of its page.
        let two = transfer(&attention_ranks(2), &attention_ranks(2), pages);
        assert_eq!(two.len(), 2 * 2 * 2);
        assert!(two.iter().all(|span| span.rows == 1 && span.bytes == 128));
    }

    fn refused(from: &[ArenaClass], to: &[ArenaClass]) -> String {
        let pages = named(&[0, 512], to[0].pages[0].bytes);
        spans(
            &side(1, None, from),
            &side(2, None, to),
            &[(to[0].class, &pages, &pages)],
            Transport::Nixl,
        )
        .unwrap_err()
    }

    /// A destination's range no source rank holds, a source part of other axes, or an FP8 part
    /// refuse the import, which the request then computes again.
    #[test]
    fn uncovered_ranges_other_axes_and_fp8_parts_are_refused() {
        // The lender's rank of the second half of the heads is missing.
        let half = vec![attention(0, 2, false)];
        assert!(refused(&half, &attention_ranks(1)).contains("no rank of the lender holds"));

        let mut other = attention(0, 1, false);
        for page in &mut other.pages {
            for part in &mut page.parts {
                part.ranges[0].extent = 8;
                part.ranges[0].count = 8;
                part.ranges[0].element = HEAD / 2;
            }
        }
        assert!(refused(&[other], &attention_ranks(1)).contains("other representations"));

        let scaled = |ranks| {
            (0..ranks)
                .map(|rank| attention(rank, ranks, true))
                .collect()
        };
        let from: Vec<ArenaClass> = scaled(2);
        let to: Vec<ArenaClass> = scaled(1);
        assert!(refused(&from, &to).contains("FP8"));
    }
}
